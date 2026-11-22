import Testing
import Foundation
import CoreGraphics
import CoreVideo
import CoreML
import ImageIO
import simd
import FoveaCore
import FoveaGeometry
import FoveaCapture
import FoveaVision
import FoveaCalibration
import FoveaControl
import FoveaEngine

// MARK: - Test Assets & Helpers

private struct GoldenOutputs: Decodable {
    struct Portrait: Decodable {
        struct FaceDetector: Decodable {
            let score: Double
        }
        struct FaceLandmarker: Decodable {
            let faceFlag: Double
            let leftIrisCenterFramePx: [Double]
            let rightIrisCenterFramePx: [Double]
            let noseTipFramePx: [Double]
        }
        struct FaceBlendshapes: Decodable {
            let key: [String: Double]
        }
        struct GazeRef: Decodable {
            let pitchRad: Double
            let yawRad: Double
            let pitchDeg: Double
            let yawDeg: Double
            let vectorNCS: [Double]
        }

        let frameSize: [Int]
        let faceDetector: FaceDetector
        let faceLandmarker: FaceLandmarker
        let faceBlendshapes: FaceBlendshapes
        let mobileOneGaze: GazeRef
        let uniGazeB16: GazeRef
    }

    struct VideoSpec: Decodable {
        let width: Int
        let height: Int
        let fps: Int
        let numFrames: Int
    }

    let videoAsset: String
    let videoSpec: VideoSpec
    let portraits: [String: Portrait]
}

private enum E2ETestAssetError: Error, CustomStringConvertible {
    case directoryNotFound(String)
    case imageLoadFailed(String)
    case pixelBufferCreationFailed(Int, Int, CVReturn)
    case bitmapContextFailed(Int, Int)

    var description: String {
        switch self {
        case .directoryNotFound(let path):
            return "Repository models directory not found at: \(path)"
        case .imageLoadFailed(let path):
            return "Failed to decode image via CGImageSource at: \(path)"
        case .pixelBufferCreationFailed(let w, let h, let status):
            return "Failed to allocate \(w)x\(h) BGRA CVPixelBuffer (status=\(status))"
        case .bitmapContextFailed(let w, let h):
            return "Failed to create \(w)x\(h) BGRA CGContext"
        }
    }
}

/// Locates `<repo>/models` deterministically relative to `#filePath`.
private func locateRepoModelsDirectory(filePath: StaticString = #filePath) throws -> URL {
    let sourceURL = URL(fileURLWithPath: "\(filePath)")
    let repoRoot = sourceURL
        .deletingLastPathComponent() // FoveaTests
        .deletingLastPathComponent() // Tests
        .deletingLastPathComponent() // Fovea
        .deletingLastPathComponent() // repo root
    let modelsURL = repoRoot.appendingPathComponent("models", isDirectory: true)
    var isDir: ObjCBool = false
    guard FileManager.default.fileExists(atPath: modelsURL.path, isDirectory: &isDir), isDir.boolValue else {
        throw E2ETestAssetError.directoryNotFound(modelsURL.path)
    }
    return modelsURL
}

/// Decodes a JPEG/PNG image via `CGImageSource` and renders it into an IOSurface-backed `32BGRA` `CVPixelBuffer`.
private func loadBGRAPixelBuffer(from imageURL: URL) throws -> CVPixelBuffer {
    guard let source = CGImageSourceCreateWithURL(imageURL as CFURL, nil),
          let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
        throw E2ETestAssetError.imageLoadFailed(imageURL.path)
    }

    let width = cgImage.width
    let height = cgImage.height
    var pixelBuffer: CVPixelBuffer?
    let attrs: [CFString: Any] = [
        kCVPixelBufferCGImageCompatibilityKey: true,
        kCVPixelBufferCGBitmapContextCompatibilityKey: true,
        kCVPixelBufferMetalCompatibilityKey: true,
        kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any]
    ]
    let status = CVPixelBufferCreate(
        kCFAllocatorDefault,
        width,
        height,
        kCVPixelFormatType_32BGRA,
        attrs as CFDictionary,
        &pixelBuffer
    )
    guard status == kCVReturnSuccess, let buffer = pixelBuffer else {
        throw E2ETestAssetError.pixelBufferCreationFailed(width, height, status)
    }

    CVPixelBufferLockBaseAddress(buffer, [])
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }

    guard let baseAddress = CVPixelBufferGetBaseAddress(buffer) else {
        throw E2ETestAssetError.bitmapContextFailed(width, height)
    }
    let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue

    guard let ctx = CGContext(
        data: baseAddress,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: bytesPerRow,
        space: colorSpace,
        bitmapInfo: bitmapInfo
    ) else {
        throw E2ETestAssetError.bitmapContextFailed(width, height)
    }

    ctx.interpolationQuality = .high
    ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
    return buffer
}

private func angularDeviationDegrees(from a: SIMD3<Double>, to b: SIMD3<Double>) -> Double {
    let dot = simd_clamp(simd_dot(simd_normalize(a), simd_normalize(b)), -1.0, 1.0)
    return Radians(acos(dot)).degrees.value
}

private func medianOf(_ values: [Double]) -> Double {
    guard !values.isEmpty else { return 0.0 }
    let sorted = values.sorted()
    let mid = sorted.count / 2
    if sorted.count % 2 == 1 {
        return sorted[mid]
    }
    return 0.5 * (sorted[mid - 1] + sorted[mid])
}

/// Thread-safe collector used when streaming `VideoFileFrameSource` into `FoveaEngine`.
private final class VideoPassCollector: @unchecked Sendable {
    private let lock = NSLock()
    private var _pts: [Double] = []
    private var _sequences: [UInt64] = []
    private var _samples: [GazeSample] = []
    private var _frameLatenciesMs: [Double] = []

    func append(pts: Double, sequence: UInt64, sample: GazeSample, latencyMs: Double) {
        lock.withLock {
            _pts.append(pts)
            _sequences.append(sequence)
            _samples.append(sample)
            _frameLatenciesMs.append(latencyMs)
        }
    }

    func snapshot() -> (pts: [Double], sequences: [UInt64], samples: [GazeSample], latenciesMs: [Double]) {
        lock.withLock { (_pts, _sequences, _samples, _frameLatenciesMs) }
    }
}

// MARK: - End-to-End Real Core ML & Video Integration Suite

@Suite("End-to-End Real Core ML & Video Integration", .serialized)
struct EndToEndCoreMLTests {

    // MARK: Test 1 — Real ModelRegistry Loading, Strict SHA-256 Verification & ANE Warmup

    @Test("Test 1: Real ModelRegistry loads all 5 slots with strict SHA-256 verification and ANE warmup")
    func modelRegistryStrictSHA256AndANEWarmup() throws {
        let modelsDir = try locateRepoModelsDirectory()
        let registry = try ModelRegistry(
            modelsDirectory: modelsDir,
            computeUnits: .cpuAndNeuralEngine,
            checksumPolicy: .strict
        )

        let manifest = try #require(registry.manifest, "models/manifest.json must decode cleanly")
        #expect(manifest.schemaVersion == 1)
        #expect(manifest.models.count == 5, "Expected 5 model entries in manifest.json")
        #expect(registry.computeUnits == .cpuAndNeuralEngine)

        let expectedSlots: [ModelSlot] = [
            .faceDetector,
            .faceLandmarker,
            .faceBlendshapes,
            .gazeMobileOne,
            .gazeUniGaze
        ]

        var loadedBySlot: [ModelSlot: LoadedModel] = [:]
        for slot in expectedSlots {
            #expect(registry.isAvailable(slot: slot), "Slot \(slot.rawValue) must exist on disk")

            let loadTimer = StageTimer()
            let loaded = try registry.load(slot: slot)
            let loadMs = loadTimer.elapsed.milliseconds
            loadedBySlot[slot] = loaded

            let entry = try #require(loaded.entry, "Slot \(slot.rawValue) must have a manifest entry")
            #expect(entry.sha256.count == 64, "SHA-256 hex digest must be 64 characters for \(slot.rawValue)")

            // Explicitly cross-check deterministic Data/com.apple.CoreML/* SHA-256 against manifest.json.
            let actualSHA256 = try ModelRegistry.coreMLDataSHA256(at: loaded.packageURL)
            #expect(
                actualSHA256 == entry.sha256.lowercased(),
                "SHA-256 mismatch for \(slot.rawValue): expected \(entry.sha256), actual \(actualSHA256)"
            )

            print(String(
                format: "[E2E Test 1] Loaded %-16s (%s) in %6.1f ms | sha256=%s... OK",
                (slot.rawValue as NSString).utf8String!,
                (entry.filename as NSString).utf8String!,
                loadMs,
                (String(actualSHA256.prefix(12)) as NSString).utf8String!
            ))
        }

        // Verify introspected Core ML I/O specifications for all 5 models.
        let detInsp = try #require(loadedBySlot[.faceDetector]?.inspection)
        let detIn = try #require(detInsp.input(preferredName: "image"))
        #expect(detIn.imageSize?.width == 128 && detIn.imageSize?.height == 128)
        #expect(detInsp.output(named: "regressors")?.elementCount == 896 * 16)
        #expect(detInsp.output(named: "classificators")?.elementCount == 896)

        let lmInsp = try #require(loadedBySlot[.faceLandmarker]?.inspection)
        let lmIn = try #require(lmInsp.input(preferredName: "image"))
        #expect(lmIn.imageSize?.width == 256 && lmIn.imageSize?.height == 256)
        #expect(lmInsp.output(named: "landmarks")?.elementCount == 478 * 3)
        #expect(lmInsp.output(named: "face_flag")?.elementCount == 1)

        let bsInsp = try #require(loadedBySlot[.faceBlendshapes]?.inspection)
        let bsIn = try #require(bsInsp.input(preferredName: "landmarks"))
        if case .multiArray(let shape, _) = bsIn.kind {
            #expect(shape == [1, 146, 2])
        } else {
            Issue.record("FaceBlendshapes input 'landmarks' must be a multiArray, got \(bsIn.kind)")
        }
        #expect(bsInsp.output(named: "blendshapes")?.elementCount == 52)

        let mobInsp = try #require(loadedBySlot[.gazeMobileOne]?.inspection)
        let mobIn = try #require(mobInsp.input(preferredName: "image"))
        #expect(mobIn.imageSize?.width == 448 && mobIn.imageSize?.height == 448)
        #expect(mobInsp.output(named: "yaw_logits")?.elementCount == 90)
        #expect(mobInsp.output(named: "pitch_logits")?.elementCount == 90)

        let uniInsp = try #require(loadedBySlot[.gazeUniGaze]?.inspection)
        let uniIn = try #require(uniInsp.input(preferredName: "image"))
        #expect(uniIn.imageSize?.width == 224 && uniIn.imageSize?.height == 224)
        #expect(uniInsp.output(named: "gaze_pitch_yaw")?.elementCount == 2)

        // Warm up all 5 slots on .cpuAndNeuralEngine (2 dummy inferences each).
        let warmupTimer = StageTimer()
        try registry.warmUp(iterations: 2)
        let warmupMs = warmupTimer.elapsed.milliseconds

        for slot in expectedSlots {
            let loaded = try #require(registry.loadedModel(for: slot))
            #expect(loaded.isWarmedUp, "Slot \(slot.rawValue) must report isWarmedUp == true after warmUp(iterations: 2)")
        }
        print(String(format: "[E2E Test 1] All 5 models warmed up (2x each on CPU_AND_NE) in %.1f ms", warmupMs))
    }

    // MARK: Test 2 — Real Studio Portraits End-to-End (portrait_straight.jpg & portrait_right_up.jpg)

    private struct PortraitRun {
        let detection: FaceDetection
        let landmarks: FaceLandmarksResult
        let blendshapes: FaceBlendshapes
        let headPose: HeadPose
        let uniGaze: GazePrediction
        let uniDirCCS: SIMD3<Double>
        let mobileOne: GazePrediction
        let mobileOneDirCCS: SIMD3<Double>
    }

    private func runPortraitPipeline(
        pixelBuffer: CVPixelBuffer,
        label: String,
        visionEngine: VisionEngine,
        headPoseSolver: HeadPoseSolver
    ) throws -> PortraitRun {
        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        // Reset tracker so BlazeFace performs a fresh full-frame detection on each portrait.
        visionEngine.resetTracking()

        let step = try visionEngine.detectAndTrackLandmarks(in: pixelBuffer)
        let detection = try #require(step.detection, "\(label): BlazeFace must detect face")
        let landmarks = try #require(step.landmarks, "\(label): FaceLandmarker must produce landmarks")
        let blendshapes = try #require(landmarks.blendshapes, "\(label): FaceBlendshapes must produce 52 scores")

        #expect(detection.score > 0.75, "\(label): face score \(detection.score) must exceed 0.75")
        #expect(landmarks.landmarks.count == 478, "\(label): expected 478 landmarks, got \(landmarks.landmarks.count)")
        #expect(landmarks.presenceScore > 0.85, "\(label): presenceScore \(landmarks.presenceScore) must exceed 0.85")
        #expect(blendshapes.allScores.count == 52)

        let intrinsics = CameraIntrinsics.prior(
            horizontalFieldOfView: Degrees(55.0),
            width: w,
            height: h
        )
        let lm2D = landmarks.landmarks.map { SIMD2<Double>($0.x, $0.y) }
        let poseEst = try #require(
            headPoseSolver.solve(allUndistortedLandmarks: lm2D, intrinsics: intrinsics, faceScale: 1.0, previousPose: nil),
            "\(label): HeadPoseSolver must succeed on 478 landmarks"
        )
        let normTransform = try #require(
            NormalizationTransform.forFace(headPose: poseEst.pose, intrinsics: intrinsics, faceScale: 1.0, spec: .uniGazeFace),
            "\(label): NormalizationTransform.forFace must succeed"
        )

        // Run UniGaze-B/16 on Zhang-normalized 224x224 face crop.
        let uniOut = try visionEngine.normalizeAndPredictGaze(
            from: pixelBuffer,
            inverseHomography: normTransform.inverseWarp,
            outputSize: 224,
            photometric: .default,
            faceConfidence: landmarks.presenceScore,
            preferredModel: .uniGazeB16
        )
        let uniDirCCS = normTransform.denormalize(
            pitch: uniOut.prediction.pitch,
            yaw: uniOut.prediction.yaw,
            convention: .uniGaze
        )

        // Run MobileOne-S0 Gaze on Zhang-normalized 448x448 face crop (same virtual camera geometry).
        let mobileSpec = NormalizationSpec(
            outputWidth: 448,
            outputHeight: 448,
            focalLength: 1920.0,
            virtualDistance: Millimeters(600.0)
        )
        let mobileTransform = try #require(
            NormalizationTransform.forFace(headPose: poseEst.pose, intrinsics: intrinsics, faceScale: 1.0, spec: mobileSpec)
        )
        let mobOut = try visionEngine.normalizeAndPredictGaze(
            from: pixelBuffer,
            inverseHomography: mobileTransform.inverseWarp,
            outputSize: 448,
            photometric: .default,
            faceConfidence: landmarks.presenceScore,
            preferredModel: .mobileOneS0
        )
        let mobDirCCS = mobileTransform.denormalize(
            pitch: mobOut.prediction.pitch,
            yaw: mobOut.prediction.yaw,
            convention: .uniGaze
        )

        let uniAngleFromCamera = angularDeviationDegrees(from: uniDirCCS, to: SIMD3(0, 0, -1))
        let mobAngleFromCamera = angularDeviationDegrees(from: mobDirCCS, to: SIMD3(0, 0, -1))
        print(String(
            format: "[E2E Test 2] %-10s | det=%.3f lm=%.3f | lookOutL=%.3f lookInR=%.3f | UniGaze(p=%+.2f°, y=%+.2f°, dir=(%+.3f,%+.3f,%+.3f), dev=%.2f°, %.2fms) | MobileOne(p=%+.2f°, y=%+.2f°, dir=(%+.3f,%+.3f,%+.3f), dev=%.2f°, %.2fms)",
            (label as NSString).utf8String!,
            detection.score,
            landmarks.presenceScore,
            blendshapes.eyeLookOutLeft,
            blendshapes.eyeLookInRight,
            uniOut.prediction.pitch.degrees.value,
            uniOut.prediction.yaw.degrees.value,
            uniDirCCS.x, uniDirCCS.y, uniDirCCS.z,
            uniAngleFromCamera,
            uniOut.gazeMs,
            mobOut.prediction.pitch.degrees.value,
            mobOut.prediction.yaw.degrees.value,
            mobDirCCS.x, mobDirCCS.y, mobDirCCS.z,
            mobAngleFromCamera,
            mobOut.gazeMs
        ))

        return PortraitRun(
            detection: detection,
            landmarks: landmarks,
            blendshapes: blendshapes,
            headPose: poseEst.pose,
            uniGaze: uniOut.prediction,
            uniDirCCS: uniDirCCS,
            mobileOne: mobOut.prediction,
            mobileOneDirCCS: mobDirCCS
        )
    }

    @Test("Test 2: Real studio portraits end-to-end through VisionEngine (BlazeFace, Landmarker, Blendshapes, UniGaze & MobileOne)")
    func realStudioPortraitsEndToEnd() throws {
        let modelsDir = try locateRepoModelsDirectory()
        let assetsDir = modelsDir.appendingPathComponent("test_assets", isDirectory: true)
        let goldenURL = assetsDir.appendingPathComponent("golden_outputs.json")
        let straightURL = assetsDir.appendingPathComponent("portrait_straight.jpg")
        let rightUpURL = assetsDir.appendingPathComponent("portrait_right_up.jpg")

        let goldenData = try Data(contentsOf: goldenURL)
        let golden = try JSONDecoder().decode(GoldenOutputs.self, from: goldenData)
        let goldenStraight = try #require(golden.portraits["straight"])
        let goldenRightUp = try #require(golden.portraits["rightUp"])

        let straightBuffer = try loadBGRAPixelBuffer(from: straightURL)
        let rightUpBuffer = try loadBGRAPixelBuffer(from: rightUpURL)
        #expect(CVPixelBufferGetWidth(straightBuffer) == goldenStraight.frameSize[0])
        #expect(CVPixelBufferGetHeight(straightBuffer) == goldenStraight.frameSize[1])
        #expect(CVPixelBufferGetWidth(rightUpBuffer) == goldenRightUp.frameSize[0])
        #expect(CVPixelBufferGetHeight(rightUpBuffer) == goldenRightUp.frameSize[1])

        let registry = try ModelRegistry(
            modelsDirectory: modelsDir,
            computeUnits: .cpuAndNeuralEngine,
            checksumPolicy: .strict
        )
        let visionEngine = VisionEngine(
            registry: registry,
            normalizer: MetalNormalizer(),
            preferredGazeModel: .uniGazeB16,
            enableVisionFallback: false
        )
        try visionEngine.loadAvailableModels(warmUp: true)
        #expect(visionEngine.hasLandmarker)
        #expect(visionEngine.hasUniGaze)
        #expect(visionEngine.hasMobileOneGaze)

        let headPoseSolver = HeadPoseSolver()
        let straight = try runPortraitPipeline(
            pixelBuffer: straightBuffer,
            label: "straight",
            visionEngine: visionEngine,
            headPoseSolver: headPoseSolver
        )
        let rightUp = try runPortraitPipeline(
            pixelBuffer: rightUpBuffer,
            label: "right_up",
            visionEngine: visionEngine,
            headPoseSolver: headPoseSolver
        )

        // Verify landmark geometry aligns with golden_outputs.json (nose tip & iris centers).
        let straightNose = straight.landmarks.landmarks[1]
        let goldenStraightNose = SIMD2(goldenStraight.faceLandmarker.noseTipFramePx[0], goldenStraight.faceLandmarker.noseTipFramePx[1])
        #expect(
            simd_length(SIMD2(straightNose.x, straightNose.y) - goldenStraightNose) < 25.0,
            "Straight portrait nose tip must match golden reference within 25 px"
        )
        let rightUpNose = rightUp.landmarks.landmarks[1]
        let goldenRightUpNose = SIMD2(goldenRightUp.faceLandmarker.noseTipFramePx[0], goldenRightUp.faceLandmarker.noseTipFramePx[1])
        #expect(
            simd_length(SIMD2(rightUpNose.x, rightUpNose.y) - goldenRightUpNose) < 25.0,
            "Right-up portrait nose tip must match golden reference within 25 px"
        )

        // Straight portrait: gaze points straight toward camera (dir.z < -0.90, deviation from (0,0,-1) < 15°).
        let straightAxis = SIMD3<Double>(0, 0, -1)
        let straightUniDev = angularDeviationDegrees(from: straight.uniDirCCS, to: straightAxis)
        let straightMobDev = angularDeviationDegrees(from: straight.mobileOneDirCCS, to: straightAxis)

        #expect(straight.uniDirCCS.z < -0.90, "Straight UniGaze dir.z=\(straight.uniDirCCS.z) must be < -0.90")
        #expect(straightUniDev < 15.0, "Straight UniGaze angular deviation \(straightUniDev)° must be < 15°")
        #expect(straight.mobileOneDirCCS.z < -0.90, "Straight MobileOne dir.z=\(straight.mobileOneDirCCS.z) must be < -0.90")
        #expect(straightMobDev < 15.0, "Straight MobileOne angular deviation \(straightMobDev)° must be < 15°")

        // Right-up portrait: blendshapes show decisive viewer's-right eye look (> 0.6) vs straight portrait.
        let goldenLookOutL = goldenRightUp.faceBlendshapes.key["eyeLookOutLeft"] ?? 0.9
        let goldenLookInR = goldenRightUp.faceBlendshapes.key["eyeLookInRight"] ?? 0.9
        #expect(goldenLookOutL > 0.6 && goldenLookInR > 0.6)
        #expect(
            rightUp.blendshapes.eyeLookOutLeft > 0.6 || rightUp.blendshapes.eyeLookInRight > 0.6,
            "Right-up blendshapes must indicate strong viewer's-right look (outL=\(rightUp.blendshapes.eyeLookOutLeft), inR=\(rightUp.blendshapes.eyeLookInRight))"
        )
        #expect(rightUp.blendshapes.eyeLookOutLeft > straight.blendshapes.eyeLookOutLeft + 0.4)
        #expect(rightUp.blendshapes.eyeLookInRight > straight.blendshapes.eyeLookInRight + 0.4)

        // Both UniGazeB16 and MobileOneGaze shift strongly toward viewer's right (+X in CCS) vs straight portrait.
        let uniShiftX = rightUp.uniDirCCS.x - straight.uniDirCCS.x
        let mobShiftX = rightUp.mobileOneDirCCS.x - straight.mobileOneDirCCS.x
        #expect(uniShiftX > 0.25, "UniGaze +X shift (\(uniShiftX)) must strongly move toward viewer's right")
        #expect(mobShiftX > 0.10, "MobileOne +X shift (\(mobShiftX)) must move toward viewer's right")
        #expect(rightUp.uniDirCCS.x > straight.uniDirCCS.x)
        #expect(rightUp.mobileOneDirCCS.x > straight.mobileOneDirCCS.x)
    }

    // MARK: Test 3 — Real 60 FPS Video End-to-End Through FoveaEngine (test_face_60fps.mp4)

    @Test("Test 3: Real 60 FPS video end-to-end through FoveaEngine with MobileOneS0 and UniGazeB16 + .fvs SessionRecorder/Reader")
    func real60FPSVideoEndToEndThroughFoveaEngine() async throws {
        let modelsDir = try locateRepoModelsDirectory()
        let videoURL = modelsDir
            .appendingPathComponent("test_assets", isDirectory: true)
            .appendingPathComponent("test_face_60fps.mp4")

        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("fovea-e2e-video-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        // Deterministic MacBook Pro 16" display geometry for reproducible PoR evaluation across hosts.
        let testDisplay = DisplayGeometry(
            displayID: 1,
            name: "Built-in Retina Display",
            frameInPoints: CGRect(x: 0, y: 0, width: 1728, height: 1117),
            physicalWidth: Millimeters(344.245),
            physicalHeight: Millimeters(222.524),
            backingScaleFactor: 2.0,
            isMain: true,
            physicalSizeIsTrustworthy: true
        )
        let testExtrinsics = ScreenExtrinsics.builtInDisplay(
            display: testDisplay,
            safeAreaInsetsTopPoints: 32.0
        )

        struct BackendPassResult {
            let backend: GazeBackendPreference
            let frameCount: Int
            let activeTrackedCount: Int
            let trackingCount: Int
            let validHeadCount: Int
            let validPORCount: Int
            let earlyMeanPorXMM: Double
            let lateMeanPorXMM: Double
            let measuredFPS: Double
            let medianFrameMs: Double
            let fvsRecordCount: Int
        }

        func runVideoPass(backend: GazeBackendPreference) async throws -> BackendPassResult {
            let passDir = tempRoot.appendingPathComponent(backend.rawValue, isDirectory: true)
            var cfg = FoveaConfiguration()
            cfg.gazeBackend = backend
            cfg.enableGeometricIrisFusion = true
            cfg.enableImplicitClickCalibration = false
            cfg.enableLiveLidAngleSensor = false
            cfg.cursorMode = .off
            cfg.gestureMode = .off
            cfg.enableLocalWebSocket = false

            let engine = FoveaEngine(
                configuration: cfg,
                modelsDirectory: modelsDir,
                profileStore: ProfileStore(rootDirectory: passDir.appendingPathComponent("profiles", isDirectory: true)),
                opticsStore: OpticsStore(rootDirectory: passDir.appendingPathComponent("optics", isDirectory: true)),
                mediaKeySender: MockMediaKeySender()
            )
            await engine.prepareModelsAndGeometry()
            engine.configureManualGeometry(
                intrinsics: DeviceOpticsCatalog.cameraIntrinsicsPrior(
                    forModelIdentifier: "Mac16,5",
                    width: 640,
                    height: 480,
                    includeDistortionPrior: false
                ),
                displays: [testDisplay],
                extrinsicsByDisplayID: [testDisplay.displayID: testExtrinsics]
            )

            let fvsURL = passDir.appendingPathComponent("session-\(backend.rawValue).fvs")
            try engine.startRecording(to: fvsURL, protocolName: "e2e-60fps-\(backend.rawValue)")

            let source = try VideoFileFrameSource(
                url: videoURL,
                realtime: false,
                loop: false,
                waitForConsumer: true
            )
            #expect(source.frameWidth == 640)
            #expect(source.frameHeight == 480)
            #expect(abs(source.nominalFrameRate.value - 60.0) < 1.0)

            let collector = VideoPassCollector()
            let wallStart = monotonicSeconds()
            try source.start { frame in
                let t0 = monotonicSeconds()
                let sample = engine.processFrame(frame)
                let latencyMs = (monotonicSeconds() - t0) * 1000.0
                collector.append(
                    pts: frame.presentationTime.value,
                    sequence: frame.sequence,
                    sample: sample,
                    latencyMs: latencyMs
                )
                source.markProcessingFinished()
            }

            let finished = source.waitUntilFinished(timeout: Seconds(30.0))
            let totalWallSec = max(monotonicSeconds() - wallStart, 1e-6)
            engine.stopRecording()
            engine.stop()

            #expect(finished, "\(backend.rawValue): VideoFileFrameSource must finish within 30s")

            let snap = collector.snapshot()
            #expect(snap.pts.count == 60, "\(backend.rawValue): expected 60 decoded frames, got \(snap.pts.count)")
            #expect(snap.samples.count == 60)

            // Verify strictly monotonic PTS with ~60 fps cadence (~16.67 ms per step).
            var deltas: [Double] = []
            deltas.reserveCapacity(max(0, snap.pts.count - 1))
            for i in 1..<snap.pts.count {
                let dt = snap.pts[i] - snap.pts[i - 1]
                #expect(dt > 0, "Frame \(i) PTS must strictly increase (prev=\(snap.pts[i - 1]), curr=\(snap.pts[i]))")
                deltas.append(dt)
            }
            let medianDt = medianOf(deltas)
            #expect(
                medianDt > (1.0 / 65.0) && medianDt < (1.0 / 55.0),
                "Expected ~60 fps PTS interval (~0.01667 s), got \(medianDt) s"
            )

            // Validate HeadPose, PointOfRegard, and active gaze states across all 60 frames.
            var trackingCount = 0
            var activeTrackedCount = 0
            var noFaceCount = 0
            var validHeadCount = 0
            var validPORCount = 0
            var headDistancesMM: [Double] = []
            var earlyPorXMM: [Double] = []
            var latePorXMM: [Double] = []

            for (idx, sample) in snap.samples.enumerated() {
                switch sample.state {
                case .tracking:
                    trackingCount += 1
                    activeTrackedCount += 1
                case .lowConfidence, .offScreen:
                    activeTrackedCount += 1
                case .noFace:
                    noFaceCount += 1
                case .warming, .blink, .paused:
                    break
                }

                if let head = sample.head {
                    let euler = head.eulerAngles
                    let distMM = head.distance.value
                    let finiteEuler = euler.yaw.isFinite && euler.pitch.isFinite && euler.roll.isFinite
                    if finiteEuler && distMM > 150.0 && distMM < 1800.0 {
                        validHeadCount += 1
                        headDistancesMM.append(distMM)
                    }
                }
                if let por = sample.pointOfRegard,
                   por.pointsX.isFinite && por.pointsY.isFinite && por.millimetersX.isFinite && por.millimetersY.isFinite {
                    validPORCount += 1
                    if idx < 15 {
                        earlyPorXMM.append(por.millimetersX.value)
                    } else if idx >= 35 && idx < 55 {
                        latePorXMM.append(por.millimetersX.value)
                    }
                }
            }

            #expect(noFaceCount == 0, "\(backend.rawValue): expected 0 noFace frames, got \(noFaceCount)")
            #expect(activeTrackedCount >= 55, "\(backend.rawValue): expected >=55/60 active face-tracked frames, got \(activeTrackedCount)")
            #expect(validHeadCount >= 55, "\(backend.rawValue): expected >=55/60 valid 3D head poses, got \(validHeadCount)")
            #expect(validPORCount >= 55, "\(backend.rawValue): expected >=55/60 valid PointOfRegard outputs, got \(validPORCount)")

            // Verify real gaze motion across video: straight segment (frames 0..14, screen center ~172 mm) ->
            // subject's leftward gaze (eyeLookOutLeft=0.90, eyeLookInRight=0.91 -> +X_ccs -> left side of screen < 100 mm).
            let earlyMeanX = earlyPorXMM.reduce(0.0, +) / Double(max(earlyPorXMM.count, 1))
            let lateMeanX = latePorXMM.reduce(0.0, +) / Double(max(latePorXMM.count, 1))
            #expect(
                earlyMeanX - lateMeanX > 50.0,
                "\(backend.rawValue): PoR X must shift decisively toward the left side of screen (subject's left, +X_ccs) across video (early=\(earlyMeanX) mm, late=\(lateMeanX) mm)"
            )

            // Measure real end-to-end throughput (decode + vision + geometry + filter + .fvs recording).
            let measuredFPS = Double(snap.samples.count) / totalWallSec
            let medianMs = medianOf(snap.latenciesMs)
            #expect(
                measuredFPS > 60.0,
                "\(backend.rawValue): real end-to-end throughput must exceed 60 FPS on Apple Silicon, got \(String(format: "%.1f", measuredFPS)) FPS (median \(String(format: "%.2f", medianMs)) ms)"
            )

            // Verify deterministic .fvs SessionReader round-trip of all 60 recorded frames.
            let reader = try SessionReader(url: fvsURL)
            #expect(reader.header.protocolName == "e2e-60fps-\(backend.rawValue)")
            let records = try reader.readAllRecords()
            #expect(records.count == 60, "\(backend.rawValue): SessionReader must read back all 60 frames, got \(records.count)")
            for i in 0..<records.count {
                #expect(records[i].sequence == snap.sequences[i])
                #expect(abs(records[i].timestamp.value - snap.pts[i]) < 1e-6)
                #expect(records[i].sample.state == snap.samples[i].state)
                if i > 0 {
                    #expect(records[i].timestamp.value > records[i - 1].timestamp.value)
                }
            }
            let recordsWithLandmarks = records.filter { ($0.landmarks2D?.count ?? 0) == 478 }.count
            #expect(recordsWithLandmarks >= 55, "Recorded .fvs frames should preserve 478 landmarks2D")

            let medianDistMM = medianOf(headDistancesMM)
            print(String(
                format: "[E2E Test 3] %-12s | 60/60 frames | active=%2d (tracking=%2d) head=%2d (med %.1fmm) por=%2d (X: %.1f -> %.1f mm) | %.1f FPS (median %.2f ms/frame, wall %.3fs) | .fvs=%d records OK",
                (backend.rawValue as NSString).utf8String!,
                activeTrackedCount,
                trackingCount,
                validHeadCount,
                medianDistMM,
                validPORCount,
                earlyMeanX,
                lateMeanX,
                measuredFPS,
                medianMs,
                totalWallSec,
                records.count
            ))

            return BackendPassResult(
                backend: backend,
                frameCount: snap.samples.count,
                activeTrackedCount: activeTrackedCount,
                trackingCount: trackingCount,
                validHeadCount: validHeadCount,
                validPORCount: validPORCount,
                earlyMeanPorXMM: earlyMeanX,
                lateMeanPorXMM: lateMeanX,
                measuredFPS: measuredFPS,
                medianFrameMs: medianMs,
                fvsRecordCount: records.count
            )
        }

        let mobileOneResult = try await runVideoPass(backend: .mobileOneS0)
        let uniGazeResult = try await runVideoPass(backend: .uniGazeB16)

        #expect(mobileOneResult.frameCount == 60 && mobileOneResult.fvsRecordCount == 60)
        #expect(uniGazeResult.frameCount == 60 && uniGazeResult.fvsRecordCount == 60)
        #expect(mobileOneResult.measuredFPS > 60.0)
        #expect(uniGazeResult.measuredFPS > 60.0)
    }

    // MARK: Test 4 — Full EvaluationHarness KPI Gate & HTML Report

    @Test("Test 4: Full EvaluationHarness synthetic KPI gate (Protocol 3.1, 3.2, 2D baseline, 1-hour gestures, HTML report)")
    func fullEvaluationHarnessKPIGate() throws {
        let evalTimer = StageTimer()
        let summary = EvaluationHarness.runFullSyntheticEvaluation()
        let evalMs = evalTimer.elapsed.milliseconds

        print(String(
            format: "[E2E Test 4] EvaluationHarness (%.0f ms) | gridMed=%.3f° (P95=%.3f°, SD=%.3f°) | poseMed=%.3f° (P95=%.3f°) | yawShift=%.3f° vs 2D=%.3f° (%.1fx) | zeroCal=%.3f° | FP/hr=%.2f recall=%.1f%%",
            evalMs,
            summary.gridMedianDeg,
            summary.gridP95Deg,
            summary.gridPrecisionSDDeg,
            summary.poseMedianDeg,
            summary.poseP95Deg,
            summary.yawBiasShiftDeg,
            summary.baseline2DYawShiftDeg,
            summary.baseline2DYawShiftDeg / max(summary.yawBiasShiftDeg, 1e-6),
            summary.zeroCalMedianDeg,
            summary.gestureFalsePositivesPerHour,
            summary.gestureRecall * 100.0
        ))

        // Mandatory project KPI gates.
        #expect(summary.gridMedianDeg <= 1.0, "Protocol 3.1 gridMedianDeg=\(summary.gridMedianDeg)° must be <= 1.0°")
        #expect(summary.poseMedianDeg <= 1.6, "Protocol 3.2 poseMedianDeg=\(summary.poseMedianDeg)° must be <= 1.6°")
        #expect(summary.yawBiasShiftDeg <= 0.6, "KEY KPI yawBiasShiftDeg=\(summary.yawBiasShiftDeg)° must be <= 0.6°")
        #expect(summary.zeroCalMedianDeg <= 3.0, "Zero-cal median=\(summary.zeroCalMedianDeg)° must be <= 3.0°")
        #expect(
            summary.baseline2DYawShiftDeg > summary.yawBiasShiftDeg * 5.0,
            "3D geometry must beat 2D polynomial baseline by >5x under yaw motion (3D=\(summary.yawBiasShiftDeg)°, 2D=\(summary.baseline2DYawShiftDeg)°)"
        )
        #expect(summary.gestureFalsePositivesPerHour == 0.0, "1-hour gesture stress FP/hr must be 0.0, got \(summary.gestureFalsePositivesPerHour)")
        #expect(summary.gestureRecall == 1.0, "Intentional gesture recall must be 1.0, got \(summary.gestureRecall)")

        // Verify curve completeness and Codable round-trip.
        #expect(summary.perYawBinBias.count == 7)
        #expect(summary.perGridPointError.count == 25)
        let encoded = try JSONEncoder().encode(summary)
        let decoded = try JSONDecoder().decode(EvaluationSummary.self, from: encoded)
        #expect(abs(decoded.yawBiasShiftDeg - summary.yawBiasShiftDeg) < 1e-12)

        // Generate self-contained dark-mode HTML report and validate SVG charts, KPI summary, and size.
        let html = EvaluationHarness.generateHTMLReport(
            summary,
            benchmarkInfo: "Apple M4 Max End-to-End Integration Verification"
        )
        #expect(html.contains("<svg"), "HTML report must contain embedded <svg charts")
        #expect(html.contains("ALL KPI TARGETS PASSED") || html.contains("Key KPI"), "HTML report must contain KPI summary")
        #expect(html.contains("Protocol 3.1"), "HTML report must document Protocol 3.1")
        #expect(html.contains("Protocol 3.2"), "HTML report must document Protocol 3.2")
        #expect(html.utf8.count > 5_000, "HTML report size (\(html.utf8.count) bytes) must exceed 5 KB")

        print("[E2E Test 4] HTML report generated: \(html.utf8.count) bytes (contains embedded SVGs & KPI summary)")
    }
}
