import Foundation
import CoreML
import CoreVideo
import simd
import FoveaCore

// MARK: - Face ROI & Stabilized Tracker

/// Square rotated face region of interest in full-frame pixel coordinates.
public struct FaceROI: Sendable, Equatable, Codable {
    public var centerX: Double
    public var centerY: Double
    /// Side length of the square crop in full-frame pixels.
    public var size: Double
    /// Rotation angle in radians (clockwise in image coordinates) to level the eye-line.
    public var rotationRad: Double

    public init(centerX: Double, centerY: Double, size: Double, rotationRad: Double) {
        self.centerX = centerX
        self.centerY = centerY
        self.size = size
        self.rotationRad = rotationRad
    }

    /// Constructs an aligned face ROI from a `FaceDetection` (expanded by `expansion`, default 1.5×).
    public static func fromDetection(
        _ detection: FaceDetection,
        imageWidth: Int,
        imageHeight: Int,
        expansion: Double = 1.5
    ) -> FaceROI {
        let imgW = Double(imageWidth)
        let imgH = Double(imageHeight)
        let bw = Double(detection.boundingBox.width) * imgW
        let bh = Double(detection.boundingBox.height) * imgH
        let cx = (Double(detection.boundingBox.origin.x) + Double(detection.boundingBox.width) * 0.5) * imgW
        let cy = (Double(detection.boundingBox.origin.y) + Double(detection.boundingBox.height) * 0.5) * imgH
        let side = max(max(bw, bh) * expansion, 32.0)
        let angle = detection.eyeRotationRadians(imageWidth: imageWidth, imageHeight: imageHeight)
        return FaceROI(centerX: cx, centerY: cy, size: side, rotationRad: angle)
    }

    /// Constructs the next-frame aligned face ROI from 478 full-frame pixel landmarks,
    /// matching MediaPipe `FaceLandmarkerGraph` (`rotation_vector: 33 → 263`, `scale = 1.5`, `square_long = true`).
    public static func fromLandmarks(
        _ landmarks: [SIMD3<Double>],
        expansion: Double = 1.5
    ) -> FaceROI? {
        guard landmarks.count >= 468 else { return nil }

        let meshCount = min(468, landmarks.count)
        var minX = Double.infinity
        var maxX = -Double.infinity
        var minY = Double.infinity
        var maxY = -Double.infinity

        for i in 0..<meshCount {
            let p = landmarks[i]
            if p.x < minX { minX = p.x }
            if p.x > maxX { maxX = p.x }
            if p.y < minY { minY = p.y }
            if p.y > maxY { maxY = p.y }
        }

        guard minX.isFinite, maxX > minX, maxY > minY else { return nil }

        // Eye-line vector: landmark 33 (image-left outer eye corner) → landmark 263 (image-right outer eye corner).
        let p33 = landmarks[33]
        let p263 = landmarks[263]
        let angle = atan2(p263.y - p33.y, p263.x - p33.x)

        // Compute tight axis-aligned span in the eye-rotated frame so tilted heads stay well-framed.
        let cx0 = (minX + maxX) * 0.5
        let cy0 = (minY + maxY) * 0.5
        let cosA = cos(-angle)
        let sinA = sin(-angle)
        var rMinX = Double.infinity
        var rMaxX = -Double.infinity
        var rMinY = Double.infinity
        var rMaxY = -Double.infinity
        for i in 0..<meshCount {
            let dx = landmarks[i].x - cx0
            let dy = landmarks[i].y - cy0
            let rx = cosA * dx - sinA * dy
            let ry = sinA * dx + cosA * dy
            if rx < rMinX { rMinX = rx }
            if rx > rMaxX { rMaxX = rx }
            if ry < rMinY { rMinY = ry }
            if ry > rMaxY { rMaxY = ry }
        }

        let rcx = (rMinX + rMaxX) * 0.5
        let rcy = (rMinY + rMaxY) * 0.5
        let invCos = cos(angle)
        let invSin = sin(angle)
        let centerX = cx0 + invCos * rcx - invSin * rcy
        let centerY = cy0 + invSin * rcx + invCos * rcy
        let side = max(max(rMaxX - rMinX, rMaxY - rMinY) * expansion, 32.0)

        return FaceROI(centerX: centerX, centerY: centerY, size: side, rotationRad: angle)
    }

    /// Maps a landmark `(u, v, z)` normalized to `[0, 1]` inside this rotated square ROI
    /// back into full-frame pixel coordinates `(x_px, y_px, z_px)`.
    ///
    /// Exact algebraic inverse of `MetalNormalizer.cropRotatedROI`.
    @inline(__always)
    public func projectNormalizedLandmark(_ local: SIMD3<Double>) -> SIMD3<Double> {
        let u = local.x - 0.5
        let v = local.y - 0.5
        let cosA = cos(rotationRad)
        let sinA = sin(rotationRad)
        let px = centerX + (cosA * u - sinA * v) * size
        let py = centerY + (sinA * u + cosA * v) * size
        let pz = local.z * size
        return SIMD3<Double>(px, py, pz)
    }
}

/// Stabilized face ROI tracker with motion-adaptive exponential smoothing and periodic redetection.
///
/// Eliminates bounding-box jitter when the head is stationary (`alpha ≈ 0.25`) while ramping
/// responsiveness (`alpha → 0.88`) during fast head motion. Triggers full-frame face detection
/// ONLY on the first frame, every `redetectInterval` frames (default 30), or whenever
/// `presenceScore < minPresenceScore` (default 0.65).
public struct FaceROITracker: Sendable {
    public var redetectInterval: Int
    public var minPresenceScore: Double
    public var expansion: Double
    public var baseAlpha: Double
    public var maxAlpha: Double
    public var motionGain: Double

    public private(set) var currentROI: FaceROI?
    public private(set) var framesSinceDetection: Int = 0
    public private(set) var lastPresenceScore: Double = 0.0

    public init(
        redetectInterval: Int = 30,
        minPresenceScore: Double = 0.65,
        expansion: Double = 1.5,
        baseAlpha: Double = 0.18,
        maxAlpha: Double = 0.88,
        motionGain: Double = 4.0
    ) {
        self.redetectInterval = max(1, redetectInterval)
        self.minPresenceScore = minPresenceScore
        self.expansion = expansion
        self.baseAlpha = baseAlpha
        self.maxAlpha = maxAlpha
        self.motionGain = motionGain
    }

    /// Returns `true` when BlazeFace / Vision full-frame detection should run on this frame.
    public var needsRedetection: Bool {
        currentROI == nil
            || framesSinceDetection >= redetectInterval
            || lastPresenceScore < minPresenceScore
    }

    /// Resets the periodic redetection counter while preserving the active high-confidence
    /// landmark-derived ROI (prevents coarse detector bounding-box sawtooth jumps).
    public mutating func acknowledgeHealthyTracking() {
        framesSinceDetection = 0
    }

    /// Updates ROI from a fresh full-frame face detection (resets redetection counter).
    @discardableResult
    public mutating func update(fromDetection detection: FaceDetection, imageWidth: Int, imageHeight: Int) -> FaceROI {
        let raw = FaceROI.fromDetection(
            detection,
            imageWidth: imageWidth,
            imageHeight: imageHeight,
            expansion: expansion
        )
        framesSinceDetection = 0
        if let prev = currentROI {
            let smoothed = smooth(previous: prev, measured: raw)
            currentROI = smoothed
            return smoothed
        }
        currentROI = raw
        return raw
    }

    /// Updates ROI from the current frame's 478 landmarks and face presence score.
    @discardableResult
    public mutating func update(fromLandmarks landmarks: [SIMD3<Double>], presenceScore: Double) -> FaceROI? {
        lastPresenceScore = presenceScore
        framesSinceDetection += 1

        guard presenceScore >= minPresenceScore,
              let measured = FaceROI.fromLandmarks(landmarks, expansion: expansion) else {
            if presenceScore < minPresenceScore {
                currentROI = nil
            }
            return nil
        }

        if let prev = currentROI {
            let smoothed = smooth(previous: prev, measured: measured)
            currentROI = smoothed
            return smoothed
        }
        currentROI = measured
        return measured
    }

    /// Clears tracked state so the next frame forces fresh face detection.
    public mutating func reset() {
        currentROI = nil
        framesSinceDetection = 0
        lastPresenceScore = 0.0
    }

    private func smooth(previous prev: FaceROI, measured next: FaceROI) -> FaceROI {
        let scaleRef = max(prev.size, 1.0)
        let posDelta = hypot(next.centerX - prev.centerX, next.centerY - prev.centerY) / scaleRef
        let sizeDelta = abs(next.size - prev.size) / scaleRef
        let angleDiff = atan2(sin(next.rotationRad - prev.rotationRad), cos(next.rotationRad - prev.rotationRad))
        let motion = posDelta + sizeDelta + abs(angleDiff) * 0.5

        let alpha = min(max(baseAlpha + motionGain * motion, baseAlpha), maxAlpha)
        return FaceROI(
            centerX: prev.centerX + alpha * (next.centerX - prev.centerX),
            centerY: prev.centerY + alpha * (next.centerY - prev.centerY),
            size: prev.size + alpha * (next.size - prev.size),
            rotationRad: prev.rotationRad + alpha * angleDiff
        )
    }
}

// MARK: - MediaPipe 52 ARKit-Compatible Face Blendshapes

/// 52 ARKit-compatible facial blendshape coefficients `[0, 1]` predicted by MediaPipe `FaceBlendshapes`.
///
/// Landmark subset (`146` indices) and category names (`52` entries) are verified verbatim against
/// Google MediaPipe `mediapipe/tasks/cc/vision/face_landmarker/face_blendshapes_graph.cc`.
public struct FaceBlendshapes: Sendable, Equatable, Codable {

    /// Exact 146 landmark indices (out of 478) expected by MediaPipe `face_blendshapes.tflite`.
    public static let landmarkSubsetIndices: [Int] = [
        0,   1,   4,   5,   6,   7,   8,   10,  13,  14,  17,  21,  33,  37,  39,
        40,  46,  52,  53,  54,  55,  58,  61,  63,  65,  66,  67,  70,  78,  80,
        81,  82,  84,  87,  88,  91,  93,  95,  103, 105, 107, 109, 127, 132, 133,
        136, 144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160,
        161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246,
        249, 251, 263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295,
        296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334,
        336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382,
        384, 385, 386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454,
        466, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477
    ]

    /// Exact 52 MediaPipe/ARKit blendshape category names in output index order.
    public static let categoryNames: [String] = [
        "_neutral",
        "browDownLeft",
        "browDownRight",
        "browInnerUp",
        "browOuterUpLeft",
        "browOuterUpRight",
        "cheekPuff",
        "cheekSquintLeft",
        "cheekSquintRight",
        "eyeBlinkLeft",
        "eyeBlinkRight",
        "eyeLookDownLeft",
        "eyeLookDownRight",
        "eyeLookInLeft",
        "eyeLookInRight",
        "eyeLookOutLeft",
        "eyeLookOutRight",
        "eyeLookUpLeft",
        "eyeLookUpRight",
        "eyeSquintLeft",
        "eyeSquintRight",
        "eyeWideLeft",
        "eyeWideRight",
        "jawForward",
        "jawLeft",
        "jawOpen",
        "jawRight",
        "mouthClose",
        "mouthDimpleLeft",
        "mouthDimpleRight",
        "mouthFrownLeft",
        "mouthFrownRight",
        "mouthFunnel",
        "mouthLeft",
        "mouthLowerDownLeft",
        "mouthLowerDownRight",
        "mouthPressLeft",
        "mouthPressRight",
        "mouthPucker",
        "mouthRight",
        "mouthRollLower",
        "mouthRollUpper",
        "mouthShrugLower",
        "mouthShrugUpper",
        "mouthSmileLeft",
        "mouthSmileRight",
        "mouthStretchLeft",
        "mouthStretchRight",
        "mouthUpperUpLeft",
        "mouthUpperUpRight",
        "noseSneerLeft",
        "noseSneerRight"
    ]

    private static let nameToIndex: [String: Int] = {
        Dictionary(uniqueKeysWithValues: categoryNames.enumerated().map { ($0.element, $0.offset) })
    }()

    /// All 52 blendshape scores in canonical `categoryNames` order, clamped to `[0, 1]`.
    public let allScores: [Double]

    public init(scores: [Double]) {
        if scores.count == 52 {
            self.allScores = scores.map { min(max($0, 0.0), 1.0) }
        } else {
            var padded = [Double](repeating: 0.0, count: 52)
            for i in 0..<min(52, scores.count) {
                padded[i] = min(max(scores[i], 0.0), 1.0)
            }
            self.allScores = padded
        }
    }

    public subscript(name: String) -> Double? {
        guard let idx = Self.nameToIndex[name] else { return nil }
        return allScores[idx]
    }

    public var asDictionary: [String: Double] {
        Dictionary(uniqueKeysWithValues: zip(Self.categoryNames, allScores))
    }

    public func isBlinking(threshold: Double = 0.5) -> Bool {
        eyeBlinkLeft >= threshold || eyeBlinkRight >= threshold
    }

    // MARK: - All 52 Named Properties

    public var neutral: Double { allScores[0] }
    public var browDownLeft: Double { allScores[1] }
    public var browDownRight: Double { allScores[2] }
    public var browInnerUp: Double { allScores[3] }
    public var browOuterUpLeft: Double { allScores[4] }
    public var browOuterUpRight: Double { allScores[5] }
    public var cheekPuff: Double { allScores[6] }
    public var cheekSquintLeft: Double { allScores[7] }
    public var cheekSquintRight: Double { allScores[8] }
    public var eyeBlinkLeft: Double { allScores[9] }
    public var eyeBlinkRight: Double { allScores[10] }
    public var eyeLookDownLeft: Double { allScores[11] }
    public var eyeLookDownRight: Double { allScores[12] }
    public var eyeLookInLeft: Double { allScores[13] }
    public var eyeLookInRight: Double { allScores[14] }
    public var eyeLookOutLeft: Double { allScores[15] }
    public var eyeLookOutRight: Double { allScores[16] }
    public var eyeLookUpLeft: Double { allScores[17] }
    public var eyeLookUpRight: Double { allScores[18] }
    public var eyeSquintLeft: Double { allScores[19] }
    public var eyeSquintRight: Double { allScores[20] }
    public var eyeWideLeft: Double { allScores[21] }
    public var eyeWideRight: Double { allScores[22] }
    public var jawForward: Double { allScores[23] }
    public var jawLeft: Double { allScores[24] }
    public var jawOpen: Double { allScores[25] }
    public var jawRight: Double { allScores[26] }
    public var mouthClose: Double { allScores[27] }
    public var mouthDimpleLeft: Double { allScores[28] }
    public var mouthDimpleRight: Double { allScores[29] }
    public var mouthFrownLeft: Double { allScores[30] }
    public var mouthFrownRight: Double { allScores[31] }
    public var mouthFunnel: Double { allScores[32] }
    public var mouthLeft: Double { allScores[33] }
    public var mouthLowerDownLeft: Double { allScores[34] }
    public var mouthLowerDownRight: Double { allScores[35] }
    public var mouthPressLeft: Double { allScores[36] }
    public var mouthPressRight: Double { allScores[37] }
    public var mouthPucker: Double { allScores[38] }
    public var mouthRight: Double { allScores[39] }
    public var mouthRollLower: Double { allScores[40] }
    public var mouthRollUpper: Double { allScores[41] }
    public var mouthShrugLower: Double { allScores[42] }
    public var mouthShrugUpper: Double { allScores[43] }
    public var mouthSmileLeft: Double { allScores[44] }
    public var mouthSmileRight: Double { allScores[45] }
    public var mouthStretchLeft: Double { allScores[46] }
    public var mouthStretchRight: Double { allScores[47] }
    public var mouthUpperUpLeft: Double { allScores[48] }
    public var mouthUpperUpRight: Double { allScores[49] }
    public var noseSneerLeft: Double { allScores[50] }
    public var noseSneerRight: Double { allScores[51] }
}

// MARK: - Face Landmarks Result

/// 478 MediaPipe FaceLandmarker v2 points in full-frame pixel coordinates plus optional blendshapes.
///
/// Index ranges (non-mirrored front camera image):
/// - `0..<468`: canonical 3D face mesh
/// - `468..<473`: subject-right iris (`468` center + `469..472` limbus points; image-left eye)
/// - `473..<478`: subject-left iris (`473` center + `474..477` limbus points; image-right eye)
public struct FaceLandmarksResult: Sendable, Equatable {
    /// 478 landmarks `(x_px, y_px, z_px)` in full-frame pixel coordinates.
    public let landmarks: [SIMD3<Double>]
    /// The aligned rotated face ROI used for landmark inference.
    public let normalizedROI: FaceROI
    /// Face presence probability in `[0, 1]`.
    public let presenceScore: Double
    /// 52 ARKit-compatible blendshapes, when `FaceBlendshapes.mlpackage` is loaded.
    public let blendshapes: FaceBlendshapes?

    public init(
        landmarks: [SIMD3<Double>],
        normalizedROI: FaceROI,
        presenceScore: Double,
        blendshapes: FaceBlendshapes? = nil
    ) {
        self.landmarks = landmarks
        self.normalizedROI = normalizedROI
        self.presenceScore = presenceScore
        self.blendshapes = blendshapes
    }

    /// Face mesh landmarks (`0..<468`).
    public var faceMesh: ArraySlice<SIMD3<Double>> {
        landmarks.prefix(min(468, landmarks.count))
    }

    /// Subject-right iris landmarks (`468..<473`: center + 4 limbus points).
    public var rightIris: ArraySlice<SIMD3<Double>> {
        guard landmarks.count >= 473 else { return [] }
        return landmarks[468..<473]
    }

    /// Subject-left iris landmarks (`473..<478`: center + 4 limbus points).
    public var leftIris: ArraySlice<SIMD3<Double>> {
        guard landmarks.count >= 478 else { return [] }
        return landmarks[473..<478]
    }

    public var rightIrisCenter: SIMD3<Double>? { landmarks.count > 468 ? landmarks[468] : nil }
    public var leftIrisCenter: SIMD3<Double>? { landmarks.count > 473 ? landmarks[473] : nil }
}

public enum FaceLandmarkerError: Error, LocalizedError, Sendable {
    case missingInputSpec(String)
    case missingOutputTensor(String)
    case invalidLandmarkCount(Int)

    public var errorDescription: String? {
        switch self {
        case .missingInputSpec(let model):
            return "\(model) Core ML model has no valid input specification"
        case .missingOutputTensor(let detail):
            return "FaceLandmarker missing output tensor: \(detail)"
        case .invalidLandmarkCount(let count):
            return "Expected at least 1404 (468×3) landmark values, got \(count)"
        }
    }
}

// MARK: - Face Landmarker & Blendshapes Runner

/// Runs MediaPipe FaceLandmarker v2 (`256×256` → 478 landmarks + presence score)
/// and optional `FaceBlendshapes` (`146×2` → 52 scores), coordinated by a stabilized
/// `FaceROITracker` that only invokes full-frame detection every 30 frames or on loss.
public final class FaceLandmarkerRunner: @unchecked Sendable {
    public static let defaultInputSize: Int = 256
    public static let landmarkCountWithIris: Int = 478
    public static let landmarkCountBaseMesh: Int = 468

    public let landmarkerModel: LoadedModel
    public let blendshapesModel: LoadedModel?
    public let detector: BlazeFaceRunner?
    public let fallbackDetector: AppleVisionFaceDetector?
    public let normalizer: MetalNormalizer

    private let lock = NSLock()
    private var tracker: FaceROITracker

    private let landmarkerInputSpec: ModelInputSpec
    private let landmarkOutputName: String
    private let presenceOutputNames: [String]
    private let blendshapesInputSpec: ModelInputSpec?
    private let blendshapesOutputName: String?

    public init(
        landmarkerModel: LoadedModel,
        blendshapesModel: LoadedModel? = nil,
        detector: BlazeFaceRunner? = nil,
        fallbackDetector: AppleVisionFaceDetector? = AppleVisionFaceDetector(),
        normalizer: MetalNormalizer,
        tracker: FaceROITracker = FaceROITracker()
    ) throws {
        self.landmarkerModel = landmarkerModel
        self.blendshapesModel = blendshapesModel
        self.detector = detector
        self.fallbackDetector = fallbackDetector
        self.normalizer = normalizer
        self.tracker = tracker

        let lmInsp = landmarkerModel.inspection
        guard let inSpec = lmInsp.input(preferredName: landmarkerModel.entry?.inputName) else {
            throw FaceLandmarkerError.missingInputSpec("FaceLandmarker")
        }
        self.landmarkerInputSpec = inSpec

        // Locate landmarks tensor (1434 = 478×3 or 1404 = 468×3) and scalar presence tensor(s).
        let lmOut = lmInsp.output(containingSubstring: "landmark")?.name
            ?? lmInsp.outputs.first(where: { $0.elementCount == 1434 || $0.elementCount == 1404 })?.name
            ?? lmInsp.outputs.max(by: { $0.elementCount < $1.elementCount })?.name
        guard let lmOut else {
            throw FaceLandmarkerError.missingOutputTensor("landmarks (1434)")
        }
        self.landmarkOutputName = lmOut

        let scalarOutputs = lmInsp.outputs
            .filter { $0.name != lmOut && ($0.elementCount == 1 || $0.shape.isEmpty) }
            .map(\.name)
        self.presenceOutputNames = scalarOutputs

        if let bsModel = blendshapesModel {
            let bsInsp = bsModel.inspection
            self.blendshapesInputSpec = bsInsp.input(preferredName: bsModel.entry?.inputName)
            self.blendshapesOutputName = bsInsp.output(containingSubstring: "blendshape")?.name
                ?? bsInsp.outputs.first(where: { $0.elementCount >= 52 })?.name
                ?? bsInsp.outputs.first?.name
        } else {
            self.blendshapesInputSpec = nil
            self.blendshapesOutputName = nil
        }
    }

    /// Resets the internal stabilized ROI tracker (forces detection on next frame).
    public func resetTracking() {
        lock.withLock { tracker.reset() }
    }

    /// Snapshot of the current tracked face ROI.
    public var currentROI: FaceROI? {
        lock.withLock { tracker.currentROI }
    }

    /// Detailed result from a single tracked landmark step, including per-stage timings.
    public struct StepResult: Sendable {
        public let detection: FaceDetection?
        public let landmarks: FaceLandmarksResult?
        public let detectMs: Double
        public let landmarkMs: Double
        public let blendshapeMs: Double
    }

    /// Tracks or detects the primary face in `pixelBuffer`, runs FaceLandmarker v2 + FaceBlendshapes,
    /// and updates the stabilized `FaceROITracker`.
    public func process(pixelBuffer: CVPixelBuffer) throws -> StepResult {
        let srcW = CVPixelBufferGetWidth(pixelBuffer)
        let srcH = CVPixelBufferGetHeight(pixelBuffer)

        var detectMs = 0.0
        var freshDetection: FaceDetection?
        let (activeROIInitial, mustRunDetector): (FaceROI?, Bool) = lock.withLock {
            let hasHealthyLandmarkROI = tracker.currentROI != nil
                && tracker.lastPresenceScore >= tracker.minPresenceScore
            if hasHealthyLandmarkROI {
                // Match MediaPipe FaceLandmarkerGraph: never overwrite a sub-pixel-stable
                // landmark-tracked ROI with BlazeFace's coarser bounding box while face presence
                // is high — doing so injects a periodic +3 mm PnP depth / ~80 pt gaze sawtooth.
                if tracker.needsRedetection {
                    tracker.acknowledgeHealthyTracking()
                }
                return (tracker.currentROI, false)
            }
            return (tracker.currentROI, tracker.needsRedetection)
        }

        var activeROI: FaceROI? = activeROIInitial

        if mustRunDetector {
            let detectTimer = StageTimer()
            let detections = try runFaceDetection(in: pixelBuffer)
            detectMs = detectTimer.elapsed.milliseconds

            if let primary = detections.first {
                freshDetection = primary
                activeROI = lock.withLock {
                    tracker.update(fromDetection: primary, imageWidth: srcW, imageHeight: srcH)
                }
            } else if activeROI == nil {
                return StepResult(
                    detection: nil,
                    landmarks: nil,
                    detectMs: detectMs,
                    landmarkMs: 0,
                    blendshapeMs: 0
                )
            }
        }

        guard let roi = activeROI else {
            return StepResult(
                detection: freshDetection,
                landmarks: nil,
                detectMs: detectMs,
                landmarkMs: 0,
                blendshapeMs: 0
            )
        }

        // Run FaceLandmarker v2 on rotated ROI crop.
        let lmTimer = StageTimer()
        let (landmarks, presenceScore) = try runLandmarker(in: pixelBuffer, roi: roi)
        let landmarkMs = lmTimer.elapsed.milliseconds

        // Update stabilized tracker for next frame.
        let minPresence = lock.withLock {
            _ = tracker.update(fromLandmarks: landmarks, presenceScore: presenceScore)
            return tracker.minPresenceScore
        }

        // Run FaceBlendshapes MLP/Transformer on the exact 146 landmark subset.
        var blendshapes: FaceBlendshapes?
        var blendshapeMs = 0.0
        if presenceScore >= minPresence, blendshapesModel != nil {
            let bsTimer = StageTimer()
            blendshapes = try predictBlendshapes(from: landmarks, imageWidth: srcW, imageHeight: srcH)
            blendshapeMs = bsTimer.elapsed.milliseconds
        }

        let result = FaceLandmarksResult(
            landmarks: landmarks,
            normalizedROI: roi,
            presenceScore: presenceScore,
            blendshapes: blendshapes
        )
        return StepResult(
            detection: freshDetection,
            landmarks: result,
            detectMs: detectMs,
            landmarkMs: landmarkMs,
            blendshapeMs: blendshapeMs
        )
    }

    /// Runs FaceLandmarker v2 directly on an explicit `FaceROI` (bypassing tracker state).
    public func runLandmarker(
        in pixelBuffer: CVPixelBuffer,
        roi: FaceROI
    ) throws -> (landmarks: [SIMD3<Double>], presenceScore: Double) {
        let inputSize = landmarkerInputSpec.imageSize?.width ?? Self.defaultInputSize
        let cropped = try normalizer.cropRotatedROI(
            from: pixelBuffer,
            centerX: roi.centerX,
            centerY: roi.centerY,
            size: roi.size,
            rotationRad: roi.rotationRad,
            outputWidth: inputSize,
            outputHeight: inputSize
        )

        let featureValue: MLFeatureValue
        switch landmarkerInputSpec.kind {
        case .image:
            featureValue = MLFeatureValue(pixelBuffer: cropped)
        case .multiArray(_, let dataType):
            let layout: TensorChannelLayout = landmarkerInputSpec.isChannelsLast ? .nhwc : .nchw
            let array = try normalizer.extractRGBPlanarBuffer(
                from: cropped,
                normalization: .zeroToOne,
                dataType: dataType,
                layout: layout
            )
            featureValue = MLFeatureValue(multiArray: array)
        case .other:
            throw FaceLandmarkerError.missingInputSpec("FaceLandmarker")
        }

        let output = try landmarkerModel.predict(features: [landmarkerInputSpec.name: featureValue])
        guard let lmArray = output.featureValue(for: landmarkOutputName)?.multiArrayValue else {
            throw FaceLandmarkerError.missingOutputTensor(landmarkOutputName)
        }

        let raw = MLMultiArrayIO.readFloats(lmArray)
        let numPoints = raw.count / 3
        guard numPoints >= Self.landmarkCountBaseMesh else {
            throw FaceLandmarkerError.invalidLandmarkCount(raw.count)
        }

        // MediaPipe face_landmarks_detector outputs coordinates in [0, inputSize] (pixels of the
        // 256×256 crop). Detect automatically if a converted model already divided by inputSize.
        var maxAbsXY: Float = 0
        for i in 0..<min(numPoints, 50) {
            maxAbsXY = max(maxAbsXY, abs(raw[i * 3 + 0]), abs(raw[i * 3 + 1]))
        }
        let invScale = (maxAbsXY <= 2.0) ? 1.0 : (1.0 / Double(inputSize))

        var fullFrameLandmarks: [SIMD3<Double>] = []
        fullFrameLandmarks.reserveCapacity(numPoints)
        for i in 0..<numPoints {
            let local = SIMD3<Double>(
                Double(raw[i * 3 + 0]) * invScale,
                Double(raw[i * 3 + 1]) * invScale,
                Double(raw[i * 3 + 2]) * invScale
            )
            fullFrameLandmarks.append(roi.projectNormalizedLandmark(local))
        }

        let presence = extractPresenceScore(from: output)
        return (fullFrameLandmarks, presence)
    }

    /// Runs `FaceBlendshapes.mlpackage` on the exact 146-landmark subset from 478 full-frame landmarks.
    ///
    /// Matches MediaPipe `FaceBlendshapesGraph` + `LandmarksToTensorCalculator`:
    /// `LandmarksToTensorCalculator` multiplies normalized `(x, y)` by `(imageWidth, imageHeight)`,
    /// which yields isotropic full-frame pixel coordinates `(x_px, y_px)` in shape `[1, 146, 2]`.
    /// Passing pixel coordinates preserves aspect ratio because `face_blendshapes.tflite` applies
    /// internal centroid/variance LayerNorm across the 146 points.
    public func predictBlendshapes(
        from landmarks: [SIMD3<Double>],
        imageWidth: Int,
        imageHeight: Int
    ) throws -> FaceBlendshapes? {
        guard let bsModel = blendshapesModel,
              let inSpec = blendshapesInputSpec,
              let outName = blendshapesOutputName,
              landmarks.count >= Self.landmarkCountWithIris else {
            return nil
        }

        let subset = Self.extractBlendshapeInputTensorData(
            from: landmarks,
            imageWidth: imageWidth,
            imageHeight: imageHeight,
            normalizeToUnitBox: false
        )

        let shape: [NSNumber]
        let dataType: MLMultiArrayDataType
        switch inSpec.kind {
        case .multiArray(let specShape, let dt):
            shape = specShape.isEmpty ? [1, 146, 2] : specShape.map { NSNumber(value: max(1, $0)) }
            dataType = dt
        default:
            shape = [1, 146, 2]
            dataType = .float32
        }

        let inputArray = try MLMultiArray(shape: shape, dataType: dataType)
        MLMultiArrayIO.writeFloats(subset, into: inputArray)

        let output = try bsModel.predict(features: [inSpec.name: MLFeatureValue(multiArray: inputArray)])
        guard let outArray = output.featureValue(for: outName)?.multiArrayValue else {
            throw FaceLandmarkerError.missingOutputTensor(outName)
        }

        let scores = MLMultiArrayIO.readDoubles(outArray)
        return FaceBlendshapes(scores: scores)
    }

    /// Extracts the 146×2 float vector (`292` floats) ordered by `FaceBlendshapes.landmarkSubsetIndices`.
    public static func extractBlendshapeInputTensorData(
        from landmarks: [SIMD3<Double>],
        imageWidth: Int,
        imageHeight: Int,
        normalizeToUnitBox: Bool = false
    ) -> [Float] {
        let indices = FaceBlendshapes.landmarkSubsetIndices
        var values = [Float](repeating: 0, count: indices.count * 2)
        let invW = normalizeToUnitBox ? (1.0 / Double(max(imageWidth, 1))) : 1.0
        let invH = normalizeToUnitBox ? (1.0 / Double(max(imageHeight, 1))) : 1.0

        for (i, lmIdx) in indices.enumerated() where lmIdx < landmarks.count {
            let p = landmarks[lmIdx]
            values[i * 2 + 0] = Float(p.x * invW)
            values[i * 2 + 1] = Float(p.y * invH)
        }
        return values
    }

    // MARK: - Private Helpers

    private func runFaceDetection(in pixelBuffer: CVPixelBuffer) throws -> [FaceDetection] {
        if let blaze = detector {
            let results = try blaze.detect(in: pixelBuffer)
            if !results.isEmpty { return results }
        }
        if let fallback = fallbackDetector {
            return try fallback.detect(in: pixelBuffer)
        }
        return []
    }

    /// Extracts face presence probability in `[0, 1]` from FaceLandmarker scalar output(s),
    /// guarding against double-sigmoid when models emit both raw logit and post-logistic outputs.
    private func extractPresenceScore(from output: MLFeatureProvider) -> Double {
        var scalars: [(name: String, value: Double)] = []
        for name in presenceOutputNames {
            if let arr = output.featureValue(for: name)?.multiArrayValue {
                let vals = MLMultiArrayIO.readDoubles(arr)
                if let first = vals.first, first.isFinite {
                    scalars.append((name, first))
                }
            }
        }
        guard !scalars.isEmpty else { return 1.0 }

        // If two scalar outputs exist (like MediaPipe's Identity_1 raw flag and Identity_2 logistic)
        // and one equals sigmoid(other), return the probability directly without double-sigmoid.
        if scalars.count >= 2 {
            for i in 0..<scalars.count {
                let s = Self.sigmoid(scalars[i].value)
                for j in 0..<scalars.count where i != j {
                    if abs(s - scalars[j].value) < 1e-2 {
                        return min(max(scalars[j].value, 0.0), 1.0)
                    }
                }
            }
        }

        // Prefer explicitly named score/presence/flag output; fall back to first scalar.
        let chosen = scalars.first(where: {
            let lower = $0.name.lowercased()
            return lower.contains("score") || lower.contains("presence") || lower.contains("flag")
        }) ?? scalars[0]

        // Values outside [0, 1] are raw logits (apply sigmoid). Values inside [0, 1] from our
        // converted FaceLandmarker.mlpackage (`face_flag = sigmoid(Identity_1)`) are already
        // probabilities; only apply sigmoid inside [0, 1] if manifest explicitly marks raw logit.
        let v = chosen.value
        if v < 0.0 || v > 1.0 {
            return Self.sigmoid(v)
        }
        if let label = landmarkerModel.entry?.convention?.label?.lowercased(),
           label.contains("logit") {
            return Self.sigmoid(v)
        }
        return v
    }

    @inline(__always)
    private static func sigmoid(_ x: Double) -> Double {
        let clamped = min(max(x, -80.0), 80.0)
        return 1.0 / (1.0 + exp(-clamped))
    }
}
