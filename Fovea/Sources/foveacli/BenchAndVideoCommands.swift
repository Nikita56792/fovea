import Foundation
import CoreGraphics
import CoreImage
import CoreVideo
import ImageIO
import simd
import FoveaCore
import FoveaGeometry
import FoveaCapture
import FoveaVision
import FoveaCalibration
import FoveaEngine

// MARK: - Shared Model & PixelBuffer Utilities

enum CLIModelResolver {
    static func parseBackend(_ raw: String?) -> GazeBackendPreference {
        guard let raw else { return .auto }
        switch raw.lowercased().trimmingCharacters(in: .whitespacesAndNewlines) {
        case "auto", "hybrid":
            return .auto
        case "mobileone", "mobileones0", "mobileone-s0", "fast":
            return .mobileOneS0
        case "unigaze", "unigazeb16", "unigaze-b16", "accurate":
            return .uniGazeB16
        case "iris", "geometric", "geometriciris", "geometric-iris":
            return .geometricIris
        default:
            CLIStats.fail("Неизвестная модель '\(raw)'. Допустимые значения: auto, mobileone, unigaze, iris.")
            exit(2)
        }
    }

    static func describeActiveModel(engine: FoveaEngine) -> String {
        let fusionSuffix = engine.configuration.enableGeometricIrisFusion ? " + Iris 3D" : ""
        switch engine.visionEngine.activeGazeModelKind {
        case .uniGazeB16:
            return "UniGaze-B16" + fusionSuffix
        case .mobileOneS0:
            return "MobileOne-S0" + fusionSuffix
        case .geometricIrisOnly:
            return "Geometric Iris 3D"
        case .hybridFusion:
            return "Hybrid Gaze + Iris 3D"
        case nil:
            return engine.visionEngine.hasLandmarker ? "Geometric Iris 3D" : "Apple Vision Fallback"
        }
    }

    static func defaultTestAssetURL(filename: String) -> URL? {
        if let modelsDir = try? ModelRegistry.resolveModelsDirectory() {
            let candidate = modelsDir
                .appendingPathComponent("test_assets", isDirectory: true)
                .appendingPathComponent(filename)
            if FileManager.default.fileExists(atPath: candidate.path) {
                return candidate
            }
        }
        let cwdCandidate = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
            .appendingPathComponent("models/test_assets/\(filename)")
        if FileManager.default.fileExists(atPath: cwdCandidate.path) {
            return cwdCandidate
        }
        return nil
    }
}

enum PixelBufferLoader {
    /// Загружает изображение с диска в Metal-совместимый `kCVPixelFormatType_32BGRA` `CVPixelBuffer`
    /// с учётом EXIF-ориентации.
    static func loadImage(at url: URL) -> CVPixelBuffer? {
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        guard let rawCI = CIImage(contentsOf: url, options: [.applyOrientationProperty: true]) else {
            return nil
        }
        let extent = rawCI.extent
        let width = Int(extent.width.rounded())
        let height = Int(extent.height.rounded())
        guard width > 0, height > 0 else { return nil }

        let normalizedCI: CIImage
        if extent.origin.x != 0 || extent.origin.y != 0 {
            normalizedCI = rawCI.transformed(
                by: CGAffineTransform(translationX: -extent.origin.x, y: -extent.origin.y)
            )
        } else {
            normalizedCI = rawCI
        }

        guard let pixelBuffer = makeMetalPixelBuffer(width: width, height: height) else {
            return nil
        }
        let context = CIContext(options: [.useSoftwareRenderer: false])
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        context.render(
            normalizedCI,
            to: pixelBuffer,
            bounds: CGRect(x: 0, y: 0, width: width, height: height),
            colorSpace: colorSpace
        )
        return pixelBuffer
    }

    /// Создаёт синтетический Metal-совместимый кадр `width × height` BGRA, если тестового фото нет.
    static func makeSyntheticFrame(width: Int = 1760, height: Int = 1328) -> CVPixelBuffer? {
        guard let pixelBuffer = makeMetalPixelBuffer(width: width, height: height) else {
            return nil
        }
        CVPixelBufferLockBaseAddress(pixelBuffer, [])
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return pixelBuffer }

        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let ptr = base.assumingMemoryBound(to: UInt8.self)
        let cx = Double(width) * 0.5
        let cy = Double(height) * 0.48
        let rx = Double(width) * 0.16
        let ry = Double(height) * 0.28

        for y in 0..<height {
            let row = ptr + y * bytesPerRow
            let dy = (Double(y) - cy) / ry
            for x in 0..<width {
                let dx = (Double(x) - cx) / rx
                let r2 = dx * dx + dy * dy
                let off = x * 4
                if r2 < 1.0 {
                    // Нейтральный овал с мягким градиентом освещения
                    let shade = max(0.35, 1.0 - 0.35 * r2)
                    row[off] = UInt8(clamping: Int(150.0 * shade))     // B
                    row[off + 1] = UInt8(clamping: Int(178.0 * shade)) // G
                    row[off + 2] = UInt8(clamping: Int(214.0 * shade)) // R
                    row[off + 3] = 255
                } else {
                    let bg = UInt8(42 + ((x / 32 + y / 32) & 1) * 10)
                    row[off] = bg
                    row[off + 1] = bg
                    row[off + 2] = bg
                    row[off + 3] = 255
                }
            }
        }
        return pixelBuffer
    }

    static func makeMetalPixelBuffer(width: Int, height: Int) -> CVPixelBuffer? {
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
        return status == kCVReturnSuccess ? pixelBuffer : nil
    }
}

enum CLIStats {
    static func percentile(_ values: [Double], _ p: Double) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        if sorted.count == 1 { return sorted[0] }
        let pos = min(max(p, 0.0), 1.0) * Double(sorted.count - 1)
        let lo = Int(pos.rounded(.down))
        let hi = min(lo + 1, sorted.count - 1)
        let frac = pos - Double(lo)
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }

    static func median(_ values: [Double]) -> Double {
        percentile(values, 0.5)
    }

    static func mean(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0 }
        return values.reduce(0, +) / Double(values.count)
    }

    static func badge(_ pass: Bool, passText: String = "PASS", failText: String = "FAIL") -> String {
        pass
            ? "\u{001B}[32;1m[\(passText)]\u{001B}[0m"
            : "\u{001B}[31;1m[\(failText)]\u{001B}[0m"
    }

    static func fail(_ message: String) {
        FileHandle.standardError.write("\u{001B}[31m✗ \(message)\u{001B}[0m\n".data(using: .utf8)!)
    }
}

// MARK: - Command 2: bench

enum BenchCommand {
    static func run(options: Options) async {
        let frameCount = max(1, options.int("frames") ?? 100)
        let backend = CLIModelResolver.parseBackend(options.string("model"))
        let explicitImagePath = options.string("image")

        Report.section("Бенчмарк пайплайна Core ML + ANE (foveacli bench)")

        // 1. Загружаем тестовый кадр (реальный портрет или синтетический 1760×1328 BGRA)
        let pixelBuffer: CVPixelBuffer
        let sourceDescription: String

        if let explicitImagePath {
            let url = URL(fileURLWithPath: explicitImagePath)
            guard let loaded = PixelBufferLoader.loadImage(at: url) else {
                CLIStats.fail("Не удалось загрузить изображение: \(url.path)")
                exit(1)
            }
            pixelBuffer = loaded
            sourceDescription = "\(url.path) (\(CVPixelBufferGetWidth(loaded))×\(CVPixelBufferGetHeight(loaded)) BGRA)"
        } else if let defaultAsset = CLIModelResolver.defaultTestAssetURL(filename: "portrait_straight.jpg"),
                  let loaded = PixelBufferLoader.loadImage(at: defaultAsset) {
            pixelBuffer = loaded
            sourceDescription = "\(defaultAsset.lastPathComponent) (\(CVPixelBufferGetWidth(loaded))×\(CVPixelBufferGetHeight(loaded)) BGRA)"
        } else if let synthetic = PixelBufferLoader.makeSyntheticFrame(width: 1760, height: 1328) {
            pixelBuffer = synthetic
            sourceDescription = "Синтетический кадр 1760×1328 BGRA (portrait_straight.jpg не найден)"
        } else {
            CLIStats.fail("Не удалось выделить CVPixelBuffer для бенчмарка.")
            exit(1)
        }

        let frameW = CVPixelBufferGetWidth(pixelBuffer)
        let frameH = CVPixelBufferGetHeight(pixelBuffer)

        // 2. Инициализируем FoveaEngine и прогреваем Core ML / ANE
        var config = FoveaConfiguration()
        config.gazeBackend = backend
        config.enableLocalWebSocket = false
        config.cursorMode = .off
        config.gestureMode = .off
        config.enableLiveLidAngleSensor = false

        let modelsDir = try? ModelRegistry.resolveModelsDirectory()
        let engine = FoveaEngine(configuration: config, modelsDirectory: modelsDir)

        let loadTimer = StageTimer()
        await engine.prepareModelsAndGeometry()
        let loadMs = loadTimer.elapsed.milliseconds

        let activeModel = CLIModelResolver.describeActiveModel(engine: engine)
        Report.row("Источник кадра", sourceDescription)
        Report.row("Каталог моделей", modelsDir?.path ?? "не найден", status: modelsDir != nil ? .ok : .warn)
        Report.row("Запрошенный бэкенд", backend.rawValue)
        Report.row("Активная модель", activeModel, status: .ok)
        Report.row("Загрузка + прогрев ANE", String(format: "%.1f ms", loadMs))
        Report.row("Итераций замера", "\(frameCount) (+ 5 прогревочных)")

        // 3. Прогреваем полный сквозной путь FoveaEngine (Metal шейдеры + PnP + ANE)
        var simTime = 1.0
        let dt = 1.0 / 60.0
        for w in 0..<5 {
            simTime += dt
            _ = engine.processSingleFrame(pixelBuffer, timestamp: Seconds(simTime), sequence: UInt64(w + 1))
        }

        // 4. Замер полного сквозного пайплайна FoveaEngine.processSingleFrame(...)
        var totalFrameMs: [Double] = []
        totalFrameMs.reserveCapacity(frameCount)
        var trackedCount = 0
        var lastSample: GazeSample?

        let wallTimer = StageTimer()
        for i in 0..<frameCount {
            simTime += dt
            let t = StageTimer()
            let sample = engine.processSingleFrame(
                pixelBuffer,
                timestamp: Seconds(simTime),
                sequence: UInt64(10 + i)
            )
            totalFrameMs.append(t.elapsed.milliseconds)
            if sample.state == .tracking || sample.state == .offScreen {
                trackedCount += 1
            }
            lastSample = sample
        }
        let wallElapsedSec = wallTimer.elapsed.value

        // 5. Замер детализации по стадиям (FaceDetector, FaceLandmarker, FaceBlendshapes, MetalNormalizer, GazeNet)
        let intrinsics = DeviceOpticsCatalog.cameraIntrinsicsPrior(width: frameW, height: frameH)
        let pnpSolver = HeadPoseSolver()
        let stageSamples = min(max(frameCount, 20), 60)

        var detectMs: [Double] = []
        var landmarkMs: [Double] = []
        var blendshapeMs: [Double] = []
        var normalizeMs: [Double] = []
        var gazeMs: [Double] = []

        for _ in 0..<stageSamples {
            if let out = try? engine.visionEngine.processFrame(
                pixelBuffer,
                homographyProvider: { lm in
                    let pts2D = lm.landmarks.map { SIMD2<Double>($0.x, $0.y) }
                    guard let pose = pnpSolver.solve(
                        allUndistortedLandmarks: pts2D,
                        intrinsics: intrinsics,
                        faceScale: 1.0,
                        previousPose: nil
                    )?.pose else { return nil }
                    return NormalizationTransform.forFace(
                        headPose: pose,
                        intrinsics: intrinsics,
                        faceScale: 1.0,
                        spec: .uniGazeFace
                    )?.inverseWarp
                },
                photometric: .default
            ) {
                if out.timing.detectMs > 0 { detectMs.append(out.timing.detectMs) }
                if out.timing.landmarkMs > 0 { landmarkMs.append(out.timing.landmarkMs) }
                if out.timing.blendshapeMs > 0 { blendshapeMs.append(out.timing.blendshapeMs) }
                if out.timing.normalizeMs > 0 { normalizeMs.append(out.timing.normalizeMs) }
                if out.timing.gazeMs > 0 { gazeMs.append(out.timing.gazeMs) }
            }
        }

        // Гарантируем статистику FaceDetector (BlazeFace запускается раз в 30 кадров в трекинге)
        let extraDetects = max(0, 12 - detectMs.count)
        for _ in 0..<extraDetects {
            engine.visionEngine.resetTracking()
            if let step = try? engine.visionEngine.detectAndTrackLandmarks(in: pixelBuffer),
               step.detectMs > 0 {
                detectMs.append(step.detectMs)
            }
        }

        // 6. Вывод таблицы результатов
        let medianTotal = CLIStats.median(totalFrameMs)
        let p95Total = CLIStats.percentile(totalFrameMs, 0.95)
        let throughputFPS = wallElapsedSec > 0 ? Double(frameCount) / wallElapsedSec : 0
        let latencyFPS = medianTotal > 0 ? 1000.0 / medianTotal : 0
        let targetFPS = 60.0
        let targetMs = 1000.0 / targetFPS
        let passed = medianTotal <= targetMs && throughputFPS >= targetFPS

        let medDetect = CLIStats.median(detectMs)
        let p95Detect = CLIStats.percentile(detectMs, 0.95)
        let medLandmark = CLIStats.median(landmarkMs)
        let p95Landmark = CLIStats.percentile(landmarkMs, 0.95)
        let medBlend = CLIStats.median(blendshapeMs)
        let p95Blend = CLIStats.percentile(blendshapeMs, 0.95)
        let medNorm = CLIStats.median(normalizeMs)
        let p95Norm = CLIStats.percentile(normalizeMs, 0.95)
        let medGaze = CLIStats.median(gazeMs)
        let p95Gaze = CLIStats.percentile(gazeMs, 0.95)

        let gazeStageLabel: String = {
            switch engine.visionEngine.activeGazeModelKind {
            case .uniGazeB16: return "GazeNet (UniGaze-B16)"
            case .mobileOneS0: return "GazeNet (MobileOne-S0)"
            case .geometricIrisOnly, nil: return "GazeNet (Geometric Iris)"
            case .hybridFusion: return "GazeNet (Hybrid)"
            }
        }()

        Report.section("Латентность по стадиям")
        print("  \("Стадия".padded(to: 30)) \("Медиана".padded(to: 12)) \("P95".padded(to: 12)) Примечание")
        print("  " + String(repeating: "─", count: 78))

        func printStageRow(_ name: String, med: Double, p95: Double, note: String) {
            let medStr = med > 0 ? String(format: "%6.2f ms", med) : "     —   "
            let p95Str = p95 > 0 ? String(format: "%6.2f ms", p95) : "     —   "
            print("  \(name.padded(to: 30)) \(medStr.padded(to: 12)) \(p95Str.padded(to: 12)) \(note)")
        }

        printStageRow("FaceDetector (BlazeFace)", med: medDetect, p95: p95Detect, note: "1× на 30 кадров (редетект ROI)")
        printStageRow("FaceLandmarker (478 pts)", med: medLandmark, p95: p95Landmark, note: "каждый кадр, ANE/FP16")
        printStageRow("FaceBlendshapes (52 ARKit)", med: medBlend, p95: p95Blend, note: "каждый кадр, FP32")
        printStageRow("MetalNormalizer (Zhang)", med: medNorm, p95: p95Norm,
                      note: backend == .geometricIris ? "отключено (режим iris)" : "GPU warp 224×224")
        printStageRow(gazeStageLabel, med: medGaze, p95: p95Gaze,
                      note: backend == .geometricIris ? "геометрия 3D радужки" : "ANE/FP16")
        print("  " + String(repeating: "─", count: 78))
        print(String(
            format: "  \u{001B}[1m%@ %6.2f ms    %6.2f ms    %.1f FPS (медиана)\u{001B}[0m",
            "Total frame ms (FoveaEngine)".padded(to: 30),
            medianTotal,
            p95Total,
            latencyFPS
        ))

        Report.section("Итог производительности")
        Report.row("Общее время (\(frameCount) кадров)", String(format: "%.3f s", wallElapsedSec))
        Report.row("Эффективный End-to-End FPS", String(format: "%.1f FPS", throughputFPS),
                   status: throughputFPS >= targetFPS ? .ok : .fail)
        Report.row("Медиана кадра / P95", String(format: "%.2f ms / %.2f ms  (цель ≤ %.2f ms)", medianTotal, p95Total, targetMs),
                   status: medianTotal <= targetMs ? .ok : .fail)
        let trackPct = Double(trackedCount) / Double(frameCount) * 100.0
        Report.row("Детекция лица в кадре", String(format: "%d/%d (%.1f%%)", trackedCount, frameCount, trackPct),
                   status: trackedCount > 0 ? .ok : .warn)
        if let sample = lastSample, let por = sample.pointOfRegard {
            Report.row("Точка взгляда (пример)", String(format: "(%.1f, %.1f) pt  /  (%.1f, %.1f) mm",
                                                        por.pointsX.value, por.pointsY.value,
                                                        por.millimetersX.value, por.millimetersY.value))
        }
        Report.row("Проверка цели ≥ 60 FPS", "\(CLIStats.badge(passed)) (≤ 16.67 ms/кадр)",
                   status: passed ? .ok : .fail)
        print("")
    }
}

// MARK: - Command 3: video

/// Потокобезопасный агрегатор метрик прогона `foveacli video`.
final class VideoRunCollector: @unchecked Sendable {
    private let lock = NSLock()
    private var _totalFrames: Int = 0
    private var _stateCounts: [TrackingState: Int] = [:]
    private var _latenciesMs: [Double] = []
    private var _confidences: [Double] = []
    private var _yaws: [Double] = []
    private var _pitches: [Double] = []
    private var _rolls: [Double] = []
    private var _distancesMM: [Double] = []
    private var _gazeXPt: [Double] = []
    private var _gazeYPt: [Double] = []
    private var _gazeXMM: [Double] = []
    private var _gazeYMM: [Double] = []

    struct Snapshot {
        let totalFrames: Int
        let stateCounts: [TrackingState: Int]
        let latenciesMs: [Double]
        let confidences: [Double]
        let yaws: [Double]
        let pitches: [Double]
        let rolls: [Double]
        let distancesMM: [Double]
        let gazeXPt: [Double]
        let gazeYPt: [Double]
        let gazeXMM: [Double]
        let gazeYMM: [Double]
    }

    func record(sample: GazeSample, latencyMs: Double) {
        lock.withLock {
            _totalFrames += 1
            _stateCounts[sample.state, default: 0] += 1
            _latenciesMs.append(latencyMs)
            if sample.confidence > 0 {
                _confidences.append(sample.confidence)
            }
            if let head = sample.head {
                let euler = head.eulerAngles
                _yaws.append(euler.yaw.value)
                _pitches.append(euler.pitch.value)
                _rolls.append(euler.roll.value)
                _distancesMM.append(head.distance.value)
            }
            if let por = sample.pointOfRegard {
                _gazeXPt.append(por.pointsX.value)
                _gazeYPt.append(por.pointsY.value)
                _gazeXMM.append(por.millimetersX.value)
                _gazeYMM.append(por.millimetersY.value)
            }
        }
    }

    func snapshot() -> Snapshot {
        lock.withLock {
            Snapshot(
                totalFrames: _totalFrames,
                stateCounts: _stateCounts,
                latenciesMs: _latenciesMs,
                confidences: _confidences,
                yaws: _yaws,
                pitches: _pitches,
                rolls: _rolls,
                distancesMM: _distancesMM,
                gazeXPt: _gazeXPt,
                gazeYPt: _gazeYPt,
                gazeXMM: _gazeXMM,
                gazeYMM: _gazeYMM
            )
        }
    }
}

enum VideoCommand {
    static func run(options: Options) async {
        let backend = CLIModelResolver.parseBackend(options.string("model"))
        let outSessionPath = options.string("out")

        let inputURL: URL
        if let explicitInput = options.string("input") ?? options.positional.first {
            inputURL = URL(fileURLWithPath: explicitInput)
        } else if let defaultVideo = CLIModelResolver.defaultTestAssetURL(filename: "test_face_60fps.mp4") {
            inputURL = defaultVideo
        } else {
            CLIStats.fail("Видеофайл не указан и models/test_assets/test_face_60fps.mp4 не найден.")
            exit(1)
        }

        guard FileManager.default.fileExists(atPath: inputURL.path) else {
            CLIStats.fail("Видеофайл не найден: \(inputURL.path)")
            exit(1)
        }

        Report.section("Прогон видеофайла через FoveaEngine (foveacli video)")

        var config = FoveaConfiguration()
        config.gazeBackend = backend
        config.enableLocalWebSocket = false
        config.cursorMode = .off
        config.gestureMode = .off
        config.enableLiveLidAngleSensor = false

        let modelsDir = try? ModelRegistry.resolveModelsDirectory()
        let engine = FoveaEngine(configuration: config, modelsDirectory: modelsDir)
        await engine.prepareModelsAndGeometry()
        let activeModel = CLIModelResolver.describeActiveModel(engine: engine)

        let source: VideoFileFrameSource
        do {
            source = try VideoFileFrameSource(
                url: inputURL,
                realtime: false,
                loop: false,
                waitForConsumer: true
            )
        } catch {
            CLIStats.fail("Не удалось открыть видео: \(error)")
            exit(1)
        }

        Report.row("Входной файл", inputURL.path)
        Report.row("Формат видео", String(format: "%d×%d @ %.1f fps (%.2f s)",
                                          source.frameWidth, source.frameHeight,
                                          source.nominalFrameRate.value, source.duration.value))
        Report.row("Активная модель", activeModel, status: .ok)

        var recordingURL: URL?
        if let outSessionPath {
            let url = URL(fileURLWithPath: outSessionPath)
            do {
                try engine.startRecording(to: url, protocolName: "video:\(inputURL.lastPathComponent)")
                recordingURL = url
                Report.row("Запись сессии .fvs", url.path, status: .ok)
            } catch {
                CLIStats.fail("Не удалось начать запись сессии \(url.path): \(error)")
                exit(1)
            }
        }

        let collector = VideoRunCollector()
        let wallTimer = StageTimer()
        do {
            try source.start { frame in
                defer { source.markProcessingFinished() }
                let frameTimer = StageTimer()
                let sample = engine.processSingleFrame(
                    frame.pixelBuffer,
                    timestamp: frame.presentationTime,
                    sequence: frame.sequence
                )
                collector.record(sample: sample, latencyMs: frameTimer.elapsed.milliseconds)
            }
        } catch {
            engine.stopRecording()
            CLIStats.fail("Ошибка запуска VideoFileFrameSource: \(error)")
            exit(1)
        }

        source.waitUntilFinished()
        let wallElapsed = wallTimer.elapsed.value
        engine.stopRecording()

        let snap = collector.snapshot()
        let total = snap.totalFrames
        let measuredFPS = wallElapsed > 0 ? Double(total) / wallElapsed : 0
        let trackingCount = snap.stateCounts[.tracking, default: 0]
        let offScreenCount = snap.stateCounts[.offScreen, default: 0]
        let blinkCount = snap.stateCounts[.blink, default: 0]
        let noFaceCount = snap.stateCounts[.noFace, default: 0]
        let lowConfCount = snap.stateCounts[.lowConfidence, default: 0]
        let facePresentCount = max(0, total - noFaceCount)
        let trackingPct = total > 0 ? Double(trackingCount) / Double(total) * 100.0 : 0
        let facePresentPct = total > 0 ? Double(facePresentCount) / Double(total) * 100.0 : 0
        let noFacePct = total > 0 ? Double(noFaceCount) / Double(total) * 100.0 : 0
        let medLatency = CLIStats.median(snap.latenciesMs)
        let p95Latency = CLIStats.percentile(snap.latenciesMs, 0.95)
        let medConf = CLIStats.median(snap.confidences)

        Report.section("Результаты прогона видео")
        Report.row("Обработано кадров", "\(total)", status: total > 0 ? .ok : .fail)
        Report.row("Время обработки", String(format: "%.3f s", wallElapsed))
        Report.row("Измеренный End-to-End FPS", String(format: "%.1f FPS", measuredFPS),
                   status: measuredFPS >= 60.0 ? .ok : (measuredFPS >= 30.0 ? .warn : .fail))
        Report.row("Медианная / P95 задержка", String(format: "%.2f ms / %.2f ms", medLatency, p95Latency),
                   status: medLatency <= 16.67 ? .ok : .warn)
        Report.row("Трекинг (tracking)", String(format: "%d / %d (%.1f%%)", trackingCount, total, trackingPct),
                   status: trackingPct >= 50.0 ? .ok : (facePresentPct >= 80.0 ? .plain : .warn))
        Report.row("Лицо найдено / noFace",
                   String(format: "%d/%d (%.1f%%)  |  noFace: %d (%.1f%%)",
                          facePresentCount, total, facePresentPct, noFaceCount, noFacePct),
                   status: noFacePct < 15.0 ? .ok : .warn)
        if offScreenCount > 0 || blinkCount > 0 || lowConfCount > 0 {
            Report.row("Прочие состояния",
                       "offScreen: \(offScreenCount), blink: \(blinkCount), lowConfidence: \(lowConfCount)")
        }
        Report.row("Медианная уверенность", String(format: "%.3f", medConf))

        if !snap.yaws.isEmpty {
            let yawMin = snap.yaws.min() ?? 0
            let yawMax = snap.yaws.max() ?? 0
            let pitchMin = snap.pitches.min() ?? 0
            let pitchMax = snap.pitches.max() ?? 0
            let rollMin = snap.rolls.min() ?? 0
            let rollMax = snap.rolls.max() ?? 0
            let distMin = snap.distancesMM.min() ?? 0
            let distMax = snap.distancesMM.max() ?? 0

            Report.row("Диапазон позы головы",
                       String(format: "yaw [%+.1f°, %+.1f°]  pitch [%+.1f°, %+.1f°]  roll [%+.1f°, %+.1f°]",
                              yawMin, yawMax, pitchMin, pitchMax, rollMin, rollMax))
            Report.row("Дистанция до камеры", String(format: "%.0f – %.0f mm (медиана %.0f mm)",
                                                      distMin, distMax, CLIStats.median(snap.distancesMM)))
        } else {
            Report.row("Поза головы", "не определена (нет валидных кадров лица)", status: .warn)
        }

        if !snap.gazeXPt.isEmpty {
            let medXPt = CLIStats.median(snap.gazeXPt)
            let medYPt = CLIStats.median(snap.gazeYPt)
            let medXMM = CLIStats.median(snap.gazeXMM)
            let medYMM = CLIStats.median(snap.gazeYMM)
            Report.row("Медиана взгляда (экран)",
                       String(format: "(%.1f, %.1f) pt   |   (%.1f, %.1f) mm", medXPt, medYPt, medXMM, medYMM))
        } else {
            Report.row("Медиана взгляда (экран)", "нет попаданий на дисплей", status: .warn)
        }

        Report.row("Активная модель", activeModel)
        if let recordingURL {
            Report.row("Сохранена сессия .fvs", "\(recordingURL.path) (\(total) записей)", status: .ok)
        }
        print("")
    }
}

// MARK: - Command 6: replay

enum ReplayCommand {
    static func run(options: Options) {
        guard let sessionPath = options.string("session") ?? options.positional.first else {
            CLIStats.fail("Укажите файл сессии: foveacli replay --session <path.fvs>")
            exit(2)
        }

        let skipCorrupted = options.flag("skip-corrupted")
        let url = URL(fileURLWithPath: sessionPath)

        let reader: SessionReader
        do {
            reader = try SessionReader(url: url)
        } catch {
            CLIStats.fail("Не удалось открыть сессию \(url.path): \(error)")
            exit(1)
        }

        let records: [SessionRecord]
        do {
            records = try reader.readAllRecords(skipCorrupted: skipCorrupted)
        } catch {
            CLIStats.fail("Ошибка чтения записей сессии: \(error)")
            exit(1)
        }

        let h = reader.header
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withFullDate, .withFullTime, .withSpaceBetweenDateAndTime]

        Report.section("Метаданные сессии .fvs (foveacli replay)")
        Report.row("Файл", url.path, status: .ok)
        if let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
           let bytes = attrs[.size] as? NSNumber {
            let sizeText = bytes.intValue >= 1_048_576
                ? String(format: "%.2f MB", Double(bytes.intValue) / 1_048_576.0)
                : String(format: "%.1f KB", Double(bytes.intValue) / 1024.0)
            Report.row("Размер файла", sizeText)
        }
        Report.row("Схема / ID", "v\(h.schemaVersion)  |  \(h.sessionID.uuidString)")
        Report.row("Создана", iso.string(from: h.createdAt))
        Report.row("Протокол", h.protocolName)
        if let cam = h.camera {
            Report.row("Камера", "\(cam.localizedName) (\(cam.uniqueID))")
        }
        if let fmt = h.format {
            Report.row("Формат захвата", fmt.summary)
        }
        if let displayName = h.displayName {
            var details = displayName
            if let wMM = h.displayWidthMillimeters, let hMM = h.displayHeightMillimeters {
                details += String(format: "  (%.1f × %.1f mm", wMM, hMM)
                if let wPt = h.displayWidthPoints, let hPt = h.displayHeightPoints {
                    details += String(format: ", %.0f × %.0f pt", wPt, hPt)
                }
                details += ")"
            }
            Report.row("Дисплей", details)
        }
        if let ext = h.extrinsics {
            Report.row("Экстринсики экрана",
                       String(format: "%@  t=(%.1f, %.1f, %.1f) mm",
                              ext.provenance.rawValue, ext.translation.x, ext.translation.y, ext.translation.z))
        }
        if let notes = h.notes, !notes.isEmpty {
            Report.row("Заметки", notes)
        }
        for key in h.metadata.keys.sorted() {
            if let val = h.metadata[key] {
                Report.row("  meta.\(key)", val)
            }
        }

        Report.section("Статистика записей")
        let count = records.count
        Report.row("Всего записей", "\(count)", status: count > 0 ? .ok : .warn)

        guard count > 0 else {
            print("")
            return
        }

        var stateCounts: [TrackingState: Int] = [:]
        var confidences: [Double] = []
        var deltas: [Double] = []
        var yaws: [Double] = []
        var pitches: [Double] = []
        var rolls: [Double] = []
        var distances: [Double] = []
        var gazeXPt: [Double] = []
        var gazeYPt: [Double] = []
        var targetCount = 0
        var landmarksCount = 0
        var blendshapesCount = 0

        var prevTS: Double?
        for rec in records {
            stateCounts[rec.sample.state, default: 0] += 1
            confidences.append(rec.sample.confidence)
            let ts = rec.timestamp.value
            if let prev = prevTS {
                let d = ts - prev
                if d > 1e-6 && d < 5.0 { deltas.append(d) }
            }
            prevTS = ts

            if let head = rec.sample.head {
                let e = head.eulerAngles
                yaws.append(e.yaw.value)
                pitches.append(e.pitch.value)
                rolls.append(e.roll.value)
                distances.append(head.distance.value)
            }
            if let por = rec.sample.pointOfRegard {
                gazeXPt.append(por.pointsX.value)
                gazeYPt.append(por.pointsY.value)
            }
            if rec.target != nil { targetCount += 1 }
            if rec.landmarks2D != nil { landmarksCount += 1 }
            if rec.blendshapes != nil { blendshapesCount += 1 }
        }

        let firstTS = records.first!.timestamp.value
        let lastTS = records.last!.timestamp.value
        let spanSec = max(0.0, lastTS - firstTS)
        let medianDt = CLIStats.median(deltas)
        let medianFPS = medianDt > 1e-6 ? 1.0 / medianDt : 0
        let avgFPS = (spanSec > 1e-6 && count > 1) ? Double(count - 1) / spanSec : medianFPS
        let medConf = CLIStats.median(confidences)
        let p05Conf = CLIStats.percentile(confidences, 0.05)

        Report.row("Длительность", String(format: "%.2f s (PTS %.3f → %.3f)", spanSec, firstTS, lastTS))
        Report.row("Частота (FPS)", String(format: "%.2f FPS (медиана Δt=%.2f ms, средн. %.2f FPS)",
                                           medianFPS, medianDt * 1000.0, avgFPS),
                   status: medianFPS >= 28.0 ? .ok : .warn)
        Report.row("Медианная уверенность", String(format: "%.3f  (P05: %.3f)", medConf, p05Conf),
                   status: medConf >= 0.60 ? .ok : .warn)
        Report.row("Доп. данные", "targets: \(targetCount), landmarks2D: \(landmarksCount), blendshapes: \(blendshapesCount)")

        Report.section("Распределение состояний трекинга")
        for state in TrackingState.allCases {
            let c = stateCounts[state, default: 0]
            if c == 0 { continue }
            let pct = Double(c) / Double(count) * 100.0
            let status: Report.Status
            switch state {
            case .tracking: status = .ok
            case .noFace, .lowConfidence: status = pct > 20 ? .warn : .plain
            default: status = .plain
            }
            Report.row("  \(state.rawValue)", String(format: "%6d  (%5.1f%%)", c, pct), status: status)
        }

        if !yaws.isEmpty {
            Report.row("Диапазон позы головы",
                       String(format: "yaw [%+.1f°, %+.1f°]  pitch [%+.1f°, %+.1f°]  dist %.0f–%.0f mm",
                              yaws.min() ?? 0, yaws.max() ?? 0,
                              pitches.min() ?? 0, pitches.max() ?? 0,
                              distances.min() ?? 0, distances.max() ?? 0))
        }
        if !gazeXPt.isEmpty {
            Report.row("Медиана взгляда (pt)",
                       String(format: "(%.1f, %.1f) pt", CLIStats.median(gazeXPt), CLIStats.median(gazeYPt)))
        }
        print("")
    }
}
