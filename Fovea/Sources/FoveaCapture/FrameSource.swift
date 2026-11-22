import Foundation
import AVFoundation
import CoreVideo
import CoreMedia
import CoreGraphics
import FoveaCore

// MARK: - Унифицированный источник кадров

/// Абстракция источника видеокадров: живая камера, видеофайл или синтетический генератор.
///
/// Позволяет гонять один и тот же пайплайн (детект лица → геометрия → калибровка → фильтр → IPC)
/// на живой камере, на записанных `.mp4`/`.mov` файлах без участия человека и в юнит-тестах.
public protocol FrameSource: AnyObject, Sendable {
    var status: CaptureStatus { get }
    var statistics: CaptureStatistics { get }
    var frameWidth: Int { get }
    var frameHeight: Int { get }
    var nominalFrameRate: Hertz { get }

    func start(handler: @escaping @Sendable (CapturedFrame) -> Void) throws
    func stop()
    func markProcessingFinished()
}

extension CaptureController: FrameSource {
    public var frameWidth: Int { selectedFormat.width }
    public var frameHeight: Int { selectedFormat.height }
    public var nominalFrameRate: Hertz { targetFrameRate }
}

// MARK: - Источник из видеофайла (.mp4 / .mov)

/// Ошибки чтения видеофайла.
public enum VideoFileSourceError: Error, CustomStringConvertible {
    case fileNotFound(URL)
    case noVideoTrack
    case readerCreationFailed(String)
    case readerFailed(String)

    public var description: String {
        switch self {
        case .fileNotFound(let url):
            return "Видеофайл не найден: \(url.path)"
        case .noVideoTrack:
            return "В файле отсутствует видеодорожка"
        case .readerCreationFailed(let reason):
            return "Не удалось создать AVAssetReader: \(reason)"
        case .readerFailed(let reason):
            return "Ошибка декодирования видео: \(reason)"
        }
    }
}

/// Потоковый источник `CapturedFrame` из локального `.mp4`/`.mov` файла.
///
/// Декодирует кадры в `kCVPixelFormatType_32BGRA` через `AVAssetReader` с сохранением
/// аутентичных меток времени экспозиции (PTS). Поддерживает два режима:
/// - `realtime: false` — максимальная скорость для офлайн-бенчмарков и регрессионных тестов,
///   ни один кадр не выбрасывается;
/// - `realtime: true` — воспроизведение в темпе реального времени с политикой drop-late-frames,
///   точно имитирующей живую камеру.
public final class VideoFileFrameSource: FrameSource, @unchecked Sendable {

    public let url: URL
    public let realtime: Bool
    public let loop: Bool
    public let waitForConsumer: Bool
    public let frameWidth: Int
    public let frameHeight: Int
    public let nominalFrameRate: Hertz
    public let duration: Seconds

    private let asset: AVURLAsset
    private let queue = DispatchQueue(label: "dev.fovea.capture.videofile", qos: .userInitiated)
    private let onComplete: (@Sendable () -> Void)?

    private let condition = NSCondition()
    private var _status: CaptureStatus = .idle
    private var _statistics = CaptureStatistics()
    private var _isProcessing = false
    private var _stopRequested = false
    private var _finished = true
    private var intervals = RollingStats(window: 300)
    private var latencies = RollingStats(window: 300)

    public var status: CaptureStatus {
        condition.lock()
        defer { condition.unlock() }
        return _status
    }

    public var statistics: CaptureStatistics {
        condition.lock()
        defer { condition.unlock() }
        var s = _statistics
        s.medianInterval = Seconds(intervals.isEmpty ? 0 : intervals.median)
        s.maximumInterval = Seconds(intervals.isEmpty ? 0 : intervals.max)
        s.medianTransportLatency = Seconds(latencies.isEmpty ? 0 : latencies.median)
        return s
    }

    /// Асинхронное открытие видеофайла с загрузкой метаданных дорожки.
    public static func open(url: URL,
                            realtime: Bool = false,
                            loop: Bool = false,
                            waitForConsumer: Bool = false,
                            onComplete: (@Sendable () -> Void)? = nil) async throws -> VideoFileFrameSource {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw VideoFileSourceError.fileNotFound(url)
        }
        let asset = AVURLAsset(url: url)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        guard let track = tracks.first else {
            throw VideoFileSourceError.noVideoTrack
        }
        let naturalSize = try await track.load(.naturalSize)
        let preferredTransform = try await track.load(.preferredTransform)
        let nominalFPS = try await track.load(.nominalFrameRate)
        let assetDuration = try await asset.load(.duration)

        let transformed = naturalSize.applying(preferredTransform)
        let width = max(1, Int(abs(transformed.width).rounded()))
        let height = max(1, Int(abs(transformed.height).rounded()))
        let fps = nominalFPS > 0 ? Double(nominalFPS) : 30.0
        let durationSec = assetDuration.isNumeric ? max(0, CMTimeGetSeconds(assetDuration)) : 0

        return VideoFileFrameSource(asset: asset,
                                    url: url,
                                    frameWidth: width,
                                    frameHeight: height,
                                    nominalFrameRate: Hertz(fps),
                                    duration: Seconds(durationSec),
                                    realtime: realtime,
                                    loop: loop,
                                    waitForConsumer: waitForConsumer,
                                    onComplete: onComplete)
    }

    /// Синхронное открытие видеофайла.
    public convenience init(url: URL,
                            realtime: Bool = false,
                            loop: Bool = false,
                            waitForConsumer: Bool = false,
                            onComplete: (@Sendable () -> Void)? = nil) throws {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw VideoFileSourceError.fileNotFound(url)
        }
        let asset = AVURLAsset(url: url)

        final class MetadataBox: @unchecked Sendable {
            var result: Result<(Int, Int, Double, Double), Error>?
        }
        let box = MetadataBox()
        let sem = DispatchSemaphore(value: 0)
        Task.detached {
            do {
                let tracks = try await asset.loadTracks(withMediaType: .video)
                guard let track = tracks.first else {
                    box.result = .failure(VideoFileSourceError.noVideoTrack)
                    sem.signal()
                    return
                }
                let naturalSize = try await track.load(.naturalSize)
                let preferredTransform = try await track.load(.preferredTransform)
                let nominalFPS = try await track.load(.nominalFrameRate)
                let assetDuration = try await asset.load(.duration)
                let transformed = naturalSize.applying(preferredTransform)
                let width = max(1, Int(abs(transformed.width).rounded()))
                let height = max(1, Int(abs(transformed.height).rounded()))
                let fps = nominalFPS > 0 ? Double(nominalFPS) : 30.0
                let durationSec = assetDuration.isNumeric ? max(0, CMTimeGetSeconds(assetDuration)) : 0
                box.result = .success((width, height, fps, durationSec))
            } catch {
                box.result = .failure(error)
            }
            sem.signal()
        }
        sem.wait()

        let metadata: (Int, Int, Double, Double)
        switch box.result {
        case .success(let value): metadata = value
        case .failure(let error): throw error
        case .none: throw VideoFileSourceError.noVideoTrack
        }

        self.init(asset: asset,
                  url: url,
                  frameWidth: metadata.0,
                  frameHeight: metadata.1,
                  nominalFrameRate: Hertz(metadata.2),
                  duration: Seconds(metadata.3),
                  realtime: realtime,
                  loop: loop,
                  waitForConsumer: waitForConsumer,
                  onComplete: onComplete)
    }

    private init(asset: AVURLAsset,
                 url: URL,
                 frameWidth: Int,
                 frameHeight: Int,
                 nominalFrameRate: Hertz,
                 duration: Seconds,
                 realtime: Bool,
                 loop: Bool,
                 waitForConsumer: Bool,
                 onComplete: (@Sendable () -> Void)?) {
        self.asset = asset
        self.url = url
        self.frameWidth = frameWidth
        self.frameHeight = frameHeight
        self.nominalFrameRate = nominalFrameRate
        self.duration = duration
        self.realtime = realtime
        self.loop = loop
        self.waitForConsumer = waitForConsumer
        self.onComplete = onComplete
    }

    public func start(handler: @escaping @Sendable (CapturedFrame) -> Void) throws {
        // Предварительно проверяем возможность создания AVAssetReader до перехода в фон.
        let testReader: AVAssetReader
        do {
            testReader = try AVAssetReader(asset: asset)
        } catch {
            throw VideoFileSourceError.readerCreationFailed(error.localizedDescription)
        }
        _ = testReader

        condition.lock()
        _stopRequested = false
        _finished = false
        _isProcessing = false
        _status = .running
        _statistics = CaptureStatistics()
        intervals = RollingStats(window: 300)
        latencies = RollingStats(window: 300)
        condition.unlock()

        queue.async { [weak self] in
            self?.runReadLoop(handler: handler)
        }
    }

    public func stop() {
        condition.lock()
        _stopRequested = true
        _isProcessing = false
        condition.broadcast()
        condition.unlock()
    }

    public func markProcessingFinished() {
        condition.lock()
        _isProcessing = false
        condition.signal()
        condition.unlock()
    }

    /// Блокируется до завершения чтения файла (или до `timeout`). Полезно в офлайн-тестах.
    @discardableResult
    public func waitUntilFinished(timeout: Seconds? = nil) -> Bool {
        let deadline = timeout.map { Date().addingTimeInterval($0.value) }
        condition.lock()
        defer { condition.unlock() }
        while !_finished {
            if let deadline {
                if !condition.wait(until: deadline) { return _finished }
            } else {
                condition.wait()
            }
        }
        return true
    }

    private func runReadLoop(handler: @escaping @Sendable (CapturedFrame) -> Void) {
        var sequence: UInt64 = 0
        var loopOffset = 0.0
        var lastPTS: Double?
        let wallStart = monotonicSeconds()
        var firstGlobalPTS: Double?

        defer {
            condition.lock()
            if _status == .running { _status = .idle }
            _finished = true
            condition.broadcast()
            condition.unlock()
            onComplete?()
        }

        repeat {
            guard let (reader, output) = createReaderAndOutput() else {
                condition.lock()
                _status = .failed
                condition.unlock()
                return
            }
            guard reader.startReading() else {
                Log.capture.error("AVAssetReader не смог стартовать: \(reader.error?.localizedDescription ?? "unknown", privacy: .public)")
                condition.lock()
                _status = .failed
                condition.unlock()
                return
            }

            var maxTrackPTS = 0.0

            while true {
                if isStopRequested() {
                    reader.cancelReading()
                    return
                }

                guard let sampleBuffer = output.copyNextSampleBuffer() else {
                    break
                }
                guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
                    continue
                }

                let rawPTS = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sampleBuffer))
                let validRawPTS = rawPTS.isFinite ? rawPTS : (Double(sequence) / nominalFrameRate.value)
                maxTrackPTS = max(maxTrackPTS, validRawPTS)
                let pts = validRawPTS + loopOffset

                if firstGlobalPTS == nil { firstGlobalPTS = pts }

                // В режиме realtime выдерживаем паузу до наступления PTS, но просыпаемся
                // мгновенно при вызове stop().
                if realtime, let basePTS = firstGlobalPTS {
                    let targetWall = wallStart + (pts - basePTS)
                    let sleepDuration = targetWall - monotonicSeconds()
                    if sleepDuration > 0.0005 {
                        if !sleepInterruptible(seconds: sleepDuration) {
                            reader.cancelReading()
                            return
                        }
                    }
                }

                let now = monotonicSeconds()
                let width = CVPixelBufferGetWidth(pixelBuffer)
                let height = CVPixelBufferGetHeight(pixelBuffer)

                condition.lock()
                _statistics.deliveredFrames += 1
                if let prev = lastPTS, pts > prev {
                    intervals.add(pts - prev)
                }
                lastPTS = pts

                if realtime {
                    if _isProcessing {
                        _statistics.droppedLate += 1
                        condition.unlock()
                        continue
                    }
                    _isProcessing = true
                } else if waitForConsumer {
                    while _isProcessing && !_stopRequested {
                        condition.wait()
                    }
                    if _stopRequested {
                        condition.unlock()
                        reader.cancelReading()
                        return
                    }
                    _isProcessing = true
                }

                sequence += 1
                let frameSeq = sequence
                latencies.add(0)
                condition.unlock()

                let frame = CapturedFrame(
                    pixelBuffer: pixelBuffer,
                    presentationTime: Seconds(pts),
                    receivedAt: Seconds(now),
                    sequence: frameSeq,
                    width: width,
                    height: height)
                handler(frame)
            }

            if reader.status == .failed {
                Log.capture.error("Ошибка чтения видеофайла: \(reader.error?.localizedDescription ?? "unknown", privacy: .public)")
                condition.lock()
                _status = .failed
                condition.unlock()
                return
            }

            let step = duration.value > 0 ? duration.value : (maxTrackPTS + 1.0 / nominalFrameRate.value)
            loopOffset += max(step, 1.0 / nominalFrameRate.value)
        } while loop && !isStopRequested()
    }

    private func createReaderAndOutput() -> (AVAssetReader, AVAssetReaderTrackOutput)? {
        final class TrackBox: @unchecked Sendable {
            var track: AVAssetTrack?
        }
        let box = TrackBox()
        let sem = DispatchSemaphore(value: 0)
        let localAsset = asset
        Task.detached {
            box.track = try? await localAsset.loadTracks(withMediaType: .video).first
            sem.signal()
        }
        sem.wait()

        guard let track = box.track,
              let reader = try? AVAssetReader(asset: asset) else {
            return nil
        }

        let settings: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        ]
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: settings)
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { return nil }
        reader.add(output)
        return (reader, output)
    }

    private func isStopRequested() -> Bool {
        condition.lock()
        defer { condition.unlock() }
        return _stopRequested
    }

    private func sleepInterruptible(seconds: Double) -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        condition.lock()
        defer { condition.unlock() }
        while !_stopRequested {
            if !condition.wait(until: deadline) { break }
        }
        return !_stopRequested
    }
}

// MARK: - Синтетический источник для тестов и бенчмарков

/// Генератор синтетических `CapturedFrame` (32BGRA) для детерминированных тестов пайплайна.
public final class SyntheticFrameSource: FrameSource, @unchecked Sendable {

    public let frameWidth: Int
    public let frameHeight: Int
    public let nominalFrameRate: Hertz
    public let frameCount: Int
    public let realtime: Bool

    private let pixelGenerator: (@Sendable (_ index: Int, _ buffer: CVPixelBuffer) -> Void)?
    private let queue = DispatchQueue(label: "dev.fovea.capture.synthetic", qos: .userInitiated)
    private let condition = NSCondition()
    private var _status: CaptureStatus = .idle
    private var _statistics = CaptureStatistics()
    private var _stopRequested = false
    private var _finished = true
    private var intervals = RollingStats(window: 120)

    public var status: CaptureStatus {
        condition.lock(); defer { condition.unlock() }; return _status
    }

    public var statistics: CaptureStatistics {
        condition.lock(); defer { condition.unlock() }
        var s = _statistics
        s.medianInterval = Seconds(intervals.isEmpty ? 0 : intervals.median)
        s.maximumInterval = Seconds(intervals.isEmpty ? 0 : intervals.max)
        return s
    }

    public init(width: Int = 640,
                height: Int = 480,
                frameRate: Hertz = Hertz(60),
                frameCount: Int = 60,
                realtime: Bool = false,
                pixelGenerator: (@Sendable (_ index: Int, _ buffer: CVPixelBuffer) -> Void)? = nil) {
        self.frameWidth = width
        self.frameHeight = height
        self.nominalFrameRate = frameRate
        self.frameCount = frameCount
        self.realtime = realtime
        self.pixelGenerator = pixelGenerator
    }

    public func start(handler: @escaping @Sendable (CapturedFrame) -> Void) throws {
        condition.lock()
        _stopRequested = false
        _finished = false
        _status = .running
        _statistics = CaptureStatistics()
        intervals = RollingStats(window: 120)
        condition.unlock()

        queue.async { [weak self] in
            self?.runLoop(handler: handler)
        }
    }

    public func stop() {
        condition.lock()
        _stopRequested = true
        condition.broadcast()
        condition.unlock()
    }

    public func markProcessingFinished() {}

    @discardableResult
    public func waitUntilFinished(timeout: Seconds? = nil) -> Bool {
        let deadline = timeout.map { Date().addingTimeInterval($0.value) }
        condition.lock()
        defer { condition.unlock() }
        while !_finished {
            if let deadline {
                if !condition.wait(until: deadline) { return _finished }
            } else {
                condition.wait()
            }
        }
        return true
    }

    private func runLoop(handler: @escaping @Sendable (CapturedFrame) -> Void) {
        let dt = 1.0 / max(nominalFrameRate.value, 1.0)
        let startWall = monotonicSeconds()

        defer {
            condition.lock()
            _status = .idle
            _finished = true
            condition.broadcast()
            condition.unlock()
        }

        for i in 0..<frameCount {
            condition.lock()
            let stopped = _stopRequested
            condition.unlock()
            if stopped { return }

            guard let buffer = Self.makePixelBuffer(width: frameWidth, height: frameHeight) else {
                return
            }
            if let generator = pixelGenerator {
                generator(i, buffer)
            } else {
                Self.fillDefaultPattern(buffer: buffer, frameIndex: i)
            }

            let pts = Double(i) * dt
            if realtime {
                let targetWall = startWall + pts
                let remaining = targetWall - monotonicSeconds()
                if remaining > 0.0005 {
                    let deadline = Date().addingTimeInterval(remaining)
                    condition.lock()
                    while !_stopRequested {
                        if !condition.wait(until: deadline) { break }
                    }
                    let cancelled = _stopRequested
                    condition.unlock()
                    if cancelled { return }
                }
            }

            let now = monotonicSeconds()
            condition.lock()
            _statistics.deliveredFrames += 1
            if i > 0 { intervals.add(dt) }
            condition.unlock()

            let frame = CapturedFrame(
                pixelBuffer: buffer,
                presentationTime: Seconds(pts),
                receivedAt: Seconds(now),
                sequence: UInt64(i + 1),
                width: frameWidth,
                height: frameHeight)
            handler(frame)
        }
    }

    public static func makePixelBuffer(width: Int, height: Int) -> CVPixelBuffer? {
        var pixelBuffer: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
        ]
        let status = CVPixelBufferCreate(kCFAllocatorDefault,
                                         width, height,
                                         kCVPixelFormatType_32BGRA,
                                         attrs as CFDictionary,
                                         &pixelBuffer)
        return status == kCVReturnSuccess ? pixelBuffer : nil
    }

    private static func fillDefaultPattern(buffer: CVPixelBuffer, frameIndex: Int) {
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return }
        let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
        let w = CVPixelBufferGetWidth(buffer)
        let h = CVPixelBufferGetHeight(buffer)
        let ptr = base.assumingMemoryBound(to: UInt8.self)
        let phase = (frameIndex * 7) & 0xFF
        for y in 0..<h {
            let row = ptr + y * bytesPerRow
            for x in 0..<w {
                let checker = (((x >> 4) + (y >> 4)) & 1) == 0 ? 180 : 90
                let v = UInt8((checker + (phase >> 3)) & 0xFF)
                let offset = x * 4
                row[offset] = v
                row[offset + 1] = v
                row[offset + 2] = v
                row[offset + 3] = 255
            }
        }
    }
}

// MARK: - Быстрая оценка качества кадра (< 0.15 мс)

/// Состояние экспозиции и контраста кадра.
public enum ExposureHealth: String, Codable, Sendable, Equatable {
    case good
    case tooDark
    case tooBright
    case lowContrast
    case overexposed
}

/// Быстрая оценка резкости, яркости и контраста напрямую по `CVPixelBuffer` (BGRA / YUV)
/// без аллокаций и конвертации полного кадра (< 0.15 мс на Apple Silicon).
public enum FrameQualityEvaluator {

    public struct Result: Sendable, Codable, Equatable {
        /// Нормализованная резкость в [0, 1] (0 — сильное размытие, 1 — идеально резкий кадр).
        public let sharpness: Double
        /// Сырая дисперсия дискретного лапласиана яркости в [0, 1]².
        public let laplacianVariance: Double
        /// Средняя яркость кадра (Rec. 709) в [0, 1].
        public let brightness: Double
        /// Стандартное отклонение яркости в [0, 1] — мера контраста.
        public let contrast: Double
        /// Доля пикселей с провалом в чёрный (< 0.03).
        public let clippedDarkFraction: Double
        /// Доля пикселей с выбиванием в белый (> 0.97).
        public let clippedBrightFraction: Double
        public let exposureHealth: ExposureHealth
        public let isSharp: Bool
        public let isUsable: Bool
        public let sampledPoints: Int
    }

    /// Оценивает качество кадра на субдискретизированной сетке (по умолчанию ~64×48 точек).
    ///
    /// Для каждой выбранной точки вычисляется **однопиксельный** 5-точечный лапласиан
    /// `4·L(x,y) − L(x−1,y) − L(x+1,y) − L(x,y−1) − L(x,y+1)`, поэтому измеряется
    /// истинная высокочастотная резкость (смаз/дефокус), а не макроконтраст.
    ///
    /// - Parameters:
    ///   - pixelBuffer: входной `CVPixelBuffer` (`32BGRA`, `420v` или `420f`).
    ///   - normalizedROI: опциональная область интереса в нормализованных координатах `[0, 1]²`
    ///     (например, прямоугольник лица).
    ///   - gridColumns: целевое число точек выборки по горизонтали.
    ///   - gridRows: целевое число точек выборки по вертикали.
    ///   - sharpnessVarianceThreshold: порог дисперсии лапласиана для флага `isSharp`.
    public static func evaluate(pixelBuffer: CVPixelBuffer,
                                normalizedROI: CGRect? = nil,
                                gridColumns: Int = 64,
                                gridRows: Int = 48,
                                sharpnessVarianceThreshold: Double = 0.0004) -> Result {
        let format = CVPixelBufferGetPixelFormatType(pixelBuffer)
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        switch format {
        case kCVPixelFormatType_32BGRA:
            guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return .empty }
            return evaluateBGRA(base: base.assumingMemoryBound(to: UInt8.self),
                                width: CVPixelBufferGetWidth(pixelBuffer),
                                height: CVPixelBufferGetHeight(pixelBuffer),
                                bytesPerRow: CVPixelBufferGetBytesPerRow(pixelBuffer),
                                normalizedROI: normalizedROI,
                                gridColumns: gridColumns,
                                gridRows: gridRows,
                                sharpnessVarianceThreshold: sharpnessVarianceThreshold)

        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
             kCVPixelFormatType_420YpCbCr8BiPlanarFullRange:
            guard let base = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0) else { return .empty }
            let isVideoRange = format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            return evaluateLumaPlane(base: base.assumingMemoryBound(to: UInt8.self),
                                     width: CVPixelBufferGetWidthOfPlane(pixelBuffer, 0),
                                     height: CVPixelBufferGetHeightOfPlane(pixelBuffer, 0),
                                     bytesPerRow: CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0),
                                     videoRange: isVideoRange,
                                     normalizedROI: normalizedROI,
                                     gridColumns: gridColumns,
                                     gridRows: gridRows,
                                     sharpnessVarianceThreshold: sharpnessVarianceThreshold)
        default:
            return .empty
        }
    }

    private static func pixelBounds(width: Int, height: Int, roi: CGRect?) -> (minX: Int, maxX: Int, minY: Int, maxY: Int)? {
        guard width >= 3, height >= 3 else { return nil }
        let r = roi ?? CGRect(x: 0, y: 0, width: 1, height: 1)
        let x0 = max(1, Int((r.minX * Double(width)).rounded(.down)))
        let x1 = min(width - 2, Int((r.maxX * Double(width)).rounded(.up)))
        let y0 = max(1, Int((r.minY * Double(height)).rounded(.down)))
        let y1 = min(height - 2, Int((r.maxY * Double(height)).rounded(.up)))
        guard x1 >= x0, y1 >= y0 else { return nil }
        return (x0, x1, y0, y1)
    }

    private static func evaluateBGRA(base: UnsafePointer<UInt8>,
                                     width: Int,
                                     height: Int,
                                     bytesPerRow: Int,
                                     normalizedROI: CGRect?,
                                     gridColumns: Int,
                                     gridRows: Int,
                                     sharpnessVarianceThreshold: Double) -> Result {
        guard let b = pixelBounds(width: width, height: height, roi: normalizedROI) else {
            return .empty
        }

        let spanX = max(1, b.maxX - b.minX + 1)
        let spanY = max(1, b.maxY - b.minY + 1)
        let stepX = max(1, spanX / max(1, gridColumns))
        let stepY = max(1, spanY / max(1, gridRows))

        // Целочисленная аппроксимация Rec. 709: (54*R + 183*G + 19*B) / (256 * 255)
        // в разы быстрее Double-арифметики в горячем 5-точечном цикле (< 0.08 мс даже в Debug).
        let invScale = 1.0 / (256.0 * 255.0)
        let darkThreshold = Int(0.03 * 256.0 * 255.0)
        let brightThreshold = Int(0.97 * 256.0 * 255.0)

        var count = 0
        var sumLuma: Int64 = 0
        var sumLumaSq = 0.0
        var sumLap: Int64 = 0
        var sumLapSq = 0.0
        var darkCount = 0
        var brightCount = 0

        var y = b.minY
        while y <= b.maxY {
            let rowUp = base + (y - 1) * bytesPerRow
            let rowCur = base + y * bytesPerRow
            let rowDn = base + (y + 1) * bytesPerRow

            var x = b.minX
            while x <= b.maxX {
                let i = x &* 4
                let c = 19 &* Int(rowCur[i]) &+ 183 &* Int(rowCur[i &+ 1]) &+ 54 &* Int(rowCur[i &+ 2])
                let iL = i &- 4
                let l = 19 &* Int(rowCur[iL]) &+ 183 &* Int(rowCur[iL &+ 1]) &+ 54 &* Int(rowCur[iL &+ 2])
                let iR = i &+ 4
                let r = 19 &* Int(rowCur[iR]) &+ 183 &* Int(rowCur[iR &+ 1]) &+ 54 &* Int(rowCur[iR &+ 2])
                let u = 19 &* Int(rowUp[i]) &+ 183 &* Int(rowUp[i &+ 1]) &+ 54 &* Int(rowUp[i &+ 2])
                let d = 19 &* Int(rowDn[i]) &+ 183 &* Int(rowDn[i &+ 1]) &+ 54 &* Int(rowDn[i &+ 2])

                let lap = (c &<< 2) &- (l &+ r &+ u &+ d)
                sumLuma &+= Int64(c)
                let cF = Double(c)
                sumLumaSq += cF * cF
                sumLap &+= Int64(lap)
                let lapF = Double(lap)
                sumLapSq += lapF * lapF
                if c < darkThreshold { darkCount &+= 1 }
                if c > brightThreshold { brightCount &+= 1 }
                count &+= 1
                x &+= stepX
            }
            y &+= stepY
        }

        let invScaleSq = invScale * invScale
        return finalize(count: count,
                        sumLuma: Double(sumLuma) * invScale,
                        sumLumaSq: sumLumaSq * invScaleSq,
                        sumLap: Double(sumLap) * invScale,
                        sumLapSq: sumLapSq * invScaleSq,
                        darkCount: darkCount,
                        brightCount: brightCount,
                        sharpnessVarianceThreshold: sharpnessVarianceThreshold)
    }

    private static func evaluateLumaPlane(base: UnsafePointer<UInt8>,
                                          width: Int,
                                          height: Int,
                                          bytesPerRow: Int,
                                          videoRange: Bool,
                                          normalizedROI: CGRect?,
                                          gridColumns: Int,
                                          gridRows: Int,
                                          sharpnessVarianceThreshold: Double) -> Result {
        guard let b = pixelBounds(width: width, height: height, roi: normalizedROI) else {
            return .empty
        }

        let spanX = max(1, b.maxX - b.minX + 1)
        let spanY = max(1, b.maxY - b.minY + 1)
        let stepX = max(1, spanX / max(1, gridColumns))
        let stepY = max(1, spanY / max(1, gridRows))

        let scale = videoRange ? (1.0 / 219.0) : (1.0 / 255.0)
        let bias = videoRange ? -16.0 : 0.0

        @inline(__always)
        func luma(_ v: UInt8) -> Double {
            min(max((Double(v) + bias) * scale, 0.0), 1.0)
        }

        var count = 0
        var sumLuma = 0.0
        var sumLumaSq = 0.0
        var sumLap = 0.0
        var sumLapSq = 0.0
        var darkCount = 0
        var brightCount = 0

        var y = b.minY
        while y <= b.maxY {
            let rowUp = base + (y - 1) * bytesPerRow
            let rowCur = base + y * bytesPerRow
            let rowDn = base + (y + 1) * bytesPerRow

            var x = b.minX
            while x <= b.maxX {
                let c = luma(rowCur[x])
                let l = luma(rowCur[x - 1])
                let r = luma(rowCur[x + 1])
                let u = luma(rowUp[x])
                let d = luma(rowDn[x])

                let lap = 4.0 * c - (l + r + u + d)
                sumLuma += c
                sumLumaSq += c * c
                sumLap += lap
                sumLapSq += lap * lap
                if c < 0.03 { darkCount += 1 }
                if c > 0.97 { brightCount += 1 }
                count += 1
                x += stepX
            }
            y += stepY
        }

        return finalize(count: count,
                        sumLuma: sumLuma,
                        sumLumaSq: sumLumaSq,
                        sumLap: sumLap,
                        sumLapSq: sumLapSq,
                        darkCount: darkCount,
                        brightCount: brightCount,
                        sharpnessVarianceThreshold: sharpnessVarianceThreshold)
    }

    private static func finalize(count: Int,
                                 sumLuma: Double,
                                 sumLumaSq: Double,
                                 sumLap: Double,
                                 sumLapSq: Double,
                                 darkCount: Int,
                                 brightCount: Int,
                                 sharpnessVarianceThreshold: Double) -> Result {
        guard count > 0 else { return .empty }
        let invN = 1.0 / Double(count)
        let brightness = sumLuma * invN
        let lumaVar = max(0.0, sumLumaSq * invN - brightness * brightness)
        let contrast = lumaVar.squareRoot()
        let lapMean = sumLap * invN
        let lapVar = max(0.0, sumLapSq * invN - lapMean * lapMean)
        let clippedDark = Double(darkCount) * invN
        let clippedBright = Double(brightCount) * invN

        // Гладкая нормализация в [0, 1] с точкой полунасыщения 0.002.
        let sharpness = lapVar / (lapVar + 0.002)

        let health: ExposureHealth
        if clippedBright > 0.25 {
            health = .overexposed
        } else if brightness < 0.14 {
            health = .tooDark
        } else if brightness > 0.88 {
            health = .tooBright
        } else if contrast < 0.05 {
            health = .lowContrast
        } else {
            health = .good
        }

        let isSharp = lapVar >= sharpnessVarianceThreshold
        return Result(sharpness: sharpness,
                      laplacianVariance: lapVar,
                      brightness: brightness,
                      contrast: contrast,
                      clippedDarkFraction: clippedDark,
                      clippedBrightFraction: clippedBright,
                      exposureHealth: health,
                      isSharp: isSharp,
                      isUsable: isSharp && health == .good,
                      sampledPoints: count)
    }
}

private extension FrameQualityEvaluator.Result {
    static let empty = FrameQualityEvaluator.Result(
        sharpness: 0,
        laplacianVariance: 0,
        brightness: 0,
        contrast: 0,
        clippedDarkFraction: 0,
        clippedBrightFraction: 0,
        exposureHealth: .tooDark,
        isSharp: false,
        isUsable: false,
        sampledPoints: 0)
}
