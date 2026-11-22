import Foundation
import AVFoundation
import CoreVideo
import CoreMedia
import FoveaCore

/// Кадр, пришедший из камеры.
///
/// `CVPixelBuffer` — тип Core Foundation, не помеченный `Sendable`. Владение кадром
/// передаётся ровно одному потребителю (пайплайну), одновременного доступа нет —
/// это и есть основание для `@unchecked Sendable`.
public struct CapturedFrame: @unchecked Sendable {
    public let pixelBuffer: CVPixelBuffer
    /// Момент **экспозиции** кадра по часам представления камеры.
    /// Именно он, а не время прихода в callback, служит временно́й основой всего пайплайна:
    /// callback может опоздать, экспозиция — нет.
    public let presentationTime: Seconds
    /// Время получения в процессе — разница с `presentationTime` даёт транспортную задержку.
    public let receivedAt: Seconds
    public let sequence: UInt64
    public let width: Int
    public let height: Int

    public init(pixelBuffer: CVPixelBuffer,
                presentationTime: Seconds,
                receivedAt: Seconds,
                sequence: UInt64,
                width: Int,
                height: Int) {
        self.pixelBuffer = pixelBuffer
        self.presentationTime = presentationTime
        self.receivedAt = receivedAt
        self.sequence = sequence
        self.width = width
        self.height = height
    }

    public var transportLatency: Seconds { Seconds(receivedAt.value - presentationTime.value) }
}

/// Причина, по которой захват не может продолжаться.
public enum CaptureError: Error, CustomStringConvertible {
    case noCameraFound
    case accessDenied
    case noSuitableFormat
    case configurationFailed(String)

    public var description: String {
        switch self {
        case .noCameraFound: return "Камера не найдена"
        case .accessDenied: return "Доступ к камере запрещён (Privacy & Security → Camera)"
        case .noSuitableFormat: return "Нет формата, удовлетворяющего требованиям"
        case .configurationFailed(let m): return "Не удалось настроить захват: \(m)"
        }
    }
}

/// Состояние потока захвата.
public enum CaptureStatus: String, Sendable {
    case idle
    /// Камера запущена, но автоэкспозиция ещё сходится — кадры наружу не отдаются.
    case warming
    case running
    case interrupted
    case failed
}

/// Статистика потока. Считается по PTS, а не по времени callback.
public struct CaptureStatistics: Sendable {
    public var deliveredFrames: UInt64 = 0
    public var droppedByCamera: UInt64 = 0
    /// Кадры, выброшенные нами, потому что предыдущий ещё обрабатывался.
    public var droppedLate: UInt64 = 0
    /// Кадры до вступления рабочего формата в силу. Ненулевое значение в
    /// установившемся режиме означает, что формат сбросился — геометрия недействительна.
    public var droppedWrongFormat: UInt64 = 0
    public var medianInterval: Seconds = Seconds(0)
    public var maximumInterval: Seconds = Seconds(0)
    public var medianTransportLatency: Seconds = Seconds(0)

    public var effectiveFrameRate: Hertz {
        medianInterval.value > 0 ? Hertz(1 / medianInterval.value) : Hertz(0)
    }
}

/// Захват видео с камеры.
///
/// Политика — **drop-late-frames**: если предыдущий кадр ещё обрабатывается, новый
/// выбрасывается. Для интерактивного трекинга задержка важнее полноты: устаревшая точка
/// взгляда бесполезна, а очередь кадров превращает задержку в неограниченную.
///
/// Класс `@unchecked Sendable`: изменяемое состояние живёт под `NSLock`, кадры приходят
/// на выделенную очередь AVFoundation.
public final class CaptureController: NSObject, @unchecked Sendable {

    /// Сколько кадров считаем «прогревом»: за это время сходятся автоэкспозиция и AGC.
    /// Замер показал ~1 с до первого кадра и заметную нестабильность яркости в начале
    /// (docs/HARDWARE_FINDINGS.md §8). Управлять экспозицией мы не можем, поэтому
    /// единственная защита — не отдавать наружу непрогретые кадры.
    public static let warmupFrameCount = 30

    private let session = AVCaptureSession()
    private let output = AVCaptureVideoDataOutput()
    private let queue = DispatchQueue(label: "dev.fovea.capture", qos: .userInteractive)
    private let device: AVCaptureDevice

    private let lock = NSLock()
    private var _status: CaptureStatus = .idle
    private var _statistics = CaptureStatistics()
    private var _handler: (@Sendable (CapturedFrame) -> Void)?
    private var _isProcessing = false
    private var sequence: UInt64 = 0
    private var warmupRemaining = CaptureController.warmupFrameCount
    private var lastPresentationTime: Double?
    private var intervals = RollingStats(window: 300)
    private var latencies = RollingStats(window: 300)

    public let selectedFormat: CameraFormatInfo
    public let deviceInfo: CameraDeviceInfo
    /// Принудительно удерживаемая частота кадров.
    public let targetFrameRate: Hertz

    public var status: CaptureStatus { lock.withLock { _status } }

    public var statistics: CaptureStatistics {
        lock.withLock {
            var s = _statistics
            s.medianInterval = Seconds(intervals.isEmpty ? 0 : intervals.median)
            s.maximumInterval = Seconds(intervals.isEmpty ? 0 : intervals.max)
            s.medianTransportLatency = Seconds(latencies.isEmpty ? 0 : latencies.median)
            return s
        }
    }

    /// Текущее состояние видеоэффектов. Читается по требованию: KVO-наблюдение
    /// добавляется отдельно потребителем, которому нужно реагировать на изменения.
    public var effects: VideoEffectsState { VideoEffects.state(of: device) }

    // MARK: - Инициализация

    public init(device: AVCaptureDevice? = nil,
                selector: FormatSelector = FormatSelector(),
                frameRate: Hertz? = nil) throws {
        guard let device = device ?? CameraCatalog.defaultDevice() else {
            throw CaptureError.noCameraFound
        }
        self.device = device
        self.deviceInfo = CameraCatalog.info(for: device)
        guard let format = selector.best(from: deviceInfo.formats) else {
            throw CaptureError.noSuitableFormat
        }
        self.selectedFormat = format
        self.targetFrameRate = frameRate ?? Hertz(min(format.maxFrameRate, 120))
        super.init()
        try configure()
    }

    private func configure() throws {
        // Center Stage геометрически разрушает трекинг — гасим до конфигурации сессии.
        do {
            try VideoEffects.suppressCenterStage()
        } catch {
            Log.capture.warning("Не удалось выключить Center Stage: \(String(describing: error))")
        }

        session.beginConfiguration()
        defer { session.commitConfiguration() }

        // Пресет сессии здесь намеренно не трогаем: на macOS `.inputPriority`
        // недоступен (`canSetSessionPreset` возвращает false, присвоение бросает
        // NSException), а любой поддерживаемый пресет перебивает `activeFormat`
        // в момент `commitConfiguration`. Рабочий формат применяется после
        // `startRunning()` — см. `applyFormat()` и docs/HARDWARE_FINDINGS.md §2.

        let input: AVCaptureDeviceInput
        do {
            input = try AVCaptureDeviceInput(device: device)
        } catch {
            throw CaptureError.configurationFailed(error.localizedDescription)
        }
        guard session.canAddInput(input) else {
            throw CaptureError.configurationFailed("вход не принимается сессией")
        }
        session.addInput(input)

        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)
        guard session.canAddOutput(output) else {
            throw CaptureError.configurationFailed("выход не принимается сессией")
        }
        session.addOutput(output)
    }

    /// Применяет рабочий формат.
    ///
    /// Порядок принципиален и установлен экспериментально: если задать `activeFormat`
    /// внутри `beginConfiguration`/`commitConfiguration`, пресет сессии его перезапишет
    /// (проверено: запрашиваем 1760×1328, получаем 1920×1080, причём подменяется и сам
    /// `device.activeFormat`). После `startRunning()` присвоение вступает в силу и
    /// сохраняется при любом пресете.
    private func applyFormat() throws {
        // На внешних камерах и Continuity Camera одно и то же разрешение может встречаться
        // в нескольких форматах (например, 1080p@30 и 1080p@60). Выбираем формат, который
        // совпадает по размеру И действительно поддерживает запрошенную частоту кадров.
        let matchingSize = device.formats.filter { format in
            let d = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            return Int(d.width) == selectedFormat.width && Int(d.height) == selectedFormat.height
        }
        let target = matchingSize.first { format in
            let subtype = CameraCatalog.fourCharCode(CMFormatDescriptionGetMediaSubType(format.formatDescription))
            let supportsFPS = format.videoSupportedFrameRateRanges.contains {
                $0.maxFrameRate >= targetFrameRate.value - 0.1
            }
            return subtype == selectedFormat.pixelFormat && supportsFPS
        } ?? matchingSize.first { format in
            format.videoSupportedFrameRateRanges.contains {
                $0.maxFrameRate >= targetFrameRate.value - 0.1
            }
        } ?? matchingSize.first

        guard let target else { throw CaptureError.noSuitableFormat }

        let supportedRanges = target.videoSupportedFrameRateRanges
        let maxSupported = supportedRanges.map(\.maxFrameRate).max() ?? targetFrameRate.value
        let minSupported = supportedRanges.map(\.minFrameRate).min() ?? 1.0
        let clampedFPS = min(max(targetFrameRate.value, minSupported), maxSupported)

        let duration: CMTime
        if let exactRange = supportedRanges.first(where: { abs($0.maxFrameRate - clampedFPS) < 0.05 }) {
            // Используем точный `minFrameDuration` от AVFoundation, чтобы избежать расхождения
            // округления на дробных частотах вроде 59.94 / 119.88 Гц.
            duration = exactRange.minFrameDuration
        } else {
            let candidate = CMTime(value: 1, timescale: CMTimeScale(max(1, Int32(clampedFPS.rounded()))))
            if let range = supportedRanges.first(where: {
                clampedFPS >= $0.minFrameRate - 0.05 && clampedFPS <= $0.maxFrameRate + 0.05
            }) {
                duration = CMTimeClampToRange(candidate,
                                              range: CMTimeRange(start: range.minFrameDuration,
                                                                 end: range.maxFrameDuration))
            } else {
                duration = candidate
            }
        }

        do {
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }
            device.activeFormat = target
            // Обе границы обязательны. Только `activeVideoMinFrameDuration` (потолок fps)
            // недостаточно: автоэкспозиция при недостатке света удлиняет выдержку и роняет
            // частоту вдвое — замерено 16.6 fps вместо 30 при обычном комнатном освещении.
            //
            // Мы принудительно держим целевую частоту (30–120 Гц), потому что для трекинга
            // смаз радужки вреднее шума: смазанный лимб смещает оценку центра радужки
            // систематически, а шум — случайно и усредняется по кадрам фиксации.
            device.activeVideoMinFrameDuration = duration
            device.activeVideoMaxFrameDuration = duration
        } catch {
            throw CaptureError.configurationFailed("lockForConfiguration: \(error.localizedDescription)")
        }
    }

    // MARK: - Управление

    /// Запрашивает доступ к камере. Возвращает `true`, если доступ есть.
    public static func requestAccess() async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: return true
        case .notDetermined: return await AVCaptureDevice.requestAccess(for: .video)
        default: return false
        }
    }

    /// Начинает захват. `handler` вызывается на очереди захвата для каждого прогретого кадра.
    public func start(handler: @escaping @Sendable (CapturedFrame) -> Void) throws {
        lock.withLock {
            _handler = handler
            _status = .warming
            warmupRemaining = Self.warmupFrameCount
            lastPresentationTime = nil
            _statistics.droppedWrongFormat = 0
        }
        session.startRunning()
        // Только теперь формат «приклеивается» — до старта его перебивает пресет сессии.
        try applyFormat()
        Log.capture.info("Захват запущен: \(self.selectedFormat.summary, privacy: .public)")
    }

    public func stop() {
        session.stopRunning()
        lock.withLock {
            _handler = nil
            _status = .idle
        }
    }

    /// Сигнал от пайплайна, что обработка кадра завершена и можно принимать следующий.
    public func markProcessingFinished() {
        lock.withLock { _isProcessing = false }
    }
}

// MARK: - Приём кадров

extension CaptureController: AVCaptureVideoDataOutputSampleBufferDelegate {

    public func captureOutput(_ output: AVCaptureOutput,
                              didOutput sampleBuffer: CMSampleBuffer,
                              from connection: AVCaptureConnection) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }

        let presentation = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sampleBuffer))
        let now = monotonicSeconds()
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)

        let handler: (@Sendable (CapturedFrame) -> Void)?
        let frameSequence: UInt64

        lock.lock()

        // Проверка формата по факту, а не по намерению. Пресет сессии может молча
        // подменить `activeFormat`; кадр другого размера означает, что интринсики,
        // масштаб и вся метрика к нему неприменимы, поэтому он не годится вовсе.
        guard width == selectedFormat.width, height == selectedFormat.height else {
            _statistics.deliveredFrames += 1
            _statistics.droppedWrongFormat += 1
            // Пока формат не тот, прогрев не начинаем.
            warmupRemaining = Self.warmupFrameCount
            lastPresentationTime = nil
            lock.unlock()
            return
        }

        // Защита от дублирующихся кадров с одинаковым PTS (на macOS 27 / 12MP Center Stage
        // AVFoundation может отдавать один и тот же кадр дважды с dt == 0.0 мс, что ломает
        // классификатор событий, Калман/1€-фильтры, ESKF и удваивает нагрузку на ANE).
        if !presentation.isFinite {
            lock.unlock()
            return
        }
        if let last = lastPresentationTime {
            if presentation <= last + 1e-5 {
                lock.unlock()
                return
            }
            intervals.add(presentation - last)
        }
        lastPresentationTime = presentation
        _statistics.deliveredFrames += 1
        latencies.add(now - presentation)

        if warmupRemaining > 0 {
            warmupRemaining -= 1
            if warmupRemaining == 0 {
                _status = .running
                Log.capture.info("Прогрев завершён, кадры отдаются потребителю")
            }
            lock.unlock()
            return
        }

        // drop-late-frames: устаревшая точка взгляда бесполезна.
        if _isProcessing {
            _statistics.droppedLate += 1
            lock.unlock()
            return
        }
        _isProcessing = true
        sequence += 1
        frameSequence = sequence
        handler = _handler
        lock.unlock()

        guard let handler else {
            lock.withLock { _isProcessing = false }
            return
        }

        let frame = CapturedFrame(
            pixelBuffer: pixelBuffer,
            presentationTime: Seconds(presentation),
            receivedAt: Seconds(now),
            sequence: frameSequence,
            width: width,
            height: height)

        handler(frame)
    }

    public func captureOutput(_ output: AVCaptureOutput,
                              didDrop sampleBuffer: CMSampleBuffer,
                              from connection: AVCaptureConnection) {
        lock.withLock { _statistics.droppedByCamera += 1 }
    }
}

/// Монотонные секунды в той же шкале, что и `CMSampleBuffer` presentation timestamp
/// (mach absolute time). Стенные часы для этого не годятся: они прыгают при
/// синхронизации времени и при переходе на летнее время.
public func monotonicSeconds() -> Double {
    var info = mach_timebase_info_data_t()
    mach_timebase_info(&info)
    let nanos = Double(mach_absolute_time()) * Double(info.numer) / Double(info.denom)
    return nanos / 1_000_000_000
}
