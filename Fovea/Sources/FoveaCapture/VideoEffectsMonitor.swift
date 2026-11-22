import Foundation
import AVFoundation
import FoveaCore

/// KVO-наблюдатель за системными видеоэффектами macOS в реальном времени.
///
/// Пользователь может включить Portrait, Studio Light, Center Stage, Reactions или
/// Background Replacement прямо во время работы трекера через Control Center.
/// Любой из этих эффектов ломает метрическую геометрию кадра, поэтому пайплайн и UI
/// обязаны узнавать об изменении немедленно, а не по таймеру.
///
/// Наблюдаются как свойства экземпляра `AVCaptureDevice` (`portraitEffectActive`,
/// `studioLightActive`, `backgroundReplacementActive`, `activeFormat`), так и свойства
/// класса `AVCaptureDevice` (`centerStageEnabled`, `reactionEffectsEnabled`).
public final class VideoEffectsMonitor: NSObject, @unchecked Sendable {

    private var kvoContextPointer: UnsafeMutableRawPointer {
        Unmanaged.passUnretained(self).toOpaque()
    }

    public let device: AVCaptureDevice
    private let onChange: @Sendable (VideoEffectsState) -> Void

    private let lock = NSLock()
    private var isObserving = false
    private var lastState: VideoEffectsState
    private var instanceObservations: [NSKeyValueObservation] = []
    private var observedClassKeyPaths: [String] = []

    /// Текущее состояние эффектов на устройстве.
    public var currentState: VideoEffectsState {
        VideoEffects.state(of: device)
    }

    public init(device: AVCaptureDevice,
                onChange: @escaping @Sendable (VideoEffectsState) -> Void) {
        self.device = device
        self.onChange = onChange
        self.lastState = VideoEffects.state(of: device)
        super.init()
    }

    deinit {
        stop()
    }

    /// Запускает KVO-наблюдение. Повторный вызов безопасен (идемпотентен).
    /// - Parameter emitInitial: если `true`, немедленно отправляет текущее состояние в `onChange`.
    public func start(emitInitial: Bool = false) {
        var initialStateToEmit: VideoEffectsState?

        lock.withLock {
            guard !isObserving else { return }
            isObserving = true

            // 1. Свойства экземпляра AVCaptureDevice.
            var observations: [NSKeyValueObservation] = []
            observations.append(device.observe(\.isPortraitEffectActive, options: [.new]) { [weak self] _, _ in
                self?.evaluateChange()
            })
            observations.append(device.observe(\.isStudioLightActive, options: [.new]) { [weak self] _, _ in
                self?.evaluateChange()
            })
            observations.append(device.observe(\.activeFormat, options: [.new]) { [weak self] _, _ in
                self?.evaluateChange()
            })
            if #available(macOS 15.0, *) {
                observations.append(device.observe(\.isBackgroundReplacementActive, options: [.new]) { [weak self] _, _ in
                    self?.evaluateChange()
                })
            }
            instanceObservations = observations

            // 2. Свойства класса AVCaptureDevice (в ObjC KVO регистрируются на метаклассе).
            var classKeys = ["centerStageEnabled"]
            if #available(macOS 14.0, *) {
                classKeys.append("reactionEffectsEnabled")
            }
            for keyPath in classKeys {
                AVCaptureDevice.addObserver(self, forKeyPath: keyPath, options: [.new], context: kvoContextPointer)
            }
            observedClassKeyPaths = classKeys

            let snapshot = VideoEffects.state(of: device)
            lastState = snapshot
            if emitInitial {
                initialStateToEmit = snapshot
            }
        }

        if let initialStateToEmit {
            onChange(initialStateToEmit)
        }
    }

    /// Останавливает наблюдение и снимает все KVO-подписки.
    public func stop() {
        let (observations, classKeys): ([NSKeyValueObservation], [String]) = lock.withLock {
            guard isObserving else { return ([], []) }
            isObserving = false
            let obs = instanceObservations
            let keys = observedClassKeyPaths
            instanceObservations = []
            observedClassKeyPaths = []
            return (obs, keys)
        }

        for observation in observations {
            observation.invalidate()
        }
        for keyPath in classKeys {
            AVCaptureDevice.removeObserver(self, forKeyPath: keyPath, context: kvoContextPointer)
        }
    }

    public override func observeValue(forKeyPath keyPath: String?,
                                      of object: Any?,
                                      change: [NSKeyValueChangeKey: Any]?,
                                      context: UnsafeMutableRawPointer?) {
        guard context == kvoContextPointer else {
            super.observeValue(forKeyPath: keyPath, of: object, change: change, context: context)
            return
        }
        evaluateChange()
    }

    private func evaluateChange() {
        let state = VideoEffects.state(of: device)
        let shouldNotify: Bool = lock.withLock {
            guard isObserving, state != lastState else { return false }
            lastState = state
            return true
        }
        if shouldNotify {
            Log.capture.info("Изменилось состояние видеоэффектов: clean=\(state.isGeometricallyClean, privacy: .public), disable=\(state.userMustDisable.joined(separator: ", "), privacy: .public)")
            onChange(state)
        }
    }
}
