import Foundation
import AppKit
import ApplicationServices
import UniformTypeIdentifiers
import CoreGraphics
import Observation
import simd
import FoveaCore
import FoveaGeometry
import FoveaCapture
import FoveaVision
import FoveaCalibration
import FoveaFilter
import FoveaControl
import FoveaIPC
import FoveaEngine

// MARK: - Navigation & Shared UI Models

/// Разделы боковой панели главного окна Fovea.
public enum FoveaSection: String, CaseIterable, Identifiable, Hashable, Sendable {
    case dashboard
    case calibration
    case gesturesMusic
    case diagnostics
    case settings

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .dashboard: return "Обзор"
        case .calibration: return "Калибровка"
        case .gesturesMusic: return "Жесты и Музыка"
        case .diagnostics: return "Диагностика"
        case .settings: return "Настройки"
        }
    }

    public var symbol: String {
        switch self {
        case .dashboard: return "gauge.with.dots.needle.67percent"
        case .calibration: return "scope"
        case .gesturesMusic: return "music.note.list"
        case .diagnostics: return "waveform.path.ecg"
        case .settings: return "gearshape"
        }
    }
}

/// Запись в журнале подтверждённых жестов.
public struct GestureLogEntry: Identifiable, Sendable, Equatable {
    public let id: UInt64
    public let date: Date
    public let kind: GestureKind
    public let action: GestureAction
    public let mode: GestureMode
    public let confidence: Double
    public let holdDurationMs: Int
    public let isSyntheticTest: Bool

    public var gestureTitle: String {
        isSyntheticTest ? "Тест из студии" : FoveaText.gestureKindName(kind)
    }

    public var actionTitle: String {
        FoveaText.gestureActionName(action)
    }

    public var actionSymbol: String {
        FoveaText.gestureActionSymbol(action)
    }

    public var modeTitle: String {
        FoveaText.gestureModeShortName(mode.configMode)
    }
}

// MARK: - Russian Localization & Display Helpers

public enum FoveaText {
    public static func engineStateLabel(_ state: EngineState) -> String {
        switch state {
        case .stopped: return "Остановлен"
        case .starting: return "Запуск…"
        case .warming: return "Прогрев камеры…"
        case .running: return "Активный трекинг"
        case .calibrating: return "Калибровка"
        case .error(let msg): return "Ошибка: \(msg)"
        }
    }

    public static func trackingStateLabel(_ state: TrackingState) -> String {
        switch state {
        case .warming: return "Прогрев"
        case .tracking: return "Отслеживание"
        case .noFace: return "Лицо не найдено"
        case .blink: return "Моргание"
        case .lowConfidence: return "Низкая уверенность"
        case .offScreen: return "Вне экрана"
        case .paused: return "Пауза"
        }
    }

    public static func eyeMovementLabel(_ type: EyeMovementType?) -> String {
        switch type {
        case .fixation: return "Фиксация"
        case .saccade: return "Саккада"
        case .pursuit: return "Плавное слежение"
        case .blink: return "Моргание"
        case .unknown, .none: return "—"
        }
    }

    public static func cursorModeName(_ mode: CursorControlMode) -> String {
        switch mode {
        case .off: return "Выкл"
        case .magic: return "MAGIC"
        case .absolute: return "Точный"
        case .hybrid: return "Гибрид"
        }
    }

    public static func cursorModeDescription(_ mode: CursorControlMode) -> String {
        switch mode {
        case .off: return "Только трекинг и оверлей — курсор не перемещается."
        case .magic: return "Телепортация курсора к точке взгляда в момент начала движения мыши."
        case .absolute: return "Прямое следование за взглядом с привязкой к кнопкам macOS (AX)."
        case .hybrid: return "MAGIC по умолчанию с временным переходом в точный режим."
        }
    }

    public static func gestureModeName(_ mode: GestureOperatingMode) -> String {
        switch mode {
        case .off: return "Выкл"
        case .standard: return "Стандарт (клики веками)"
        case .music: return "🎵 Музыка"
        case .accessibility: return "Без рук"
        }
    }

    public static func gestureModeShortName(_ mode: GestureOperatingMode) -> String {
        switch mode {
        case .off: return "Выкл"
        case .standard: return "Стандарт"
        case .music: return "🎵 Музыка"
        case .accessibility: return "Без рук"
        }
    }

    public static func strictnessName(_ s: GestureStrictness) -> String {
        switch s {
        case .balanced: return "Сбалансированный"
        case .strict: return "Строгий — 0.00/ч"
        case .armedOnly: return "Только по взведению"
        }
    }

    public static func gazeBackendName(_ b: GazeBackendPreference) -> String {
        switch b {
        case .auto: return "Авто"
        case .uniGazeB16: return "UniGaze-B16"
        case .mobileOneS0: return "MobileOne-S0 [MIT]"
        case .geometricIris: return "3D Радужка"
        }
    }

    public static func gestureKindName(_ kind: GestureKind) -> String {
        switch kind {
        case .leftWink: return "Левое подмигивание"
        case .rightWink: return "Правое подмигивание"
        case .deliberateLongBlink: return "Долгое моргание"
        case .doubleBlink: return "Двойное моргание"
        case .tripleBlink: return "Тройное моргание"
        case .eyebrowRaiseHold: return "Поднятие бровей"
        case .headTiltLeft: return "Наклон головы влево"
        case .headTiltRight: return "Наклон головы вправо"
        case .headNod: return "Кивок головой"
        case .headShake: return "Покачивание головой"
        }
    }

    public static func gestureActionName(_ action: GestureAction) -> String {
        switch action {
        case .none: return "Без действия"
        case .leftClick: return "Левый клик"
        case .rightClick: return "Правый клик"
        case .doubleClick: return "Двойной клик"
        case .togglePrecisionZoom: return "Точный зум ×4"
        case .mediaPlayPause: return "Пауза / Воспроизведение"
        case .mediaNextTrack: return "Следующий трек"
        case .mediaPreviousTrack: return "Предыдущий трек"
        case .mediaVolumeUp: return "Громкость +"
        case .mediaVolumeDown: return "Громкость −"
        case .toggleMusicMode: return "Переключить 🎵 Музыку"
        case .toggleArmWindow: return "Окно взведения (3 с)"
        case .scrollUp: return "Прокрутка вверх"
        case .scrollDown: return "Прокрутка вниз"
        case .missionControl: return "Mission Control"
        case .escape: return "Escape"
        case .customShortcut: return "Сочетание клавиш"
        }
    }

    public static func gestureActionSymbol(_ action: GestureAction) -> String {
        switch action {
        case .none: return "eye"
        case .leftClick: return "cursorarrow.click"
        case .rightClick: return "cursorarrow.click.2"
        case .doubleClick: return "cursorarrow.click.badge.clock"
        case .togglePrecisionZoom: return "magnifyingglass.circle.fill"
        case .mediaPlayPause: return "playpause.fill"
        case .mediaNextTrack: return "forward.end.fill"
        case .mediaPreviousTrack: return "backward.end.fill"
        case .mediaVolumeUp: return "speaker.wave.3.fill"
        case .mediaVolumeDown: return "speaker.wave.1.fill"
        case .toggleMusicMode: return "music.note.list"
        case .toggleArmWindow: return "bolt.circle.fill"
        case .scrollUp: return "arrow.up.circle.fill"
        case .scrollDown: return "arrow.down.circle.fill"
        case .missionControl: return "rectangle.3.group"
        case .escape: return "escape"
        case .customShortcut: return "command"
        }
    }

    public static func inhibitionReasonName(_ reason: GestureInhibitionReason?) -> String {
        guard let reason else { return "Готов — защита активна" }
        switch reason {
        case .modeOff: return "Жесты выключены"
        case .talkingOrYawning: return "Подавлено: разговор / зевота"
        case .smilingOrLaughing: return "Подавлено: улыбка / смех"
        case .rapidHeadMotion: return "Подавлено: быстрый поворот головы"
        case .unstableTracking: return "Подавлено: нестабильный трекинг"
        case .unarmed: return "Ожидание взведения (брови / кнопка)"
        }
    }

    public static func verdictName(_ verdict: CalibrationVerdict) -> String {
        switch verdict {
        case .excellent: return "Отлично"
        case .good: return "Хорошо"
        case .acceptable: return "Приемлемо"
        case .needsRecalibration: return "Нужна перекалибровка"
        }
    }

    public static func videoEffectLocalized(_ effect: String) -> String {
        switch effect {
        case "Portrait": return "Портрет (Portrait)"
        case "Studio Light": return "Студийный свет (Studio Light)"
        case "Reactions": return "Реакции (Reactions)"
        case "Background Replacement": return "Замена фона"
        default: return effect
        }
    }

    public static func calibrationPhaseHeader(_ phase: CalibrationPhase, isValidating: Bool) -> String {
        if isValidating { return "Расчёт персональной модели" }
        switch phase {
        case .anchor: return "Фаза 1 • Опорные точки"
        case .smoothPursuit: return "Фаза 2 • Плавное слежение"
        case .headPose: return "Фаза 3 • Повороты головы"
        case .distance: return "Фаза 4 • Дистанция до экрана"
        }
    }

    public static func calibrationPhaseOrdinal(_ phase: CalibrationPhase, preset: CalibrationPreset) -> (index: Int, total: Int) {
        let total: Int
        switch preset {
        case .quick: total = 2
        case .standard: total = 3
        case .precision: total = 4
        }
        let idx: Int
        switch phase {
        case .anchor: idx = 1
        case .smoothPursuit: idx = 2
        case .headPose: idx = 3
        case .distance: idx = 4
        }
        return (min(idx, total), total)
    }

    public static func calibrationBriefingTitle(for phase: CalibrationPhase) -> String {
        switch phase {
        case .anchor: return "Опорные точки"
        case .smoothPursuit: return "Плавное слежение"
        case .headPose: return "Повороты головы"
        case .distance: return "Изменение дистанции"
        }
    }

    public static func calibrationBriefingBody(for phase: CalibrationPhase) -> String {
        switch phase {
        case .anchor:
            return "Держите голову спокойно и смотрите точно в центр каждой точки. Запись начнётся автоматически, когда кольцо станет зелёным."
        case .smoothPursuit:
            return "Плавно следите глазами за движущейся точкой по всему экрану, стараясь не отрывать от неё взгляд."
        case .headPose:
            return "Не отрывайте взгляд от точки! Подсказка со стрелкой появится прямо рядом с точкой, и перед каждым шагом будет пауза 1.6 с."
        case .distance:
            return "Удерживайте взгляд на точке, плавно наклоняясь чуть ближе или дальше от экрана по подсказке рядом с точкой."
        }
    }

    /// Краткая контрастная подсказка, отображаемая прямо рядом с калибровочной точкой
    /// (чтобы пользователю не приходилось отводить взгляд на край экрана).
    public static func calibrationDotCue(for state: CalibrationLiveState) -> String {
        switch state.phase {
        case .anchor:
            let step = "\(state.stepIndex + 1)/\(max(1, state.stepCount))"
            return state.isSettling
                ? "Точка \(step) • наведите взгляд"
                : "Точка \(step) • держите взгляд"
        case .smoothPursuit:
            return state.isSettling
                ? "Приготовьтесь следить…"
                : "Плавно следите за точкой"
        case .headPose:
            let yaw = state.desiredHeadYawDegrees ?? 0
            let pitch = state.desiredHeadPitchDegrees ?? 0
            if abs(yaw) > 5 && abs(pitch) > 3 {
                if yaw > 0 && pitch < 0 { return "Голова вправо-вверх • взгляд в точку" }
                if yaw < 0 && pitch > 0 { return "Голова влево-вниз • взгляд в точку" }
                return yaw > 0 ? "Голова вправо • взгляд в точку" : "Голова влево • взгляд в точку"
            } else if yaw < -5 {
                return "Поверните голову влево"
            } else if yaw > 5 {
                return "Поверните голову вправо"
            } else if pitch < -5 {
                return "Слегка поднимите подбородок"
            } else if pitch > 5 {
                return "Слегка опустите подбородок"
            }
            return "Поверните голову • взгляд в точку"
        case .distance:
            if let targetMM = state.desiredDistanceMM {
                let cm = Int((targetMM / 10.0).rounded())
                return targetMM <= 510 ? "Чуть ближе (~\(cm) см)" : "Чуть дальше (~\(cm) см)"
            }
            return "Измените дистанцию"
        }
    }

    public static func calibrationInstruction(for state: CalibrationLiveState) -> String {
        if state.isValidating {
            return "Обучение слоёв A и B и проверка точности на контрольных точках…"
        }
        if state.isPhaseBriefing {
            return calibrationBriefingBody(for: state.phase)
        }
        switch state.phase {
        case .anchor:
            return state.isSettling
                ? "Переведите взгляд в центр новой точки…"
                : "Спокойно смотрите в точку, не двигая головой"
        case .smoothPursuit:
            return state.isSettling
                ? "Зафиксируйте взгляд на стартовой точке…"
                : "Плавно следите глазами за движущейся точкой"
        case .headPose:
            let yaw = state.desiredHeadYawDegrees ?? 0
            let pitch = state.desiredHeadPitchDegrees ?? 0
            if abs(yaw) > 5 && abs(pitch) > 3 {
                if yaw > 0 && pitch < 0 {
                    return "Смотрите в точку, слегка повернув голову вправо и вверх"
                } else if yaw < 0 && pitch > 0 {
                    return "Смотрите в точку, слегка повернув голову влево и вниз"
                } else if yaw > 0 {
                    return "Смотрите в точку, слегка повернув голову вправо"
                } else {
                    return "Смотрите в точку, слегка повернув голову влево"
                }
            } else if yaw < -5 {
                return "Медленно поверните голову влево, не отрывая взгляд от точки"
            } else if yaw > 5 {
                return "Медленно поверните голову вправо, не отрывая взгляд от точки"
            } else if pitch < -5 {
                return "Слегка поднимите подбородок, не отрывая взгляд от точки"
            } else if pitch > 5 {
                return "Слегка опустите подбородок, не отрывая взгляд от точки"
            }
            return "Плавно поверните голову, удерживая взгляд на точке"
        case .distance:
            if let targetMM = state.desiredDistanceMM {
                let cm = Int((targetMM / 10.0).rounded())
                if targetMM <= 510 {
                    return "Слегка приблизьтесь к экрану (~\(cm) см), не отрывая взгляд от точки"
                } else {
                    return "Слегка отдалитесь от экрана (~\(cm) см), не отрывая взгляд от точки"
                }
            }
            return "Слегка приблизьтесь или отдалитесь, удерживая взгляд на точке"
        }
    }
}

// MARK: - Main Application ViewModel

/// Центральный реактивный контроллер состояния нативного приложения Fovea.
///
/// Разделяет контур обновления:
/// - **60–120 Гц**: прямое обновление `GazeOverlayWindowController` и `CalibrationOverlayWindowController`.
/// - **~30 Гц**: сглаженное обновление SwiftUI-состояния дашборда, графиков и меню-бара.
@MainActor
@Observable
public final class AppViewModel {

    // MARK: - Core Subsystems

    public let engine: FoveaEngine
    public let overlayController: GazeOverlayWindowController
    public let calibrationOverlayController: CalibrationOverlayWindowController

    // MARK: - Published Live State

    public var selectedSection: FoveaSection = .dashboard
    public var telemetry: EngineTelemetry
    public var config: FoveaConfiguration

    public var previewImage: CGImage?
    public var previewLandmarks: [SIMD2<Double>] = []
    public var previewGazeSample: GazeSample?

    public var recentGestures: [GestureLogEntry] = []
    public var errorMessage: String?

    public var isVideoFileMode: Bool = false
    public var videoFileName: String?

    public var lastEvaluationSummary: EvaluationSummary?
    public var lastEvaluationReportURL: URL?
    public var isRunningEvaluation: Bool = false

    public var deviceModelIdentifier: String
    public var deviceModelName: String
    public var autoDisplaySummary: String
    public var displayNotchSummary: String
    public var intrinsicsProvenanceSummary: String
    public var lidSensorAvailable: Bool
    public var liveLidAngleDegrees: Double?

    public var activeProfile: PersonalProfile?
    public var lastValidationReport: CalibrationValidationReport?
    public var accessibilityTrusted: Bool
    public var ipcServerRunning: Bool = false
    public var ipcServerPort: UInt16

    // MARK: - Internal High-Rate Overlay & Throttling Buffers

    @ObservationIgnored private var trailRingBuffer: [CGPoint] = []
    @ObservationIgnored private let maxTrailLength: Int = 20
    @ObservationIgnored private var lastSwiftUIUpdateMonotonic: Double = 0
    @ObservationIgnored private let swiftUIMinIntervalSeconds: Double = 1.0 / 30.0
    @ObservationIgnored private var lastLoggedGestureEventID: UInt64 = 0
    @ObservationIgnored private var syntheticEventCounter: UInt64 = 1_000_000
    @ObservationIgnored private var localToast: (text: String, symbol: String, time: TimeInterval)?
    @ObservationIgnored private var globalMouseMonitor: Any?
    @ObservationIgnored private var calibrationStartGraceUntil: TimeInterval = 0

    // MARK: - Computed Status Helpers

    public var isRunning: Bool {
        telemetry.state.isRunning
    }

    public var isCalibrating: Bool {
        telemetry.state == .calibrating || (telemetry.calibration?.isActive == true)
    }

    public var menuBarSymbolName: String {
        if !telemetry.state.isRunning {
            return "eye.slash"
        }
        if config.gestureMode == .music {
            return "music.note.list"
        }
        if config.cursorMode != .off {
            return "cursorarrow.rays"
        }
        return "eye.fill"
    }

    public var activeCalibrationSummaryText: String {
        if let deg = activeProfile?.validation.medianErrorDegrees.value ?? telemetry.calibrationAccuracyDeg {
            return String(format: "%.2f°", deg)
        }
        return "Zero-Cal"
    }

    public var effectiveLidAngleDegrees: Double? {
        telemetry.lidAngleDegrees ?? liveLidAngleDegrees
    }

    public var webSocketEndpointURLString: String {
        "ws://127.0.0.1:\(ipcServerPort)"
    }

    // MARK: - Initialization

    public init() {
        let loadedConfig = FoveaConfiguration.load()
        let eng = FoveaEngine(configuration: loadedConfig)

        self.engine = eng
        self.overlayController = GazeOverlayWindowController()
        self.calibrationOverlayController = CalibrationOverlayWindowController()
        self.config = eng.configuration
        self.telemetry = eng.latestTelemetry
        self.activeProfile = eng.activeProfile
        self.lastValidationReport = eng.activeProfile?.validation
        self.accessibilityTrusted = AXIsProcessTrusted()
        self.ipcServerPort = eng.configuration.webSocketPort

        let hwModel = DeviceOpticsCatalog.currentHardwareModel() ?? "Mac"
        let opticsProfile = DeviceOpticsCatalog.currentProfile()
        self.deviceModelIdentifier = hwModel
        self.deviceModelName = opticsProfile?.marketingName ?? hwModel
        self.lidSensorAvailable = eng.lidAngleSensor.isAvailable
        self.liveLidAngleDegrees = eng.lidAngleSensor.readAngle()?.value

        self.autoDisplaySummary = "Определение дисплея…"
        self.displayNotchSummary = "Автоопределение геометрии"
        self.intrinsicsProvenanceSummary = "Априор устройства"

        refreshHardwareGeometrySummary()
        wireEngineCallbacks()
    }

    // MARK: - Hardware Geometry Summary

    public func refreshHardwareGeometrySummary() {
        accessibilityTrusted = AXIsProcessTrusted()
        let displays = DisplayGeometry.current()
        let mainDisplay = displays.first(where: \.isMain) ?? displays.first ?? engine.availableDisplays.first
        let opticsProfile = DeviceOpticsCatalog.currentProfile()
        let safeTop = NSScreen.main.map { Double($0.safeAreaInsets.top) } ?? 0

        if let d = mainDisplay {
            let mmW = String(format: "%.1f", d.physicalWidth.value)
            let mmH = String(format: "%.1f", d.physicalHeight.value)
            let ptW = Int(d.frameInPoints.width.rounded())
            let ptH = Int(d.frameInPoints.height.rounded())
            let scaleStr = String(format: "%.2f", d.scale.pointsPerMillimeterX)
            autoDisplaySummary = "\(d.name) • \(mmW)×\(mmH) мм (\(ptW)×\(ptH) pt, \(scaleStr) pt/мм)"

            if safeTop > 0 {
                let notchMM = d.scale.millimeters(y: Points(safeTop)).value
                let offsetMM = -notchMM / 2.0
                displayNotchSummary = String(
                    format: "Вырез (Notch) %.0f pt (%.2f мм) • камера по центру (t_y = %.2f мм)",
                    safeTop, notchMM, offsetMM
                )
            } else if let prof = opticsProfile, prof.hasNotch {
                displayNotchSummary = String(
                    format: "Вырез (каталог %@) • t_y = %.2f мм",
                    prof.modelIdentifier, prof.screenTopOffsetFromCameraY.value
                )
            } else {
                let bezelY = opticsProfile?.screenTopOffsetFromCameraY.value ?? 7.0
                displayNotchSummary = String(
                    format: "Верхняя рамка • смещение камеры t_y = +%.1f мм",
                    bezelY
                )
            }
        } else {
            autoDisplaySummary = "Встроенный дисплей (авто)"
            displayNotchSummary = "Априор \(deviceModelIdentifier)"
        }

        if let prof = opticsProfile {
            intrinsicsProvenanceSummary = String(
                format: "Заводской априор %@ • %d×%d • HFOV %.0f°",
                prof.modelIdentifier,
                prof.nativeCameraWidth,
                prof.nativeCameraHeight,
                prof.cameraHorizontalFOV.value
            )
        } else {
            intrinsicsProvenanceSummary = "Адаптивный априор оптики (по формату кадра)"
        }

        if lidSensorAvailable {
            liveLidAngleDegrees = engine.lidAngleSensor.readAngle()?.value
        }
    }

    // MARK: - Engine Callbacks Wiring

    private func wireEngineCallbacks() {
        engine.onTelemetry = { [weak self] snapshot in
            Task { @MainActor [weak self] in
                self?.handleHighRateTelemetry(snapshot)
            }
        }

        engine.onPreviewFrame = { [weak self] image, landmarks, sample in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.previewImage = image
                self.previewLandmarks = landmarks
                self.previewGazeSample = sample
            }
        }

        engine.onStateChange = { [weak self] newState in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.telemetry.state = newState
                self.ipcServerRunning = self.engine.isIPCServerRunning
                if let port = self.engine.serverPort {
                    self.ipcServerPort = port
                }
                if !newState.isRunning {
                    self.overlayController.setVisible(false)
                    self.calibrationOverlayController.hide()
                    self.trailRingBuffer.removeAll(keepingCapacity: true)
                    self.stopImplicitClickMonitor()
                }
            }
        }

        engine.onCalibrationComplete = { [weak self] result in
            Task { @MainActor [weak self] in
                self?.handleCalibrationCompletion(result)
            }
        }
    }

    // MARK: - High-Rate Telemetry Processing (60–120 Hz Overlay + ~30 Hz SwiftUI)

    private func handleHighRateTelemetry(_ snapshot: EngineTelemetry) {
        let nowMono = snapshot.timestamp.value

        // 1. Calibration overlay runs at full 60–120 Hz for silky Lissajous smooth pursuit
        if let calState = snapshot.calibration, calState.isActive {
            calibrationStartGraceUntil = 0
            if !calibrationOverlayController.isVisible {
                overlayController.setVisible(false)
                calibrationOverlayController.show(onCancel: { [weak self] in
                    self?.cancelCalibration()
                })
            }
            calibrationOverlayController.update(
                state: calState,
                headEuler: snapshot.headEulerDegrees,
                headDistanceMM: snapshot.headDistanceMM
            )
        } else if calibrationOverlayController.isVisible,
                  Date().timeIntervalSinceReferenceDate >= calibrationStartGraceUntil {
            calibrationOverlayController.hide()
            if snapshot.state.isRunning && config.showGazeOverlay {
                overlayController.setVisible(true)
            }
        }

        // 2. Gaze overlay runs at full 60–120 Hz (hidden while calibrating)
        let shouldShowOverlay = snapshot.state.isRunning
            && config.showGazeOverlay
            && !(snapshot.calibration?.isActive ?? false)

        if shouldShowOverlay {
            let overlaySnapshot = buildOverlaySnapshot(from: snapshot)
            overlayController.setVisible(true)
            overlayController.update(overlaySnapshot)
        } else {
            overlayController.setVisible(false)
        }

        // 3. Deduplicate and record confirmed gesture events immediately
        var hasNewGesture = false
        if let gRes = snapshot.gestureResult, !gRes.events.isEmpty {
            for event in gRes.events where event.id > lastLoggedGestureEventID {
                lastLoggedGestureEventID = event.id
                hasNewGesture = true
                let entry = GestureLogEntry(
                    id: event.id,
                    date: Date(),
                    kind: event.kind,
                    action: event.action,
                    mode: event.mode,
                    confidence: event.confidence,
                    holdDurationMs: Int(event.holdDuration.milliseconds.rounded()),
                    isSyntheticTest: false
                )
                recentGestures.insert(entry, at: 0)
                if recentGestures.count > 80 {
                    recentGestures.removeLast(recentGestures.count - 80)
                }
                // Sync & persist config when triple-blink toggles music mode inside the engine
                if event.action == .toggleMusicMode {
                    config.gestureMode = engine.configuration.gestureMode
                    try? config.save()
                }
            }
        }

        // 4. Sync cursor mode if Kill-Switch hotkey (`⌃⌥⌘G`) fired inside engine
        let engineCursorMode = engine.configuration.cursorMode
        let cursorModeChanged = config.cursorMode != engineCursorMode
        if cursorModeChanged {
            config.cursorMode = engineCursorMode
        }

        // 5. Throttle SwiftUI observable state updates cleanly to ~30 Hz
        let stateChanged = telemetry.state != snapshot.state
        let elapsedSinceUI = nowMono - lastSwiftUIUpdateMonotonic
        if stateChanged || hasNewGesture || cursorModeChanged || elapsedSinceUI >= swiftUIMinIntervalSeconds {
            lastSwiftUIUpdateMonotonic = nowMono
            telemetry = snapshot
            ipcServerRunning = engine.isIPCServerRunning
            if let port = engine.serverPort {
                ipcServerPort = port
            }
            if let lid = snapshot.lidAngleDegrees {
                liveLidAngleDegrees = lid
            }
        }
    }

    private func buildOverlaySnapshot(from snapshot: EngineTelemetry) -> GazeOverlaySnapshot {
        let sample = snapshot.predictedSample
        let isBlinking = sample.state == .blink || sample.event?.type == .blink
        let isFixation = sample.event?.type == .fixation

        let screenPoint: CGPoint?
        if (sample.state == .tracking || sample.state == .blink), let por = sample.pointOfRegard {
            let pt = CGPoint(x: por.pointsX.value, y: por.pointsY.value)
            screenPoint = pt
            if sample.state == .tracking {
                if let last = trailRingBuffer.last {
                    let dist = hypot(pt.x - last.x, pt.y - last.y)
                    if dist > 450 {
                        trailRingBuffer.removeAll(keepingCapacity: true)
                    }
                }
                trailRingBuffer.append(pt)
                if trailRingBuffer.count > maxTrailLength {
                    trailRingBuffer.removeFirst(trailRingBuffer.count - maxTrailLength)
                }
            }
        } else {
            screenPoint = nil
            if sample.state == .noFace || sample.state == .paused {
                trailRingBuffer.removeAll(keepingCapacity: true)
            }
        }

        let dwell = snapshot.cursorResult?.dwellProgress
        let dwellProgress = (dwell?.isRefractory == true) ? 0.0 : (dwell?.progress ?? 0.0)
        let dwellRect = dwell?.targetBounds ?? snapshot.cursorResult?.snappedTarget?.frame

        let armFeedback = snapshot.gestureResult?.armingFeedback
        let armLabel: String? = armFeedback.map { fb in
            if fb.isConfirmed {
                return "✓ Отпустите → \(FoveaText.gestureActionName(fb.pendingAction))"
            }
            return "\(FoveaText.gestureKindName(fb.kind)) → \(FoveaText.gestureActionName(fb.pendingAction))"
        }
        let armProgress = armFeedback?.progress ?? 0.0

        var zoomCenter: CGPoint? = nil
        var zoomScale: CGFloat = 4.0
        if case let .active(roiCenter, scale) = snapshot.cursorResult?.precisionZoomState {
            zoomCenter = roiCenter
            zoomScale = CGFloat(scale)
        }

        // Pick newest toast between engine toast and local UI toast
        var toastText: String? = nil
        var toastSymbol: String? = nil
        var toastTime: TimeInterval = 0
        if config.showGestureHUD {
            let engineToast = snapshot.lastToast
            if let loc = localToast, loc.time >= (engineToast?.time ?? 0) {
                toastText = loc.text
                toastSymbol = loc.symbol
                toastTime = loc.time
            } else if let eng = engineToast {
                toastText = eng.text
                toastSymbol = eng.symbol
                toastTime = eng.time
            }
        }

        var badgeParts: [String] = []
        if config.gestureMode == .music {
            badgeParts.append("🎵 Музыка")
        } else if config.gestureMode == .accessibility {
            badgeParts.append("Без рук")
        }
        if config.cursorMode != .off {
            badgeParts.append("Курсор: \(FoveaText.cursorModeName(config.cursorMode))")
        }
        if snapshot.gestureResult?.isArmed == true {
            let rem = snapshot.gestureResult?.armRemainingSeconds ?? 0
            badgeParts.append(String(format: "Взведено %.1f с", rem))
        }
        let modeBadge = badgeParts.isEmpty ? nil : badgeParts.joined(separator: " • ")

        return GazeOverlaySnapshot(
            screenPoint: screenPoint,
            uncertaintyRadiusPoints: CGFloat(sample.pointOfRegard?.sigma.value ?? 24.0),
            confidence: sample.confidence,
            isFixation: isFixation,
            isBlinking: isBlinking,
            trail: config.showGazeTrail ? trailRingBuffer : [],
            dwellProgress: dwellProgress,
            dwellTargetRect: dwellRect,
            gestureArmingLabel: config.showGestureHUD ? armLabel : nil,
            gestureArmingProgress: config.showGestureHUD ? armProgress : 0,
            precisionZoomCenter: zoomCenter,
            precisionZoomScale: zoomScale,
            hudToastText: toastText,
            hudToastSymbol: toastSymbol,
            hudToastTimestamp: toastTime,
            activeModeBadge: modeBadge,
            opacity: config.overlayOpacity,
            showTrail: config.showGazeTrail,
            showUncertaintyHalo: config.showUncertaintyHalo
        )
    }

    private func handleCalibrationCompletion(_ result: Result<PersonalProfile, Error>) {
        calibrationOverlayController.hide()
        if isRunning && config.showGazeOverlay {
            overlayController.setVisible(true)
        }
        switch result {
        case .success(let profile):
            activeProfile = profile
            lastValidationReport = profile.validation
            errorMessage = nil
            let deg = String(format: "%.2f°", profile.validation.medianErrorDegrees.value)
            let verdict = FoveaText.verdictName(profile.validation.verdict)
            postLocalToast(text: "Калибровка готова • \(deg) (\(verdict))", symbol: "checkmark.seal.fill")
        case .failure(let error):
            errorMessage = "Не удалось завершить калибровку: \(error.localizedDescription)"
            postLocalToast(text: "Ошибка калибровки", symbol: "exclamationmark.triangle.fill")
        }
    }

    // MARK: - Primary Actions

    public func startLiveTracking() {
        errorMessage = nil
        isVideoFileMode = false
        videoFileName = nil
        trailRingBuffer.removeAll(keepingCapacity: true)

        Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                self.engine.updateConfiguration(self.config)
                try await self.engine.startLiveCamera()
                self.refreshHardwareGeometrySummary()
                self.ipcServerRunning = self.engine.isIPCServerRunning
                if let port = self.engine.serverPort {
                    self.ipcServerPort = port
                }
                if self.config.showGazeOverlay {
                    self.overlayController.setVisible(true)
                }
                self.startImplicitClickMonitor()
                self.postLocalToast(text: "Трекинг запущен", symbol: "eye.fill")
            } catch {
                self.errorMessage = error.localizedDescription
            }
        }
    }

    public func stopTracking() {
        calibrationOverlayController.hide()
        overlayController.setVisible(false)
        stopImplicitClickMonitor()
        engine.stop()
        config.cursorMode = .off
        isVideoFileMode = false
        videoFileName = nil
        trailRingBuffer.removeAll(keepingCapacity: true)
        ipcServerRunning = false
        telemetry = engine.latestTelemetry
    }

    /// Запускает обработку видеофайла: если `url == nil`, автоматически ищет
    /// `models/test_assets/test_face_60fps.mp4`, а если файл не найден — открывает `NSOpenPanel`.
    public func runDemoVideo(url: URL? = nil) {
        if let explicitURL = url {
            startVideoTracking(url: explicitURL)
            return
        }
        if let autoURL = locateDemoVideoAsset() {
            startVideoTracking(url: autoURL)
        } else {
            pickAndRunVideoFile()
        }
    }

    /// Открывает системный `NSOpenPanel` для выбора `.mp4` / `.mov` и запускает реальный пайплайн.
    public func pickAndRunVideoFile() {
        let panel = NSOpenPanel()
        panel.title = "Выберите тестовое видео лица (.mp4 / .mov)"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.mpeg4Movie, .quickTimeMovie, .movie]

        if let demoURL = locateDemoVideoAsset() {
            panel.directoryURL = demoURL.deletingLastPathComponent()
        }

        if panel.runModal() == .OK, let selectedURL = panel.url {
            startVideoTracking(url: selectedURL)
        }
    }

    private func startVideoTracking(url: URL) {
        errorMessage = nil
        isVideoFileMode = true
        videoFileName = url.lastPathComponent
        trailRingBuffer.removeAll(keepingCapacity: true)

        Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                self.engine.updateConfiguration(self.config)
                try await self.engine.startVideoFile(url: url, realtime: true, loop: true)
                self.ipcServerRunning = self.engine.isIPCServerRunning
                if let port = self.engine.serverPort {
                    self.ipcServerPort = port
                }
                if self.config.showGazeOverlay {
                    self.overlayController.setVisible(true)
                }
                self.postLocalToast(text: "Видео: \(url.lastPathComponent)", symbol: "film.fill")
            } catch {
                self.isVideoFileMode = false
                self.videoFileName = nil
                self.errorMessage = "Ошибка открытия видео: \(error.localizedDescription)"
            }
        }
    }

    private func locateDemoVideoAsset() -> URL? {
        let fm = FileManager.default
        let relativePath = "test_assets/test_face_60fps.mp4"
        for modelsDir in ModelRegistry.candidateModelsDirectories() {
            let candidate = modelsDir.appendingPathComponent(relativePath)
            if fm.fileExists(atPath: candidate.path) {
                return candidate
            }
        }
        let cwdCandidate = URL(fileURLWithPath: fm.currentDirectoryPath)
            .appendingPathComponent("models/\(relativePath)")
        if fm.fileExists(atPath: cwdCandidate.path) {
            return cwdCandidate
        }
        return nil
    }

    // MARK: - Calibration Actions

    public func startCalibration(preset: CalibrationPreset) {
        errorMessage = nil
        if isRunning {
            beginCalibrationSession(preset: preset)
            return
        }

        // Если трекинг ещё не запущен — запускаем камеру автоматически и сразу стартуем калибровку.
        Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                self.engine.updateConfiguration(self.config)
                try await self.engine.startLiveCamera()
                self.refreshHardwareGeometrySummary()
                self.startImplicitClickMonitor()
                self.beginCalibrationSession(preset: preset)
            } catch {
                self.errorMessage = "Для калибровки нужна активная камера: \(error.localizedDescription)"
            }
        }
    }

    private func beginCalibrationSession(preset: CalibrationPreset) {
        let plan = CalibrationPlan(preset: preset)
        let initialState = CalibrationLiveState(
            isActive: true,
            preset: preset,
            phase: .anchor,
            elapsedSeconds: 0,
            totalSeconds: plan.totalDuration.value,
            progress: 0,
            targetPointNormalized: SIMD2(0.5, 0.5),
            targetScreenMM: .zero,
            instructionText: "Keep head steady and look into the center of each dot",
            collectedSamples: 0,
            coverageFraction: 0,
            isValidating: false,
            isSettling: true,
            isPhaseBriefing: true,
            pauseRemainingSeconds: plan.phaseBriefingDuration.value,
            stepIndex: 0,
            stepCount: plan.anchorPointsNormalized.count
        )
        calibrationStartGraceUntil = Date().timeIntervalSinceReferenceDate + 0.4
        overlayController.setVisible(false)
        calibrationOverlayController.show(onCancel: { [weak self] in
            self?.cancelCalibration()
        })
        calibrationOverlayController.update(
            state: initialState,
            headEuler: telemetry.headEulerDegrees,
            headDistanceMM: telemetry.headDistanceMM
        )
        engine.startCalibration(preset: preset)
    }

    public func cancelCalibration() {
        calibrationStartGraceUntil = 0
        engine.cancelCalibration()
        calibrationOverlayController.hide()
        if isRunning && config.showGazeOverlay {
            overlayController.setVisible(true)
        }
        postLocalToast(text: "Калибровка отменена", symbol: "xmark.circle")
    }

    public func resetCalibration() {
        engine.resetPersonalProfile()
        activeProfile = nil
        lastValidationReport = nil
        postLocalToast(text: "Профиль сброшен (Zero-Cal)", symbol: "arrow.counterclockwise")
    }

    // MARK: - Cursor, Gesture & Overlay Controls

    public func setCursorMode(_ mode: CursorControlMode) {
        config.cursorMode = mode
        engine.setCursorMode(mode)
        if mode != .off && !AXIsProcessTrusted() {
            accessibilityTrusted = false
            postLocalToast(text: "Нужен доступ Универсального доступа (AX)", symbol: "lock.shield")
        } else {
            postLocalToast(text: "Курсор: \(FoveaText.cursorModeName(mode))", symbol: mode == .off ? "cursorarrow.slash" : "cursorarrow.rays")
        }
        saveConfig()
    }

    public func setGestureMode(_ mode: GestureOperatingMode) {
        config.gestureMode = mode
        engine.setGestureMode(mode)
        postLocalToast(
            text: "Жесты: \(FoveaText.gestureModeShortName(mode))",
            symbol: mode == .music ? "music.note.list" : (mode == .off ? "hand.raised.slash" : "eye")
        )
        saveConfig()
    }

    public func setGestureStrictness(_ strictness: GestureStrictness) {
        config.gestureStrictness = strictness
        engine.setGestureStrictness(strictness)
        postLocalToast(text: "Защита: \(FoveaText.strictnessName(strictness))", symbol: "shield.lefthalf.filled")
        saveConfig()
    }

    public func toggleMusicMode() {
        engine.toggleMusicMode()
        config.gestureMode = engine.configuration.gestureMode
        let isMusic = config.gestureMode == .music
        postLocalToast(
            text: isMusic ? "🎵 Музыкальный режим: ВКЛ" : "🎵 Музыкальный режим: ВЫКЛ",
            symbol: isMusic ? "music.note.list" : "music.note"
        )
        saveConfig()
    }

    public func triggerKillSwitch() {
        engine.triggerKillSwitch()
        config.cursorMode = .off
        postLocalToast(text: "Аварийный стоп: курсор ВЫКЛ", symbol: "hand.raised.fill")
        saveConfig()
    }

    public func armGesturesNow() {
        engine.armGesturesNow()
        postLocalToast(text: "Окно взведения жестов (3 с)", symbol: "bolt.circle.fill")
    }

    public func toggleOverlay() {
        config.showGazeOverlay.toggle()
        if isRunning && !isCalibrating {
            overlayController.setVisible(config.showGazeOverlay)
        }
        saveConfig()
    }

    public func sendTestMediaKey(_ key: MediaKey) {
        let ok = engine.mediaKeySender.send(key)
        let action: GestureAction = {
            switch key {
            case .playPause: return .mediaPlayPause
            case .nextTrack: return .mediaNextTrack
            case .previousTrack: return .mediaPreviousTrack
            case .volumeUp: return .mediaVolumeUp
            case .volumeDown: return .mediaVolumeDown
            case .mute: return .none
            }
        }()
        syntheticEventCounter += 1
        let entry = GestureLogEntry(
            id: syntheticEventCounter,
            date: Date(),
            kind: .deliberateLongBlink,
            action: action,
            mode: .music,
            confidence: ok ? 1.0 : 0.0,
            holdDurationMs: 0,
            isSyntheticTest: true
        )
        recentGestures.insert(entry, at: 0)
        if recentGestures.count > 80 {
            recentGestures.removeLast(recentGestures.count - 80)
        }
        postLocalToast(
            text: ok
                ? "🎵 \(FoveaText.gestureActionName(action))"
                : "Нет активного плеера для: \(FoveaText.gestureActionName(action))",
            symbol: ok ? FoveaText.gestureActionSymbol(action) : "exclamationmark.triangle"
        )
    }

    public func clearGestureLog() {
        recentGestures.removeAll()
    }

    // MARK: - Offline Synthetic Evaluation (Protocol 3.1 / 3.2)

    public func runOfflineEvaluation() {
        guard !isRunningEvaluation else { return }
        isRunningEvaluation = true
        errorMessage = nil

        let deviceSummary = "\(deviceModelName) (\(deviceModelIdentifier)) • \(autoDisplaySummary)"
        let modelName = telemetry.activeModelName

        Task { @MainActor [weak self] in
            guard let self else { return }
            let result: (EvaluationSummary, URL?) = await Task.detached(priority: .userInitiated) {
                let summary = EvaluationHarness.runFullSyntheticEvaluation()
                let benchInfo = """
                Device: \(deviceSummary)
                Active Vision Backend: \(modelName)
                Synthetic Protocol: 3.1 (5x5 Grid x3) + 3.2 (4-Axis Pose Invariance) + 1h Gesture Stress
                """
                let html = EvaluationHarness.generateHTMLReport(summary, benchmarkInfo: benchInfo)
                let savedURL = Self.persistEvaluationReportHTML(html)
                return (summary, savedURL)
            }.value

            self.lastEvaluationSummary = result.0
            self.lastEvaluationReportURL = result.1
            self.isRunningEvaluation = false
            self.postLocalToast(
                text: String(format: "Бенчмарк: %.2f° • Yaw %.2f°", result.0.gridMedianDeg, result.0.yawBiasShiftDeg),
                symbol: "chart.bar.doc.horizontal.fill"
            )
        }
    }

    public func openLastEvaluationReport() {
        guard let url = lastEvaluationReportURL else { return }
        NSWorkspace.shared.open(url)
    }

    private nonisolated static func persistEvaluationReportHTML(_ html: String) -> URL? {
        guard let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first else {
            return nil
        }
        let dir = appSupport
            .appendingPathComponent("Fovea", isDirectory: true)
            .appendingPathComponent("Reports", isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let fmt = DateFormatter()
            fmt.dateFormat = "yyyyMMdd-HHmmss"
            let filename = "fovea-evaluation-\(fmt.string(from: Date())).html"
            let url = dir.appendingPathComponent(filename)
            try html.write(to: url, atomically: true, encoding: .utf8)
            return url
        } catch {
            return nil
        }
    }

    // MARK: - System Integration & Configuration Persistence

    public func openSystemVideoEffects() {
        VideoEffects.showSystemVideoEffectsUI()
    }

    public func openAccessibilitySettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
            NSWorkspace.shared.open(url)
        }
    }

    public func refreshAccessibilityTrustStatus() {
        accessibilityTrusted = AXIsProcessTrusted()
    }

    public func copyWebSocketEndpoint() {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(webSocketEndpointURLString, forType: .string)
        postLocalToast(text: "Скопировано: \(webSocketEndpointURLString)", symbol: "doc.on.doc")
    }

    public func saveConfig() {
        engine.updateConfiguration(config)
        do {
            try config.save()
        } catch {
            errorMessage = "Не удалось сохранить настройки: \(error.localizedDescription)"
        }
        if isRunning && !isCalibrating {
            overlayController.setVisible(config.showGazeOverlay)
        }
    }

    public func teardown() {
        stopImplicitClickMonitor()
        calibrationOverlayController.teardown()
        overlayController.teardown()
        engine.stop()
    }

    // MARK: - Implicit Click Auto-Refinement Monitor

    private func startImplicitClickMonitor() {
        stopImplicitClickMonitor()
        globalMouseMonitor = NSEvent.addGlobalMonitorForEvents(matching: .leftMouseDown) { [weak self] _ in
            let loc = NSEvent.mouseLocation
            Task { @MainActor [weak self] in
                guard let self, self.config.enableImplicitClickCalibration else { return }
                _ = self.engine.observeImplicitClick(atGlobalPoint: loc)
                if let updated = self.engine.activeProfile {
                    self.activeProfile = updated
                }
            }
        }
    }

    private func stopImplicitClickMonitor() {
        if let monitor = globalMouseMonitor {
            NSEvent.removeMonitor(monitor)
            globalMouseMonitor = nil
        }
    }

    private func postLocalToast(text: String, symbol: String) {
        localToast = (text: text, symbol: symbol, time: Date().timeIntervalSinceReferenceDate)
    }
}
