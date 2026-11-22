import Foundation
import AVFoundation
import CoreVideo
import CoreGraphics
import CoreImage
import AppKit
import simd
import os
import FoveaCore
import FoveaGeometry
import FoveaCapture
import FoveaVision
import FoveaCalibration
import FoveaFilter
import FoveaControl
import FoveaIPC

// MARK: - Engine State & Live Telemetry Types

/// Lifecycle state of ``FoveaEngine``.
public enum EngineState: Sendable, Equatable {
    case stopped
    case starting
    case warming
    case running
    case calibrating
    case error(String)

    public var isRunning: Bool {
        switch self {
        case .warming, .running, .calibrating:
            return true
        case .stopped, .starting, .error:
            return false
        }
    }

    public var displayName: String {
        switch self {
        case .stopped: return "Stopped"
        case .starting: return "Starting"
        case .warming: return "Warming Up"
        case .running: return "Running"
        case .calibrating: return "Calibrating"
        case .error(let msg): return "Error: \(msg)"
        }
    }
}

/// Real-time state snapshot for an active or recently completed personal calibration flow.
public struct CalibrationLiveState: Sendable, Equatable {
    public var isActive: Bool
    public var preset: CalibrationPreset
    public var phase: CalibrationPhase
    public var elapsedSeconds: Double
    public var totalSeconds: Double
    public var progress: Double
    public var targetPointNormalized: SIMD2<Double>
    public var targetScreenMM: SIMD2<Double>
    public var instructionText: String
    public var collectedSamples: Int
    public var coverageFraction: Double
    public var isValidating: Bool
    public var lastReport: CalibrationValidationReport?
    public var isSettling: Bool
    public var isPhaseBriefing: Bool
    public var pauseRemainingSeconds: Double
    public var stepIndex: Int
    public var stepCount: Int
    public var desiredHeadYawDegrees: Double?
    public var desiredHeadPitchDegrees: Double?
    public var desiredDistanceMM: Double?
    public var targetGlobalPoint: CGPoint?
    public var errorMessage: String?

    public init(
        isActive: Bool,
        preset: CalibrationPreset,
        phase: CalibrationPhase,
        elapsedSeconds: Double,
        totalSeconds: Double,
        progress: Double,
        targetPointNormalized: SIMD2<Double>,
        targetScreenMM: SIMD2<Double>,
        instructionText: String,
        collectedSamples: Int,
        coverageFraction: Double,
        isValidating: Bool,
        lastReport: CalibrationValidationReport? = nil,
        isSettling: Bool = false,
        isPhaseBriefing: Bool = false,
        pauseRemainingSeconds: Double = 0,
        stepIndex: Int = 0,
        stepCount: Int = 1,
        desiredHeadYawDegrees: Double? = nil,
        desiredHeadPitchDegrees: Double? = nil,
        desiredDistanceMM: Double? = nil,
        targetGlobalPoint: CGPoint? = nil,
        errorMessage: String? = nil
    ) {
        self.isActive = isActive
        self.preset = preset
        self.phase = phase
        self.elapsedSeconds = elapsedSeconds
        self.totalSeconds = totalSeconds
        self.progress = progress
        self.targetPointNormalized = targetPointNormalized
        self.targetScreenMM = targetScreenMM
        self.instructionText = instructionText
        self.collectedSamples = collectedSamples
        self.coverageFraction = coverageFraction
        self.isValidating = isValidating
        self.lastReport = lastReport
        self.isSettling = isSettling
        self.isPhaseBriefing = isPhaseBriefing
        self.pauseRemainingSeconds = pauseRemainingSeconds
        self.stepIndex = stepIndex
        self.stepCount = stepCount
        self.desiredHeadYawDegrees = desiredHeadYawDegrees
        self.desiredHeadPitchDegrees = desiredHeadPitchDegrees
        self.desiredDistanceMM = desiredDistanceMM
        self.targetGlobalPoint = targetGlobalPoint
        self.errorMessage = errorMessage
    }
}

/// Complete 60–120 Hz telemetry snapshot published by ``FoveaEngine`` for the menu bar UI,
/// overlay renderer, diagnostics window, and IPC diagnostics.
public struct EngineTelemetry: Sendable {
    public var state: EngineState
    public var timestamp: Seconds
    public var cameraFPS: Double
    public var pipelineFPS: Double
    public var outputFPS: Double
    public var pipelineLatencyMs: Double
    public var stageTimings: StageTiming
    public var gazeSample: GazeSample
    public var predictedSample: GazeSample
    public var landmarks2D: [SIMD2<Double>]
    public var headEulerDegrees: (yaw: Double, pitch: Double, roll: Double)?
    public var headDistanceMM: Double?
    public var lidAngleDegrees: Double?
    public var videoEffects: VideoEffectsState?
    public var activeCameraName: String
    public var activeCameraFormat: String
    public var activeModelName: String
    public var isCalibrated: Bool
    public var calibrationAccuracyDeg: Double?
    public var gestureResult: GestureStepResult?
    public var cursorResult: CursorStepResult?
    public var lastToast: (text: String, symbol: String, time: TimeInterval)?
    public var calibration: CalibrationLiveState?

    public init(
        state: EngineState,
        timestamp: Seconds,
        cameraFPS: Double = 0,
        pipelineFPS: Double = 0,
        outputFPS: Double = 0,
        pipelineLatencyMs: Double = 0,
        stageTimings: StageTiming = StageTiming(),
        gazeSample: GazeSample,
        predictedSample: GazeSample,
        landmarks2D: [SIMD2<Double>] = [],
        headEulerDegrees: (yaw: Double, pitch: Double, roll: Double)? = nil,
        headDistanceMM: Double? = nil,
        lidAngleDegrees: Double? = nil,
        videoEffects: VideoEffectsState? = nil,
        activeCameraName: String = "No Camera",
        activeCameraFormat: String = "—",
        activeModelName: String = "Initializing",
        isCalibrated: Bool = false,
        calibrationAccuracyDeg: Double? = nil,
        gestureResult: GestureStepResult? = nil,
        cursorResult: CursorStepResult? = nil,
        lastToast: (text: String, symbol: String, time: TimeInterval)? = nil,
        calibration: CalibrationLiveState? = nil
    ) {
        self.state = state
        self.timestamp = timestamp
        self.cameraFPS = cameraFPS
        self.pipelineFPS = pipelineFPS
        self.outputFPS = outputFPS
        self.pipelineLatencyMs = pipelineLatencyMs
        self.stageTimings = stageTimings
        self.gazeSample = gazeSample
        self.predictedSample = predictedSample
        self.landmarks2D = landmarks2D
        self.headEulerDegrees = headEulerDegrees
        self.headDistanceMM = headDistanceMM
        self.lidAngleDegrees = lidAngleDegrees
        self.videoEffects = videoEffects
        self.activeCameraName = activeCameraName
        self.activeCameraFormat = activeCameraFormat
        self.activeModelName = activeModelName
        self.isCalibrated = isCalibrated
        self.calibrationAccuracyDeg = calibrationAccuracyDeg
        self.gestureResult = gestureResult
        self.cursorResult = cursorResult
        self.lastToast = lastToast
        self.calibration = calibration
    }

    public static func idle(timestamp: Seconds = Seconds(monotonicSeconds())) -> EngineTelemetry {
        let empty = GazeSample.empty(timestamp: timestamp, sequence: 0, state: .paused)
        return EngineTelemetry(
            state: .stopped,
            timestamp: timestamp,
            gazeSample: empty,
            predictedSample: empty
        )
    }
}

// MARK: - Config ↔ Control Enum Bridges

public extension CursorControlMode {
    var controlMode: CursorMode {
        switch self {
        case .off: return .off
        case .magic: return .magic
        case .absolute: return .absolute
        case .hybrid: return .hybrid
        }
    }
}

public extension CursorMode {
    var configMode: CursorControlMode {
        switch self {
        case .off: return .off
        case .magic: return .magic
        case .absolute: return .absolute
        case .hybrid: return .hybrid
        }
    }
}

public extension GestureOperatingMode {
    var engineMode: GestureMode {
        switch self {
        case .off: return .off
        case .standard: return .standard
        case .music: return .music
        case .accessibility: return .accessibility
        }
    }
}

public extension GestureMode {
    var configMode: GestureOperatingMode {
        switch self {
        case .off: return .off
        case .standard: return .standard
        case .music: return .music
        case .accessibility: return .accessibility
        }
    }
}

public extension GestureStrictness {
    var engineStrictness: FalsePositiveStrictness {
        switch self {
        case .balanced: return .balanced
        case .strict: return .strict
        case .armedOnly: return .armedOnly
        }
    }
}

public extension GazeBackendPreference {
    var visionModelKind: GazeModelKind {
        switch self {
        case .auto: return .hybridFusion
        case .uniGazeB16: return .uniGazeB16
        case .mobileOneS0: return .mobileOneS0
        case .geometricIris: return .geometricIrisOnly
        }
    }
}

// MARK: - Errors

public enum FoveaEngineError: Error, LocalizedError, Sendable {
    case cameraAccessDenied
    case noDisplayAvailable
    case alreadyRunning
    case invalidProfile(String)

    public var errorDescription: String? {
        switch self {
        case .cameraAccessDenied:
            return "Camera access denied. Grant permission in System Settings → Privacy & Security → Camera."
        case .noDisplayAvailable:
            return "No active display geometry could be queried."
        case .alreadyRunning:
            return "FoveaEngine is already running."
        case .invalidProfile(let detail):
            return "Invalid profile: \(detail)"
        }
    }
}

// MARK: - Master Real-Time Eye-Tracking Engine

/// Unified real-time orchestration engine for Fovea.
///
/// Coordinates zero-calibration automatic device optics discovery, camera/video capture,
/// Core ML vision (`BlazeFace` → `FaceLandmarker` → `FaceBlendshapes` → `UniGaze` / `MobileOne`),
/// 6DoF head pose PnP + ESKF, iris metric scale fusion, personal two-layer calibration,
/// blink-gated adaptive Kalman + 1€ filtering, 60–120 Hz kinematic prediction, anti-false-positive
/// gesture control, safe cursor control, `.fvs` session recording, and local WebSocket/Unix IPC.
public final class FoveaEngine: @unchecked Sendable {

    // MARK: - Subsystems

    public let visionEngine: VisionEngine
    public let lidAngleSensor: LidAngleSensor
    public let profileStore: ProfileStore
    public let opticsStore: OpticsStore
    public let mediaKeySender: any MediaKeyControlling

    private let lock = NSLock()
    private let pipelineQueue = DispatchQueue(label: "dev.fovea.engine.pipeline", qos: .userInteractive)
    private let outputQueue = DispatchQueue(label: "dev.fovea.engine.output", qos: .userInteractive)
    private let previewQueue = DispatchQueue(label: "dev.fovea.engine.preview", qos: .utility)
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    private var _configuration: FoveaConfiguration
    private var _state: EngineState = .stopped
    private var _isPaused: Bool = false

    // Geometry & optics state
    private let hardwareModel: String?
    private let deviceOpticsProfile: DeviceOpticsProfile?
    private var activeCameraUniqueID: String = "default-camera"
    private var activeCameraName: String = "No Camera"
    private var activeCameraFormat: String = "—"
    private var currentIntrinsics: CameraIntrinsics
    private var displays: [DisplayGeometry] = []
    private var baseExtrinsicsByDisplayID: [CGDirectDisplayID: ScreenExtrinsics] = [:]
    private var screenResolver: ScreenResolver = ScreenResolver(targets: [])
    private var calibratedResolver: ScreenResolver = ScreenResolver(targets: [])

    // Core estimation & filtering structs (protected by `lock`)
    private var headPoseSolver: HeadPoseSolver
    private var headPoseESKF: HeadPoseESKF
    private var irisScaleEstimator: IrisScaleEstimator
    private var binocularFusion: BinocularFusion
    private var gazeFilterPipeline: GazeFilterPipeline
    private var highRatePredictor: HighRatePredictor
    private var gestureEngine: GestureEngine
    private var cursorController: CursorController
    private var implicitBiasAdapter: ImplicitBiasAdapter
    private var activeProfileData: PersonalProfile?
    private var estimatedIrisFaceScale: Double = 1.0
    private var lastRawHeadPose: HeadPose?
    private var lastFilteredGazeSample: GazeSample
    private var lastPredictedGazeSample: GazeSample
    private var lastRawTimestamp: Seconds?
    private var lastFrameTimestamp: Seconds?
    private var frameSequenceCounter: UInt64 = 0

    // Capture, effects, IPC, hotkey, recorder
    private var frameSource: (any FrameSource)?
    private var videoEffectsMonitor: VideoEffectsMonitor?
    private var latestVideoEffects: VideoEffectsState?
    private var ipcServer: FoveaServer!
    private var ipcServerRunning: Bool = false
    private var sessionRecorder: SessionRecorder?
    private var globalKillSwitch = GlobalKillSwitchHotKey()
    private var outputTimer: DispatchSourceTimer?
    private var modelsLoaded: Bool = false

    // Telemetry & timing stats
    private var pipelineIntervals = RollingStats(window: 90)
    private var pipelineLatenciesMs = RollingStats(window: 90)
    private var outputIntervals = RollingStats(window: 120)
    private var lastOutputTickTime: Double?
    private var lastDiagnosticsPublishTime: Double = 0
    private var lastLidReadTime: Double = -10
    private var cachedLidAngleDeg: Double?
    private var lastPreviewEmitTime: Double = -10
    private var latestStageTiming = StageTiming()
    private var latestLandmarks2D: [SIMD2<Double>] = []
    private var latestHeadEuler: (yaw: Double, pitch: Double, roll: Double)?
    private var latestHeadDistanceMM: Double?
    private var latestGestureResult: GestureStepResult?
    private var pendingGestureEvents: [GestureEvent] = []
    private var latestCursorResult: CursorStepResult?
    private var latestToast: (text: String, symbol: String, time: TimeInterval)?
    private var latestTelemetrySnapshot: EngineTelemetry
    private var lastRawCalibratedRay: GazeRay?
    private var lastRawExtrinsics: ScreenExtrinsics?
    private var implicitPersistCounter: Int = 0

    // Calibration runtime state
    private struct ActiveCalibrationSession {
        var plan: CalibrationPlan
        var startMonotonic: Seconds
        var display: DisplayGeometry
        var baseExtrinsics: ScreenExtrinsics
        var samples: [PersonalCalibrationSample]
        var coverage: CoverageMap
        var isValidating: Bool
        var liveState: CalibrationLiveState
    }

    private var calibrationSession: ActiveCalibrationSession?
    private var lastCalibrationReport: CalibrationValidationReport?

    // Callbacks (protected by `lock`)
    private var _onTelemetry: (@Sendable (EngineTelemetry) -> Void)?
    private var _onPreviewFrame: (@Sendable (CGImage, [SIMD2<Double>], GazeSample) -> Void)?
    private var _onStateChange: (@Sendable (EngineState) -> Void)?
    private var _onCalibrationComplete: (@Sendable (Result<PersonalProfile, Error>) -> Void)?

    // MARK: - Public Callbacks & Read-Only Properties

    /// High-rate (60–120 Hz) telemetry callback for UI, overlay, and logging.
    public var onTelemetry: (@Sendable (EngineTelemetry) -> Void)? {
        get { lock.withLock { _onTelemetry } }
        set { lock.withLock { _onTelemetry = newValue } }
    }

    /// Diagnostics preview frame callback, throttled to ~16–18 Hz.
    public var onPreviewFrame: (@Sendable (CGImage, [SIMD2<Double>], GazeSample) -> Void)? {
        get { lock.withLock { _onPreviewFrame } }
        set { lock.withLock { _onPreviewFrame = newValue } }
    }

    /// Lifecycle state transition callback.
    public var onStateChange: (@Sendable (EngineState) -> Void)? {
        get { lock.withLock { _onStateChange } }
        set { lock.withLock { _onStateChange = newValue } }
    }

    /// Invoked upon personal calibration completion or failure.
    public var onCalibrationComplete: (@Sendable (Result<PersonalProfile, Error>) -> Void)? {
        get { lock.withLock { _onCalibrationComplete } }
        set { lock.withLock { _onCalibrationComplete = newValue } }
    }

    public var state: EngineState { lock.withLock { _state } }
    public var configuration: FoveaConfiguration { lock.withLock { _configuration } }
    public var activeProfile: PersonalProfile? { lock.withLock { activeProfileData } }
    public var latestTelemetry: EngineTelemetry { lock.withLock { latestTelemetrySnapshot } }
    public var availableDisplays: [DisplayGeometry] { lock.withLock { displays } }
    public var isRecording: Bool { lock.withLock { sessionRecorder != nil } }
    public var isIPCServerRunning: Bool { lock.withLock { ipcServerRunning } }
    public var serverPort: UInt16? { ipcServer.listeningPort }

    // MARK: - Initialization (Zero-Calibration Ready)

    public init(
        configuration: FoveaConfiguration = FoveaConfiguration.load(),
        modelsDirectory: URL? = nil,
        profileStore: ProfileStore = ProfileStore(),
        opticsStore: OpticsStore = OpticsStore(),
        mediaKeySender: any MediaKeyControlling = SystemMediaKeySender(),
        eventInjector: any SystemEventInjecting = CoreGraphicsEventInjector(),
        accessibilityProvider: any AccessibilityElementProviding = MacAccessibilityProvider()
    ) {
        self._configuration = configuration
        self.profileStore = profileStore
        self.opticsStore = opticsStore
        self.mediaKeySender = mediaKeySender
        self.hardwareModel = DeviceOpticsCatalog.currentHardwareModel()
        self.deviceOpticsProfile = DeviceOpticsCatalog.currentProfile()
        self.lidAngleSensor = LidAngleSensor()

        let registry: ModelRegistry
        if let resolved = try? ModelRegistry(modelsDirectory: modelsDirectory) {
            registry = resolved
        } else {
            let fallbackDir = modelsDirectory ?? ModelRegistry.candidateModelsDirectories().first
                ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent("models", isDirectory: true)
            registry = ModelRegistry(uncheckedModelsDirectory: fallbackDir)
        }
        self.visionEngine = VisionEngine(
            registry: registry,
            normalizer: MetalNormalizer(),
            preferredGazeModel: configuration.gazeBackend.visionModelKind,
            enableVisionFallback: true
        )

        let defaultW = deviceOpticsProfile?.nativeCameraWidth ?? 1760
        let defaultH = deviceOpticsProfile?.nativeCameraHeight ?? 1328
        self.currentIntrinsics = DeviceOpticsCatalog.cameraIntrinsicsPrior(
            forModelIdentifier: hardwareModel,
            width: defaultW,
            height: defaultH
        )

        self.headPoseSolver = HeadPoseSolver()
        self.headPoseESKF = HeadPoseESKF()
        self.irisScaleEstimator = IrisScaleEstimator()
        self.binocularFusion = BinocularFusion()
        self.gazeFilterPipeline = GazeFilterPipeline()
        self.highRatePredictor = HighRatePredictor()
        self.gestureEngine = GestureEngine(
            mode: configuration.gestureMode.engineMode,
            strictness: configuration.gestureStrictness.engineStrictness
        )

        var cursorConfig = CursorController.Configuration()
        cursorConfig.magicTeleportThreshold = Points(configuration.magicTeleportThresholdPoints)
        cursorConfig.mouseTakeoverCooldown = Seconds(configuration.mouseTakeoverCooldownSeconds)
        cursorConfig.dwellClickEnabled = configuration.enableDwellClick
        cursorConfig.dwell.initialDwellDuration = Seconds(configuration.dwellDurationSeconds)
        self.cursorController = CursorController(
            config: cursorConfig,
            eventInjector: eventInjector,
            accessibilityProvider: accessibilityProvider
        )
        // Safety invariant: always boot with cursor control off unless explicitly engaged by user.
        if configuration.cursorMode != .off {
            self._configuration.cursorMode = .off
        }

        let loadedProfile = (try? profileStore.loadActiveProfile()) ?? nil
        self.activeProfileData = loadedProfile
        self.implicitBiasAdapter = loadedProfile.map { ImplicitBiasAdapter(from: $0) } ?? ImplicitBiasAdapter()
        self.lastCalibrationReport = loadedProfile?.validation

        let bootTS = Seconds(monotonicSeconds())
        let emptySample = GazeSample.empty(timestamp: bootTS, sequence: 0, state: .paused)
        self.lastFilteredGazeSample = emptySample
        self.lastPredictedGazeSample = emptySample
        self.latestTelemetrySnapshot = EngineTelemetry.idle(timestamp: bootTS)

        // Bootstrap displays synchronously via CoreGraphics (upgraded with NSScreen safeAreaInsets on async start).
        let cgDisplays = Self.queryDisplaysViaCoreGraphics()
        self.displays = cgDisplays
        self.rebuildGeometryLocked(safeAreaTopByDisplayID: [:])

        let ipcConfig = FoveaServerConfig(
            host: "127.0.0.1",
            port: configuration.webSocketPort,
            unixSocketPath: nil,
            maxStreamRateHz: max(60.0, configuration.outputRefreshRateHz),
            sessionInfo: IPCSessionInfo(
                serverName: "Fovea",
                activeProfileID: loadedProfile?.id.uuidString,
                activeProfileName: loadedProfile?.name,
                nominalFrameRate: 30,
                displays: cgDisplays.map(IPCDisplaySummary.init(from:))
            )
        )
        self.ipcServer = FoveaServer(
            config: ipcConfig,
            onControlCommand: { [weak self] command in
                guard let self else {
                    return .failure(FoveaEngineError.invalidProfile("Engine deallocated"))
                }
                return await self.handleIPCControlCommand(command)
            },
            diagnosticsProvider: { [weak self] in
                guard let self else {
                    return DiagnosticsMessage(
                        timestamp: monotonicSeconds(),
                        fps: 0,
                        droppedFrames: 0,
                        pipelineLatencyMs: 0,
                        trackingState: .paused,
                        connectedClients: 0
                    )
                }
                return self.makeDiagnosticsMessage()
            }
        )
    }

    deinit {
        stop()
    }

    // MARK: - Startup & Lifecycle

    /// Loads & warms up available Core ML models (gracefully supporting UniGaze, MobileOne,
    /// or geometric-iris-only fallback) and refreshes exact display/notch geometry.
    public func prepareModelsAndGeometry() async {
        await refreshDisplaysFromAppKit()
        let needsLoad = lock.withLock { !modelsLoaded }
        if needsLoad {
            await Task.detached(priority: .userInitiated) { [weak self] in
                guard let self else { return }
                do {
                    try self.visionEngine.loadAvailableModels(warmUp: true)
                    self.lock.withLock { self.modelsLoaded = true }
                    Log.vision.info("FoveaEngine models ready: \(self.computeActiveModelName(), privacy: .public)")
                } catch {
                    Log.vision.warning("Optional Core ML model load incomplete (falling back cleanly): \(error.localizedDescription, privacy: .public)")
                    self.lock.withLock { self.modelsLoaded = true }
                }
            }.value
        }
    }

    /// Starts live tracking from the configured (or default built-in/high-FPS) webcam.
    public func startLiveCamera() async throws {
        stop()
        transitionState(.starting)

        let granted = await CaptureController.requestAccess()
        guard granted else {
            transitionState(.error(FoveaEngineError.cameraAccessDenied.localizedDescription))
            throw FoveaEngineError.cameraAccessDenied
        }

        await prepareModelsAndGeometry()

        let cfg = configuration
        let selectedDevice = Self.resolveCaptureDevice(preferredUniqueID: cfg.preferredCameraUniqueID)
        let selector = FormatSelector(
            preferHighFrameRate: cfg.preferHighFrameRateCamera,
            preferredFrameRate: cfg.preferHighFrameRateCamera ? 60.0 : 30.0
        )

        let controller: CaptureController
        do {
            controller = try CaptureController(device: selectedDevice, selector: selector)
        } catch {
            transitionState(.error(error.localizedDescription))
            throw error
        }

        let devInfo = controller.deviceInfo
        let fmt = controller.selectedFormat

        lock.withLock {
            activeCameraUniqueID = devInfo.uniqueID
            activeCameraName = devInfo.localizedName
            activeCameraFormat = fmt.summary
            resolveIntrinsicsLocked(width: fmt.width, height: fmt.height)
            rebuildGeometryLocked(safeAreaTopByDisplayID: nil)
            resetFiltersLocked()
            frameSource = controller
            latestVideoEffects = controller.effects
        }

        if let device = selectedDevice ?? CameraCatalog.defaultDevice() {
            let monitor = VideoEffectsMonitor(device: device) { [weak self] effectsState in
                guard let self else { return }
                self.lock.withLock {
                    self.latestVideoEffects = effectsState
                    if !effectsState.isGeometricallyClean && !effectsState.userMustDisable.isEmpty {
                        self.setToastLocked(
                            text: "Disable macOS Video Effects: \(effectsState.userMustDisable.joined(separator: ", "))",
                            symbol: "exclamationmark.triangle.fill"
                        )
                    }
                }
            }
            monitor.start(emitInitial: true)
            lock.withLock { videoEffectsMonitor = monitor }
        }

        await MainActor.run { [weak self] in
            guard let self else { return }
            _ = self.globalKillSwitch.install { [weak self] in
                self?.triggerKillSwitch()
            }
        }

        await startIPCServerIfEnabled()
        updateIPCSessionInfo()

        transitionState(.warming)

        do {
            try controller.start { [weak self] frame in
                guard let self else { return }
                self.pipelineQueue.async {
                    defer { controller.markProcessingFinished() }
                    let currentState = self.state
                    if currentState == .warming {
                        self.transitionState(.running)
                    }
                    _ = self.processSingleFrame(
                        frame.pixelBuffer,
                        timestamp: frame.presentationTime,
                        sequence: frame.sequence
                    )
                }
            }
        } catch {
            stop()
            transitionState(.error(error.localizedDescription))
            throw error
        }

        startOutputTimer()
        Log.app.info("FoveaEngine live camera started: \(devInfo.localizedName, privacy: .public) (\(fmt.summary, privacy: .public))")
    }

    /// Starts processing a local `.mp4`/`.mov` video file through the exact same real-time pipeline.
    public func startVideoFile(
        url: URL,
        realtime: Bool = true,
        loop: Bool = false,
        onComplete: (@Sendable () -> Void)? = nil
    ) async throws {
        stop()
        transitionState(.starting)
        await prepareModelsAndGeometry()

        let source: VideoFileFrameSource
        do {
            source = try await VideoFileFrameSource.open(
                url: url,
                realtime: realtime,
                loop: loop,
                waitForConsumer: !realtime,
                onComplete: { [weak self] in
                    onComplete?()
                    guard let self else { return }
                    if !loop {
                        self.stopOutputTimer()
                        self.transitionState(.stopped)
                    }
                }
            )
        } catch {
            transitionState(.error(error.localizedDescription))
            throw error
        }

        lock.withLock {
            activeCameraUniqueID = "video-file:\(url.lastPathComponent)"
            activeCameraName = url.lastPathComponent
            activeCameraFormat = "\(source.frameWidth)×\(source.frameHeight) @ \(Int(source.nominalFrameRate.value.rounded())) fps"
            resolveIntrinsicsLocked(width: source.frameWidth, height: source.frameHeight)
            rebuildGeometryLocked(safeAreaTopByDisplayID: nil)
            resetFiltersLocked()
            frameSource = source
            latestVideoEffects = nil
        }

        await startIPCServerIfEnabled()
        updateIPCSessionInfo()
        transitionState(.running)

        do {
            try source.start { [weak self] frame in
                guard let self else { return }
                self.pipelineQueue.async {
                    defer { source.markProcessingFinished() }
                    _ = self.processSingleFrame(
                        frame.pixelBuffer,
                        timestamp: frame.presentationTime,
                        sequence: frame.sequence
                    )
                }
            }
        } catch {
            stop()
            transitionState(.error(error.localizedDescription))
            throw error
        }

        startOutputTimer()
        Log.app.info("FoveaEngine video file started: \(url.lastPathComponent, privacy: .public) (realtime=\(realtime, privacy: .public))")
    }

    /// Stops capture, high-rate timer, video effects monitoring, recording, and IPC server.
    public func stop() {
        stopOutputTimer()

        let (source, monitor, recorder, shouldStopIPC) = lock.withLock {
            let s = frameSource
            let m = videoEffectsMonitor
            let r = sessionRecorder
            let ipcActive = ipcServerRunning
            frameSource = nil
            videoEffectsMonitor = nil
            sessionRecorder = nil
            ipcServerRunning = false
            calibrationSession = nil
            _isPaused = false
            cursorController.triggerKillSwitch()
            _configuration.cursorMode = .off
            return (s, m, r, ipcActive)
        }

        source?.stop()
        monitor?.stop()
        try? recorder?.close()
        if shouldStopIPC {
            ipcServer.stop()
        }
        globalKillSwitch.uninstall()
        transitionState(.stopped)
    }

    // MARK: - Single-Frame Processing Entry Points (Benchmarking & CLI Video Processing)

    /// Synchronous single-frame pipeline entry point (unlabeled pixelBuffer overload).
    @discardableResult
    public func processSingleFrame(
        _ pixelBuffer: CVPixelBuffer,
        timestamp: Seconds = Seconds(monotonicSeconds()),
        sequence: UInt64? = nil
    ) -> GazeSample {
        processSingleFrameCore(pixelBuffer: pixelBuffer, timestamp: timestamp, sequence: sequence)
    }

    /// Synchronous single-frame pipeline entry point (labeled `pixelBuffer:` overload).
    @discardableResult
    public func processSingleFrame(
        pixelBuffer: CVPixelBuffer,
        timestamp: Seconds = Seconds(monotonicSeconds()),
        sequence: UInt64? = nil
    ) -> GazeSample {
        processSingleFrameCore(pixelBuffer: pixelBuffer, timestamp: timestamp, sequence: sequence)
    }

    /// Convenience wrapper accepting a `CapturedFrame`.
    @discardableResult
    public func processFrame(_ frame: CapturedFrame) -> GazeSample {
        processSingleFrameCore(
            pixelBuffer: frame.pixelBuffer,
            timestamp: frame.presentationTime,
            sequence: frame.sequence
        )
    }

    /// Configures explicit intrinsics & display targets (useful for offline CLI video benchmarks & unit tests).
    public func configureManualGeometry(
        intrinsics: CameraIntrinsics? = nil,
        displays: [DisplayGeometry]? = nil,
        extrinsicsByDisplayID: [CGDirectDisplayID: ScreenExtrinsics]? = nil
    ) {
        lock.withLock {
            if let intrinsics {
                self.currentIntrinsics = intrinsics
            }
            if let displays {
                self.displays = displays
            }
            if let extrinsicsByDisplayID {
                self.baseExtrinsicsByDisplayID = extrinsicsByDisplayID
                rebuildResolversOnlyLocked()
            } else if displays != nil {
                rebuildGeometryLocked(safeAreaTopByDisplayID: nil)
            }
        }
    }

    // MARK: - Core Per-Frame Pipeline Implementation

    private func processSingleFrameCore(
        pixelBuffer: CVPixelBuffer,
        timestamp: Seconds,
        sequence explicitSequence: UInt64?
    ) -> GazeSample {
        let totalTimer = StageTimer()
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)

        let (seq, isPaused, intrinsics, cfg, profile, resolverBase, resolverCal, prevPose, prevTS, faceScalePrior):
            (UInt64, Bool, CameraIntrinsics, FoveaConfiguration, PersonalProfile?, ScreenResolver, ScreenResolver, HeadPose?, Seconds?, Double) = lock.withLock {
            let s: UInt64
            if let explicitSequence {
                s = explicitSequence
                frameSequenceCounter = max(frameSequenceCounter, explicitSequence)
            } else {
                frameSequenceCounter &+= 1
                s = frameSequenceCounter
            }
            if currentIntrinsics.imageWidth != width || currentIntrinsics.imageHeight != height {
                resolveIntrinsicsLocked(width: width, height: height)
            }
            if let prev = lastFrameTimestamp {
                let interval = (timestamp - prev).value
                if interval > 0.0005 && interval < 1.0 {
                    pipelineIntervals.add(interval)
                }
            }
            lastFrameTimestamp = timestamp
            let scale = activeProfileData?.faceScale ?? estimatedIrisFaceScale
            return (
                s,
                _isPaused,
                currentIntrinsics,
                _configuration,
                activeProfileData,
                screenResolver,
                calibratedResolver,
                lastRawHeadPose,
                lastRawTimestamp,
                scale
            )
        }

        if isPaused {
            let paused = GazeSample.empty(timestamp: timestamp, sequence: seq, state: .paused)
            lock.withLock {
                let filtered = gazeFilterPipeline.process(paused)
                highRatePredictor.ingest(filtered)
                lastFilteredGazeSample = filtered.sample
                lastRawTimestamp = timestamp
            }
            return paused
        }

        // Fast frame sharpness & brightness telemetry (< 0.15 ms)
        let frameQuality = FrameQualityEvaluator.evaluate(pixelBuffer: pixelBuffer)

        // Stage 1–3: Face detection + 478 Landmarks + 52 Blendshapes
        let stepResult: FaceLandmarkerRunner.StepResult
        do {
            stepResult = try visionEngine.detectAndTrackLandmarks(in: pixelBuffer)
        } catch {
            Log.vision.error("Vision landmark stage failed: \(error.localizedDescription, privacy: .public)")
            return handleNoFaceFrame(
                pixelBuffer: pixelBuffer,
                timestamp: timestamp,
                sequence: seq,
                timing: StageTiming(),
                frameQuality: frameQuality,
                totalTimer: totalTimer
            )
        }

        var timing = StageTiming(
            detectMs: stepResult.detectMs,
            landmarkMs: stepResult.landmarkMs,
            blendshapeMs: stepResult.blendshapeMs
        )

        guard let lmResult = stepResult.landmarks,
              lmResult.presenceScore >= 0.45,
              lmResult.landmarks.count >= CanonicalFaceMesh.faceVertexCount else {
            return handleNoFaceFrame(
                pixelBuffer: pixelBuffer,
                timestamp: timestamp,
                sequence: seq,
                timing: timing,
                frameQuality: frameQuality,
                totalTimer: totalTimer
            )
        }

        // Undistort 2D landmarks in pixel space (cheap & exact: avoids full-image remap)
        let rawLandmarks2D = lmResult.landmarks.map { SIMD2<Double>($0.x, $0.y) }
        var undistorted2D = rawLandmarks2D
        if intrinsics.distortion != .zero {
            for item in CanonicalFaceMesh.rigidPnPWeights where item.index < undistorted2D.count {
                undistorted2D[item.index] = intrinsics.undistortPixel(rawLandmarks2D[item.index])
            }
            if undistorted2D.count >= CanonicalFaceMesh.totalLandmarkCount {
                for idx in 468..<478 {
                    undistorted2D[idx] = intrinsics.undistortPixel(rawLandmarks2D[idx])
                }
            }
        }

        let ear = CanonicalFaceMesh.eyeAspectRatio(landmarks2D: rawLandmarks2D)

        // Fit iris ellipses (right eye: 468..472, left eye: 473..477)
        let rightIrisEllipse: IrisEllipse?
        let leftIrisEllipse: IrisEllipse?
        if undistorted2D.count >= CanonicalFaceMesh.totalLandmarkCount {
            rightIrisEllipse = IrisEllipse.fitMediaPipe(
                center: undistorted2D[CanonicalFaceMesh.rightIrisCenter],
                limbPoints: CanonicalFaceMesh.rightIrisLimb.map { undistorted2D[$0] }
            )
            leftIrisEllipse = IrisEllipse.fitMediaPipe(
                center: undistorted2D[CanonicalFaceMesh.leftIrisCenter],
                limbPoints: CanonicalFaceMesh.leftIrisLimb.map { undistorted2D[$0] }
            )
        } else {
            rightIrisEllipse = nil
            leftIrisEllipse = nil
        }

        // Stage 4: 6DoF Head Pose PnP + Iris Metric Scale + ESKF smoothing
        guard let poseEstimate = headPoseSolver.solve(
            allUndistortedLandmarks: undistorted2D,
            intrinsics: intrinsics,
            faceScale: faceScalePrior,
            previousPose: prevPose
        ) else {
            return handleNoFaceFrame(
                pixelBuffer: pixelBuffer,
                timestamp: timestamp,
                sequence: seq,
                timing: timing,
                frameQuality: frameQuality,
                totalTimer: totalTimer
            )
        }

        let dtSeconds: Seconds = {
            guard let prevTS else { return Seconds(1.0 / 30.0) }
            let d = (timestamp - prevTS).value
            return Seconds(d > 0.0005 && d < 0.5 ? d : (1.0 / 30.0))
        }()

        let (smoothedPose, effectiveFaceScale, irisDiameterPx, lidAngleDeg):
            (HeadPose, Double, Double?, Double?) = lock.withLock {
            lastRawHeadPose = poseEstimate.pose
            lastRawTimestamp = timestamp

            let irisEst = irisScaleEstimator.update(
                pnpDepth: Millimeters(poseEstimate.pose.translation.z),
                rightIris: rightIrisEllipse,
                leftIris: leftIrisEllipse,
                intrinsics: intrinsics,
                dt: dtSeconds
            )
            // When uncalibrated, gently fuse iris metric depth ratio to refine face scale.
            if activeProfileData == nil,
               irisEst.irisDepth != nil,
               irisEst.scaleRatio >= 0.80,
               irisEst.scaleRatio <= 1.25 {
                let targetScale = min(max(estimatedIrisFaceScale * irisEst.scaleRatio, 0.82), 1.22)
                estimatedIrisFaceScale = 0.96 * estimatedIrisFaceScale + 0.04 * targetScale
            }
            let smoothed = headPoseESKF.update(
                measurement: poseEstimate.pose,
                dt: dtSeconds,
                reprojectionRMS: poseEstimate.reprojectionRMS
            )

            let diameters = [rightIrisEllipse?.majorDiameter.value, leftIrisEllipse?.majorDiameter.value].compactMap { $0 }
            let meanDiam: Double? = diameters.isEmpty ? nil : (diameters.reduce(0, +) / Double(diameters.count))

            // Poll hardware lid-angle HID sensor at ~2 Hz if enabled
            if cfg.enableLiveLidAngleSensor, (timestamp.value - lastLidReadTime) >= 0.5 {
                lastLidReadTime = timestamp.value
                cachedLidAngleDeg = lidAngleSensor.readAngle()?.value
            }

            let finalScale = activeProfileData?.faceScale ?? estimatedIrisFaceScale
            return (smoothed, finalScale, meanDiam, cachedLidAngleDeg)
        }

        // Stage 5: 3D Geometric Iris Rays + Zhang 2018 Perspective Normalization + Neural GazeNet
        let rightIrisCenterUndistorted = rightIrisEllipse?.center
            ?? (undistorted2D.count > CanonicalFaceMesh.rightIrisCenter ? undistorted2D[CanonicalFaceMesh.rightIrisCenter] : nil)
        let leftIrisCenterUndistorted = leftIrisEllipse?.center
            ?? (undistorted2D.count > CanonicalFaceMesh.leftIrisCenter ? undistorted2D[CanonicalFaceMesh.leftIrisCenter] : nil)

        let geometricRays = GeometricIrisGaze.binocularRays(
            headPose: smoothedPose,
            rightIrisPixel: rightIrisCenterUndistorted,
            leftIrisPixel: leftIrisCenterUndistorted,
            intrinsics: intrinsics,
            faceScale: effectiveFaceScale,
            pixelIsUndistorted: true
        )

        let normTransform = NormalizationTransform.forFace(
            headPose: smoothedPose,
            intrinsics: intrinsics,
            faceScale: effectiveFaceScale,
            spec: .uniGazeFace
        )

        var neuralPrediction: GazePrediction?
        var neuralDirCCS: SIMD3<Double>?
        let shouldRunNeural = cfg.gazeBackend != .geometricIris
            && (visionEngine.hasUniGaze || visionEngine.hasMobileOneGaze)

        if shouldRunNeural, let normTransform {
            do {
                let gazeOut = try visionEngine.normalizeAndPredictGaze(
                    from: pixelBuffer,
                    inverseHomography: normTransform.inverseWarp,
                    outputSize: NormalizationSpec.uniGazeFace.outputWidth,
                    photometric: .default,
                    faceConfidence: lmResult.presenceScore,
                    preferredModel: cfg.gazeBackend.visionModelKind
                )
                timing.normalizeMs = gazeOut.normalizeMs
                timing.gazeMs = gazeOut.gazeMs
                neuralPrediction = gazeOut.prediction
                neuralDirCCS = normTransform.denormalize(
                    pitch: gazeOut.prediction.pitch,
                    yaw: gazeOut.prediction.yaw,
                    convention: .uniGaze
                )
            } catch {
                Log.vision.debug("Neural gaze prediction fallback to geometric iris: \(error.localizedDescription, privacy: .public)")
            }
        }

        // Combine Neural GazeNet + 3D Geometric Iris into per-eye optical rays in CCS.
        // Full-face GazeNet (UniGaze / MobileOne) predicts a Cyclopean direction originating at
        // the midpoint between the eyes. Project it to a vergence point on the primary screen plane
        // so left/right eyeball rays converge physically instead of sitting 63 mm apart in parallel
        // (which would create artificial binocular disparity and inflate sigma in zero-cal mode).
        let primaryBaseExtrinsics = resolverBase.targets.first?.extrinsics
            ?? ScreenExtrinsics.builtInDisplay(
                screenWidth: Millimeters(344.245),
                topEdgeOffsetY: DeviceOpticsCatalog.notchedCameraTopOffsetY
            )
        let eyeCenters = CanonicalFaceMesh.eyeballCentersCCS(headPose: smoothedPose, scale: effectiveFaceScale)
        let (neuralDirLeft, neuralDirRight): (SIMD3<Double>?, SIMD3<Double>?) = {
            guard let nDir = neuralDirCCS else { return (nil, nil) }
            let midEye = 0.5 * (eyeCenters.left + eyeCenters.right)
            let cyclopeanRay = GazeRay(origin: midEye, direction: nDir)
            let vergencePoint: SIMD3<Double>
            if let hit = primaryBaseExtrinsics.plane.intersection(with: cyclopeanRay) {
                vergencePoint = hit.point
            } else {
                let fallbackDist = max(smoothedPose.distance.value, 500.0)
                vergencePoint = midEye + nDir * fallbackDist
            }
            return (
                simd_normalize(vergencePoint - eyeCenters.left),
                simd_normalize(vergencePoint - eyeCenters.right)
            )
        }()

        let (leftOpticalDir, leftSigma) = fuseOpticalDirection(
            neuralDir: neuralDirLeft,
            neuralSigma: neuralPrediction?.combinedSigma,
            geometricRay: geometricRays.left?.ray,
            enableFusion: cfg.enableGeometricIrisFusion
        )
        let (rightOpticalDir, rightSigma) = fuseOpticalDirection(
            neuralDir: neuralDirRight,
            neuralSigma: neuralPrediction?.combinedSigma,
            geometricRay: geometricRays.right?.ray,
            enableFusion: cfg.enableGeometricIrisFusion
        )

        // Normalized pitch/yaw feature for Layer B residual model & recording
        let (normPitch, normYaw): (Double, Double) = {
            if let pred = neuralPrediction {
                return (pred.pitch.value, pred.yaw.value)
            }
            if let normTransform {
                let dirs = [leftOpticalDir, rightOpticalDir].compactMap { $0 }
                if !dirs.isEmpty {
                    let meanDir = simd_normalize(dirs.reduce(.zero, +))
                    let py = normTransform.normalizeToPitchYaw(gazeDirectionInCamera: meanDir, convention: .uniGaze)
                    return (py.pitch.value, py.yaw.value)
                }
            }
            return (0.0, 0.0)
        }()

        // Compute eye openness [0, 1] from blendshapes (preferred) or EAR
        let blendshapes = lmResult.blendshapes
        let leftOpenness: Double = {
            if let bs = blendshapes {
                return min(max(1.0 - bs.eyeBlinkLeft, 0.0), 1.0)
            }
            return min(max((ear.left - 0.09) / 0.21, 0.0), 1.0)
        }()
        let rightOpenness: Double = {
            if let bs = blendshapes {
                return min(max(1.0 - bs.eyeBlinkRight, 0.0), 1.0)
            }
            return min(max((ear.right - 0.09) / 0.21, 0.0), 1.0)
        }()

        let euler = smoothedPose.eulerAngles
        let poseInRange = abs(euler.yaw.value) <= 35.0
            && abs(euler.pitch.value) <= 25.0
            && smoothedPose.distance.value >= 300.0
            && smoothedPose.distance.value <= 1100.0

        // Stage 6: Apply Personal Calibration (Layer A + Layer B + Implicit Bias) & Multi-Display Binocular Fusion
        let leftEyeObs: EyeObservation?
        let rightEyeObs: EyeObservation?
        let activeResolver: ScreenResolver
        let activePrimaryExtrinsics: ScreenExtrinsics

        if let profile {
            // Note: PersonalCalibrator.apply multiplies raw origins by profile.faceScale,
            // so pass unscaled (scale=1.0) eyeball origins when invoking apply() to avoid double-scaling.
            let unscaledCenters = CanonicalFaceMesh.eyeballCentersCCS(headPose: smoothedPose, scale: 1.0)
            let rawInput = RawGazeInput(
                headPose: smoothedPose,
                leftEyeOriginCCS: leftOpticalDir != nil ? unscaledCenters.left : nil,
                leftRawDirectionCCS: leftOpticalDir,
                leftConfidence: leftOpenness,
                rightEyeOriginCCS: rightOpticalDir != nil ? unscaledCenters.right : nil,
                rightRawDirectionCCS: rightOpticalDir,
                rightConfidence: rightOpenness,
                normalizedPitch: normPitch,
                normalizedYaw: normYaw,
                baseExtrinsics: primaryBaseExtrinsics
            )
            let calibrated = PersonalCalibrator.apply(profile: profile, to: rawInput)
            activeResolver = resolverCal
            activePrimaryExtrinsics = calibrated.refinedExtrinsics

            leftEyeObs = calibrated.leftRay.map { ray in
                EyeObservation(
                    ray: GazeRay(origin: ray.origin, direction: ray.direction, sigma: leftSigma),
                    openness: leftOpenness,
                    irisDiameterPixels: leftIrisEllipse?.majorDiameter,
                    isValid: true
                )
            }
            rightEyeObs = calibrated.rightRay.map { ray in
                EyeObservation(
                    ray: GazeRay(origin: ray.origin, direction: ray.direction, sigma: rightSigma),
                    openness: rightOpenness,
                    irisDiameterPixels: rightIrisEllipse?.majorDiameter,
                    isValid: true
                )
            }
        } else {
            // Zero-calibration mode: apply optional implicit click bias adapter if active
            let implicitBias = lock.withLock { (yaw: implicitBiasAdapter.biasYaw.value, pitch: implicitBiasAdapter.biasPitch.value) }
            let headR = simd_matrix3x3(smoothedPose.rotation)
            let hasBias = cfg.enableImplicitClickCalibration && (abs(implicitBias.yaw) > 1e-9 || abs(implicitBias.pitch) > 1e-9)

            activeResolver = resolverBase
            activePrimaryExtrinsics = primaryBaseExtrinsics

            leftEyeObs = leftOpticalDir.map { rawDir in
                let dir = hasBias
                    ? PersonalCalibrator.applyKappaInHCS(
                        directionCCS: rawDir,
                        headRotation: headR,
                        kappaYaw: implicitBias.yaw,
                        kappaPitch: implicitBias.pitch
                    )
                    : rawDir
                return EyeObservation(
                    ray: GazeRay(origin: eyeCenters.left, direction: dir, sigma: leftSigma),
                    openness: leftOpenness,
                    irisDiameterPixels: leftIrisEllipse?.majorDiameter,
                    isValid: true
                )
            }
            rightEyeObs = rightOpticalDir.map { rawDir in
                let dir = hasBias
                    ? PersonalCalibrator.applyKappaInHCS(
                        directionCCS: rawDir,
                        headRotation: headR,
                        kappaYaw: implicitBias.yaw,
                        kappaPitch: implicitBias.pitch
                    )
                    : rawDir
                return EyeObservation(
                    ray: GazeRay(origin: eyeCenters.right, direction: dir, sigma: rightSigma),
                    openness: rightOpenness,
                    irisDiameterPixels: rightIrisEllipse?.majorDiameter,
                    isValid: true
                )
            }
        }

        let fusionResult = binocularFusion.fuse(
            left: leftEyeObs,
            right: rightEyeObs,
            resolver: activeResolver,
            headYaw: euler.yaw
        )

        let rawTrackingState: TrackingState = {
            guard let fusionResult else { return .lowConfidence }
            return fusionResult.isInsideBounds ? .tracking : .offScreen
        }()

        let neuralConf = neuralPrediction?.confidence ?? 0.72
        let disparityPenalty = (fusionResult?.hasHighDisparity == true) ? 0.65 : 1.0
        let rawConfidence = min(max(lmResult.presenceScore * neuralConf * disparityPenalty, 0.0), 1.0)

        let quality = FrameQuality(
            landmarkScore: lmResult.presenceScore,
            sharpness: frameQuality.sharpness,
            brightness: frameQuality.brightness,
            poseInRange: poseInRange,
            isCalibrated: profile != nil,
            binocularDisparity: fusionResult?.disparity
        )

        let rawSample = GazeSample(
            timestamp: timestamp,
            sequence: seq,
            state: rawTrackingState,
            pointOfRegard: fusionResult?.pointOfRegard,
            gaze: fusionResult?.fusedRay,
            leftEye: leftEyeObs,
            rightEye: rightEyeObs,
            head: smoothedPose,
            event: nil,
            confidence: rawConfidence,
            quality: quality
        )

        let blinkInput = BlinkInput(
            timestamp: timestamp,
            leftEAR: ear.left,
            rightEAR: ear.right,
            leftBlendshape: blendshapes?.eyeBlinkLeft,
            rightBlendshape: blendshapes?.eyeBlinkRight,
            leftOpenness: leftOpenness,
            rightOpenness: rightOpenness
        )

        // Stage 7: Filter, Predictor Ingest, Calibration Collection, Gesture Engine & Recording
        let totalLatencyMs = totalTimer.elapsed.milliseconds
        let (filteredOutput, gestureStep, mediaKeysToSend, recordedTarget, recorderRef, previewCallback, calibrationToFinalize):
            (
                FilteredGazeOutput,
                GestureStepResult,
                [MediaKey],
                SessionTarget?,
                SessionRecorder?,
                (@Sendable (CGImage, [SIMD2<Double>], GazeSample) -> Void)?,
                (samples: [PersonalCalibrationSample], display: DisplayGeometry, extrinsics: ScreenExtrinsics, preset: CalibrationPreset)?
            ) = lock.withLock {
            pipelineLatenciesMs.add(totalLatencyMs)
            latestStageTiming = timing
            latestLandmarks2D = rawLandmarks2D
            latestHeadEuler = (yaw: euler.yaw.value, pitch: euler.pitch.value, roll: euler.roll.value)
            latestHeadDistanceMM = smoothedPose.distance.value
            lastRawCalibratedRay = fusionResult?.fusedRay
            lastRawExtrinsics = activePrimaryExtrinsics

            let filtered = gazeFilterPipeline.process(rawSample, blinkInput: blinkInput)
            highRatePredictor.ingest(filtered)
            lastFilteredGazeSample = filtered.sample

            // Calibration sample collection (uses unscaled raw optical rays so calibration learns faceScale cleanly)
            var finalizePayload: (samples: [PersonalCalibrationSample], display: DisplayGeometry, extrinsics: ScreenExtrinsics, preset: CalibrationPreset)?
            var sessionTarget: SessionTarget?

            if var cal = calibrationSession, !cal.isValidating {
                let elapsed = max(0.0, (timestamp - cal.startMonotonic).value)
                let screenSizeMM = SIMD2<Double>(cal.display.physicalWidth.value, cal.display.physicalHeight.value)
                if let targetState = cal.plan.targetPosition(at: Seconds(elapsed), screenSizeMM: screenSizeMM) {
                    let globalTarget = cal.display.globalPoint(fromScreenMillimeters: targetState.positionMM)
                    sessionTarget = SessionTarget(
                        displayID: cal.display.displayID,
                        millimeters: targetState.positionMM,
                        points: SIMD2<Double>(Double(globalTarget.x), Double(globalTarget.y)),
                        groupID: targetState.targetGroupID,
                        label: targetState.phase.rawValue
                    )

                    let isStableEye = !targetState.isSettling
                        && filtered.blink.policy == .passThrough
                        && filtered.classification.event.type != .saccade
                        && lmResult.presenceScore >= 0.60
                        && leftOpenness > 0.35
                        && rightOpenness > 0.35

                    if isStableEye, let lDir = leftOpticalDir, let rDir = rightOpticalDir {
                        let unscaledCenters = CanonicalFaceMesh.eyeballCentersCCS(headPose: smoothedPose, scale: 1.0)
                        let calSample = PersonalCalibrationSample(
                            timestamp: timestamp,
                            targetDisplayID: cal.display.displayID,
                            targetMillimeters: targetState.positionMM,
                            targetGroupID: targetState.targetGroupID,
                            phase: targetState.phase,
                            headPose: smoothedPose,
                            leftEyeOriginCCS: unscaledCenters.left,
                            rightEyeOriginCCS: unscaledCenters.right,
                            leftRawDirectionCCS: lDir,
                            rightRawDirectionCCS: rDir,
                            normalizedPitch: normPitch,
                            normalizedYaw: normYaw,
                            irisDiameterPixels: irisDiameterPx,
                            confidence: rawConfidence
                        )
                        cal.samples.append(calSample)
                        cal.coverage.record(calSample, screenSizeMM: screenSizeMM)
                    }

                    cal.liveState = CalibrationLiveState(
                        isActive: true,
                        preset: cal.plan.preset,
                        phase: targetState.phase,
                        elapsedSeconds: elapsed,
                        totalSeconds: cal.plan.totalDuration.value,
                        progress: targetState.progress,
                        targetPointNormalized: targetState.normalizedPosition,
                        targetScreenMM: targetState.positionMM,
                        instructionText: targetState.guidanceText,
                        collectedSamples: cal.samples.count,
                        coverageFraction: cal.coverage.overallCoverage,
                        isValidating: false,
                        lastReport: lastCalibrationReport,
                        isSettling: targetState.isSettling,
                        isPhaseBriefing: targetState.isPhaseBriefing,
                        pauseRemainingSeconds: targetState.pauseRemainingSeconds,
                        stepIndex: targetState.stepIndex,
                        stepCount: targetState.stepCount,
                        desiredHeadYawDegrees: targetState.desiredHeadYawDegrees,
                        desiredHeadPitchDegrees: targetState.desiredHeadPitchDegrees,
                        desiredDistanceMM: targetState.desiredDistanceMM,
                        targetGlobalPoint: globalTarget,
                        errorMessage: nil
                    )
                    calibrationSession = cal
                } else {
                    cal.isValidating = true
                    cal.liveState.progress = 1.0
                    cal.liveState.elapsedSeconds = cal.plan.totalDuration.value
                    cal.liveState.isValidating = true
                    cal.liveState.instructionText = "Computing & validating personal calibration model…"
                    calibrationSession = cal
                    finalizePayload = (cal.samples, cal.display, cal.baseExtrinsics, cal.plan.preset)
                }
            }

            // Gesture engine step (suppressed while actively calibrating to prevent accidental clicks).
            // Fuse MediaPipe eyeBlink blendshape with pure EAR closure derived from BlinkDetector's
            // adaptive open-eye baseline (avoiding double-weighting blendshape inside BlinkDetector),
            // so intentional long blinks and winks cleanly reach threshold even with glasses or downward gaze.
            let earLeftClosure = Self.earClosure(ear: ear.left, baseline: filtered.blink.baselineLeftEAR)
            let earRightClosure = Self.earClosure(ear: ear.right, baseline: filtered.blink.baselineRightEAR)
            let fusedLeftBlink: Double = {
                if let bs = blendshapes?.eyeBlinkLeft {
                    return min(1.0, max(bs, 0.50 * bs + 0.50 * earLeftClosure))
                }
                return filtered.blink.leftClosure
            }()
            let fusedRightBlink: Double = {
                if let bs = blendshapes?.eyeBlinkRight {
                    return min(1.0, max(bs, 0.50 * bs + 0.50 * earRightClosure))
                }
                return filtered.blink.rightClosure
            }()

            let gInput = GestureInput(
                timestamp: timestamp,
                leftBlink: fusedLeftBlink,
                rightBlink: fusedRightBlink,
                leftSquint: blendshapes?.eyeSquintLeft ?? 0,
                rightSquint: blendshapes?.eyeSquintRight ?? 0,
                browInnerUp: blendshapes?.browInnerUp ?? 0,
                browOuterUpLeft: blendshapes?.browOuterUpLeft ?? 0,
                browOuterUpRight: blendshapes?.browOuterUpRight ?? 0,
                jawOpen: blendshapes?.jawOpen ?? 0,
                mouthSmileLeft: blendshapes?.mouthSmileLeft ?? 0,
                mouthSmileRight: blendshapes?.mouthSmileRight ?? 0,
                headPose: smoothedPose,
                gazeValid: filtered.sample.state == .tracking && calibrationSession == nil,
                eyeMovement: filtered.sample.event?.type ?? .unknown
            )

            let gResult: GestureStepResult
            if calibrationSession != nil {
                gResult = GestureStepResult(
                    events: [],
                    armingFeedback: nil,
                    isArmed: false,
                    armRemainingSeconds: 0,
                    activeMode: gestureEngine.mode,
                    normalizedLevels: GestureFeatureLevels(
                        leftBlink: gInput.leftBlink,
                        rightBlink: gInput.rightBlink,
                        bilateralBlink: 0.5 * (gInput.leftBlink + gInput.rightBlink),
                        winkAsymmetry: gInput.leftBlink - gInput.rightBlink,
                        browRaise: gInput.browInnerUp,
                        jawOpen: gInput.jawOpen,
                        mouthSmile: max(gInput.mouthSmileLeft, gInput.mouthSmileRight),
                        headRollDegrees: euler.roll.value,
                        headPitchDegrees: euler.pitch.value,
                        headYawDegrees: euler.yaw.value,
                        headAngularSpeedDegPerSec: 0,
                        isInhibited: true,
                        inhibitionReason: .modeOff,
                        baselineLeftBlink: 0,
                        baselineRightBlink: 0,
                        baselineBrow: 0
                    )
                )
            } else {
                gResult = gestureEngine.step(gInput)
            }
            latestGestureResult = gResult
            if !gResult.events.isEmpty {
                pendingGestureEvents.append(contentsOf: gResult.events)
            }

            // Execute confirmed gesture actions & collect external media keys to dispatch outside lock
            var queuedMediaKeys: [MediaKey] = []
            for event in gResult.events {
                if let key = executeConfirmedGestureLocked(event, sample: filtered.sample) {
                    queuedMediaKeys.append(key)
                }
            }

            // Check preview frame throttle (~16–18 Hz)
            var previewCb: (@Sendable (CGImage, [SIMD2<Double>], GazeSample) -> Void)?
            if let cb = _onPreviewFrame, (timestamp.value - lastPreviewEmitTime) >= 0.055 {
                lastPreviewEmitTime = timestamp.value
                previewCb = cb
            }

            return (filtered, gResult, queuedMediaKeys, sessionTarget, sessionRecorder, previewCb, finalizePayload)
        }

        // Dispatch media & volume commands OUTSIDE `lock` (exact same path as manual studio buttons!)
        for key in mediaKeysToSend {
            _ = mediaKeySender.send(key)
        }

        // Publish confirmed gestures to IPC outside lock
        for event in gestureStep.events {
            let msg = GestureEventMessage(
                timestamp: event.timestamp.value,
                type: "\(event.kind.rawValue):\(String(describing: event.action))",
                confidence: event.confidence,
                displayID: filteredOutput.sample.pointOfRegard?.displayID,
                xPt: filteredOutput.sample.pointOfRegard?.pointsX.value,
                yPt: filteredOutput.sample.pointOfRegard?.pointsY.value,
                metadata: ["mode": event.mode.rawValue]
            )
            ipcServer.publish(gesture: msg)
        }

        // Append to .fvs session recorder outside lock
        if let recorderRef {
            let record = SessionRecord(
                timestamp: timestamp,
                sequence: seq,
                sample: filteredOutput.sample,
                target: recordedTarget,
                landmarks2D: rawLandmarks2D,
                blendshapes: blendshapes?.asDictionary,
                normalizedPitch: normPitch,
                normalizedYaw: normYaw
            )
            try? recorderRef.append(record)
        }

        // Dispatch throttled diagnostics preview image (CGImage is Sendable)
        if let previewCallback {
            let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
            if let cgImage = ciContext.createCGImage(ciImage, from: ciImage.extent) {
                let sampleCopy = filteredOutput.sample
                previewQueue.async {
                    previewCallback(cgImage, rawLandmarks2D, sampleCopy)
                }
            }
        }

        // Kick off async personal calibration fit when plan finishes
        if let payload = calibrationToFinalize {
            runAsyncCalibrationFit(
                samples: payload.samples,
                display: payload.display,
                baseExtrinsics: payload.extrinsics,
                preset: payload.preset
            )
        }

        _ = lidAngleDeg
        return filteredOutput.sample
    }

    private func handleNoFaceFrame(
        pixelBuffer: CVPixelBuffer,
        timestamp: Seconds,
        sequence: UInt64,
        timing: StageTiming,
        frameQuality: FrameQualityEvaluator.Result,
        totalTimer: StageTimer
    ) -> GazeSample {
        let noFace = GazeSample(
            timestamp: timestamp,
            sequence: sequence,
            state: .noFace,
            confidence: 0,
            quality: FrameQuality(
                landmarkScore: 0,
                sharpness: frameQuality.sharpness,
                brightness: frameQuality.brightness,
                poseInRange: false,
                isCalibrated: activeProfile != nil
            )
        )

        let (filteredSample, previewCb, recorderRef):
            (GazeSample, (@Sendable (CGImage, [SIMD2<Double>], GazeSample) -> Void)?, SessionRecorder?) = lock.withLock {
            headPoseESKF.reset()
            irisScaleEstimator.reset()
            lastRawHeadPose = nil
            pipelineLatenciesMs.add(totalTimer.elapsed.milliseconds)
            latestStageTiming = timing
            latestLandmarks2D = []
            latestHeadEuler = nil
            latestHeadDistanceMM = nil

            let filtered = gazeFilterPipeline.process(noFace)
            highRatePredictor.ingest(filtered)
            lastFilteredGazeSample = filtered.sample

            var cb: (@Sendable (CGImage, [SIMD2<Double>], GazeSample) -> Void)?
            if let existing = _onPreviewFrame, (timestamp.value - lastPreviewEmitTime) >= 0.055 {
                lastPreviewEmitTime = timestamp.value
                cb = existing
            }
            return (filtered.sample, cb, sessionRecorder)
        }

        if let recorderRef {
            try? recorderRef.append(SessionRecord(timestamp: timestamp, sequence: sequence, sample: filteredSample))
        }

        if let previewCb {
            let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
            if let cgImage = ciContext.createCGImage(ciImage, from: ciImage.extent) {
                previewQueue.async {
                    previewCb(cgImage, [], filteredSample)
                }
            }
        }

        return filteredSample
    }

    // MARK: - 60–120 Hz High-Rate Prediction & Telemetry Loop

    private func startOutputTimer() {
        stopOutputTimer()
        let rateHz = lock.withLock { min(max(_configuration.outputRefreshRateHz, 30.0), 120.0) }
        let intervalNs = UInt64((1_000_000_000.0 / rateHz).rounded())

        let timer = DispatchSource.makeTimerSource(flags: .strict, queue: outputQueue)
        timer.schedule(deadline: .now(), repeating: .nanoseconds(Int(intervalNs)), leeway: .milliseconds(1))
        timer.setEventHandler { [weak self] in
            self?.tickHighRateOutput()
        }
        lock.withLock { outputTimer = timer }
        timer.resume()
    }

    private func stopOutputTimer() {
        let timer = lock.withLock { () -> DispatchSourceTimer? in
            let t = outputTimer
            outputTimer = nil
            return t
        }
        timer?.cancel()
    }

    private func tickHighRateOutput() {
        let nowVal = monotonicSeconds()
        let now = Seconds(nowVal)

        let (telemetry, predicted, shouldPublishDiag, telemetryCb, calibrationToFinalize):
            (
                EngineTelemetry,
                GazeSample,
                Bool,
                (@Sendable (EngineTelemetry) -> Void)?,
                (samples: [PersonalCalibrationSample], display: DisplayGeometry, extrinsics: ScreenExtrinsics, preset: CalibrationPreset)?
            ) = lock.withLock {
            if let prevOut = lastOutputTickTime {
                let dt = nowVal - prevOut
                if dt > 0.0005 && dt < 1.0 {
                    outputIntervals.add(dt)
                }
            }
            lastOutputTickTime = nowVal

            // Smoothly update calibration target dot at 60–120 Hz (critical for Lissajous pursuit on 30 Hz cams)
            var finalizePayload: (samples: [PersonalCalibrationSample], display: DisplayGeometry, extrinsics: ScreenExtrinsics, preset: CalibrationPreset)?
            if var cal = calibrationSession, !cal.isValidating {
                let elapsed = max(0.0, (now - cal.startMonotonic).value)
                let screenSizeMM = SIMD2<Double>(cal.display.physicalWidth.value, cal.display.physicalHeight.value)
                if let targetState = cal.plan.targetPosition(at: Seconds(elapsed), screenSizeMM: screenSizeMM) {
                    let globalTarget = cal.display.globalPoint(fromScreenMillimeters: targetState.positionMM)
                    cal.liveState.phase = targetState.phase
                    cal.liveState.elapsedSeconds = elapsed
                    cal.liveState.progress = targetState.progress
                    cal.liveState.targetPointNormalized = targetState.normalizedPosition
                    cal.liveState.targetScreenMM = targetState.positionMM
                    cal.liveState.instructionText = targetState.guidanceText
                    cal.liveState.isSettling = targetState.isSettling
                    cal.liveState.isPhaseBriefing = targetState.isPhaseBriefing
                    cal.liveState.pauseRemainingSeconds = targetState.pauseRemainingSeconds
                    cal.liveState.stepIndex = targetState.stepIndex
                    cal.liveState.stepCount = targetState.stepCount
                    cal.liveState.desiredHeadYawDegrees = targetState.desiredHeadYawDegrees
                    cal.liveState.desiredHeadPitchDegrees = targetState.desiredHeadPitchDegrees
                    cal.liveState.desiredDistanceMM = targetState.desiredDistanceMM
                    cal.liveState.targetGlobalPoint = globalTarget
                    calibrationSession = cal
                } else {
                    cal.isValidating = true
                    cal.liveState.progress = 1.0
                    cal.liveState.elapsedSeconds = cal.plan.totalDuration.value
                    cal.liveState.isValidating = true
                    cal.liveState.instructionText = "Computing & validating personal calibration model…"
                    calibrationSession = cal
                    finalizePayload = (cal.samples, cal.display, cal.baseExtrinsics, cal.plan.preset)
                }
            }

            let pred = highRatePredictor.sample(at: now) ?? lastFilteredGazeSample
            lastPredictedGazeSample = pred

            // Cursor control runs at full 60–120 Hz output rate (disabled during active calibration)
            if calibrationSession == nil {
                latestCursorResult = cursorController.process(pred)
            }

            let camFPS = frameSource?.statistics.effectiveFrameRate.value ?? 0
            let pipeMed = pipelineIntervals.isEmpty ? 0 : pipelineIntervals.median
            let pipeFPS = pipeMed > 1e-6 ? (1.0 / pipeMed) : 0
            let outMed = outputIntervals.isEmpty ? 0 : outputIntervals.median
            let outFPS = outMed > 1e-6 ? (1.0 / outMed) : 0
            let latMs = pipelineLatenciesMs.isEmpty ? 0 : pipelineLatenciesMs.median

            let calState: CalibrationLiveState? = calibrationSession?.liveState ?? lastCalibrationReport.map { report in
                CalibrationLiveState(
                    isActive: false,
                    preset: .standard,
                    phase: .anchor,
                    elapsedSeconds: 0,
                    totalSeconds: 0,
                    progress: 1.0,
                    targetPointNormalized: SIMD2(0.5, 0.5),
                    targetScreenMM: .zero,
                    instructionText: "Calibrated (\(String(format: "%.2f°", report.medianErrorDegrees.value)))",
                    collectedSamples: report.totalSampleCount,
                    coverageFraction: 1.0,
                    isValidating: false,
                    lastReport: report
                )
            }

            let publishedGestureResult: GestureStepResult? = {
                guard let latest = latestGestureResult else { return nil }
                guard !pendingGestureEvents.isEmpty else { return latest }
                let mergedEvents = pendingGestureEvents
                pendingGestureEvents.removeAll(keepingCapacity: true)
                return GestureStepResult(
                    events: mergedEvents,
                    armingFeedback: latest.armingFeedback,
                    isArmed: latest.isArmed,
                    armRemainingSeconds: latest.armRemainingSeconds,
                    activeMode: latest.activeMode,
                    normalizedLevels: latest.normalizedLevels
                )
            }()

            let snapshot = EngineTelemetry(
                state: _state,
                timestamp: now,
                cameraFPS: camFPS,
                pipelineFPS: pipeFPS,
                outputFPS: outFPS,
                pipelineLatencyMs: latMs,
                stageTimings: latestStageTiming,
                gazeSample: lastFilteredGazeSample,
                predictedSample: pred,
                landmarks2D: latestLandmarks2D,
                headEulerDegrees: latestHeadEuler,
                headDistanceMM: latestHeadDistanceMM,
                lidAngleDegrees: cachedLidAngleDeg,
                videoEffects: latestVideoEffects,
                activeCameraName: activeCameraName,
                activeCameraFormat: activeCameraFormat,
                activeModelName: computeActiveModelNameLocked(),
                isCalibrated: activeProfileData != nil,
                calibrationAccuracyDeg: activeProfileData?.validation.medianErrorDegrees.value,
                gestureResult: publishedGestureResult,
                cursorResult: latestCursorResult,
                lastToast: latestToast,
                calibration: calState
            )
            latestTelemetrySnapshot = snapshot

            let publishDiag = (nowVal - lastDiagnosticsPublishTime) >= 1.0
            if publishDiag {
                lastDiagnosticsPublishTime = nowVal
            }
            return (snapshot, pred, publishDiag, _onTelemetry, finalizePayload)
        }

        if ipcServerRunning {
            ipcServer.publish(sample: predicted)
            if shouldPublishDiag {
                ipcServer.publish(diagnostics: makeDiagnosticsMessage())
            }
        }

        telemetryCb?(telemetry)

        if let payload = calibrationToFinalize {
            runAsyncCalibrationFit(
                samples: payload.samples,
                display: payload.display,
                baseExtrinsics: payload.extrinsics,
                preset: payload.preset
            )
        }
    }

    // MARK: - Live Calibration Lifecycle

    /// Begins guided prop-free personal calibration using the selected preset (`quick`, `standard`, or `precision`).
    public func startCalibration(preset: CalibrationPreset) {
        let plan = CalibrationPlan(preset: preset)
        let now = Seconds(monotonicSeconds())

        let started: Bool = lock.withLock {
            guard let display = displays.first(where: \.isMain) ?? displays.first else {
                return false
            }
            let baseExt = baseExtrinsicsByDisplayID[display.displayID]
                ?? DeviceOpticsCatalog.builtInScreenExtrinsics(for: display)
            let screenSizeMM = SIMD2<Double>(display.physicalWidth.value, display.physicalHeight.value)
            let initialTarget = plan.targetPosition(at: .zero, screenSizeMM: screenSizeMM)
            let normPos = initialTarget?.normalizedPosition ?? SIMD2(0.5, 0.5)
            let posMM = initialTarget?.positionMM ?? (normPos * screenSizeMM)
            let globalPt = display.globalPoint(fromScreenMillimeters: posMM)

            let liveState = CalibrationLiveState(
                isActive: true,
                preset: preset,
                phase: initialTarget?.phase ?? .anchor,
                elapsedSeconds: 0,
                totalSeconds: plan.totalDuration.value,
                progress: 0,
                targetPointNormalized: normPos,
                targetScreenMM: posMM,
                instructionText: initialTarget?.guidanceText ?? "Look naturally at the dot",
                collectedSamples: 0,
                coverageFraction: 0,
                isValidating: false,
                lastReport: lastCalibrationReport,
                isSettling: true,
                isPhaseBriefing: initialTarget?.isPhaseBriefing ?? true,
                pauseRemainingSeconds: initialTarget?.pauseRemainingSeconds ?? plan.phaseBriefingDuration.value,
                stepIndex: initialTarget?.stepIndex ?? 0,
                stepCount: initialTarget?.stepCount ?? plan.anchorPointsNormalized.count,
                desiredHeadYawDegrees: initialTarget?.desiredHeadYawDegrees,
                desiredHeadPitchDegrees: initialTarget?.desiredHeadPitchDegrees,
                desiredDistanceMM: initialTarget?.desiredDistanceMM,
                targetGlobalPoint: globalPt,
                errorMessage: nil
            )

            calibrationSession = ActiveCalibrationSession(
                plan: plan,
                startMonotonic: now,
                display: display,
                baseExtrinsics: baseExt,
                samples: [],
                coverage: CoverageMap(),
                isValidating: false,
                liveState: liveState
            )
            // Suspend cursor movement during calibration for safety.
            cursorController.setMode(.off)
            setToastLocked(text: "Calibration Started (\(preset.rawValue.capitalized))", symbol: "scope")
            return true
        }

        if started {
            transitionState(.calibrating)
            Log.calibration.info("Started live calibration preset=\(preset.rawValue, privacy: .public)")
        }
    }

    /// Cancels an in-progress personal calibration session and restores tracking.
    public func cancelCalibration() {
        let wasActive = lock.withLock { () -> Bool in
            guard calibrationSession != nil else { return false }
            calibrationSession = nil
            cursorController.setMode(_configuration.cursorMode.controlMode)
            setToastLocked(text: "Calibration Cancelled", symbol: "xmark.circle")
            return true
        }
        if wasActive {
            let nextState: EngineState = lock.withLock { frameSource != nil ? .running : .stopped }
            transitionState(nextState)
            Log.calibration.info("Calibration cancelled by user")
        }
    }

    private func runAsyncCalibrationFit(
        samples: [PersonalCalibrationSample],
        display: DisplayGeometry,
        baseExtrinsics: ScreenExtrinsics,
        preset: CalibrationPreset
    ) {
        let cameraID = lock.withLock { activeCameraUniqueID }
        let displayKey = OpticsStore.displayKey(
            name: display.name,
            widthMillimeters: display.physicalWidth.value,
            heightMillimeters: display.physicalHeight.value
        )
        let screenSizeMM = SIMD2<Double>(display.physicalWidth.value, display.physicalHeight.value)
        let displayScale = display.scale
        let store = profileStore

        Task.detached(priority: .userInitiated) { [weak self] in
            guard let self else { return }
            do {
                let profile = try PersonalCalibrator.calibrate(
                    samples: samples,
                    baseExtrinsics: baseExtrinsics,
                    displaySizeMM: screenSizeMM,
                    displayScale: displayScale,
                    cameraUniqueID: cameraID,
                    displayKey: displayKey,
                    profileName: "Personal (\(preset.rawValue.capitalized))"
                )
                try store.save(profile, samples: samples, setActive: true)

                let (completionCb, nextState) = self.lock.withLock { () -> ((@Sendable (Result<PersonalProfile, Error>) -> Void)?, EngineState) in
                    self.activeProfileData = profile
                    self.implicitBiasAdapter = ImplicitBiasAdapter(from: profile)
                    self.lastCalibrationReport = profile.validation
                    self.rebuildResolversOnlyLocked()
                    self.calibrationSession = nil
                    self.cursorController.setMode(self._configuration.cursorMode.controlMode)
                    let degText = String(format: "%.2f°", profile.validation.medianErrorDegrees.value)
                    self.setToastLocked(text: "Calibrated • \(degText) (\(profile.validation.verdict.rawValue))", symbol: "checkmark.seal.fill")
                    return (self._onCalibrationComplete, self.frameSource != nil ? .running : .stopped)
                }

                self.updateIPCSessionInfo()
                self.transitionState(nextState)
                completionCb?(.success(profile))
                Log.calibration.info("Personal calibration succeeded: median=\(profile.validation.medianErrorDegrees.value, format: .fixed(precision: 2))°")
            } catch {
                let (completionCb, nextState) = self.lock.withLock { () -> ((@Sendable (Result<PersonalProfile, Error>) -> Void)?, EngineState) in
                    self.calibrationSession = nil
                    self.cursorController.setMode(self._configuration.cursorMode.controlMode)
                    self.setToastLocked(text: "Calibration Failed: \(error.localizedDescription)", symbol: "exclamationmark.triangle.fill")
                    return (self._onCalibrationComplete, self.frameSource != nil ? .running : .stopped)
                }
                self.transitionState(nextState)
                completionCb?(.failure(error))
                Log.calibration.error("Personal calibration failed: \(error.localizedDescription, privacy: .public)")
            }
        }
    }

    // MARK: - Runtime Controls & Configuration

    /// Updates live engine configuration (gaze backend, refresh rate, cursor/gesture settings, IPC, etc.).
    public func updateConfiguration(_ newConfig: FoveaConfiguration) {
        let (rateChanged, ipcChanged, wasRunning): (Bool, Bool, Bool) = lock.withLock {
            let old = _configuration
            _configuration = newConfig

            visionEngine.preferredGazeModel = newConfig.gazeBackend.visionModelKind

            cursorController.config.magicTeleportThreshold = Points(newConfig.magicTeleportThresholdPoints)
            cursorController.config.mouseTakeoverCooldown = Seconds(newConfig.mouseTakeoverCooldownSeconds)
            cursorController.config.dwellClickEnabled = newConfig.enableDwellClick
            cursorController.config.dwell.initialDwellDuration = Seconds(newConfig.dwellDurationSeconds)
            if calibrationSession == nil && old.cursorMode != newConfig.cursorMode {
                cursorController.setMode(newConfig.cursorMode.controlMode)
            }

            if old.gestureMode != newConfig.gestureMode {
                gestureEngine.setMode(newConfig.gestureMode.engineMode)
            }
            if old.gestureStrictness != newConfig.gestureStrictness {
                gestureEngine.setStrictness(newConfig.gestureStrictness.engineStrictness)
            }

            let rateDelta = abs(old.outputRefreshRateHz - newConfig.outputRefreshRateHz) > 0.5
            let ipcDelta = old.enableLocalWebSocket != newConfig.enableLocalWebSocket || old.webSocketPort != newConfig.webSocketPort
            return (rateDelta, ipcDelta, outputTimer != nil)
        }

        if rateChanged && wasRunning {
            startOutputTimer()
        }
        if ipcChanged {
            Task { [weak self] in
                guard let self else { return }
                let wasIPC = self.lock.withLock { () -> Bool in
                    let running = self.ipcServerRunning
                    self.ipcServerRunning = false
                    return running
                }
                if wasIPC {
                    self.ipcServer.stop()
                }
                if newConfig.enableLocalWebSocket && self.state.isRunning {
                    await self.startIPCServerIfEnabled()
                }
            }
        }
        try? newConfig.save()
    }

    /// Switches gaze-assisted cursor control mode (`off`, `magic`, `absolute`, `hybrid`).
    public func setCursorMode(_ mode: CursorControlMode) {
        lock.withLock {
            _configuration.cursorMode = mode
            if calibrationSession == nil {
                cursorController.setMode(mode.controlMode)
            }
            let symbol = mode == .off ? "cursorarrow.slash" : "cursorarrow.motionlines"
            setToastLocked(text: "Cursor Mode: \(mode.rawValue.uppercased())", symbol: symbol)
        }
    }

    /// Switches facial & head gesture mode (`off`, `standard`, `music`, `accessibility`).
    public func setGestureMode(_ mode: GestureOperatingMode) {
        lock.withLock {
            _configuration.gestureMode = mode
            gestureEngine.setMode(mode.engineMode)
            let symbol = mode == .music ? "music.note" : (mode == .off ? "hand.raised.slash" : "eye")
            setToastLocked(text: "Gesture Mode: \(mode.rawValue.capitalized)", symbol: symbol)
        }
    }

    /// Adjusts anti-false-positive strictness (`balanced`, `strict`, `armedOnly`).
    public func setGestureStrictness(_ strictness: GestureStrictness) {
        lock.withLock {
            _configuration.gestureStrictness = strictness
            gestureEngine.setStrictness(strictness.engineStrictness)
            setToastLocked(text: "Gesture Strictness: \(strictness.rawValue)", symbol: "shield.lefthalf.filled")
        }
    }

    /// Emergency kill-switch (`⌃⌥⌘G` or programmatic): immediately disables cursor control and precision zoom.
    public func triggerKillSwitch() {
        lock.withLock {
            cursorController.triggerKillSwitch()
            _configuration.cursorMode = .off
            setToastLocked(text: "Kill-Switch: Cursor Control OFF", symbol: "hand.raised.fill")
        }
        Log.control.warning("FoveaEngine kill-switch triggered: cursor control disabled")
    }

    /// Toggles Music Control Mode on/off.
    public func toggleMusicMode() {
        lock.withLock {
            if gestureEngine.mode == .music {
                gestureEngine.setMode(.standard)
                _configuration.gestureMode = .standard
                setToastLocked(text: "Режим жестов «Музыка»: ВЫКЛ", symbol: "music.note")
            } else {
                gestureEngine.setMode(.music)
                _configuration.gestureMode = .music
                setToastLocked(text: "🎵 Режим жестов «Музыка»: ВКЛ", symbol: "music.note.list")
            }
        }
    }

    /// Opens the Armed Intention Window immediately (for `armedOnly` strictness or nod/shake actions).
    public func armGesturesNow() {
        let now = Seconds(monotonicSeconds())
        lock.withLock {
            gestureEngine.arm(at: now)
            setToastLocked(text: "Gestures Armed (3s)", symbol: "bolt.circle.fill")
        }
    }

    /// Clears the active personal calibration profile and reverts cleanly to zero-calibration geometry.
    public func resetPersonalProfile() {
        try? profileStore.setActiveProfile(id: nil)
        lock.withLock {
            activeProfileData = nil
            lastCalibrationReport = nil
            implicitBiasAdapter.reset()
            estimatedIrisFaceScale = 1.0
            rebuildResolversOnlyLocked()
            setToastLocked(text: "Personal Calibration Reset", symbol: "arrow.counterclockwise")
        }
        updateIPCSessionInfo()
        Log.calibration.info("Active personal profile cleared; reverted to zero-calibration mode")
    }

    /// Feeds an intentional physical mouse click (AppKit global points) into ``ImplicitBiasAdapter``
    /// to quietly eliminate long-term posture/lid-angle drift during fixations.
    @discardableResult
    public func observeImplicitClick(atGlobalPoint point: CGPoint) -> Bool {
        var profileToPersist: PersonalProfile?
        let accepted: Bool = lock.withLock {
            guard _configuration.enableImplicitClickCalibration,
                  calibrationSession == nil,
                  lastFilteredGazeSample.state == .tracking,
                  lastFilteredGazeSample.event?.type == .fixation,
                  let ray = lastRawCalibratedRay,
                  let head = lastFilteredGazeSample.head,
                  let display = displays.first(where: { $0.frameInPoints.contains(point) }) else {
                return false
            }
            let scale = display.scale
            let mmX = (Double(point.x) - Double(display.frameInPoints.minX)) / scale.pointsPerMillimeterX
            let mmY = (Double(display.frameInPoints.maxY) - Double(point.y)) / scale.pointsPerMillimeterY
            let baseExt = baseExtrinsicsByDisplayID[display.displayID]
                ?? DeviceOpticsCatalog.builtInScreenExtrinsics(for: display)
            let effExt = activeProfileData?.refinedExtrinsics(from: baseExt) ?? baseExt

            let ok = implicitBiasAdapter.observe(
                predictedRay: ray,
                headPose: head,
                clickPointMM: SIMD2<Double>(mmX, mmY),
                extrinsics: effExt
            )
            if ok, var prof = activeProfileData {
                implicitBiasAdapter.apply(to: &prof)
                activeProfileData = prof
                implicitPersistCounter += 1
                if implicitPersistCounter >= 10 {
                    implicitPersistCounter = 0
                    profileToPersist = prof
                }
            }
            return ok
        }
        if let profileToPersist {
            try? profileStore.save(profileToPersist, samples: nil, setActive: true)
        }
        return accepted
    }

    // MARK: - Session Recording (.fvs)

    /// Begins streaming all processed frames and telemetry to a `.fvs` JSON-lines session file.
    public func startRecording(to url: URL, protocolName: String = "live") throws {
        let header: SessionHeader = lock.withLock {
            let primary = displays.first(where: \.isMain) ?? displays.first
            let baseExt = primary.flatMap { baseExtrinsicsByDisplayID[$0.displayID] }
            let effExt = baseExt.map { activeProfileData?.refinedExtrinsics(from: $0) ?? $0 }
            let camController = frameSource as? CaptureController
            return SessionHeader.make(
                protocolName: protocolName,
                camera: camController?.deviceInfo,
                format: camController?.selectedFormat,
                display: primary,
                extrinsics: effExt,
                metadata: [
                    "model": computeActiveModelNameLocked(),
                    "hardware": hardwareModel ?? "unknown"
                ]
            )
        }
        let recorder = try SessionRecorder(url: url, header: header)
        let previous = lock.withLock { () -> SessionRecorder? in
            let prev = sessionRecorder
            sessionRecorder = recorder
            setToastLocked(text: "Recording Started", symbol: "record.circle.fill")
            return prev
        }
        try? previous?.close()
        Log.capture.info("Session recording started: \(url.path, privacy: .public)")
    }

    /// Flushes and closes the active `.fvs` session recorder.
    public func stopRecording() {
        let recorder = lock.withLock { () -> SessionRecorder? in
            let r = sessionRecorder
            sessionRecorder = nil
            if r != nil {
                setToastLocked(text: "Recording Saved", symbol: "stop.circle.fill")
            }
            return r
        }
        try? recorder?.close()
    }

    // MARK: - Private Helpers

    private func transitionState(_ newState: EngineState) {
        let cb: (@Sendable (EngineState) -> Void)? = lock.withLock {
            guard _state != newState else { return nil }
            _state = newState
            latestTelemetrySnapshot.state = newState
            return _onStateChange
        }
        cb?(newState)
    }

    private func resetFiltersLocked() {
        headPoseESKF.reset()
        irisScaleEstimator.reset()
        gazeFilterPipeline.reset(resetBaselines: false)
        highRatePredictor.reset()
        gestureEngine.reset(resetBaselines: false)
        pendingGestureEvents.removeAll(keepingCapacity: true)
        visionEngine.resetTracking()
        lastRawHeadPose = nil
        lastRawTimestamp = nil
        lastFrameTimestamp = nil
        lastOutputTickTime = nil
        pipelineIntervals = RollingStats(window: 90)
        pipelineLatenciesMs = RollingStats(window: 90)
        outputIntervals = RollingStats(window: 120)
    }

    private func fuseOpticalDirection(
        neuralDir: SIMD3<Double>?,
        neuralSigma: Degrees?,
        geometricRay: GazeRay?,
        enableFusion: Bool
    ) -> (direction: SIMD3<Double>?, sigma: Degrees) {
        switch (neuralDir, geometricRay) {
        case let (nDir?, gRay?) where enableFusion:
            let sN = max(neuralSigma?.value ?? 2.0, 0.5)
            let sG = max(gRay.sigma.value, 1.5)
            let cosAngle = simd_clamp(simd_dot(nDir, gRay.direction), -1.0, 1.0)
            let angularDiffDeg = Radians(acos(cosAngle)).degrees.value
            if angularDiffDeg <= 14.0 {
                // Inverse-variance blend giving primary weight to GazeNet while stabilizing with 3D iris geometry.
                let wN = 1.0 / (sN * sN)
                let wG = 0.35 / (sG * sG)
                let fused = simd_normalize(nDir * wN + gRay.direction * wG)
                let fusedSigma = Degrees(max(0.5, (1.0 / (wN + wG)).squareRoot()))
                return (fused, fusedSigma)
            }
            return (nDir, Degrees(sN))

        case let (nDir?, _):
            return (nDir, Degrees(max(neuralSigma?.value ?? 2.0, 0.5)))

        case let (nil, gRay?):
            return (gRay.direction, gRay.sigma)

        case (nil, nil):
            return (nil, Degrees(10.0))
        }
    }

    /// Pure EAR-derived closure in `[0, 1]` relative to `BlinkDetector`'s adaptive open-eye baseline.
    private static func earClosure(ear: Double, baseline: Double) -> Double {
        let openRef = max(baseline, 0.16)
        let closedRef = openRef * 0.30
        let span = max(openRef - closedRef, 0.05)
        return min(max((openRef - ear) / span, 0.0), 1.0)
    }

    private func executeConfirmedGestureLocked(_ event: GestureEvent, sample: GazeSample) -> MediaKey? {
        _ = sample
        switch event.action {
        case .toggleMusicMode:
            _configuration.gestureMode = gestureEngine.mode.configMode
            let isMusic = gestureEngine.mode == .music
            setToastLocked(
                text: isMusic ? "🎵 Режим жестов «Музыка»: ВКЛ" : "Режим жестов «Музыка»: ВЫКЛ",
                symbol: isMusic ? "music.note.list" : "music.note"
            )
            return nil
        case .toggleArmWindow:
            setToastLocked(text: "⚡ Окно жестов взведено (3 с)", symbol: "bolt.circle.fill")
            return nil
        case .mediaPlayPause:
            setToastLocked(text: "🎵 Пауза / Воспроизведение", symbol: "playpause.fill")
            return .playPause
        case .mediaNextTrack:
            setToastLocked(text: "🎵 Следующий трек", symbol: "forward.end.fill")
            return .nextTrack
        case .mediaPreviousTrack:
            setToastLocked(text: "🎵 Предыдущий трек", symbol: "backward.end.fill")
            return .previousTrack
        case .mediaVolumeUp:
            setToastLocked(text: "🔊 Громкость +", symbol: "speaker.wave.3.fill")
            return .volumeUp
        case .mediaVolumeDown:
            setToastLocked(text: "🔉 Громкость −", symbol: "speaker.wave.1.fill")
            return .volumeDown
        case .none:
            return nil
        default:
            _ = cursorController.executeGestureAction(event.action, mediaKeys: nil)
            let (label, symbol) = Self.toastDescription(for: event.action)
            setToastLocked(text: label, symbol: symbol)
            return nil
        }
    }

    private static func toastDescription(for action: GestureAction) -> (String, String) {
        switch action {
        case .leftClick: return ("Левый клик", "cursorarrow.click")
        case .rightClick: return ("Правый клик", "cursorarrow.click.2")
        case .doubleClick: return ("Двойной клик", "cursorarrow.click.badge.clock")
        case .togglePrecisionZoom: return ("Точный зум ×4", "magnifyingglass.circle.fill")
        case .mediaPlayPause: return ("🎵 Пауза / Воспроизведение", "playpause.fill")
        case .mediaNextTrack: return ("🎵 Следующий трек", "forward.end.fill")
        case .mediaPreviousTrack: return ("🎵 Предыдущий трек", "backward.end.fill")
        case .mediaVolumeUp: return ("🔊 Громкость +", "speaker.wave.3.fill")
        case .mediaVolumeDown: return ("🔉 Громкость −", "speaker.wave.1.fill")
        case .toggleMusicMode: return ("🎵 Режим жестов «Музыка»", "music.note")
        case .toggleArmWindow: return ("⚡ Окно жестов взведено", "bolt.circle.fill")
        case .scrollUp: return ("Прокрутка вверх", "arrow.up.circle")
        case .scrollDown: return ("Прокрутка вниз", "arrow.down.circle")
        case .missionControl: return ("Mission Control", "rectangle.3.group")
        case .escape: return ("Escape", "escape")
        case .customShortcut: return ("Сочетание клавиш", "command")
        case .none: return ("Жест", "eye")
        }
    }

    private func setToastLocked(text: String, symbol: String) {
        latestToast = (text: text, symbol: symbol, time: Date().timeIntervalSinceReferenceDate)
    }

    private func computeActiveModelName() -> String {
        lock.withLock { computeActiveModelNameLocked() }
    }

    private func computeActiveModelNameLocked() -> String {
        let fusionSuffix = _configuration.enableGeometricIrisFusion ? " + Iris 3D" : ""
        switch visionEngine.activeGazeModelKind {
        case .uniGazeB16:
            return "UniGaze-B16" + fusionSuffix
        case .mobileOneS0:
            return "MobileOne-S0" + fusionSuffix
        case .geometricIrisOnly:
            return "Geometric Iris 3D"
        case .hybridFusion:
            return "Hybrid Gaze + Iris 3D"
        case nil:
            return visionEngine.hasLandmarker ? "Geometric Iris 3D" : "Apple Vision Fallback"
        }
    }

    private func resolveIntrinsicsLocked(width: Int, height: Int) {
        if let saved = (try? opticsStore.loadOptics(cameraUniqueID: activeCameraUniqueID)) ?? nil,
           let matched = saved.intrinsics(forWidth: width, height: height) {
            currentIntrinsics = matched
            return
        }
        currentIntrinsics = DeviceOpticsCatalog.cameraIntrinsicsPrior(
            forModelIdentifier: hardwareModel,
            width: width,
            height: height
        )
    }

    private func refreshDisplaysFromAppKit() async {
        let (queriedDisplays, safeTopMap): ([DisplayGeometry], [CGDirectDisplayID: Double]) = await MainActor.run {
            let current = DisplayGeometry.current()
            var map: [CGDirectDisplayID: Double] = [:]
            for screen in NSScreen.screens {
                if let num = screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber {
                    map[CGDirectDisplayID(num.uint32Value)] = Double(screen.safeAreaInsets.top)
                }
            }
            return (current, map)
        }
        guard !queriedDisplays.isEmpty else { return }
        lock.withLock {
            displays = queriedDisplays
            rebuildGeometryLocked(safeAreaTopByDisplayID: safeTopMap)
        }
    }

    private func rebuildGeometryLocked(safeAreaTopByDisplayID: [CGDirectDisplayID: Double]?) {
        var extMap: [CGDirectDisplayID: ScreenExtrinsics] = [:]
        for display in displays {
            let key = OpticsStore.displayKey(
                name: display.name,
                widthMillimeters: display.physicalWidth.value,
                heightMillimeters: display.physicalHeight.value
            )
            if let saved = (try? opticsStore.loadScreenGeometry(cameraUniqueID: activeCameraUniqueID, displayKey: key)) ?? nil {
                extMap[display.displayID] = saved.extrinsics
            } else if let existing = baseExtrinsicsByDisplayID[display.displayID], safeAreaTopByDisplayID == nil {
                extMap[display.displayID] = existing
            } else {
                let safeTop = safeAreaTopByDisplayID?[display.displayID]
                extMap[display.displayID] = DeviceOpticsCatalog.builtInScreenExtrinsics(
                    for: display,
                    modelIdentifier: hardwareModel,
                    safeAreaInsetsTopPoints: safeTop
                )
            }
        }
        baseExtrinsicsByDisplayID = extMap
        if let main = displays.first(where: \.isMain) ?? displays.first {
            cursorController.screenBounds = main.frameInPoints
            gazeFilterPipeline.config.fallbackDisplayScale = main.scale
            highRatePredictor.config.fallbackDisplayScale = main.scale
        }
        rebuildResolversOnlyLocked()
    }

    private func rebuildResolversOnlyLocked() {
        var baseTargets: [ScreenResolver.Target] = []
        var calTargets: [ScreenResolver.Target] = []
        for display in displays {
            let baseExt = baseExtrinsicsByDisplayID[display.displayID]
                ?? DeviceOpticsCatalog.builtInScreenExtrinsics(for: display, modelIdentifier: hardwareModel)
            baseTargets.append(ScreenResolver.Target(display: display, extrinsics: baseExt))
            let calExt = activeProfileData?.refinedExtrinsics(from: baseExt) ?? baseExt
            calTargets.append(ScreenResolver.Target(display: display, extrinsics: calExt))
        }
        screenResolver = ScreenResolver(targets: baseTargets)
        calibratedResolver = ScreenResolver(targets: calTargets)
    }

    private static func queryDisplaysViaCoreGraphics() -> [DisplayGeometry] {
        var count: UInt32 = 0
        guard CGGetActiveDisplayList(0, nil, &count) == .success, count > 0 else {
            return []
        }
        var ids = [CGDirectDisplayID](repeating: 0, count: Int(count))
        guard CGGetActiveDisplayList(count, &ids, &count) == .success else {
            return []
        }
        let mainID = CGMainDisplayID()
        let mainBounds = CGDisplayBounds(mainID)
        return ids.prefix(Int(count)).map { id in
            let cgBounds = CGDisplayBounds(id)
            // Convert CG top-left origin rect into AppKit bottom-left origin coordinates.
            let appKitFrame = CGRect(
                x: cgBounds.origin.x,
                y: mainBounds.height - cgBounds.origin.y - cgBounds.height,
                width: cgBounds.width,
                height: cgBounds.height
            )
            let mmSize = CGDisplayScreenSize(id)
            let trustworthy = mmSize.width > 10 && mmSize.height > 10
            let widthMM = trustworthy ? Double(mmSize.width) : Double(cgBounds.width) / 5.0
            let heightMM = trustworthy ? Double(mmSize.height) : Double(cgBounds.height) / 5.0
            let isBuiltIn = CGDisplayIsBuiltin(id) != 0
            return DisplayGeometry(
                displayID: id,
                name: isBuiltIn ? "Built-in Retina Display" : "Display \(id)",
                frameInPoints: appKitFrame,
                physicalWidth: Millimeters(widthMM),
                physicalHeight: Millimeters(heightMM),
                backingScaleFactor: 2.0,
                isMain: id == mainID,
                physicalSizeIsTrustworthy: trustworthy
            )
        }
    }

    private static func resolveCaptureDevice(preferredUniqueID: String?) -> AVCaptureDevice? {
        if let uniqueID = preferredUniqueID, !uniqueID.isEmpty {
            let types: [AVCaptureDevice.DeviceType] = [.builtInWideAngleCamera, .continuityCamera, .external]
            let discovery = AVCaptureDevice.DiscoverySession(
                deviceTypes: types,
                mediaType: .video,
                position: .unspecified
            )
            if let match = discovery.devices.first(where: { $0.uniqueID == uniqueID }) {
                return match
            }
        }
        return CameraCatalog.defaultDevice()
    }

    // MARK: - IPC Integration

    private func startIPCServerIfEnabled() async {
        let shouldStart = lock.withLock { _configuration.enableLocalWebSocket && !ipcServerRunning }
        guard shouldStart else { return }
        do {
            try await ipcServer.start()
            lock.withLock { ipcServerRunning = true }
        } catch {
            Log.ipc.warning("Failed to start local FoveaServer: \(error.localizedDescription, privacy: .public)")
        }
    }

    private func updateIPCSessionInfo() {
        let info = lock.withLock {
            IPCSessionInfo(
                serverName: "Fovea",
                activeProfileID: activeProfileData?.id.uuidString,
                activeProfileName: activeProfileData?.name,
                nominalFrameRate: frameSource?.nominalFrameRate.value ?? 30.0,
                displays: displays.map(IPCDisplaySummary.init(from:))
            )
        }
        ipcServer.updateSessionInfo(info)
    }

    private func makeDiagnosticsMessage() -> DiagnosticsMessage {
        lock.withLock {
            let stats = frameSource?.statistics
            let dropped = (stats?.droppedByCamera ?? 0) + (stats?.droppedLate ?? 0)
            let latMs = pipelineLatenciesMs.isEmpty ? 0 : pipelineLatenciesMs.median
            let medInterval = pipelineIntervals.isEmpty ? 0 : pipelineIntervals.median
            let fps = medInterval > 1e-6 ? (1.0 / medInterval) : 0
            let thermal: String
            switch ProcessInfo.processInfo.thermalState {
            case .nominal: thermal = "nominal"
            case .fair: thermal = "fair"
            case .serious: thermal = "serious"
            case .critical: thermal = "critical"
            @unknown default: thermal = "unknown"
            }
            return DiagnosticsMessage(
                timestamp: monotonicSeconds(),
                fps: fps,
                droppedFrames: dropped,
                pipelineLatencyMs: latMs,
                stageLatenciesMs: [
                    "detect": latestStageTiming.detectMs,
                    "landmark": latestStageTiming.landmarkMs,
                    "blendshape": latestStageTiming.blendshapeMs,
                    "normalize": latestStageTiming.normalizeMs,
                    "gaze": latestStageTiming.gazeMs
                ],
                trackingState: lastFilteredGazeSample.state,
                connectedClients: ipcServer.connectedClientCount,
                thermalState: thermal
            )
        }
    }

    private func handleIPCControlCommand(_ command: ControlCommand) async -> Result<String, Error> {
        switch command {
        case .calibrate(let mode):
            let preset = CalibrationPreset(rawValue: mode.lowercased()) ?? .standard
            startCalibration(preset: preset)
            return .success("calibration_started:\(preset.rawValue)")

        case .setCursorMode(let mode):
            guard let parsed = CursorControlMode(rawValue: mode.lowercased()) else {
                return .failure(FoveaEngineError.invalidProfile("Unknown cursor mode: \(mode)"))
            }
            setCursorMode(parsed)
            return .success("cursor_mode:\(parsed.rawValue)")

        case .setProfile(let idString):
            guard let uuid = UUID(uuidString: idString) else {
                return .failure(FoveaEngineError.invalidProfile("Invalid profile UUID: \(idString)"))
            }
            do {
                guard let loaded = try profileStore.loadProfile(id: uuid) else {
                    return .failure(FoveaEngineError.invalidProfile("Profile not found: \(idString)"))
                }
                try profileStore.setActiveProfile(id: uuid)
                lock.withLock {
                    activeProfileData = loaded
                    implicitBiasAdapter = ImplicitBiasAdapter(from: loaded)
                    lastCalibrationReport = loaded.validation
                    rebuildResolversOnlyLocked()
                }
                updateIPCSessionInfo()
                return .success("profile_activated:\(loaded.name)")
            } catch {
                return .failure(error)
            }

        case .pause:
            lock.withLock {
                _isPaused = true
                cursorController.triggerKillSwitch()
                _configuration.cursorMode = .off
            }
            return .success("paused")

        case .resume:
            lock.withLock { _isPaused = false }
            return .success("resumed")

        case .getDiagnostics:
            return .success("ok")
        }
    }
}
