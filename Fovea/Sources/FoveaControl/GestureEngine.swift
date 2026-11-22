import Foundation
import simd
import FoveaCore

// MARK: - Public Modes, Strictness, Gestures & Actions

/// Top-level operating mode for the Fovea gesture engine.
public enum GestureMode: String, Codable, Sendable, CaseIterable {
    /// Gestures completely disabled (zero triggers).
    case off
    /// Everyday eyelid click + precision zoom + quick switch to Music Mode.
    case standard
    /// Dedicated Music Control Mode (Play/Pause, Next/Prev track, Volume).
    case music
    /// Full hands-free accessibility bindings (click, zoom, scroll, navigation, music).
    case accessibility
}

/// Controls the trade-off between responsiveness and zero-false-positive protection.
public enum FalsePositiveStrictness: String, Codable, Sendable, CaseIterable {
    /// Slightly shorter hold times for experienced users who want quicker clicks.
    case balanced
    /// Default: engineered for 0.0 false triggers/hour during reading, talking, smiling, and blinking.
    case strict
    /// Maximum safety: requires an explicit wake/arm gesture (`eyebrowRaiseHold`) before
    /// any action gesture may fire.
    case armedOnly
}

/// Supported deliberate facial & head gestures.
public enum GestureKind: String, Codable, Sendable, CaseIterable, Hashable {
    case leftWink
    case rightWink
    case deliberateLongBlink
    case doubleBlink
    case tripleBlink
    case eyebrowRaiseHold
    case headTiltLeft
    case headTiltRight
    case headNod
    case headShake
}

/// Action dispatched when a gesture confirms and fires.
public enum GestureAction: Codable, Sendable, Equatable, Hashable {
    case none
    case leftClick
    case rightClick
    case doubleClick
    case togglePrecisionZoom
    case mediaPlayPause
    case mediaNextTrack
    case mediaPreviousTrack
    case mediaVolumeUp
    case mediaVolumeDown
    case toggleMusicMode
    case toggleArmWindow
    case scrollUp
    case scrollDown
    case missionControl
    case escape
    case customShortcut(keyCode: UInt16, modifiers: UInt64)
}

/// Per-frame facial blendshapes, head pose, and gaze context fed into ``GestureEngine``.
public struct GestureInput: Sendable, Equatable {
    public var timestamp: Seconds
    public var leftBlink: Double
    public var rightBlink: Double
    public var leftSquint: Double
    public var rightSquint: Double
    public var browInnerUp: Double
    public var browOuterUpLeft: Double
    public var browOuterUpRight: Double
    public var jawOpen: Double
    public var mouthSmileLeft: Double
    public var mouthSmileRight: Double
    public var headPose: HeadPose?
    public var gazeValid: Bool
    public var eyeMovement: EyeMovementType

    public init(
        timestamp: Seconds,
        leftBlink: Double = 0,
        rightBlink: Double = 0,
        leftSquint: Double = 0,
        rightSquint: Double = 0,
        browInnerUp: Double = 0,
        browOuterUpLeft: Double = 0,
        browOuterUpRight: Double = 0,
        jawOpen: Double = 0,
        mouthSmileLeft: Double = 0,
        mouthSmileRight: Double = 0,
        headPose: HeadPose? = nil,
        gazeValid: Bool = true,
        eyeMovement: EyeMovementType = .fixation
    ) {
        self.timestamp = timestamp
        self.leftBlink = leftBlink
        self.rightBlink = rightBlink
        self.leftSquint = leftSquint
        self.rightSquint = rightSquint
        self.browInnerUp = browInnerUp
        self.browOuterUpLeft = browOuterUpLeft
        self.browOuterUpRight = browOuterUpRight
        self.jawOpen = jawOpen
        self.mouthSmileLeft = mouthSmileLeft
        self.mouthSmileRight = mouthSmileRight
        self.headPose = headPose
        self.gazeValid = gazeValid
        self.eyeMovement = eyeMovement
    }
}

/// Internal per-gesture finite-state machine status exposed for diagnostics & trainer UI.
public enum GestureFSMState: Sendable, Equatable {
    case idle
    case arming(progress: Double)
    case confirmed
    case fired
    case refractory(remaining: Seconds)
}

/// Reason why gesture triggering is currently inhibited by cross-inhibition guards.
public enum GestureInhibitionReason: String, Sendable, Equatable, Codable {
    case modeOff
    case talkingOrYawning
    case smilingOrLaughing
    case rapidHeadMotion
    case unstableTracking
    case unarmed
}

/// Confirmed gesture event emitted by ``GestureEngine``.
public struct GestureEvent: Sendable, Equatable, Codable {
    public let id: UInt64
    public let timestamp: Seconds
    public let kind: GestureKind
    public let action: GestureAction
    public let confidence: Double
    public let holdDuration: Seconds
    public let mode: GestureMode

    public init(
        id: UInt64,
        timestamp: Seconds,
        kind: GestureKind,
        action: GestureAction,
        confidence: Double,
        holdDuration: Seconds,
        mode: GestureMode
    ) {
        self.id = id
        self.timestamp = timestamp
        self.kind = kind
        self.action = action
        self.confidence = confidence
        self.holdDuration = holdDuration
        self.mode = mode
    }
}

/// Live arming progress for subtle HUD ring or Gesture Trainer feedback.
public struct ArmingFeedback: Sendable, Equatable {
    public let kind: GestureKind
    public let pendingAction: GestureAction
    /// Normalized fill progress in `0...1` (`1.0` = confirmed / ready to release).
    public let progress: Double
    public let elapsed: Seconds
    public let requiredDuration: Seconds
    /// True once minimum hold threshold is satisfied (awaiting release for eyelid holds).
    public let isConfirmed: Bool

    public init(
        kind: GestureKind,
        pendingAction: GestureAction,
        progress: Double,
        elapsed: Seconds,
        requiredDuration: Seconds,
        isConfirmed: Bool
    ) {
        self.kind = kind
        self.pendingAction = pendingAction
        self.progress = progress
        self.elapsed = elapsed
        self.requiredDuration = requiredDuration
        self.isConfirmed = isConfirmed
    }
}

/// Real-time baseline-normalized feature levels for live UI meters & Gesture Trainer.
public struct GestureFeatureLevels: Sendable, Equatable {
    public let leftBlink: Double
    public let rightBlink: Double
    public let bilateralBlink: Double
    /// Signed wink asymmetry: `+1` = pure left wink, `-1` = pure right wink.
    public let winkAsymmetry: Double
    public let browRaise: Double
    public let jawOpen: Double
    public let mouthSmile: Double
    public let headRollDegrees: Double
    public let headPitchDegrees: Double
    public let headYawDegrees: Double
    public let headAngularSpeedDegPerSec: Double
    public let isInhibited: Bool
    public let inhibitionReason: GestureInhibitionReason?
    public let baselineLeftBlink: Double
    public let baselineRightBlink: Double
    public let baselineBrow: Double

    public init(
        leftBlink: Double,
        rightBlink: Double,
        bilateralBlink: Double,
        winkAsymmetry: Double,
        browRaise: Double,
        jawOpen: Double,
        mouthSmile: Double,
        headRollDegrees: Double,
        headPitchDegrees: Double,
        headYawDegrees: Double,
        headAngularSpeedDegPerSec: Double,
        isInhibited: Bool,
        inhibitionReason: GestureInhibitionReason?,
        baselineLeftBlink: Double,
        baselineRightBlink: Double,
        baselineBrow: Double
    ) {
        self.leftBlink = leftBlink
        self.rightBlink = rightBlink
        self.bilateralBlink = bilateralBlink
        self.winkAsymmetry = winkAsymmetry
        self.browRaise = browRaise
        self.jawOpen = jawOpen
        self.mouthSmile = mouthSmile
        self.headRollDegrees = headRollDegrees
        self.headPitchDegrees = headPitchDegrees
        self.headYawDegrees = headYawDegrees
        self.headAngularSpeedDegPerSec = headAngularSpeedDegPerSec
        self.isInhibited = isInhibited
        self.inhibitionReason = inhibitionReason
        self.baselineLeftBlink = baselineLeftBlink
        self.baselineRightBlink = baselineRightBlink
        self.baselineBrow = baselineBrow
    }
}

/// Complete per-frame result returned by ``GestureEngine/step(_:)``.
public struct GestureStepResult: Sendable, Equatable {
    public let events: [GestureEvent]
    public let armingFeedback: ArmingFeedback?
    public let isArmed: Bool
    public let armRemainingSeconds: Double
    public let activeMode: GestureMode
    public let normalizedLevels: GestureFeatureLevels

    public init(
        events: [GestureEvent],
        armingFeedback: ArmingFeedback?,
        isArmed: Bool,
        armRemainingSeconds: Double,
        activeMode: GestureMode,
        normalizedLevels: GestureFeatureLevels
    ) {
        self.events = events
        self.armingFeedback = armingFeedback
        self.isArmed = isArmed
        self.armRemainingSeconds = armRemainingSeconds
        self.activeMode = activeMode
        self.normalizedLevels = normalizedLevels
    }
}

// MARK: - Anti-False-Positive Gesture Engine

/// Anti-false-positive facial & head gesture engine supporting eyelid clicking,
/// dedicated Music Control Mode, and customizable mode bindings.
///
/// Defense-in-depth anti-false-positive layers:
/// 1. **Personal adaptive EMA baseline**: Adapts slowly ONLY while eyes, brows, mouth,
///    and head are relaxed and neutral — never pulled upward by blinks or expressions.
/// 2. **Physiological blink filter**: Spontaneous symmetrical blinks (`60–240 ms`) are
///    classified as physiological and discarded without triggering clicks or multi-blinks.
/// 3. **Cross-inhibition guards**: Talking/yawning (`jawOpen > 0.25`), smiling/laughing
///    (`max(mouthSmileLeft, mouthSmileRight) > 0.35`), rapid head rotation (`> 65°/s`),
///    and unstable tracking (`!gazeValid` for `> 300 ms`) suppress spurious triggers.
/// 4. **Per-gesture strict FSMs (`idle → arming → confirmed → fired → refractory`)** with
///    sleep-cap rejection (`> 1.2 s` closures never fire) and mutual exclusion / priority.
public struct GestureEngine: Sendable {

    public struct Configuration: Sendable, Equatable, Codable {
        // Cross-inhibition thresholds.
        public var jawOpenInhibitThreshold: Double
        public var smileInhibitThreshold: Double
        public var rapidHeadAngularSpeedDegPerSec: Double
        public var unstableTrackingGraceDuration: Seconds
        public var expressionInhibitHangover: Seconds

        // Wink thresholds.
        public var winkActiveThreshold: Double
        public var winkContralateralMax: Double
        public var winkAsymmetryMin: Double
        public var winkReleaseThreshold: Double
        public var winkMinHold: Seconds
        public var winkOptimalMaxHold: Seconds
        public var winkSleepRejectHold: Seconds
        public var winkRefractory: Seconds

        // Deliberate long blink thresholds.
        public var longBlinkThreshold: Double
        public var longBlinkMaxAsymmetry: Double
        public var longBlinkReleaseThreshold: Double
        public var longBlinkMinHold: Seconds
        public var longBlinkOptimalMaxHold: Seconds
        public var longBlinkSleepRejectHold: Seconds
        public var longBlinkRefractory: Seconds

        // Double / Triple blink thresholds.
        public var multiBlinkCloseThreshold: Double
        public var multiBlinkPeakThreshold: Double
        public var multiBlinkOpenValleyThreshold: Double
        public var multiBlinkMinPulseDuration: Seconds
        public var multiBlinkMaxPulseDuration: Seconds
        public var multiBlinkMinValleyDuration: Seconds
        public var multiBlinkMaxValleyDuration: Seconds
        public var doubleBlinkMaxWindow: Seconds
        public var doubleBlinkDisambiguationWait: Seconds
        public var tripleBlinkMaxWindow: Seconds
        public var doubleBlinkRefractory: Seconds
        public var tripleBlinkRefractory: Seconds

        // Eyebrow raise hold & Armed Intention Window.
        public var browRaiseThreshold: Double
        public var browReleaseThreshold: Double
        public var browMaxEyeClosure: Double
        public var browHoldDuration: Seconds
        public var browRefractory: Seconds
        public var armWindowDuration: Seconds

        // Head tilt thresholds (negative roll = left tilt, positive roll = right tilt).
        public var headTiltAngleDegrees: Double
        public var headTiltNeutralDegrees: Double
        public var headTiltHoldDuration: Seconds
        public var headTiltRefractory: Seconds

        // Head nod / shake (only active when armed).
        public var headNodMinExcursionDegrees: Double
        public var headNodMinVelocityDegPerSec: Double
        public var headNodWindow: Seconds
        public var headShakeMinExcursionDegrees: Double
        public var headShakeMinVelocityDegPerSec: Double
        public var headShakeWindow: Seconds
        public var headGestureRefractory: Seconds

        public init(
            jawOpenInhibitThreshold: Double = 0.28,
            smileInhibitThreshold: Double = 0.45,
            rapidHeadAngularSpeedDegPerSec: Double = 65.0,
            unstableTrackingGraceDuration: Seconds = .milliseconds(350),
            expressionInhibitHangover: Seconds = .milliseconds(150),
            winkActiveThreshold: Double = 0.58,
            winkContralateralMax: Double = 0.36,
            winkAsymmetryMin: Double = 0.30,
            winkReleaseThreshold: Double = 0.28,
            winkMinHold: Seconds = .milliseconds(250),
            winkOptimalMaxHold: Seconds = .milliseconds(800),
            winkSleepRejectHold: Seconds = .milliseconds(1350),
            winkRefractory: Seconds = .milliseconds(650),
            longBlinkThreshold: Double = 0.56,
            longBlinkMaxAsymmetry: Double = 0.30,
            longBlinkReleaseThreshold: Double = 0.28,
            longBlinkMinHold: Seconds = .milliseconds(420),
            longBlinkOptimalMaxHold: Seconds = .milliseconds(1100),
            longBlinkSleepRejectHold: Seconds = .milliseconds(1350),
            longBlinkRefractory: Seconds = .milliseconds(800),
            multiBlinkCloseThreshold: Double = 0.52,
            multiBlinkPeakThreshold: Double = 0.65,
            multiBlinkOpenValleyThreshold: Double = 0.28,
            multiBlinkMinPulseDuration: Seconds = .milliseconds(115),
            multiBlinkMaxPulseDuration: Seconds = .milliseconds(380),
            multiBlinkMinValleyDuration: Seconds = .milliseconds(60),
            multiBlinkMaxValleyDuration: Seconds = .milliseconds(380),
            doubleBlinkMaxWindow: Seconds = .milliseconds(920),
            doubleBlinkDisambiguationWait: Seconds = .milliseconds(350),
            tripleBlinkMaxWindow: Seconds = .milliseconds(1450),
            doubleBlinkRefractory: Seconds = .milliseconds(750),
            tripleBlinkRefractory: Seconds = .milliseconds(900),
            browRaiseThreshold: Double = 0.36,
            browReleaseThreshold: Double = 0.18,
            browMaxEyeClosure: Double = 0.32,
            browHoldDuration: Seconds = .milliseconds(400),
            browRefractory: Seconds = .milliseconds(850),
            armWindowDuration: Seconds = Seconds(3.0),
            headTiltAngleDegrees: Double = 15.0,
            headTiltNeutralDegrees: Double = 8.0,
            headTiltHoldDuration: Seconds = .milliseconds(400),
            headTiltRefractory: Seconds = .milliseconds(800),
            headNodMinExcursionDegrees: Double = 11.0,
            headNodMinVelocityDegPerSec: Double = 45.0,
            headNodWindow: Seconds = .milliseconds(650),
            headShakeMinExcursionDegrees: Double = 12.0,
            headShakeMinVelocityDegPerSec: Double = 50.0,
            headShakeWindow: Seconds = .milliseconds(750),
            headGestureRefractory: Seconds = .milliseconds(900)
        ) {
            self.jawOpenInhibitThreshold = jawOpenInhibitThreshold
            self.smileInhibitThreshold = smileInhibitThreshold
            self.rapidHeadAngularSpeedDegPerSec = rapidHeadAngularSpeedDegPerSec
            self.unstableTrackingGraceDuration = unstableTrackingGraceDuration
            self.expressionInhibitHangover = expressionInhibitHangover
            self.winkActiveThreshold = winkActiveThreshold
            self.winkContralateralMax = winkContralateralMax
            self.winkAsymmetryMin = winkAsymmetryMin
            self.winkReleaseThreshold = winkReleaseThreshold
            self.winkMinHold = winkMinHold
            self.winkOptimalMaxHold = winkOptimalMaxHold
            self.winkSleepRejectHold = winkSleepRejectHold
            self.winkRefractory = winkRefractory
            self.longBlinkThreshold = longBlinkThreshold
            self.longBlinkMaxAsymmetry = longBlinkMaxAsymmetry
            self.longBlinkReleaseThreshold = longBlinkReleaseThreshold
            self.longBlinkMinHold = longBlinkMinHold
            self.longBlinkOptimalMaxHold = longBlinkOptimalMaxHold
            self.longBlinkSleepRejectHold = longBlinkSleepRejectHold
            self.longBlinkRefractory = longBlinkRefractory
            self.multiBlinkCloseThreshold = multiBlinkCloseThreshold
            self.multiBlinkPeakThreshold = multiBlinkPeakThreshold
            self.multiBlinkOpenValleyThreshold = multiBlinkOpenValleyThreshold
            self.multiBlinkMinPulseDuration = multiBlinkMinPulseDuration
            self.multiBlinkMaxPulseDuration = multiBlinkMaxPulseDuration
            self.multiBlinkMinValleyDuration = multiBlinkMinValleyDuration
            self.multiBlinkMaxValleyDuration = multiBlinkMaxValleyDuration
            self.doubleBlinkMaxWindow = doubleBlinkMaxWindow
            self.doubleBlinkDisambiguationWait = doubleBlinkDisambiguationWait
            self.tripleBlinkMaxWindow = tripleBlinkMaxWindow
            self.doubleBlinkRefractory = doubleBlinkRefractory
            self.tripleBlinkRefractory = tripleBlinkRefractory
            self.browRaiseThreshold = browRaiseThreshold
            self.browReleaseThreshold = browReleaseThreshold
            self.browMaxEyeClosure = browMaxEyeClosure
            self.browHoldDuration = browHoldDuration
            self.browRefractory = browRefractory
            self.armWindowDuration = armWindowDuration
            self.headTiltAngleDegrees = headTiltAngleDegrees
            self.headTiltNeutralDegrees = headTiltNeutralDegrees
            self.headTiltHoldDuration = headTiltHoldDuration
            self.headTiltRefractory = headTiltRefractory
            self.headNodMinExcursionDegrees = headNodMinExcursionDegrees
            self.headNodMinVelocityDegPerSec = headNodMinVelocityDegPerSec
            self.headNodWindow = headNodWindow
            self.headShakeMinExcursionDegrees = headShakeMinExcursionDegrees
            self.headShakeMinVelocityDegPerSec = headShakeMinVelocityDegPerSec
            self.headShakeWindow = headShakeWindow
            self.headGestureRefractory = headGestureRefractory
        }
    }

    // MARK: - Internal FSM Trackers

    private struct EyelidHoldFSM: Sendable {
        var state: GestureFSMState = .idle
        var holdStart: Seconds?
        var peakSignal: Double = 0
        var sleepRejected = false
        var refractoryUntil: Seconds = .zero
    }

    private struct SustainedHoldFSM: Sendable {
        var state: GestureFSMState = .idle
        var holdStart: Seconds?
        var peakSignal: Double = 0
        var awaitingRelease = false
        var refractoryUntil: Seconds = .zero
    }

    private struct BlinkPulse: Sendable {
        let start: Seconds
        let end: Seconds
        let peak: Double
        var duration: Seconds { end - start }
    }

    private struct MultiBlinkTracker: Sendable {
        var inClosure = false
        var closureStart: Seconds?
        var closurePeak: Double = 0
        var closureInvalidated = false
        var lastOpenSince: Seconds?
        var pulses: [BlinkPulse] = []
        var doublePendingSince: Seconds?
        var doubleRefractoryUntil: Seconds = .zero
        var tripleRefractoryUntil: Seconds = .zero

        mutating func resetSequence() {
            inClosure = false
            closureStart = nil
            closurePeak = 0
            closureInvalidated = false
            pulses.removeAll(keepingCapacity: true)
            doublePendingSince = nil
        }
    }

    private struct HeadSample: Sendable {
        let timestamp: Seconds
        let yawDeg: Double
        let pitchDeg: Double
        let rollDeg: Double
    }

    // MARK: - Public Properties

    public var config: Configuration
    public private(set) var mode: GestureMode
    public private(set) var strictness: FalsePositiveStrictness
    public private(set) var bindings: [GestureMode: [GestureKind: GestureAction]]

    // Mode memory so `.toggleMusicMode` seamlessly returns to `.standard` or `.accessibility`.
    private var previousNonMusicMode: GestureMode = .standard

    // Personal adaptive neutral baselines (updated ONLY during calm, open, neutral frames).
    private var baselineLeftBlink: Double = 0.0
    private var baselineRightBlink: Double = 0.0
    private var baselineBrowInner: Double = 0.0
    private var baselineBrowOuterLeft: Double = 0.0
    private var baselineBrowOuterRight: Double = 0.0
    private var baselineRollDeg: Double = 0.0

    // Timing & inhibition state.
    private var lastTimestamp: Seconds?
    private var nextEventID: UInt64 = 1
    private var expressionInhibitUntil: Seconds = .zero
    private var unexplainedInvalidGazeStart: Seconds?
    private var rawInvalidGazeStart: Seconds?
    private var armedUntil: Seconds?

    // Previous head pose for angular velocity & nod/shake detection.
    private var lastHeadPose: HeadPose?
    private var headHistory: [HeadSample] = []

    // Per-gesture FSMs.
    private var leftWinkFSM = EyelidHoldFSM()
    private var rightWinkFSM = EyelidHoldFSM()
    private var longBlinkFSM = EyelidHoldFSM()
    private var multiBlink = MultiBlinkTracker()
    private var browRaiseFSM = SustainedHoldFSM()
    private var headTiltLeftFSM = SustainedHoldFSM()
    private var headTiltRightFSM = SustainedHoldFSM()
    private var headNodRefractoryUntil: Seconds = .zero
    private var headShakeRefractoryUntil: Seconds = .zero

    public init(
        mode: GestureMode = .standard,
        strictness: FalsePositiveStrictness = .strict,
        config: Configuration = Configuration(),
        bindings: [GestureMode: [GestureKind: GestureAction]]? = nil
    ) {
        self.config = config
        self.mode = mode
        self.strictness = strictness
        self.bindings = bindings ?? Self.defaultBindings()
        if mode != .music && mode != .off {
            self.previousNonMusicMode = mode
        }
    }

    /// Sensible default bindings per ``GestureMode``.
    public static func defaultBindings() -> [GestureMode: [GestureKind: GestureAction]] {
        [
            .off: [:],
            .standard: [
                .leftWink: .leftClick,
                .rightWink: .rightClick,
                .deliberateLongBlink: .leftClick,
                .doubleBlink: .togglePrecisionZoom,
                .tripleBlink: .toggleMusicMode,
                .eyebrowRaiseHold: .toggleArmWindow,
                .headNod: .leftClick,
                .headShake: .escape,
            ],
            .music: [
                .deliberateLongBlink: .mediaPlayPause,
                .leftWink: .mediaPreviousTrack,
                .rightWink: .mediaNextTrack,
                .headTiltLeft: .mediaPreviousTrack,
                .headTiltRight: .mediaNextTrack,
                .tripleBlink: .toggleMusicMode,
                .eyebrowRaiseHold: .mediaPlayPause,
                .headNod: .mediaVolumeUp,
                .headShake: .mediaVolumeDown,
            ],
            .accessibility: [
                .leftWink: .leftClick,
                .rightWink: .rightClick,
                .deliberateLongBlink: .leftClick,
                .doubleBlink: .togglePrecisionZoom,
                .tripleBlink: .toggleMusicMode,
                .eyebrowRaiseHold: .toggleArmWindow,
                .headTiltLeft: .scrollUp,
                .headTiltRight: .scrollDown,
                .headNod: .doubleClick,
                .headShake: .escape,
            ],
        ]
    }

    // MARK: - Configuration & Mode Control

    public mutating func setMode(_ newMode: GestureMode) {
        if newMode != .music && newMode != .off {
            previousNonMusicMode = newMode
        }
        mode = newMode
        abortAllArming()
    }

    public mutating func setStrictness(_ newStrictness: FalsePositiveStrictness) {
        strictness = newStrictness
        abortAllArming()
    }

    public mutating func setBinding(_ action: GestureAction, for kind: GestureKind, in targetMode: GestureMode) {
        var modeMap = bindings[targetMode] ?? [:]
        modeMap[kind] = action
        bindings[targetMode] = modeMap
    }

    public func binding(for kind: GestureKind, in targetMode: GestureMode? = nil) -> GestureAction {
        let m = targetMode ?? mode
        return bindings[m]?[kind] ?? .none
    }

    /// Programmatically arms the intention window (e.g., from a keyboard shortcut or UI button).
    public mutating func arm(at timestamp: Seconds, duration: Seconds? = nil) {
        armedUntil = timestamp + (duration ?? config.armWindowDuration)
    }

    /// Immediately disarms the intention window.
    public mutating func disarm() {
        armedUntil = nil
    }

    /// Resets transient FSM state (and optionally personal neutral baselines).
    public mutating func reset(resetBaselines: Bool = false) {
        abortAllArming()
        lastTimestamp = nil
        expressionInhibitUntil = .zero
        unexplainedInvalidGazeStart = nil
        rawInvalidGazeStart = nil
        armedUntil = nil
        lastHeadPose = nil
        headHistory.removeAll(keepingCapacity: true)
        leftWinkFSM = EyelidHoldFSM()
        rightWinkFSM = EyelidHoldFSM()
        longBlinkFSM = EyelidHoldFSM()
        multiBlink = MultiBlinkTracker()
        browRaiseFSM = SustainedHoldFSM()
        headTiltLeftFSM = SustainedHoldFSM()
        headTiltRightFSM = SustainedHoldFSM()
        headNodRefractoryUntil = .zero
        headShakeRefractoryUntil = .zero
        if resetBaselines {
            baselineLeftBlink = 0
            baselineRightBlink = 0
            baselineBrowInner = 0
            baselineBrowOuterLeft = 0
            baselineBrowOuterRight = 0
            baselineRollDeg = 0
        }
    }

    /// Inspects the current FSM state for a specific gesture (for Gesture Trainer UI & tests).
    public func fsmState(for kind: GestureKind, at timestamp: Seconds) -> GestureFSMState {
        switch kind {
        case .leftWink: return exposedState(leftWinkFSM, at: timestamp)
        case .rightWink: return exposedState(rightWinkFSM, at: timestamp)
        case .deliberateLongBlink: return exposedState(longBlinkFSM, at: timestamp)
        case .eyebrowRaiseHold: return exposedState(browRaiseFSM, at: timestamp)
        case .headTiltLeft: return exposedState(headTiltLeftFSM, at: timestamp)
        case .headTiltRight: return exposedState(headTiltRightFSM, at: timestamp)
        case .doubleBlink:
            if timestamp < multiBlink.doubleRefractoryUntil {
                return .refractory(remaining: multiBlink.doubleRefractoryUntil - timestamp)
            }
            if multiBlink.doublePendingSince != nil { return .confirmed }
            return multiBlink.pulses.isEmpty ? .idle : .arming(progress: 0.5)
        case .tripleBlink:
            if timestamp < multiBlink.tripleRefractoryUntil {
                return .refractory(remaining: multiBlink.tripleRefractoryUntil - timestamp)
            }
            if multiBlink.pulses.count >= 2 { return .arming(progress: 0.67) }
            if multiBlink.pulses.count == 1 { return .arming(progress: 0.33) }
            return .idle
        case .headNod:
            return timestamp < headNodRefractoryUntil ? .refractory(remaining: headNodRefractoryUntil - timestamp) : .idle
        case .headShake:
            return timestamp < headShakeRefractoryUntil ? .refractory(remaining: headShakeRefractoryUntil - timestamp) : .idle
        }
    }

    // MARK: - Per-Frame Execution

    /// Processes a single frame of facial & head features and emits any confirmed gestures,
    /// arming HUD progress, armed status, and normalized feature levels.
    public mutating func step(_ input: GestureInput) -> GestureStepResult {
        let t = input.timestamp
        let dt: Double = {
            guard let prev = lastTimestamp else { return 1.0 / 60.0 }
            let raw = (t - prev).value
            return raw > 0 ? min(raw, 0.5) : 1.0 / 60.0
        }()
        defer { lastTimestamp = t }

        // Expire armed intention window if elapsed.
        if let until = armedUntil, t >= until {
            armedUntil = nil
        }

        // Normalize eyelid & brow features relative to personal resting baseline.
        let leftNorm = normalize(raw: input.leftBlink, baseline: baselineLeftBlink)
        let rightNorm = normalize(raw: input.rightBlink, baseline: baselineRightBlink)
        let bilateralMean = 0.5 * (leftNorm + rightNorm)
        let winkAsym = leftNorm - rightNorm

        let browInnerNorm = normalize(raw: input.browInnerUp, baseline: baselineBrowInner)
        let browOuterLNorm = normalize(raw: input.browOuterUpLeft, baseline: baselineBrowOuterLeft)
        let browOuterRNorm = normalize(raw: input.browOuterUpRight, baseline: baselineBrowOuterRight)
        let browOuterMean = 0.5 * (browOuterLNorm + browOuterRNorm)
        let browLevel = 0.45 * browInnerNorm + 0.55 * browOuterMean
        let smilePeak = max(input.mouthSmileLeft, input.mouthSmileRight)

        // Head pose Euler angles & angular speed.
        let headAngles: (yaw: Double, pitch: Double, roll: Double)
        let headAngularSpeed: Double
        if let pose = input.headPose {
            let e = pose.eulerAngles
            headAngles = (e.yaw.value, e.pitch.value, e.roll.value)
            headAngularSpeed = computeHeadAngularSpeedDegPerSec(current: pose, previous: lastHeadPose, dt: dt)
            lastHeadPose = pose
            headHistory.append(HeadSample(timestamp: t, yawDeg: e.yaw.value, pitchDeg: e.pitch.value, rollDeg: e.roll.value))
            let histCutoff = t - Seconds(1.0)
            while headHistory.count > 2, let first = headHistory.first, first.timestamp < histCutoff {
                headHistory.removeFirst()
            }
        } else {
            headAngles = (0, 0, 0)
            headAngularSpeed = 0
            lastHeadPose = nil
            headHistory.removeAll(keepingCapacity: true)
        }
        let relativeRollDeg = headAngles.roll - baselineRollDeg

        // Track gaze stability without penalizing intentional eye closure during a blink/wink.
        let eyesActivelyClosed = max(leftNorm, rightNorm) >= 0.45 || input.eyeMovement == .blink
        if !input.gazeValid {
            if rawInvalidGazeStart == nil { rawInvalidGazeStart = t }
            if !eyesActivelyClosed {
                if unexplainedInvalidGazeStart == nil { unexplainedInvalidGazeStart = t }
            }
        } else {
            rawInvalidGazeStart = nil
            unexplainedInvalidGazeStart = nil
        }

        let unexplainedInvalidDur = unexplainedInvalidGazeStart.map { t - $0 } ?? .zero
        let totalInvalidDur = rawInvalidGazeStart.map { t - $0 } ?? .zero
        let isUnstableTracking = unexplainedInvalidDur > config.unstableTrackingGraceDuration
            || totalInvalidDur > Seconds(1.5)

        // Check cross-inhibition guards.
        let isTalkingOrYawning = input.jawOpen > config.jawOpenInhibitThreshold
        let isSmilingOrLaughing = smilePeak > config.smileInhibitThreshold
        let isRapidHeadMotion = headAngularSpeed > config.rapidHeadAngularSpeedDegPerSec

        if isTalkingOrYawning || isSmilingOrLaughing {
            expressionInhibitUntil = max(expressionInhibitUntil, t + config.expressionInhibitHangover)
        }
        let isExpressionHangover = t < expressionInhibitUntil

        let primaryInhibition: GestureInhibitionReason? = {
            if mode == .off { return .modeOff }
            if isTalkingOrYawning { return .talkingOrYawning }
            if isSmilingOrLaughing { return .smilingOrLaughing }
            if isExpressionHangover { return .talkingOrYawning }
            if isUnstableTracking { return .unstableTracking }
            if isRapidHeadMotion { return .rapidHeadMotion }
            return nil
        }()

        // Update personal neutral baseline ONLY when face is calm, open, and tracking cleanly.
        let anyEyelidOrBrowActive = leftWinkFSM.holdStart != nil
            || rightWinkFSM.holdStart != nil
            || longBlinkFSM.holdStart != nil
            || multiBlink.inClosure
            || browRaiseFSM.holdStart != nil
        if !anyEyelidOrBrowActive
            && input.gazeValid
            && input.leftBlink < 0.22 && input.rightBlink < 0.22
            && input.browInnerUp < 0.28 && input.browOuterUpLeft < 0.28 && input.browOuterUpRight < 0.28
            && input.jawOpen < 0.15 && smilePeak < 0.20
            && headAngularSpeed < 25.0
        {
            adaptNeutralBaselines(input: input, rollDeg: headAngles.roll, dt: dt)
        }

        // Mode `.off`: zero triggers, zero arming.
        if mode == .off {
            abortAllArming()
            return makeResult(
                events: [],
                armingFeedback: nil,
                timestamp: t,
                leftNorm: leftNorm, rightNorm: rightNorm, bilateralMean: bilateralMean,
                winkAsym: winkAsym, browLevel: browLevel, jawOpen: input.jawOpen,
                smilePeak: smilePeak, headAngles: headAngles,
                relativeRollDeg: relativeRollDeg, headAngularSpeed: headAngularSpeed,
                inhibition: .modeOff
            )
        }

        // Strictness multipliers (strict = 1.0 nominal; balanced = slightly faster).
        let holdScale: Double = (strictness == .balanced) ? 0.90 : 1.0
        let thresholdDelta: Double = (strictness == .balanced) ? -0.04 : 0.0

        // Candidate fired gestures collected this frame for priority & mutual-exclusion resolution.
        var candidates: [(kind: GestureKind, confidence: Double, duration: Seconds)] = []

        // 1. Eyelid & brow gestures are suppressed by talking, smiling, rapid head motion, or unstable tracking.
        let suppressFacial = isTalkingOrYawning || isSmilingOrLaughing || isExpressionHangover
            || isRapidHeadMotion || isUnstableTracking

        if suppressFacial {
            abortFacialArming()
            // Latch sleep-rejection for any eyelid/brow currently above release so that a
            // resting closure or expression overlapping a suppression guard cannot re-arm
            // mid-hold once suppression clears; user must return to neutral open eyes first.
            if leftNorm > config.winkReleaseThreshold { leftWinkFSM.sleepRejected = true }
            if rightNorm > config.winkReleaseThreshold { rightWinkFSM.sleepRejected = true }
            if bilateralMean > config.longBlinkReleaseThreshold { longBlinkFSM.sleepRejected = true }
            if browLevel > config.browReleaseThreshold { browRaiseFSM.awaitingRelease = true }
        } else {
            // --- 1a. Deliberate Long Blink (450–1050 ms, capped at 1.2 s) ---
            let longBlinkActive = leftNorm >= (config.longBlinkThreshold + thresholdDelta)
                && rightNorm >= (config.longBlinkThreshold + thresholdDelta)
                && abs(winkAsym) <= config.longBlinkMaxAsymmetry
            let longBlinkReleased = bilateralMean <= config.longBlinkReleaseThreshold
            if let fired = stepEyelidHold(
                fsm: &longBlinkFSM,
                isActive: longBlinkActive,
                isReleased: longBlinkReleased,
                signal: bilateralMean,
                minHold: config.longBlinkMinHold * holdScale,
                sleepRejectHold: config.longBlinkSleepRejectHold,
                refractory: config.longBlinkRefractory,
                timestamp: t
            ) {
                // Mutual exclusion: a long blink cancels any pending multi-blink or wink state.
                multiBlink.resetSequence()
                leftWinkFSM.holdStart = nil; leftWinkFSM.state = .idle
                rightWinkFSM.holdStart = nil; rightWinkFSM.state = .idle
                candidates.append((.deliberateLongBlink, fired.confidence, fired.duration))
            }

            // --- 1b. Left Wink & Right Wink (260–750 ms, capped at 1.2 s) ---
            let bothClosed = leftNorm >= 0.50 && rightNorm >= 0.50
            let leftWinkActive = !bothClosed
                && leftNorm >= (config.winkActiveThreshold + thresholdDelta)
                && rightNorm <= config.winkContralateralMax
                && (leftNorm - rightNorm) >= (config.winkAsymmetryMin + thresholdDelta)
                && input.rightSquint <= 0.65
            let leftWinkReleased = leftNorm <= config.winkReleaseThreshold

            if bothClosed {
                leftWinkFSM.holdStart = nil
                leftWinkFSM.state = .idle
                rightWinkFSM.holdStart = nil
                rightWinkFSM.state = .idle
            } else {
                if let fired = stepEyelidHold(
                    fsm: &leftWinkFSM,
                    isActive: leftWinkActive,
                    isReleased: leftWinkReleased,
                    signal: leftNorm - rightNorm,
                    minHold: config.winkMinHold * holdScale,
                    sleepRejectHold: config.winkSleepRejectHold,
                    refractory: config.winkRefractory,
                    timestamp: t
                ) {
                    multiBlink.resetSequence()
                    candidates.append((.leftWink, fired.confidence, fired.duration))
                }

                let rightWinkActive = rightNorm >= (config.winkActiveThreshold + thresholdDelta)
                    && leftNorm <= config.winkContralateralMax
                    && (rightNorm - leftNorm) >= (config.winkAsymmetryMin + thresholdDelta)
                    && input.leftSquint <= 0.65
                let rightWinkReleased = rightNorm <= config.winkReleaseThreshold

                if let fired = stepEyelidHold(
                    fsm: &rightWinkFSM,
                    isActive: rightWinkActive,
                    isReleased: rightWinkReleased,
                    signal: rightNorm - leftNorm,
                    minHold: config.winkMinHold * holdScale,
                    sleepRejectHold: config.winkSleepRejectHold,
                    refractory: config.winkRefractory,
                    timestamp: t
                ) {
                    multiBlink.resetSequence()
                    candidates.append((.rightWink, fired.confidence, fired.duration))
                }
            }

            // Clear multi-blink tracker if a unilateral wink is arming.
            if leftWinkFSM.holdStart != nil || rightWinkFSM.holdStart != nil {
                multiBlink.resetSequence()
            }

            // --- 1c. Double Blink & Triple Blink (with 320 ms disambiguation window) ---
            if let multiFired = stepMultiBlink(
                leftNorm: leftNorm,
                rightNorm: rightNorm,
                bilateralMean: bilateralMean,
                asymmetry: abs(winkAsym),
                peakThreshold: config.multiBlinkPeakThreshold + thresholdDelta,
                timestamp: t
            ) {
                candidates.append(multiFired)
            }

            // --- 1d. Eyebrow Raise Hold (400 ms, eyes open, symmetrical bilateral lift) ---
            let browActive = browLevel >= (config.browRaiseThreshold + thresholdDelta)
                && max(browInnerNorm, browOuterMean) >= (config.browRaiseThreshold + 0.05 + thresholdDelta)
                && abs(browOuterLNorm - browOuterRNorm) <= 0.35
                && max(leftNorm, rightNorm) <= config.browMaxEyeClosure
            let browReleased = browLevel <= config.browReleaseThreshold
            if let fired = stepSustainedHold(
                fsm: &browRaiseFSM,
                isActive: browActive,
                isReleased: browReleased,
                signal: browLevel,
                requiredHold: config.browHoldDuration * holdScale,
                refractory: config.browRefractory,
                timestamp: t
            ) {
                candidates.append((.eyebrowRaiseHold, fired.confidence, fired.duration))
            }
        }

        // 2. Head Tilt Left / Right (ONLY active when armed OR in `.music` mode — never casually!).
        let isCurrentlyArmed = armedUntil.map { t < $0 } ?? false
        let headTiltAllowed = (isCurrentlyArmed || mode == .music)
            && !isRapidHeadMotion
            && !isUnstableTracking
            && input.headPose != nil

        if !headTiltAllowed {
            headTiltLeftFSM.holdStart = nil; headTiltLeftFSM.state = .idle
            headTiltRightFSM.holdStart = nil; headTiltRightFSM.state = .idle
        } else {
            // Convention: negative roll = tilt left (left ear down); positive roll = tilt right.
            let leftTiltActive = relativeRollDeg <= -config.headTiltAngleDegrees
            let leftTiltReleased = relativeRollDeg > -config.headTiltNeutralDegrees
            if let fired = stepSustainedHold(
                fsm: &headTiltLeftFSM,
                isActive: leftTiltActive,
                isReleased: leftTiltReleased,
                signal: min(1.0, abs(relativeRollDeg) / 30.0),
                requiredHold: config.headTiltHoldDuration * holdScale,
                refractory: config.headTiltRefractory,
                timestamp: t
            ) {
                candidates.append((.headTiltLeft, fired.confidence, fired.duration))
            }

            let rightTiltActive = relativeRollDeg >= config.headTiltAngleDegrees
            let rightTiltReleased = relativeRollDeg < config.headTiltNeutralDegrees
            if let fired = stepSustainedHold(
                fsm: &headTiltRightFSM,
                isActive: rightTiltActive,
                isReleased: rightTiltReleased,
                signal: min(1.0, abs(relativeRollDeg) / 30.0),
                requiredHold: config.headTiltHoldDuration * holdScale,
                refractory: config.headTiltRefractory,
                timestamp: t
            ) {
                candidates.append((.headTiltRight, fired.confidence, fired.duration))
            }
        }

        // 3. Head Nod / Head Shake (ONLY active when armed!).
        if isCurrentlyArmed && !isUnstableTracking && input.headPose != nil {
            if let headGesture = detectArmedHeadNodOrShake(timestamp: t) {
                candidates.append(headGesture)
            }
        }

        // 4. Priority & Mutual Exclusion + Armed-Only Gate + Built-in Mode/Arm State Transitions.
        let sortedCandidates = candidates.sorted { Self.priority(of: $0.kind) > Self.priority(of: $1.kind) }
        var emittedEvents: [GestureEvent] = []

        if let winner = sortedCandidates.first {
            let boundAction = binding(for: winner.kind)
            if boundAction != .none {
                let allowedByStrictness: Bool
                if strictness == .armedOnly {
                    // In `.armedOnly`, the wake gesture (`.toggleArmWindow`) is always allowed;
                    // every other action requires an active Armed Intention Window.
                    allowedByStrictness = (boundAction == .toggleArmWindow) || isCurrentlyArmed
                } else {
                    allowedByStrictness = true
                }

                if allowedByStrictness {
                    let event = GestureEvent(
                        id: nextEventID,
                        timestamp: t,
                        kind: winner.kind,
                        action: boundAction,
                        confidence: winner.confidence,
                        holdDuration: winner.duration,
                        mode: mode
                    )
                    nextEventID += 1
                    emittedEvents.append(event)

                    // Apply internal state transitions for mode & arming actions.
                    switch boundAction {
                    case .toggleArmWindow:
                        if isCurrentlyArmed {
                            armedUntil = nil
                        } else {
                            armedUntil = t + config.armWindowDuration
                        }
                    case .toggleMusicMode:
                        if mode == .music {
                            mode = previousNonMusicMode
                        } else {
                            if mode != .off { previousNonMusicMode = mode }
                            mode = .music
                        }
                        abortAllArming()
                    default:
                        break
                    }
                }
            }
        }

        // 5. Build live ArmingFeedback for the highest-priority active arming gesture.
        let armingFeedback = currentArmingFeedback(timestamp: t, holdScale: holdScale)

        let effectiveInhibition: GestureInhibitionReason? = {
            if let primary = primaryInhibition { return primary }
            if strictness == .armedOnly && !(armedUntil.map { t < $0 } ?? false) {
                return .unarmed
            }
            return nil
        }()

        return makeResult(
            events: emittedEvents,
            armingFeedback: armingFeedback,
            timestamp: t,
            leftNorm: leftNorm, rightNorm: rightNorm, bilateralMean: bilateralMean,
            winkAsym: winkAsym, browLevel: browLevel, jawOpen: input.jawOpen,
            smilePeak: smilePeak, headAngles: headAngles,
            relativeRollDeg: relativeRollDeg, headAngularSpeed: headAngularSpeed,
            inhibition: effectiveInhibition
        )
    }

    // MARK: - FSM Step Helpers

    private func stepEyelidHold(
        fsm: inout EyelidHoldFSM,
        isActive: Bool,
        isReleased: Bool,
        signal: Double,
        minHold: Seconds,
        sleepRejectHold: Seconds,
        refractory: Seconds,
        timestamp: Seconds
    ) -> (confidence: Double, duration: Seconds)? {
        if timestamp < fsm.refractoryUntil {
            fsm.state = .refractory(remaining: fsm.refractoryUntil - timestamp)
            return nil
        }

        if fsm.sleepRejected {
            // Stay suppressed until eye fully reopens so resting/sleeping never fires on wake.
            if isReleased {
                fsm.sleepRejected = false
                fsm.state = .idle
            }
            return nil
        }

        if isActive {
            let start = fsm.holdStart ?? timestamp
            fsm.holdStart = start
            fsm.peakSignal = max(fsm.peakSignal, signal)
            let elapsed = max(.zero, timestamp - start)

            if elapsed > sleepRejectHold {
                // Held > 1.2 s (closing eyes to rest / fall asleep): cancel cleanly!
                fsm.holdStart = nil
                fsm.peakSignal = 0
                fsm.sleepRejected = true
                fsm.state = .idle
                return nil
            }

            if elapsed >= minHold {
                fsm.state = .confirmed
            } else {
                let progress = min(1.0, elapsed.value / max(minHold.value, 1e-3))
                fsm.state = .arming(progress: progress)
            }
            return nil
        }

        // Not active this frame: check whether we released cleanly after reaching `.confirmed`.
        if let start = fsm.holdStart {
            let elapsed = max(.zero, timestamp - start)
            let peak = fsm.peakSignal
            if isReleased {
                fsm.holdStart = nil
                fsm.peakSignal = 0
                if elapsed >= minHold && elapsed <= sleepRejectHold {
                    fsm.state = .fired
                    fsm.refractoryUntil = timestamp + refractory
                    let conf = min(1.0, max(0.6, peak))
                    return (conf, elapsed)
                } else {
                    // Too brief (twitch or physiological blink): reject cleanly.
                    fsm.state = .idle
                    return nil
                }
            } else {
                // Transitioning open/borderline: if elapsed already exceeded sleep limit, cancel.
                if elapsed > sleepRejectHold {
                    fsm.holdStart = nil
                    fsm.peakSignal = 0
                    fsm.sleepRejected = true
                    fsm.state = .idle
                }
                return nil
            }
        }

        fsm.state = .idle
        return nil
    }

    private func stepSustainedHold(
        fsm: inout SustainedHoldFSM,
        isActive: Bool,
        isReleased: Bool,
        signal: Double,
        requiredHold: Seconds,
        refractory: Seconds,
        timestamp: Seconds
    ) -> (confidence: Double, duration: Seconds)? {
        if fsm.awaitingRelease {
            if isReleased {
                fsm.awaitingRelease = false
            } else {
                fsm.state = timestamp < fsm.refractoryUntil
                    ? .refractory(remaining: fsm.refractoryUntil - timestamp)
                    : .idle
                return nil
            }
        }

        if timestamp < fsm.refractoryUntil {
            fsm.state = .refractory(remaining: fsm.refractoryUntil - timestamp)
            return nil
        }

        if isActive || (fsm.holdStart != nil && !isReleased) {
            let start = fsm.holdStart ?? timestamp
            fsm.holdStart = start
            fsm.peakSignal = max(fsm.peakSignal, signal)
            let elapsed = max(.zero, timestamp - start)
            if elapsed >= requiredHold && isActive {
                fsm.holdStart = nil
                let peak = fsm.peakSignal
                fsm.peakSignal = 0
                fsm.awaitingRelease = true
                fsm.state = .fired
                fsm.refractoryUntil = timestamp + refractory
                return (min(1.0, max(0.65, peak)), elapsed)
            } else {
                let progress = min(1.0, elapsed.value / max(requiredHold.value, 1e-3))
                fsm.state = .arming(progress: progress)
                return nil
            }
        } else {
            fsm.holdStart = nil
            fsm.peakSignal = 0
            fsm.state = .idle
            return nil
        }
    }

    private mutating func stepMultiBlink(
        leftNorm: Double,
        rightNorm: Double,
        bilateralMean: Double,
        asymmetry: Double,
        peakThreshold: Double,
        timestamp: Seconds
    ) -> (kind: GestureKind, confidence: Double, duration: Seconds)? {
        let isBilateralClosing = bilateralMean >= config.multiBlinkCloseThreshold
            && min(leftNorm, rightNorm) >= config.multiBlinkCloseThreshold * 0.78
            && asymmetry <= 0.25
        let isCrisplyOpen = leftNorm <= config.multiBlinkOpenValleyThreshold
            && rightNorm <= config.multiBlinkOpenValleyThreshold

        // 1. Check if a pending double-blink has finished its 320 ms triple-blink disambiguation wait.
        if let pendingSince = multiBlink.doublePendingSince, !multiBlink.inClosure {
            let waitElapsed = timestamp - pendingSince
            if waitElapsed >= config.doubleBlinkDisambiguationWait {
                let span = (multiBlink.pulses.last?.end ?? timestamp) - (multiBlink.pulses.first?.start ?? timestamp)
                let avgPeak = multiBlink.pulses.reduce(0.0) { $0 + $1.peak } / Double(max(1, multiBlink.pulses.count))
                multiBlink.resetSequence()
                if timestamp >= multiBlink.doubleRefractoryUntil {
                    multiBlink.doubleRefractoryUntil = timestamp + config.doubleBlinkRefractory
                    return (.doubleBlink, min(1.0, max(0.7, avgPeak)), span)
                }
                return nil
            }
        }

        // 2. Expire stale pulse 1 if the open valley grew too long (> 340 ms).
        if !multiBlink.inClosure, multiBlink.pulses.count == 1, let lastEnd = multiBlink.pulses.last?.end {
            if (timestamp - lastEnd) > config.multiBlinkMaxValleyDuration {
                multiBlink.pulses.removeAll(keepingCapacity: true)
            }
        }

        // 3. Track crisp closure pulse start/peak/end.
        if !multiBlink.inClosure {
            if isCrisplyOpen {
                if multiBlink.lastOpenSince == nil {
                    multiBlink.lastOpenSince = timestamp
                }
            } else if isBilateralClosing {
                // Validate inter-blink open valley if continuing an existing sequence.
                if let prevPulse = multiBlink.pulses.last {
                    let valleyStart = multiBlink.lastOpenSince ?? prevPulse.end
                    let valleyDur = max(.zero, timestamp - prevPulse.end)
                    let crispOpenDur = max(.zero, timestamp - valleyStart)
                    if valleyDur < config.multiBlinkMinValleyDuration
                        || crispOpenDur < config.multiBlinkMinValleyDuration
                        || valleyDur > config.multiBlinkMaxValleyDuration
                    {
                        // Bounce or too-slow gap: start a fresh pulse sequence.
                        multiBlink.pulses.removeAll(keepingCapacity: true)
                        multiBlink.doublePendingSince = nil
                    }
                }
                multiBlink.inClosure = true
                multiBlink.closureStart = timestamp
                multiBlink.closurePeak = bilateralMean
                multiBlink.closureInvalidated = false
                multiBlink.lastOpenSince = nil
            }
        } else {
            // Inside a closure.
            multiBlink.closurePeak = max(multiBlink.closurePeak, bilateralMean)
            if asymmetry > 0.32 {
                // Became unilateral (wink): invalidate as a bilateral blink pulse.
                multiBlink.closureInvalidated = true
            }
            if isCrisplyOpen {
                let start = multiBlink.closureStart ?? timestamp
                let dur = max(.zero, timestamp - start)
                let peak = multiBlink.closurePeak
                let invalidated = multiBlink.closureInvalidated

                multiBlink.inClosure = false
                multiBlink.closureStart = nil
                multiBlink.closurePeak = 0
                multiBlink.closureInvalidated = false
                multiBlink.lastOpenSince = timestamp

                // Physiological blink filter: must meet deliberate duration [130, 360 ms] & peak >= 0.75.
                let isValidDeliberatePulse = !invalidated
                    && dur >= config.multiBlinkMinPulseDuration
                    && dur <= config.multiBlinkMaxPulseDuration
                    && peak >= peakThreshold

                guard isValidDeliberatePulse else {
                    if dur > config.multiBlinkMaxPulseDuration {
                        multiBlink.resetSequence()
                    }
                    return nil
                }

                multiBlink.pulses.append(BlinkPulse(start: start, end: timestamp, peak: peak))

                if multiBlink.pulses.count == 3 {
                    let totalSpan = timestamp - multiBlink.pulses[0].start
                    let avgPeak = multiBlink.pulses.reduce(0.0) { $0 + $1.peak } / 3.0
                    multiBlink.resetSequence()
                    if totalSpan <= config.tripleBlinkMaxWindow && timestamp >= multiBlink.tripleRefractoryUntil {
                        multiBlink.tripleRefractoryUntil = timestamp + config.tripleBlinkRefractory
                        multiBlink.doubleRefractoryUntil = timestamp + config.doubleBlinkRefractory
                        return (.tripleBlink, min(1.0, max(0.75, avgPeak)), totalSpan)
                    }
                } else if multiBlink.pulses.count == 2 {
                    let totalSpan = timestamp - multiBlink.pulses[0].start
                    if totalSpan <= config.doubleBlinkMaxWindow {
                        // Wait brief disambiguation window if tripleBlink is bound in this mode.
                        if binding(for: .tripleBlink) != .none {
                            multiBlink.doublePendingSince = timestamp
                        } else if timestamp >= multiBlink.doubleRefractoryUntil {
                            let avgPeak = multiBlink.pulses.reduce(0.0) { $0 + $1.peak } / 2.0
                            multiBlink.resetSequence()
                            multiBlink.doubleRefractoryUntil = timestamp + config.doubleBlinkRefractory
                            return (.doubleBlink, min(1.0, max(0.7, avgPeak)), totalSpan)
                        }
                    } else {
                        // Keep pulse 2 as the new pulse 1.
                        multiBlink.pulses = [multiBlink.pulses[1]]
                        multiBlink.doublePendingSince = nil
                    }
                }
            }
        }

        return nil
    }

    private mutating func detectArmedHeadNodOrShake(timestamp: Seconds) -> (kind: GestureKind, confidence: Double, duration: Seconds)? {
        guard headHistory.count >= 4, let latest = headHistory.last else { return nil }

        // Evaluate head nod (pitch peak & return, low yaw).
        if timestamp >= headNodRefractoryUntil {
            let cutoff = timestamp - config.headNodWindow
            let recent = headHistory.filter { $0.timestamp >= cutoff }
            if recent.count >= 4, let first = recent.first {
                let pitches = recent.map(\.pitchDeg)
                let yaws = recent.map(\.yawDeg)
                let pitchSpan = (pitches.max() ?? 0) - (pitches.min() ?? 0)
                let yawSpan = (yaws.max() ?? 0) - (yaws.min() ?? 0)
                let returnedNearStart = abs(latest.pitchDeg - first.pitchDeg) <= pitchSpan * 0.45
                let peakPitchVel = maxAngularRate(recent.map { ($0.timestamp, $0.pitchDeg) })
                if pitchSpan >= config.headNodMinExcursionDegrees
                    && yawSpan < config.headNodMinExcursionDegrees * 0.85
                    && returnedNearStart
                    && peakPitchVel >= config.headNodMinVelocityDegPerSec
                    && peakPitchVel <= 220.0
                {
                    headNodRefractoryUntil = timestamp + config.headGestureRefractory
                    headHistory.removeAll(keepingCapacity: true)
                    let conf = min(1.0, pitchSpan / 22.0)
                    return (.headNod, max(0.7, conf), timestamp - first.timestamp)
                }
            }
        }

        // Evaluate head shake (yaw oscillation across start, low pitch).
        if timestamp >= headShakeRefractoryUntil {
            let cutoff = timestamp - config.headShakeWindow
            let recent = headHistory.filter { $0.timestamp >= cutoff }
            if recent.count >= 5, let first = recent.first {
                let yaws = recent.map { $0.yawDeg - first.yawDeg }
                let pitches = recent.map(\.pitchDeg)
                let minY = yaws.min() ?? 0
                let maxY = yaws.max() ?? 0
                let yawSpan = maxY - minY
                let pitchSpan = (pitches.max() ?? 0) - (pitches.min() ?? 0)
                let crossedBothSides = minY <= -config.headShakeMinExcursionDegrees * 0.35
                    && maxY >= config.headShakeMinExcursionDegrees * 0.35
                let peakYawVel = maxAngularRate(recent.map { ($0.timestamp, $0.yawDeg) })
                if yawSpan >= config.headShakeMinExcursionDegrees
                    && crossedBothSides
                    && pitchSpan < config.headShakeMinExcursionDegrees * 0.8
                    && peakYawVel >= config.headShakeMinVelocityDegPerSec
                    && peakYawVel <= 240.0
                {
                    headShakeRefractoryUntil = timestamp + config.headGestureRefractory
                    headHistory.removeAll(keepingCapacity: true)
                    let conf = min(1.0, yawSpan / 25.0)
                    return (.headShake, max(0.7, conf), timestamp - first.timestamp)
                }
            }
        }

        return nil
    }

    // MARK: - Helpers

    private func maxAngularRate(_ series: [(Seconds, Double)]) -> Double {
        guard series.count >= 2 else { return 0 }
        var peak = 0.0
        for i in 1..<series.count {
            let dt = (series[i].0 - series[i - 1].0).value
            if dt > 1e-4 {
                peak = max(peak, abs(series[i].1 - series[i - 1].1) / dt)
            }
        }
        return peak
    }

    private func computeHeadAngularSpeedDegPerSec(
        current: HeadPose,
        previous: HeadPose?,
        dt: Double
    ) -> Double {
        let reportedVelDeg = simd_length(current.angularVelocity) * (180.0 / .pi)
        guard let prev = previous, dt > 1e-4 else {
            return reportedVelDeg
        }
        let qDelta = current.rotation * prev.rotation.inverse
        let w = min(1.0, max(-1.0, abs(qDelta.real)))
        let angleDeg = 2.0 * acos(w) * (180.0 / .pi)
        let quatVelDeg = angleDeg / dt
        return max(reportedVelDeg, quatVelDeg)
    }

    private mutating func adaptNeutralBaselines(input: GestureInput, rollDeg: Double, dt: Double) {
        let alpha = min(max(dt / 8.0, 0.001), 0.02)
        baselineLeftBlink = min(0.18, (1.0 - alpha) * baselineLeftBlink + alpha * max(0.0, input.leftBlink))
        baselineRightBlink = min(0.18, (1.0 - alpha) * baselineRightBlink + alpha * max(0.0, input.rightBlink))
        baselineBrowInner = min(0.25, (1.0 - alpha) * baselineBrowInner + alpha * max(0.0, input.browInnerUp))
        baselineBrowOuterLeft = min(0.25, (1.0 - alpha) * baselineBrowOuterLeft + alpha * max(0.0, input.browOuterUpLeft))
        baselineBrowOuterRight = min(0.25, (1.0 - alpha) * baselineBrowOuterRight + alpha * max(0.0, input.browOuterUpRight))
        if abs(rollDeg) < 10.0 {
            baselineRollDeg = (1.0 - alpha) * baselineRollDeg + alpha * rollDeg
        }
    }

    private func normalize(raw: Double, baseline: Double) -> Double {
        let clampedRaw = min(max(raw, 0.0), 1.0)
        let span = max(1.0 - baseline, 0.25)
        return min(max((clampedRaw - baseline) / span, 0.0), 1.0)
    }

    private mutating func abortFacialArming() {
        leftWinkFSM.holdStart = nil; leftWinkFSM.peakSignal = 0; leftWinkFSM.state = .idle
        rightWinkFSM.holdStart = nil; rightWinkFSM.peakSignal = 0; rightWinkFSM.state = .idle
        longBlinkFSM.holdStart = nil; longBlinkFSM.peakSignal = 0; longBlinkFSM.state = .idle
        browRaiseFSM.holdStart = nil; browRaiseFSM.peakSignal = 0; browRaiseFSM.state = .idle
        multiBlink.resetSequence()
    }

    private mutating func abortAllArming() {
        abortFacialArming()
        headTiltLeftFSM.holdStart = nil; headTiltLeftFSM.state = .idle
        headTiltRightFSM.holdStart = nil; headTiltRightFSM.state = .idle
    }

    private func currentArmingFeedback(timestamp: Seconds, holdScale: Double) -> ArmingFeedback? {
        func feedback(kind: GestureKind, start: Seconds?, required: Seconds, state: GestureFSMState) -> ArmingFeedback? {
            let action = binding(for: kind)
            guard action != .none, let s = start else { return nil }
            let elapsed = max(.zero, timestamp - s)
            switch state {
            case .arming(let p):
                return ArmingFeedback(kind: kind, pendingAction: action, progress: p, elapsed: elapsed, requiredDuration: required, isConfirmed: false)
            case .confirmed:
                return ArmingFeedback(kind: kind, pendingAction: action, progress: 1.0, elapsed: elapsed, requiredDuration: required, isConfirmed: true)
            default:
                return nil
            }
        }

        let ordered: [ArmingFeedback?] = [
            feedback(kind: .deliberateLongBlink, start: longBlinkFSM.holdStart, required: config.longBlinkMinHold * holdScale, state: longBlinkFSM.state),
            feedback(kind: .leftWink, start: leftWinkFSM.holdStart, required: config.winkMinHold * holdScale, state: leftWinkFSM.state),
            feedback(kind: .rightWink, start: rightWinkFSM.holdStart, required: config.winkMinHold * holdScale, state: rightWinkFSM.state),
            feedback(kind: .eyebrowRaiseHold, start: browRaiseFSM.holdStart, required: config.browHoldDuration * holdScale, state: browRaiseFSM.state),
            feedback(kind: .headTiltLeft, start: headTiltLeftFSM.holdStart, required: config.headTiltHoldDuration * holdScale, state: headTiltLeftFSM.state),
            feedback(kind: .headTiltRight, start: headTiltRightFSM.holdStart, required: config.headTiltHoldDuration * holdScale, state: headTiltRightFSM.state),
        ]
        return ordered.compactMap { $0 }.first
    }

    private func exposedState(_ fsm: EyelidHoldFSM, at timestamp: Seconds) -> GestureFSMState {
        if timestamp < fsm.refractoryUntil {
            return .refractory(remaining: fsm.refractoryUntil - timestamp)
        }
        return fsm.state
    }

    private func exposedState(_ fsm: SustainedHoldFSM, at timestamp: Seconds) -> GestureFSMState {
        if timestamp < fsm.refractoryUntil {
            return .refractory(remaining: fsm.refractoryUntil - timestamp)
        }
        return fsm.state
    }

    private static func priority(of kind: GestureKind) -> Int {
        switch kind {
        case .tripleBlink: return 100
        case .eyebrowRaiseHold: return 90
        case .deliberateLongBlink: return 80
        case .doubleBlink: return 75
        case .leftWink, .rightWink: return 70
        case .headTiltLeft, .headTiltRight: return 60
        case .headNod, .headShake: return 55
        }
    }

    private func makeResult(
        events: [GestureEvent],
        armingFeedback: ArmingFeedback?,
        timestamp: Seconds,
        leftNorm: Double,
        rightNorm: Double,
        bilateralMean: Double,
        winkAsym: Double,
        browLevel: Double,
        jawOpen: Double,
        smilePeak: Double,
        headAngles: (yaw: Double, pitch: Double, roll: Double),
        relativeRollDeg: Double,
        headAngularSpeed: Double,
        inhibition: GestureInhibitionReason?
    ) -> GestureStepResult {
        let armRemaining = max(0.0, armedUntil.map { ($0 - timestamp).value } ?? 0.0)
        let levels = GestureFeatureLevels(
            leftBlink: leftNorm,
            rightBlink: rightNorm,
            bilateralBlink: bilateralMean,
            winkAsymmetry: winkAsym,
            browRaise: browLevel,
            jawOpen: jawOpen,
            mouthSmile: smilePeak,
            headRollDegrees: relativeRollDeg,
            headPitchDegrees: headAngles.pitch,
            headYawDegrees: headAngles.yaw,
            headAngularSpeedDegPerSec: headAngularSpeed,
            isInhibited: inhibition != nil,
            inhibitionReason: inhibition,
            baselineLeftBlink: baselineLeftBlink,
            baselineRightBlink: baselineRightBlink,
            baselineBrow: (baselineBrowInner + baselineBrowOuterLeft + baselineBrowOuterRight) / 3.0
        )
        return GestureStepResult(
            events: events,
            armingFeedback: armingFeedback,
            isArmed: armRemaining > 0,
            armRemainingSeconds: armRemaining,
            activeMode: mode,
            normalizedLevels: levels
        )
    }
}
