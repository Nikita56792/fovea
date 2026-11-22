import Foundation
import FoveaCore

/// Output classification of eyelid state from ``BlinkDetector``.
public enum BlinkState: Sendable, Equatable, Codable {
    /// Both eyes are comfortably open.
    case open
    /// Eyelids have begun descending toward closure (pre-blink drag zone).
    case closing
    /// Both eyes are closed for the given continuous duration.
    case closed(duration: Seconds)
    /// Eyelids are lifting back open (post-blink drag guard zone).
    case reopening
    /// Left eye closed while right eye remains open.
    case leftWink
    /// Right eye closed while left eye remains open.
    case rightWink

    public var isClosedOrWink: Bool {
        switch self {
        case .closed, .leftWink, .rightWink: return true
        case .open, .closing, .reopening: return false
        }
    }
}

/// Gate policy telling downstream gaze filters how to handle the current frame.
public enum BlinkGatePolicy: String, Sendable, Equatable, Codable {
    /// Eyes are cleanly open; pass the gaze measurement through normally.
    case passThrough
    /// Closing/reopening edge, wink, or short blink (<= 200 ms): reject the raw gaze
    /// frame to suppress downward eyelid-drag spikes and hold/extrapolate the last clean
    /// pre-blink fixation.
    case holdPreBlink
    /// Prolonged bilateral closure (> 200 ms): emit `.blink` tracking state.
    case gateBlink
}

/// Raw per-frame eyelid measurements fed into ``BlinkDetector``.
///
/// Any combination of EAR (Eye Aspect Ratio), MediaPipe blendshapes (`eyeBlinkLeft`,
/// `eyeBlinkRight` in `0...1` where `1` = closed), or `EyeObservation.openness`
/// (`0...1` where `1` = open) may be provided. When both EAR and blendshapes are
/// supplied, ``BlinkDetector`` fuses them with adaptive open-eye baselines.
public struct BlinkInput: Sendable, Equatable {
    public var timestamp: Seconds
    /// Left Eye Aspect Ratio (typical open ~0.26–0.36, closed ~0.04–0.12).
    public var leftEAR: Double?
    /// Right Eye Aspect Ratio.
    public var rightEAR: Double?
    /// MediaPipe `eyeBlinkLeft` blendshape (`0` = open, `1` = closed).
    public var leftBlendshape: Double?
    /// MediaPipe `eyeBlinkRight` blendshape (`0` = open, `1` = closed).
    public var rightBlendshape: Double?
    /// Optional fallback openness from ``EyeObservation`` (`1` = open, `0` = closed).
    public var leftOpenness: Double?
    /// Optional fallback openness from ``EyeObservation`` (`1` = open, `0` = closed).
    public var rightOpenness: Double?

    public init(
        timestamp: Seconds,
        leftEAR: Double? = nil,
        rightEAR: Double? = nil,
        leftBlendshape: Double? = nil,
        rightBlendshape: Double? = nil,
        leftOpenness: Double? = nil,
        rightOpenness: Double? = nil
    ) {
        self.timestamp = timestamp
        self.leftEAR = leftEAR
        self.rightEAR = rightEAR
        self.leftBlendshape = leftBlendshape
        self.rightBlendshape = rightBlendshape
        self.leftOpenness = leftOpenness
        self.rightOpenness = rightOpenness
    }

    /// Synthesizes a ``BlinkInput`` from the eye openness fields of a ``GazeSample``.
    public init(sample: GazeSample) {
        self.timestamp = sample.timestamp
        self.leftEAR = nil
        self.rightEAR = nil
        self.leftBlendshape = nil
        self.rightBlendshape = nil
        self.leftOpenness = sample.leftEye?.openness
        self.rightOpenness = sample.rightEye?.openness
    }
}

/// Per-frame output of ``BlinkDetector``.
public struct BlinkOutput: Sendable, Equatable {
    public let state: BlinkState
    public let policy: BlinkGatePolicy
    /// Fused normalized closure for the left eye (`0` = baseline open, `1` = fully closed).
    public let leftClosure: Double
    /// Fused normalized closure for the right eye (`0` = baseline open, `1` = fully closed).
    public let rightClosure: Double
    /// Continuous closure duration while closed or winking; `.zero` otherwise.
    public let closureDuration: Seconds
    /// True when the current frame lies on a closing/reopening edge where eyelid drag
    /// corrupts vertical gaze estimates and must be suppressed.
    public let isEyelidDragSuppressed: Bool
    /// Current adaptive open-eye EAR baseline for the left eye.
    public let baselineLeftEAR: Double
    /// Current adaptive open-eye EAR baseline for the right eye.
    public let baselineRightEAR: Double

    public init(
        state: BlinkState,
        policy: BlinkGatePolicy,
        leftClosure: Double,
        rightClosure: Double,
        closureDuration: Seconds,
        isEyelidDragSuppressed: Bool,
        baselineLeftEAR: Double,
        baselineRightEAR: Double
    ) {
        self.state = state
        self.policy = policy
        self.leftClosure = leftClosure
        self.rightClosure = rightClosure
        self.closureDuration = closureDuration
        self.isEyelidDragSuppressed = isEyelidDragSuppressed
        self.baselineLeftEAR = baselineLeftEAR
        self.baselineRightEAR = baselineRightEAR
    }
}

/// Fuses Eye Aspect Ratio (EAR) and MediaPipe eye-blink blendshapes with hysteresis
/// thresholds, adaptive open-eye baselines, and edge-frame eyelid-drag rejection.
///
/// Blink-gate policy:
/// - Closing & reopening edge frames (1–2 frames on each side): suppresses downward
///   eyelid-drag gaze spikes via ``BlinkGatePolicy/holdPreBlink``.
/// - Short bilateral blinks (`<= 200 ms`): holds/extrapolates the last clean pre-blink
///   fixation without breaking fixation continuity.
/// - Longer closures (`> 200 ms`): emits ``BlinkGatePolicy/gateBlink`` so downstream
///   stages mark `TrackingState.blink`.
public struct BlinkDetector: Sendable {

    public struct Configuration: Sendable, Equatable, Codable {
        /// Weight of MediaPipe blendshape when both EAR and blendshape are present (`0...1`).
        public var blendshapeWeight: Double
        /// Hysteresis upper threshold on fused closure to enter `.closed`.
        public var closeThreshold: Double
        /// Hysteresis lower threshold on fused closure to exit `.closed` into `.reopening`.
        public var reopenThreshold: Double
        /// Closure level that triggers early `.closing` edge detection.
        public var closingEdgeThreshold: Double
        /// Closure level below which an eye is considered fully clear and open again.
        public var openClearThreshold: Double
        /// Minimum upward closure rate (`1/s`) to trigger early `.closing` edge detection.
        public var closingVelocityThreshold: Double
        /// Active-eye closure threshold for wink detection.
        public var winkActiveThreshold: Double
        /// Maximum contralateral-eye closure allowed during a wink.
        public var winkOtherMaxThreshold: Double
        /// Minimum `|leftClosure - rightClosure|` asymmetry for a wink.
        public var winkAsymmetryMin: Double
        /// Maximum bilateral blink duration held smoothly before switching to `.gateBlink`.
        public var shortBlinkHoldLimit: Seconds
        /// Maximum single-eye wink duration held smoothly before switching to `.gateBlink`.
        public var winkHoldLimit: Seconds
        /// Number of post-blink reopening frames rejected to suppress eyelid-drag spikes (1–2).
        public var reopeningGuardFrames: Int
        /// Maximum time allowed in `.closing` without reaching `.closed` before recovering.
        public var maxClosingEdgeDuration: Seconds
        /// Initial open-eye EAR prior before personal adaptation converges.
        public var initialOpenEAR: Double
        /// Fraction of open-eye EAR corresponding to a fully closed eye.
        public var closedEARRatio: Double
        /// EMA time constant (seconds) for adapting open-eye baselines while eyes are open.
        public var baselineAdaptationSeconds: Double
        /// Maximum closure value at which the open-eye baseline is allowed to adapt.
        public var baselineUpdateMaxClosure: Double

        public init(
            blendshapeWeight: Double = 0.65,
            closeThreshold: Double = 0.62,
            reopenThreshold: Double = 0.32,
            closingEdgeThreshold: Double = 0.28,
            openClearThreshold: Double = 0.18,
            closingVelocityThreshold: Double = 1.6,
            winkActiveThreshold: Double = 0.68,
            winkOtherMaxThreshold: Double = 0.28,
            winkAsymmetryMin: Double = 0.40,
            shortBlinkHoldLimit: Seconds = .milliseconds(200),
            winkHoldLimit: Seconds = .milliseconds(800),
            reopeningGuardFrames: Int = 2,
            maxClosingEdgeDuration: Seconds = .milliseconds(220),
            initialOpenEAR: Double = 0.30,
            closedEARRatio: Double = 0.30,
            baselineAdaptationSeconds: Double = 6.0,
            baselineUpdateMaxClosure: Double = 0.18
        ) {
            self.blendshapeWeight = blendshapeWeight
            self.closeThreshold = closeThreshold
            self.reopenThreshold = reopenThreshold
            self.closingEdgeThreshold = closingEdgeThreshold
            self.openClearThreshold = openClearThreshold
            self.closingVelocityThreshold = closingVelocityThreshold
            self.winkActiveThreshold = winkActiveThreshold
            self.winkOtherMaxThreshold = winkOtherMaxThreshold
            self.winkAsymmetryMin = winkAsymmetryMin
            self.shortBlinkHoldLimit = shortBlinkHoldLimit
            self.winkHoldLimit = winkHoldLimit
            self.reopeningGuardFrames = max(1, reopeningGuardFrames)
            self.maxClosingEdgeDuration = maxClosingEdgeDuration
            self.initialOpenEAR = initialOpenEAR
            self.closedEARRatio = closedEARRatio
            self.baselineAdaptationSeconds = baselineAdaptationSeconds
            self.baselineUpdateMaxClosure = baselineUpdateMaxClosure
        }
    }

    public var config: Configuration

    private var state: BlinkState = .open
    private var baselineLeftEAR: Double
    private var baselineRightEAR: Double
    private var baselineLeftBS: Double = 0.0
    private var baselineRightBS: Double = 0.0
    private var hasObservedLeftEAR = false
    private var hasObservedRightEAR = false

    private var lastTimestamp: Seconds?
    private var lastMeanClosure: Double = 0.0
    private var closureStartTimestamp: Seconds?
    private var closingStartTimestamp: Seconds?
    private var reopeningFramesRemaining: Int = 0
    private var reopeningElapsedFrames: Int = 0

    public init(config: Configuration = Configuration()) {
        self.config = config
        self.baselineLeftEAR = config.initialOpenEAR
        self.baselineRightEAR = config.initialOpenEAR
    }

    /// Resets transient blink state while preserving the learned personal baselines
    /// unless `resetBaselines` is true.
    public mutating func reset(resetBaselines: Bool = false) {
        state = .open
        lastTimestamp = nil
        lastMeanClosure = 0.0
        closureStartTimestamp = nil
        closingStartTimestamp = nil
        reopeningFramesRemaining = 0
        reopeningElapsedFrames = 0
        if resetBaselines {
            baselineLeftEAR = config.initialOpenEAR
            baselineRightEAR = config.initialOpenEAR
            baselineLeftBS = 0.0
            baselineRightBS = 0.0
            hasObservedLeftEAR = false
            hasObservedRightEAR = false
        }
    }

    public var currentState: BlinkState { state }

    /// Processes one frame of eyelid metrics and returns the fused blink state & gate policy.
    public mutating func update(_ input: BlinkInput) -> BlinkOutput {
        let dt: Double
        if let prev = lastTimestamp {
            let rawDT = (input.timestamp - prev).value
            dt = rawDT > 0 ? min(rawDT, 0.5) : 1.0 / 60.0
        } else {
            dt = 1.0 / 60.0
        }

        // Seed EAR baselines on first valid open-looking observation so individuals with
        // naturally narrower or wider palpebral fissures converge immediately.
        if !hasObservedLeftEAR, let ear = input.leftEAR, ear > 0.16 {
            baselineLeftEAR = ear
            hasObservedLeftEAR = true
        }
        if !hasObservedRightEAR, let ear = input.rightEAR, ear > 0.16 {
            baselineRightEAR = ear
            hasObservedRightEAR = true
        }

        let leftClosure = fusedClosure(
            ear: input.leftEAR,
            baselineEAR: baselineLeftEAR,
            blendshape: input.leftBlendshape,
            baselineBS: baselineLeftBS,
            openness: input.leftOpenness
        )
        let rightClosure = fusedClosure(
            ear: input.rightEAR,
            baselineEAR: baselineRightEAR,
            blendshape: input.rightBlendshape,
            baselineBS: baselineRightBS,
            openness: input.rightOpenness
        )

        let meanClosure = 0.5 * (leftClosure + rightClosure)
        let minClosure = min(leftClosure, rightClosure)
        let maxClosure = max(leftClosure, rightClosure)
        let closureVelocity = lastTimestamp != nil ? (meanClosure - lastMeanClosure) / max(dt, 1e-4) : 0.0

        let isBilateralClosed = meanClosure >= config.closeThreshold
            && minClosure >= config.closeThreshold * 0.78
        let isLeftWink = leftClosure >= config.winkActiveThreshold
            && rightClosure <= config.winkOtherMaxThreshold
            && (leftClosure - rightClosure) >= config.winkAsymmetryMin
        let isRightWink = rightClosure >= config.winkActiveThreshold
            && leftClosure <= config.winkOtherMaxThreshold
            && (rightClosure - leftClosure) >= config.winkAsymmetryMin

        var isEyelidDragSuppressed = false
        var closureDuration: Seconds = .zero
        var policy: BlinkGatePolicy = .passThrough

        switch state {
        case .open:
            if isLeftWink {
                state = .leftWink
                closureStartTimestamp = input.timestamp
                isEyelidDragSuppressed = true
                policy = .holdPreBlink
            } else if isRightWink {
                state = .rightWink
                closureStartTimestamp = input.timestamp
                isEyelidDragSuppressed = true
                policy = .holdPreBlink
            } else if isBilateralClosed {
                state = .closed(duration: .zero)
                closureStartTimestamp = input.timestamp
                isEyelidDragSuppressed = true
                policy = .holdPreBlink
            } else if maxClosure >= config.closingEdgeThreshold
                && (closureVelocity >= config.closingVelocityThreshold || meanClosure >= config.closingEdgeThreshold + 0.06)
            {
                state = .closing
                closingStartTimestamp = input.timestamp
                isEyelidDragSuppressed = true
                policy = .holdPreBlink
            } else {
                state = .open
                policy = .passThrough
                adaptBaselines(input: input, leftClosure: leftClosure, rightClosure: rightClosure, dt: dt)
            }

        case .closing:
            isEyelidDragSuppressed = true
            if isBilateralClosed {
                let start = closingStartTimestamp ?? input.timestamp
                closureStartTimestamp = start
                closureDuration = max(.zero, input.timestamp - start)
                state = .closed(duration: closureDuration)
                policy = closureDuration <= config.shortBlinkHoldLimit ? .holdPreBlink : .gateBlink
            } else if isLeftWink {
                closureStartTimestamp = input.timestamp
                state = .leftWink
                policy = .holdPreBlink
            } else if isRightWink {
                closureStartTimestamp = input.timestamp
                state = .rightWink
                policy = .holdPreBlink
            } else if maxClosure <= config.openClearThreshold {
                // Aborted blink / brief twitch: guard 1 frame on recovery.
                state = .reopening
                reopeningFramesRemaining = 0
                reopeningElapsedFrames = 0
                policy = .holdPreBlink
            } else {
                let elapsed = input.timestamp - (closingStartTimestamp ?? input.timestamp)
                if elapsed > config.maxClosingEdgeDuration {
                    // User is mildly squinting rather than blinking; do not lock gaze indefinitely.
                    state = .open
                    closingStartTimestamp = nil
                    isEyelidDragSuppressed = false
                    policy = .passThrough
                } else {
                    policy = .holdPreBlink
                }
            }

        case .closed:
            let start = closureStartTimestamp ?? input.timestamp
            if isLeftWink {
                state = .leftWink
                closureDuration = max(.zero, input.timestamp - start)
                policy = closureDuration <= config.winkHoldLimit ? .holdPreBlink : .gateBlink
            } else if isRightWink {
                state = .rightWink
                closureDuration = max(.zero, input.timestamp - start)
                policy = closureDuration <= config.winkHoldLimit ? .holdPreBlink : .gateBlink
            } else if meanClosure < config.reopenThreshold && maxClosure < config.closeThreshold {
                // This frame itself counts as reopening guard frame #1.
                state = .reopening
                reopeningFramesRemaining = max(0, config.reopeningGuardFrames - 1)
                reopeningElapsedFrames = 0
                closureStartTimestamp = nil
                closingStartTimestamp = nil
                isEyelidDragSuppressed = true
                policy = .holdPreBlink
            } else {
                closureDuration = max(.zero, input.timestamp - start)
                state = .closed(duration: closureDuration)
                policy = closureDuration <= config.shortBlinkHoldLimit ? .holdPreBlink : .gateBlink
            }

        case .leftWink:
            let start = closureStartTimestamp ?? input.timestamp
            if isBilateralClosed {
                closureDuration = max(.zero, input.timestamp - start)
                state = .closed(duration: closureDuration)
                policy = closureDuration <= config.shortBlinkHoldLimit ? .holdPreBlink : .gateBlink
            } else if leftClosure < config.reopenThreshold {
                state = .reopening
                reopeningFramesRemaining = max(0, config.reopeningGuardFrames - 1)
                reopeningElapsedFrames = 0
                closureStartTimestamp = nil
                isEyelidDragSuppressed = true
                policy = .holdPreBlink
            } else {
                closureDuration = max(.zero, input.timestamp - start)
                policy = closureDuration <= config.winkHoldLimit ? .holdPreBlink : .gateBlink
            }

        case .rightWink:
            let start = closureStartTimestamp ?? input.timestamp
            if isBilateralClosed {
                closureDuration = max(.zero, input.timestamp - start)
                state = .closed(duration: closureDuration)
                policy = closureDuration <= config.shortBlinkHoldLimit ? .holdPreBlink : .gateBlink
            } else if rightClosure < config.reopenThreshold {
                state = .reopening
                reopeningFramesRemaining = max(0, config.reopeningGuardFrames - 1)
                reopeningElapsedFrames = 0
                closureStartTimestamp = nil
                isEyelidDragSuppressed = true
                policy = .holdPreBlink
            } else {
                closureDuration = max(.zero, input.timestamp - start)
                policy = closureDuration <= config.winkHoldLimit ? .holdPreBlink : .gateBlink
            }

        case .reopening:
            reopeningElapsedFrames += 1
            if isBilateralClosed {
                closureStartTimestamp = input.timestamp
                state = .closed(duration: .zero)
                isEyelidDragSuppressed = true
                policy = .holdPreBlink
            } else if isLeftWink {
                closureStartTimestamp = input.timestamp
                state = .leftWink
                isEyelidDragSuppressed = true
                policy = .holdPreBlink
            } else if isRightWink {
                closureStartTimestamp = input.timestamp
                state = .rightWink
                isEyelidDragSuppressed = true
                policy = .holdPreBlink
            } else if reopeningFramesRemaining > 0 {
                reopeningFramesRemaining -= 1
                isEyelidDragSuppressed = true
                policy = .holdPreBlink
            } else if maxClosure <= config.openClearThreshold || reopeningElapsedFrames >= config.reopeningGuardFrames + 2 {
                state = .open
                isEyelidDragSuppressed = false
                policy = .passThrough
                adaptBaselines(input: input, leftClosure: leftClosure, rightClosure: rightClosure, dt: dt)
            } else {
                isEyelidDragSuppressed = true
                policy = .holdPreBlink
            }
        }

        lastTimestamp = input.timestamp
        lastMeanClosure = meanClosure

        return BlinkOutput(
            state: state,
            policy: policy,
            leftClosure: leftClosure,
            rightClosure: rightClosure,
            closureDuration: closureDuration,
            isEyelidDragSuppressed: isEyelidDragSuppressed,
            baselineLeftEAR: baselineLeftEAR,
            baselineRightEAR: baselineRightEAR
        )
    }

    // MARK: - Signal Fusion & Baseline Adaptation

    private func fusedClosure(
        ear: Double?,
        baselineEAR: Double,
        blendshape: Double?,
        baselineBS: Double,
        openness: Double?
    ) -> Double {
        let earClosure: Double? = ear.map { value in
            let closedEAR = baselineEAR * config.closedEARRatio
            let span = max(baselineEAR - closedEAR, 0.05)
            return Self.clamp01((baselineEAR - value) / span)
        }

        let bsClosure: Double? = blendshape.map { value in
            let span = max(1.0 - baselineBS, 0.25)
            return Self.clamp01((value - baselineBS) / span)
        }

        switch (earClosure, bsClosure) {
        case let (e?, b?):
            let w = Self.clamp01(config.blendshapeWeight)
            return Self.clamp01(w * b + (1.0 - w) * e)
        case let (nil, b?):
            return b
        case let (e?, nil):
            return e
        case (nil, nil):
            if let open = openness {
                return Self.clamp01(1.0 - Self.clamp01(open))
            }
            return 0.0
        }
    }

    private mutating func adaptBaselines(
        input: BlinkInput,
        leftClosure: Double,
        rightClosure: Double,
        dt: Double
    ) {
        guard leftClosure <= config.baselineUpdateMaxClosure,
              rightClosure <= config.baselineUpdateMaxClosure
        else { return }

        let alpha = min(max(dt / max(config.baselineAdaptationSeconds, 0.5), 0.001), 0.05)

        if let ear = input.leftEAR, ear >= 0.16, ear <= 0.55 {
            baselineLeftEAR = (1.0 - alpha) * baselineLeftEAR + alpha * ear
        }
        if let ear = input.rightEAR, ear >= 0.16, ear <= 0.55 {
            baselineRightEAR = (1.0 - alpha) * baselineRightEAR + alpha * ear
        }
        if let bs = input.leftBlendshape, bs <= 0.22 {
            baselineLeftBS = min(0.18, (1.0 - alpha) * baselineLeftBS + alpha * max(0.0, bs))
        }
        if let bs = input.rightBlendshape, bs <= 0.22 {
            baselineRightBS = min(0.18, (1.0 - alpha) * baselineRightBS + alpha * max(0.0, bs))
        }
    }

    private static func clamp01(_ x: Double) -> Double {
        min(max(x, 0.0), 1.0)
    }
}
