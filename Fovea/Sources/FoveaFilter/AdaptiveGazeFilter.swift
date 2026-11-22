import Foundation
import simd
import FoveaCore

// MARK: - One Euro Filter (Casiez et al., CHI 2012)

/// Scalar 1€ low-pass filter (Casiez, Roussel, Vogel — CHI 2012).
///
/// Adapts its cutoff frequency linearly with signal speed: heavily attenuates jitter at
/// rest (`minCutoff`) while reducing lag during fast motion (`beta`).
public struct OneEuroFilter: Sendable, Equatable {
    public var minCutoff: Double
    public var beta: Double
    public var dCutoff: Double
    /// Time gap beyond which the filter resets cleanly to the incoming sample.
    public var maxResetGap: Seconds

    private var lastTimestamp: Seconds?
    private var lastFilteredValue: Double = 0.0
    private var lastFilteredDerivative: Double = 0.0

    public init(
        minCutoff: Double = 1.2,
        beta: Double = 0.008,
        dCutoff: Double = 1.0,
        maxResetGap: Seconds = .milliseconds(500)
    ) {
        self.minCutoff = max(minCutoff, 1e-4)
        self.beta = max(beta, 0.0)
        self.dCutoff = max(dCutoff, 1e-4)
        self.maxResetGap = maxResetGap
    }

    public var isInitialized: Bool { lastTimestamp != nil }
    public var currentValue: Double { lastFilteredValue }

    public mutating func reset() {
        lastTimestamp = nil
        lastFilteredValue = 0.0
        lastFilteredDerivative = 0.0
    }

    /// Snaps the filter state immediately to `value` with zero residual lag.
    public mutating func snap(to value: Double, at timestamp: Seconds) {
        lastTimestamp = timestamp
        lastFilteredValue = value
        lastFilteredDerivative = 0.0
    }

    /// Filters a new scalar observation at `timestamp`.
    public mutating func filter(_ value: Double, timestamp: Seconds) -> Double {
        guard let prevTime = lastTimestamp else {
            snap(to: value, at: timestamp)
            return value
        }

        let dt = (timestamp - prevTime).value
        if dt <= 0 {
            return lastFilteredValue
        }
        if dt > maxResetGap.value {
            snap(to: value, at: timestamp)
            return value
        }

        let rawDerivative = (value - lastFilteredValue) / dt
        let alphaD = Self.smoothingFactor(dt: dt, cutoff: dCutoff)
        let filteredDerivative = Self.exponentialSmooth(alpha: alphaD, raw: rawDerivative, previous: lastFilteredDerivative)

        let adaptiveCutoff = minCutoff + beta * abs(filteredDerivative)
        let alpha = Self.smoothingFactor(dt: dt, cutoff: adaptiveCutoff)
        let filteredValue = Self.exponentialSmooth(alpha: alpha, raw: value, previous: lastFilteredValue)

        lastTimestamp = timestamp
        lastFilteredValue = filteredValue
        lastFilteredDerivative = filteredDerivative
        return filteredValue
    }

    static func smoothingFactor(dt: Double, cutoff: Double) -> Double {
        let r = 2.0 * .pi * max(cutoff, 1e-4) * dt
        return r / (r + 1.0)
    }

    static func exponentialSmooth(alpha: Double, raw: Double, previous: Double) -> Double {
        alpha * raw + (1.0 - alpha) * previous
    }
}

/// Isotropic 2D 1€ filter for screen coordinates (`SIMD2<Double>`).
///
/// Uses the Euclidean speed magnitude to drive the adaptive cutoff so diagonal eye
/// movements exhibit the exact same phase response as horizontal or vertical movements.
public struct OneEuroFilter2D: Sendable, Equatable {
    public var minCutoff: Double
    public var beta: Double
    public var dCutoff: Double
    public var maxResetGap: Seconds

    private var lastTimestamp: Seconds?
    private var lastFilteredPosition: SIMD2<Double> = .zero
    private var lastFilteredDerivative: SIMD2<Double> = .zero

    public init(
        minCutoff: Double = 1.4,
        beta: Double = 0.007,
        dCutoff: Double = 1.0,
        maxResetGap: Seconds = .milliseconds(500)
    ) {
        self.minCutoff = max(minCutoff, 1e-4)
        self.beta = max(beta, 0.0)
        self.dCutoff = max(dCutoff, 1e-4)
        self.maxResetGap = maxResetGap
    }

    public var isInitialized: Bool { lastTimestamp != nil }
    public var currentPosition: SIMD2<Double> { lastFilteredPosition }

    public mutating func reset() {
        lastTimestamp = nil
        lastFilteredPosition = .zero
        lastFilteredDerivative = .zero
    }

    public mutating func snap(to position: SIMD2<Double>, at timestamp: Seconds) {
        lastTimestamp = timestamp
        lastFilteredPosition = position
        lastFilteredDerivative = .zero
    }

    public mutating func filter(_ position: SIMD2<Double>, timestamp: Seconds) -> SIMD2<Double> {
        guard let prevTime = lastTimestamp else {
            snap(to: position, at: timestamp)
            return position
        }

        let dt = (timestamp - prevTime).value
        if dt <= 0 {
            return lastFilteredPosition
        }
        if dt > maxResetGap.value {
            snap(to: position, at: timestamp)
            return position
        }

        let rawDerivative = (position - lastFilteredPosition) / dt
        let alphaD = OneEuroFilter.smoothingFactor(dt: dt, cutoff: dCutoff)
        let filteredDerivative = alphaD * rawDerivative + (1.0 - alphaD) * lastFilteredDerivative

        let speed = simd_length(filteredDerivative)
        let adaptiveCutoff = minCutoff + beta * speed
        let alpha = OneEuroFilter.smoothingFactor(dt: dt, cutoff: adaptiveCutoff)
        let filteredPosition = alpha * position + (1.0 - alpha) * lastFilteredPosition

        lastTimestamp = timestamp
        lastFilteredPosition = filteredPosition
        lastFilteredDerivative = filteredDerivative
        return filteredPosition
    }
}

// MARK: - Adaptive 4-State 2D Kalman Filter

/// Outcome of a single ``AdaptiveKalmanFilter2D`` measurement update.
public struct KalmanUpdateResult: Sendable, Equatable {
    public let position: SIMD2<Double>
    public let velocity: SIMD2<Double>
    /// Posterior 1σ position uncertainty (isotropic RMS of `P_xx` and `P_yy`, in points).
    public let positionSigma: Double
    /// Squared Mahalanobis innovation distance `yᵀ S⁻¹ y`.
    public let mahalanobisDistanceSquared: Double
    /// True if the measurement was rejected as a single-frame outlier.
    public let wasOutlierRejected: Bool
    /// True if the filter snapped/reset (e.g., on saccade onset or 2nd consecutive outlier).
    public let didSnap: Bool
}

/// 4-state `[x, y, vx, vy]` constant-velocity Kalman filter with eye-event-adaptive
/// process noise `Q`, heteroscedastic measurement noise `R` driven by `PointOfRegard.sigma`,
/// instant saccade snap (~0 ms saccade lag), and 2-strike Mahalanobis outlier rejection.
public struct AdaptiveKalmanFilter2D: Sendable {

    public struct Configuration: Sendable, Equatable, Codable {
        /// Acceleration process noise spectral density (`pt²/s⁴`) during `.fixation`.
        public var fixationProcessNoise: Double
        /// Direct position random-walk process noise (`pt²/s`) during `.fixation`.
        /// Prevents steady-state covariance `P` from collapsing to zero when velocity damping is active,
        /// keeping Kalman gain responsive (~0.4 s) to subtle deliberate eye shifts while crushing jitter.
        public var fixationPositionRandomWalk: Double
        /// Acceleration process noise spectral density (`pt²/s⁴`) during `.pursuit`.
        public var pursuitProcessNoise: Double
        /// Acceleration process noise spectral density (`pt²/s⁴`) during `.unknown` / `.saccade`.
        public var defaultProcessNoise: Double
        /// Per-33ms velocity damping factor during `.fixation` (drives spurious drift to zero).
        public var fixationVelocityDecayPer33ms: Double
        /// Per-33ms velocity damping factor during `.pursuit` (preserves constant-velocity tracking).
        public var pursuitVelocityDecayPer33ms: Double
        /// Minimum measurement 1σ floor (`pt`) so tiny nominal sigmas do not cause numerical collapse.
        public var minMeasurementSigma: Double
        /// Default measurement 1σ (`pt`) if the upstream sample reports `sigma <= 0`.
        public var defaultMeasurementSigma: Double
        /// Chi-squared Mahalanobis gate (`d_M²`) for rejecting isolated tracker spikes (2 DOF: `16.0` ≈ 4σ).
        public var mahalanobisGateSquared: Double
        /// Consecutive outlier count at which the filter resets to the new measurement so it
        /// can never get permanently stuck.
        public var outlierResetCount: Int
        /// Maximum time gap (`s`) before resetting filter state.
        public var maxResetGap: Seconds

        public init(
            fixationProcessNoise: Double = 140.0,
            fixationPositionRandomWalk: Double = 55.0,
            pursuitProcessNoise: Double = 9_500.0,
            defaultProcessNoise: Double = 2_500.0,
            fixationVelocityDecayPer33ms: Double = 0.35,
            pursuitVelocityDecayPer33ms: Double = 0.96,
            minMeasurementSigma: Double = 10.0,
            defaultMeasurementSigma: Double = 16.0,
            mahalanobisGateSquared: Double = 16.0,
            outlierResetCount: Int = 2,
            maxResetGap: Seconds = .milliseconds(500)
        ) {
            self.fixationProcessNoise = fixationProcessNoise
            self.fixationPositionRandomWalk = max(fixationPositionRandomWalk, 0.0)
            self.pursuitProcessNoise = pursuitProcessNoise
            self.defaultProcessNoise = defaultProcessNoise
            self.fixationVelocityDecayPer33ms = fixationVelocityDecayPer33ms
            self.pursuitVelocityDecayPer33ms = pursuitVelocityDecayPer33ms
            self.minMeasurementSigma = minMeasurementSigma
            self.defaultMeasurementSigma = defaultMeasurementSigma
            self.mahalanobisGateSquared = mahalanobisGateSquared
            self.outlierResetCount = max(1, outlierResetCount)
            self.maxResetGap = maxResetGap
        }
    }

    public var config: Configuration

    /// State vector `[x, y, vx, vy]`.
    private var state: SIMD4<Double> = .zero
    /// 4×4 error covariance matrix `P` (column-major `simd_double4x4`).
    private var covariance: simd_double4x4 = matrix_identity_double4x4
    private var lastTimestamp: Seconds?
    private var consecutiveOutliers: Int = 0

    public init(config: Configuration = Configuration()) {
        self.config = config
    }

    public var isInitialized: Bool { lastTimestamp != nil }
    public var position: SIMD2<Double> { SIMD2(state.x, state.y) }
    public var velocity: SIMD2<Double> { SIMD2(state.z, state.w) }
    public var outlierStreak: Int { consecutiveOutliers }

    public var positionSigma: Double {
        let avgVar = max(0.0, 0.5 * (covariance[0][0] + covariance[1][1]))
        return avgVar.squareRoot()
    }

    public mutating func reset() {
        state = .zero
        covariance = matrix_identity_double4x4
        lastTimestamp = nil
        consecutiveOutliers = 0
    }

    /// Immediately resets position & velocity with tight measurement-derived covariance.
    public mutating func snap(
        to position: SIMD2<Double>,
        velocity: SIMD2<Double> = .zero,
        sigma: Double,
        timestamp: Seconds
    ) {
        let effSigma = effectiveSigma(sigma)
        let posVar = effSigma * effSigma
        let velVar = max(posVar * 25.0, 2_500.0)
        state = SIMD4(position.x, position.y, velocity.x, velocity.y)
        covariance = simd_double4x4(diagonal: SIMD4(posVar, posVar, velVar, velVar))
        lastTimestamp = timestamp
        consecutiveOutliers = 0
    }

    /// Runs a prediction-only step (used during brief blink holds or rejected frames).
    public mutating func predict(to timestamp: Seconds, mode: EyeMovementType) {
        guard let prev = lastTimestamp else { return }
        let dt = (timestamp - prev).value
        guard dt > 0 else { return }
        predictStep(dt: min(dt, config.maxResetGap.value), mode: mode)
        lastTimestamp = timestamp
    }

    /// Runs predict + adaptive measurement update for a new camera observation.
    public mutating func update(
        measurement: SIMD2<Double>,
        sigma: Double,
        timestamp: Seconds,
        mode: EyeMovementType
    ) -> KalmanUpdateResult {
        let effSigma = effectiveSigma(sigma)

        // First observation or long gap: initialize directly.
        guard let prevTime = lastTimestamp else {
            snap(to: measurement, velocity: .zero, sigma: effSigma, timestamp: timestamp)
            return KalmanUpdateResult(
                position: position,
                velocity: velocity,
                positionSigma: positionSigma,
                mahalanobisDistanceSquared: 0,
                wasOutlierRejected: false,
                didSnap: true
            )
        }

        let dt = (timestamp - prevTime).value
        if dt <= 0 {
            return KalmanUpdateResult(
                position: position,
                velocity: velocity,
                positionSigma: positionSigma,
                mahalanobisDistanceSquared: 0,
                wasOutlierRejected: false,
                didSnap: false
            )
        }

        if dt > config.maxResetGap.value {
            snap(to: measurement, velocity: .zero, sigma: effSigma, timestamp: timestamp)
            return KalmanUpdateResult(
                position: position,
                velocity: velocity,
                positionSigma: positionSigma,
                mahalanobisDistanceSquared: 0,
                wasOutlierRejected: false,
                didSnap: true
            )
        }

        // Instant saccade snap (~0 ms saccade lag) with zero residual velocity:
        // human saccades terminate abruptly on target, so injecting (dz/dt) velocity into a
        // 30 Hz constant-velocity model causes huge next-frame overshoot & false Mahalanobis rejection.
        if mode == .saccade {
            snap(to: measurement, velocity: .zero, sigma: effSigma, timestamp: timestamp)
            return KalmanUpdateResult(
                position: position,
                velocity: velocity,
                positionSigma: positionSigma,
                mahalanobisDistanceSquared: 0,
                wasOutlierRejected: false,
                didSnap: true
            )
        }

        // 1. Predict step.
        predictStep(dt: dt, mode: mode)
        lastTimestamp = timestamp

        // 2. Innovation y = z - H x_pred (H selects [x, y]).
        let y = measurement - SIMD2(state.x, state.y)

        // 3. Innovation covariance S = H P Hᵀ + R (2×2 symmetric positive definite).
        let rVar = effSigma * effSigma
        let s00 = covariance[0][0] + rVar
        let s01 = covariance[1][0]
        let s10 = covariance[0][1]
        let s11 = covariance[1][1] + rVar
        let detS = s00 * s11 - s01 * s10
        guard detS > 1e-12 else {
            snap(to: measurement, velocity: .zero, sigma: effSigma, timestamp: timestamp)
            return KalmanUpdateResult(
                position: position,
                velocity: velocity,
                positionSigma: positionSigma,
                mahalanobisDistanceSquared: 0,
                wasOutlierRejected: false,
                didSnap: true
            )
        }

        // Inverse of 2×2 S.
        let invDet = 1.0 / detS
        let invS00 = s11 * invDet
        let invS01 = -s01 * invDet
        let invS10 = -s10 * invDet
        let invS11 = s00 * invDet

        // Mahalanobis squared distance d² = yᵀ S⁻¹ y.
        let d2 = y.x * (invS00 * y.x + invS01 * y.y) + y.y * (invS10 * y.x + invS11 * y.y)

        // 4. Outlier gate (never gets stuck: resets after `outlierResetCount` consecutive hits).
        if d2 > config.mahalanobisGateSquared {
            consecutiveOutliers += 1
            if consecutiveOutliers < config.outlierResetCount {
                return KalmanUpdateResult(
                    position: position,
                    velocity: velocity,
                    positionSigma: positionSigma,
                    mahalanobisDistanceSquared: d2,
                    wasOutlierRejected: true,
                    didSnap: false
                )
            } else {
                // Confirmed genuine gaze relocation (e.g., missed saccade): snap cleanly.
                snap(to: measurement, velocity: .zero, sigma: effSigma, timestamp: timestamp)
                return KalmanUpdateResult(
                    position: position,
                    velocity: velocity,
                    positionSigma: positionSigma,
                    mahalanobisDistanceSquared: d2,
                    wasOutlierRejected: false,
                    didSnap: true
                )
            }
        }
        consecutiveOutliers = 0

        // 5. Kalman gain K = P Hᵀ S⁻¹ (4×2 matrix, represented as two 4-vectors kCol0, kCol1).
        // P Hᵀ is simply columns 0 and 1 of P (since P is symmetric).
        let ph0 = covariance[0]
        let ph1 = covariance[1]
        let k0 = ph0 * invS00 + ph1 * invS10
        let k1 = ph0 * invS01 + ph1 * invS11

        // 6. State update: x = x_pred + K y.
        state += k0 * y.x + k1 * y.y

        // 7. Joseph-form covariance update: P = (I - K H) P (I - K H)ᵀ + K R Kᵀ
        // Guarantees symmetry and positive semi-definiteness across long runs.
        var ikh = matrix_identity_double4x4
        ikh[0] -= k0
        ikh[1] -= k1
        let krkt = outerProduct(k0, k0) * rVar + outerProduct(k1, k1) * rVar
        let pNew = ikh * covariance * ikh.transpose + krkt
        // Enforce exact symmetry against floating-point rounding.
        covariance = 0.5 * (pNew + pNew.transpose)

        return KalmanUpdateResult(
            position: position,
            velocity: velocity,
            positionSigma: positionSigma,
            mahalanobisDistanceSquared: d2,
            wasOutlierRejected: false,
            didSnap: false
        )
    }

    // MARK: - Internals

    private mutating func predictStep(dt: Double, mode: EyeMovementType) {
        let decayPer33: Double
        let q: Double
        switch mode {
        case .fixation:
            decayPer33 = config.fixationVelocityDecayPer33ms
            q = config.fixationProcessNoise
        case .pursuit:
            decayPer33 = config.pursuitVelocityDecayPer33ms
            q = config.pursuitProcessNoise
        case .saccade, .blink, .unknown:
            decayPer33 = 0.85
            q = config.defaultProcessNoise
        }

        let dv = pow(decayPer33, dt / (1.0 / 30.0))

        // Transition matrix F (column-major):
        // x' = x + dt*vx, y' = y + dt*vy, vx' = dv*vx, vy' = dv*vy
        let f = simd_double4x4(
            SIMD4(1, 0, 0, 0),
            SIMD4(0, 1, 0, 0),
            SIMD4(dt, 0, dv, 0),
            SIMD4(0, dt, 0, dv)
        )

        let dt2 = dt * dt
        let dt3 = dt2 * dt
        let dt4 = dt2 * dt2
        let posWalk = (mode == .fixation) ? (dt * config.fixationPositionRandomWalk) : 0.0
        let qPos = 0.25 * dt4 * q + posWalk
        let qCross = 0.5 * dt3 * q
        let qVel = dt2 * q

        let qMat = simd_double4x4(
            SIMD4(qPos, 0, qCross, 0),
            SIMD4(0, qPos, 0, qCross),
            SIMD4(qCross, 0, qVel, 0),
            SIMD4(0, qCross, 0, qVel)
        )

        state = f * state
        let predictedP = f * covariance * f.transpose + qMat
        covariance = 0.5 * (predictedP + predictedP.transpose)
    }

    private func effectiveSigma(_ rawSigma: Double) -> Double {
        let base = (rawSigma.isFinite && rawSigma > 0) ? rawSigma : config.defaultMeasurementSigma
        return max(base, config.minMeasurementSigma)
    }

    private func outerProduct(_ a: SIMD4<Double>, _ b: SIMD4<Double>) -> simd_double4x4 {
        simd_double4x4(a * b.x, a * b.y, a * b.z, a * b.w)
    }
}

// MARK: - End-to-End Gaze Filter Pipeline

/// Enriched output from ``GazeFilterPipeline`` pairing the filtered ``GazeSample`` with
/// Kalman velocity and blink diagnostics for downstream consumers (e.g., ``HighRatePredictor``).
public struct FilteredGazeOutput: Sendable {
    public let sample: GazeSample
    /// Filtered 2D velocity in points per second from ``AdaptiveKalmanFilter2D``.
    public let velocityPtPerSec: SIMD2<Double>
    /// Blink detector diagnostics for this frame.
    public let blink: BlinkOutput
    /// Eye-movement classifier diagnostics for this frame.
    public let classification: EyeEventClassification
    /// True if the Kalman filter rejected this sample as a single-frame outlier.
    public let wasOutlierRejected: Bool

    public init(
        sample: GazeSample,
        velocityPtPerSec: SIMD2<Double>,
        blink: BlinkOutput,
        classification: EyeEventClassification,
        wasOutlierRejected: Bool
    ) {
        self.sample = sample
        self.velocityPtPerSec = velocityPtPerSec
        self.blink = blink
        self.classification = classification
        self.wasOutlierRejected = wasOutlierRejected
    }
}

/// Complete camera-rate gaze filtering pipeline:
/// `BlinkDetector → EyeEventClassifier → AdaptiveKalmanFilter2D → cosmetic OneEuroFilter2D`.
///
/// Prevents pre-blink and post-blink downward eyelid-drag gaze spikes by holding a clean
/// pre-blink anchor captured before eyelid descent began, snaps instantly on saccade onset
/// (`~0 ms` saccade lag), and delivers rock-steady reticle stability during fixations.
public struct GazeFilterPipeline: Sendable {

    public struct Configuration: Sendable, Equatable, Codable {
        public var blink: BlinkDetector.Configuration
        public var classifier: EyeEventClassifier.Configuration
        public var kalman: AdaptiveKalmanFilter2D.Configuration
        /// Cosmetic 1€ filter minimum cutoff (`Hz`) applied on top of Kalman during fixations.
        public var oneEuroMinCutoff: Double
        /// Cosmetic 1€ filter speed slope `beta`.
        public var oneEuroBeta: Double
        /// Cosmetic 1€ filter derivative cutoff (`Hz`).
        public var oneEuroDCutoff: Double
        /// Maximum 1σ uncertainty (`pt`) considered actionable (`.tracking`); above this
        /// the output state downgrades to `.lowConfidence`.
        public var maxActionableSigma: Points
        /// Minimum confidence considered actionable.
        public var minActionableConfidence: Double
        /// Number of clean frames to look back when anchoring a pre-blink fixation (1–2).
        public var preBlinkLookbackFrames: Int
        /// Default display scale (`pt/mm`) used to keep `millimetersX/Y` consistent when
        /// mapping filtered points back into ``PointOfRegard``.
        public var fallbackDisplayScale: DisplayScale
        /// Angular threshold (`deg`) above which an unambiguous large saccade snaps on frame 0
        /// (`0 ms` lag). Medium jumps between `mediumSpikeMinDegrees` and this value require
        /// 1-frame confirmation so isolated 1-frame tracker glitches never cause brief fly-outs.
        public var immediateSaccadeSnapDegrees: Double
        /// Lower angular bound (`deg`) for 1-frame fly-out spike suppression during steady fixation.
        public var mediumSpikeMinDegrees: Double
        /// Inner foveal stabilization radius (`pt`, ~0.29°): micro-jitter inside this band is
        /// strongly damped while still converging smoothly to the exact true fixation mean (zero bias).
        public var fixationLockInnerRadiusPoints: Double
        /// Outer foveal stabilization release radius (`pt`, ~0.92°): smooth Hermite transition
        /// from calm fixation lock to responsive tracking with zero sticky deadzone step.
        public var fixationLockOuterRadiusPoints: Double
        /// Minimum per-33ms blend factor at the center of a steady fixation (zero steady-state bias).
        public var fixationLockMinAlpha: Double
        /// Maximum per-33ms blend factor when shifting out of the foveal stabilization radius.
        public var fixationLockMaxAlpha: Double

        public init(
            blink: BlinkDetector.Configuration = .init(),
            classifier: EyeEventClassifier.Configuration = .init(),
            kalman: AdaptiveKalmanFilter2D.Configuration = .init(),
            oneEuroMinCutoff: Double = 0.75,
            oneEuroBeta: Double = 0.012,
            oneEuroDCutoff: Double = 1.0,
            maxActionableSigma: Points = Points(180),
            minActionableConfidence: Double = 0.25,
            preBlinkLookbackFrames: Int = 2,
            fallbackDisplayScale: DisplayScale = DisplayScale(pointsPerMillimeterX: 5.0197, pointsPerMillimeterY: 5.0197),
            immediateSaccadeSnapDegrees: Double = 3.8,
            mediumSpikeMinDegrees: Double = 1.45,
            fixationLockInnerRadiusPoints: Double = 14.0,
            fixationLockOuterRadiusPoints: Double = 42.0,
            fixationLockMinAlpha: Double = 0.11,
            fixationLockMaxAlpha: Double = 0.85
        ) {
            self.blink = blink
            self.classifier = classifier
            self.kalman = kalman
            self.oneEuroMinCutoff = oneEuroMinCutoff
            self.oneEuroBeta = oneEuroBeta
            self.oneEuroDCutoff = oneEuroDCutoff
            self.maxActionableSigma = maxActionableSigma
            self.minActionableConfidence = minActionableConfidence
            self.preBlinkLookbackFrames = max(1, min(preBlinkLookbackFrames, 4))
            self.fallbackDisplayScale = fallbackDisplayScale
            self.immediateSaccadeSnapDegrees = max(immediateSaccadeSnapDegrees, 1.5)
            self.mediumSpikeMinDegrees = max(mediumSpikeMinDegrees, 0.5)
            self.fixationLockInnerRadiusPoints = max(fixationLockInnerRadiusPoints, 1.0)
            self.fixationLockOuterRadiusPoints = max(fixationLockOuterRadiusPoints, fixationLockInnerRadiusPoints + 5.0)
            self.fixationLockMinAlpha = min(max(fixationLockMinAlpha, 0.02), 1.0)
            self.fixationLockMaxAlpha = min(max(fixationLockMaxAlpha, fixationLockMinAlpha), 1.0)
        }
    }

    private struct CleanAnchor: Sendable {
        let timestamp: Seconds
        let pointOfRegard: PointOfRegard
        let event: EyeMovementEvent?
        let confidence: Double
    }

    public var config: Configuration
    public private(set) var blinkDetector: BlinkDetector
    public private(set) var eventClassifier: EyeEventClassifier
    public private(set) var kalmanFilter: AdaptiveKalmanFilter2D
    public private(set) var oneEuroFilter: OneEuroFilter2D

    /// Rolling ring of the last few unambiguously open frames so a closing-edge spike on
    /// frame `N-1` can never poison the held pre-blink fixation anchor.
    private var cleanHistory: [CleanAnchor] = []
    private var activePreBlinkAnchor: CleanAnchor?
    private var lastDisplayID: UInt32?
    private var lastRawPoints: SIMD2<Double>?
    private var lastRawMillimeters: SIMD2<Double>?
    private var lastValidTimestamp: Seconds?
    private var inferredPtPerMMX: Double
    private var inferredPtPerMMY: Double // Signed: negative when AppKit Y-up vs screen mm Y-down.

    // Tobii-grade foveal fixation stabilizer, 3-sample median denoiser & 1-frame fly-out spike guard.
    private var stabilizedPosition: SIMD2<Double>?
    private var lastStabilizedPOR: PointOfRegard?
    private var lastStabilizedEvent: EyeMovementEvent?
    private var steadyFixationFrames: Int = 0
    private var pendingJumpRawPt: SIMD2<Double>?
    private var pendingJumpTimestamp: Seconds?
    private var rawFixationRing: [SIMD2<Double>] = []

    public init(config: Configuration = Configuration()) {
        self.config = config
        self.blinkDetector = BlinkDetector(config: config.blink)
        self.eventClassifier = EyeEventClassifier(config: config.classifier)
        self.kalmanFilter = AdaptiveKalmanFilter2D(config: config.kalman)
        self.oneEuroFilter = OneEuroFilter2D(
            minCutoff: config.oneEuroMinCutoff,
            beta: config.oneEuroBeta,
            dCutoff: config.oneEuroDCutoff
        )
        self.inferredPtPerMMX = config.fallbackDisplayScale.pointsPerMillimeterX
        self.inferredPtPerMMY = -config.fallbackDisplayScale.pointsPerMillimeterY
    }

    public mutating func reset(resetBaselines: Bool = false) {
        blinkDetector.reset(resetBaselines: resetBaselines)
        eventClassifier.reset()
        kalmanFilter.reset()
        oneEuroFilter.reset()
        cleanHistory.removeAll(keepingCapacity: true)
        activePreBlinkAnchor = nil
        lastDisplayID = nil
        lastRawPoints = nil
        lastRawMillimeters = nil
        lastValidTimestamp = nil
        stabilizedPosition = nil
        lastStabilizedPOR = nil
        lastStabilizedEvent = nil
        steadyFixationFrames = 0
        pendingJumpRawPt = nil
        pendingJumpTimestamp = nil
        rawFixationRing.removeAll(keepingCapacity: true)
    }

    /// Processes a raw camera-rate ``GazeSample`` (plus optional EAR / blendshape ``BlinkInput``)
    /// and returns the full ``FilteredGazeOutput``.
    public mutating func process(
        _ rawSample: GazeSample,
        blinkInput: BlinkInput? = nil
    ) -> FilteredGazeOutput {
        // 1. Handle non-tracking upstream states (warming, noFace, paused, offScreen).
        switch rawSample.state {
        case .warming, .noFace, .paused:
            if rawSample.state == .noFace || rawSample.state == .paused {
                kalmanFilter.reset()
                oneEuroFilter.reset()
                eventClassifier.reset()
                activePreBlinkAnchor = nil
                cleanHistory.removeAll(keepingCapacity: true)
                stabilizedPosition = nil
                lastStabilizedPOR = nil
                lastStabilizedEvent = nil
                steadyFixationFrames = 0
                pendingJumpRawPt = nil
                pendingJumpTimestamp = nil
                rawFixationRing.removeAll(keepingCapacity: true)
            }
            let blinkOut = BlinkOutput(
                state: blinkDetector.currentState,
                policy: .passThrough,
                leftClosure: 0,
                rightClosure: 0,
                closureDuration: .zero,
                isEyelidDragSuppressed: false,
                baselineLeftEAR: config.blink.initialOpenEAR,
                baselineRightEAR: config.blink.initialOpenEAR
            )
            let classOut = eventClassifier.classify(
                timestamp: rawSample.timestamp,
                pointOfRegard: nil,
                isBlinkGated: false
            )
            var outSample = rawSample
            outSample.event = classOut.event
            return FilteredGazeOutput(
                sample: outSample,
                velocityPtPerSec: .zero,
                blink: blinkOut,
                classification: classOut,
                wasOutlierRejected: false
            )

        case .offScreen:
            let bInput = blinkInput ?? BlinkInput(sample: rawSample)
            let blinkOut = blinkDetector.update(bInput)
            let classOut = eventClassifier.classify(
                timestamp: rawSample.timestamp,
                pointOfRegard: rawSample.pointOfRegard,
                gazeRay: rawSample.gaze,
                headPose: rawSample.head,
                isBlinkGated: blinkOut.policy == .gateBlink
            )
            var outSample = rawSample
            outSample.event = classOut.event
            return FilteredGazeOutput(
                sample: outSample,
                velocityPtPerSec: .zero,
                blink: blinkOut,
                classification: classOut,
                wasOutlierRejected: false
            )

        case .tracking, .blink, .lowConfidence:
            break
        }

        // 2. Blink & eyelid-drag detection.
        let effectiveBlinkInput = blinkInput ?? BlinkInput(sample: rawSample)
        let blinkOut = blinkDetector.update(effectiveBlinkInput)

        // 2a. Prolonged blink (> 200 ms) or upstream explicit blink gate.
        if blinkOut.policy == .gateBlink || (rawSample.state == .blink && blinkInput == nil) {
            activePreBlinkAnchor = nil
            let classOut = eventClassifier.classify(
                timestamp: rawSample.timestamp,
                pointOfRegard: nil,
                gazeRay: nil,
                headPose: rawSample.head,
                isBlinkGated: true
            )
            var outSample = rawSample
            outSample.state = .blink
            outSample.pointOfRegard = nil
            outSample.event = classOut.event
            outSample.confidence = 0.0
            return FilteredGazeOutput(
                sample: outSample,
                velocityPtPerSec: .zero,
                blink: blinkOut,
                classification: classOut,
                wasOutlierRejected: false
            )
        }

        // 2b. Short blink (<= 200 ms), closing/reopening edge, or wink:
        // hold the clean pre-blink fixation anchor to suppress eyelid-drag downward spikes.
        if blinkOut.policy == .holdPreBlink {
            if activePreBlinkAnchor == nil {
                activePreBlinkAnchor = selectCleanPreBlinkAnchor()
            }
            if let anchor = activePreBlinkAnchor {
                let holdElapsed = max(0.0, (rawSample.timestamp - anchor.timestamp).value)
                // Gently grow sigma & decay confidence during the brief hold without breaking tracking.
                let heldSigma = Points(anchor.pointOfRegard.sigma.value + holdElapsed * 15.0)
                let heldPOR = PointOfRegard(
                    displayID: anchor.pointOfRegard.displayID,
                    pointsX: anchor.pointOfRegard.pointsX,
                    pointsY: anchor.pointOfRegard.pointsY,
                    millimetersX: anchor.pointOfRegard.millimetersX,
                    millimetersY: anchor.pointOfRegard.millimetersY,
                    sigma: heldSigma
                )
                kalmanFilter.predict(to: rawSample.timestamp, mode: .fixation)

                var heldEvent = anchor.event ?? EyeMovementEvent(
                    type: .fixation,
                    id: 1,
                    duration: Seconds(holdElapsed),
                    centroidX: heldPOR.pointsX,
                    centroidY: heldPOR.pointsY
                )
                heldEvent.duration = Seconds(heldEvent.duration.value + holdElapsed)

                let classOut = EyeEventClassification(
                    event: heldEvent,
                    angularVelocityDegPerSec: 0,
                    pointVelocityPtPerSec: 0,
                    velocityVectorPtPerSec: .zero,
                    dispersionDegrees: 0,
                    directionalCoherence: 0
                )
                var outSample = rawSample
                outSample.state = .tracking
                outSample.pointOfRegard = heldPOR
                outSample.event = heldEvent
                outSample.confidence = max(config.minActionableConfidence, anchor.confidence * max(0.75, 1.0 - holdElapsed))
                return FilteredGazeOutput(
                    sample: outSample,
                    velocityPtPerSec: .zero,
                    blink: blinkOut,
                    classification: classOut,
                    wasOutlierRejected: false
                )
            }
        } else {
            activePreBlinkAnchor = nil
        }

        // 3. Require a valid raw PointOfRegard for normal pass-through filtering.
        guard let rawPOR = rawSample.pointOfRegard else {
            let classOut = eventClassifier.classify(
                timestamp: rawSample.timestamp,
                pointOfRegard: nil,
                isBlinkGated: false
            )
            var outSample = rawSample
            outSample.state = .lowConfidence
            outSample.event = classOut.event
            outSample.confidence = min(rawSample.confidence, 0.2)
            return FilteredGazeOutput(
                sample: outSample,
                velocityPtPerSec: .zero,
                blink: blinkOut,
                classification: classOut,
                wasOutlierRejected: false
            )
        }

        let rawPt = SIMD2<Double>(rawPOR.pointsX.value, rawPOR.pointsY.value)
        let rawMM = SIMD2<Double>(rawPOR.millimetersX.value, rawPOR.millimetersY.value)

        // Infer display scale and Y-axis orientation dynamically across consecutive frames.
        if lastDisplayID == rawPOR.displayID, let prevPt = lastRawPoints, let prevMM = lastRawMillimeters {
            let dPt = rawPt - prevPt
            let dMM = rawMM - prevMM
            if abs(dPt.x) > 5.0 && abs(dMM.x) > 0.5 {
                let ratioX = dPt.x / dMM.x
                if ratioX.isFinite && abs(ratioX) > 0.5 && abs(ratioX) < 30.0 {
                    inferredPtPerMMX = 0.8 * inferredPtPerMMX + 0.2 * ratioX
                }
            }
            if abs(dPt.y) > 5.0 && abs(dMM.y) > 0.5 {
                let ratioY = dPt.y / dMM.y
                if ratioY.isFinite && abs(ratioY) > 0.5 && abs(ratioY) < 30.0 {
                    inferredPtPerMMY = 0.8 * inferredPtPerMMY + 0.2 * ratioY
                }
            }
        }
        if lastDisplayID != nil && lastDisplayID != rawPOR.displayID {
            kalmanFilter.reset()
            oneEuroFilter.reset()
            cleanHistory.removeAll(keepingCapacity: true)
            stabilizedPosition = nil
            lastStabilizedPOR = nil
            lastStabilizedEvent = nil
            steadyFixationFrames = 0
            pendingJumpRawPt = nil
            pendingJumpTimestamp = nil
            rawFixationRing.removeAll(keepingCapacity: true)
        }

        // Duplicate / non-advancing PTS guard: return the held stabilized point cleanly
        // without corrupting pending spike disambiguation or filter time-steps.
        if let prevTS = lastValidTimestamp,
           lastDisplayID == rawPOR.displayID,
           (rawSample.timestamp - prevTS).value <= 1e-5,
           let heldPOR = lastStabilizedPOR
        {
            let heldEvent = lastStabilizedEvent ?? EyeMovementEvent(
                type: .fixation,
                id: 1,
                duration: .zero,
                centroidX: heldPOR.pointsX,
                centroidY: heldPOR.pointsY
            )
            let classOut = EyeEventClassification(
                event: heldEvent,
                angularVelocityDegPerSec: 0,
                pointVelocityPtPerSec: 0,
                velocityVectorPtPerSec: .zero,
                dispersionDegrees: 0,
                directionalCoherence: 0
            )
            var outSample = rawSample
            outSample.state = .tracking
            outSample.pointOfRegard = heldPOR
            outSample.event = heldEvent
            outSample.confidence = max(config.minActionableConfidence, rawSample.confidence)
            return FilteredGazeOutput(
                sample: outSample,
                velocityPtPerSec: kalmanFilter.velocity,
                blink: blinkOut,
                classification: classOut,
                wasOutlierRejected: false
            )
        }

        let dtSeconds: Double = {
            guard let prev = lastValidTimestamp else { return 1.0 / 30.0 }
            let d = (rawSample.timestamp - prev).value
            return (d > 1e-4 && d < 0.5) ? d : (1.0 / 30.0)
        }()

        // 3b. 2-tier fly-out spike guard during an established fixation:
        // - Unambiguous large saccades (>= immediateSaccadeSnapDegrees, ~3.8°) bypass and snap on frame 0 (0 ms lag, 0 overshoot).
        // - Medium jumps (1.45°..3.8°, ~70..180 pt) require 1-frame confirmation:
        //   * If frame 2 returns near the fixation -> isolated 1-frame fly-out is 100% swallowed!
        //   * If frame 2 stays at / advances in the same direction -> genuine micro-saccade (>= 1.8° snaps cleanly with velocity=0;
        //     gentler shifts 1.45°..1.8° glide smoothly through Kalman + 1€ without jarring jumps).
        var confirmedMediumRelocation = false
        let viewingDistMM: Double = {
            if let d = rawSample.head?.distance.value, d > 150, d < 2000 { return d }
            return config.classifier.fallbackViewingDistance.value
        }()
        let meanPtPerMM = 0.5 * (abs(inferredPtPerMMX) + abs(inferredPtPerMMY))
        let ptPerDeg = max(10.0, linearExtent(of: Degrees(1.0), atDistance: Millimeters(viewingDistMM)).value * meanPtPerMM)

        var jumpFromAnchorDeg: Double = 0.0
        if let anchorPos = stabilizedPosition,
           let heldPOR = lastStabilizedPOR,
           steadyFixationFrames >= 3,
           lastDisplayID == rawPOR.displayID
        {
            let jumpVec = rawPt - anchorPos
            jumpFromAnchorDeg = simd_length(jumpVec) / ptPerDeg

            if let pendingPt = pendingJumpRawPt,
               let pendingTS = pendingJumpTimestamp,
               (rawSample.timestamp - pendingTS).value < 0.20
            {
                let pendingVec = pendingPt - anchorPos
                let sameDirection = simd_dot(jumpVec, pendingVec) > 0
                pendingJumpRawPt = nil
                pendingJumpTimestamp = nil
                if jumpFromAnchorDeg >= max(1.8, config.mediumSpikeMinDegrees * 1.1) && sameDirection {
                    // Frame 2 confirmed a genuine reading micro-saccade — snap cleanly with zero velocity overshoot.
                    confirmedMediumRelocation = true
                    rawFixationRing.removeAll(keepingCapacity: true)
                }
                // If eye returned near the fixation, the 1-frame fly-out was 100% prevented.
            } else {
                pendingJumpRawPt = nil
                pendingJumpTimestamp = nil
                if jumpFromAnchorDeg >= config.mediumSpikeMinDegrees && jumpFromAnchorDeg < config.immediateSaccadeSnapDegrees {
                    // Hold 1 frame to disambiguate a transient 1-frame glitch from a real small saccade.
                    pendingJumpRawPt = rawPt
                    pendingJumpTimestamp = rawSample.timestamp
                    kalmanFilter.predict(to: rawSample.timestamp, mode: .fixation)
                    let heldEvent = lastStabilizedEvent ?? EyeMovementEvent(
                        type: .fixation,
                        id: 1,
                        duration: Seconds(dtSeconds),
                        centroidX: heldPOR.pointsX,
                        centroidY: heldPOR.pointsY
                    )
                    let classOut = EyeEventClassification(
                        event: heldEvent,
                        angularVelocityDegPerSec: 0,
                        pointVelocityPtPerSec: 0,
                        velocityVectorPtPerSec: .zero,
                        dispersionDegrees: 0,
                        directionalCoherence: 0
                    )
                    var outSample = rawSample
                    outSample.state = .tracking
                    outSample.pointOfRegard = heldPOR
                    outSample.event = heldEvent
                    outSample.confidence = max(config.minActionableConfidence, rawSample.confidence * 0.92)
                    lastValidTimestamp = rawSample.timestamp
                    return FilteredGazeOutput(
                        sample: outSample,
                        velocityPtPerSec: .zero,
                        blink: blinkOut,
                        classification: classOut,
                        wasOutlierRejected: true
                    )
                }
            }
        } else {
            pendingJumpRawPt = nil
            pendingJumpTimestamp = nil
        }

        lastDisplayID = rawPOR.displayID
        lastRawPoints = rawPt
        lastRawMillimeters = rawMM
        lastValidTimestamp = rawSample.timestamp

        // 4. Hybrid I-VT + I-DT eye event classification (sub-frame saccade onset).
        let classOut = eventClassifier.classify(
            timestamp: rawSample.timestamp,
            pointOfRegard: rawPOR,
            gazeRay: rawSample.gaze,
            headPose: rawSample.head,
            isBlinkGated: false
        )

        // 4b. Outlier-resistant 3-sample median pre-filter inside steady fixations:
        // suppresses isolated sub-threshold (< 1.45°) 1-frame micro-glitches with 0 bias on real shifts.
        let effectiveKalmanMode: EyeMovementType = confirmedMediumRelocation ? .saccade : classOut.event.type
        let measurementForKalman: SIMD2<Double>
        if effectiveKalmanMode == .saccade || classOut.event.type == .pursuit {
            rawFixationRing = [rawPt]
            measurementForKalman = rawPt
        } else {
            rawFixationRing.append(rawPt)
            if rawFixationRing.count > 3 {
                rawFixationRing.removeFirst(rawFixationRing.count - 3)
            }
            if rawFixationRing.count == 3 && steadyFixationFrames >= 3 {
                let medX = Self.median3(rawFixationRing[0].x, rawFixationRing[1].x, rawFixationRing[2].x)
                let medY = Self.median3(rawFixationRing[0].y, rawFixationRing[1].y, rawFixationRing[2].y)
                measurementForKalman = SIMD2(medX, medY)
            } else {
                measurementForKalman = rawPt
            }
        }

        // 5. Event-adaptive 4-state Kalman filter (scales R from `rawPOR.sigma`).
        let kalmanOut = kalmanFilter.update(
            measurement: measurementForKalman,
            sigma: rawPOR.sigma.value,
            timestamp: rawSample.timestamp,
            mode: effectiveKalmanMode
        )

        // 6. Cosmetic 1€ filter: snap on saccades / confirmed micro-saccades so saccade lag stays ~0 ms.
        let oneEuroPt: SIMD2<Double>
        if kalmanOut.didSnap || effectiveKalmanMode == .saccade {
            oneEuroFilter.snap(to: kalmanOut.position, at: rawSample.timestamp)
            oneEuroPt = kalmanOut.position
        } else {
            oneEuroPt = oneEuroFilter.filter(kalmanOut.position, timestamp: rawSample.timestamp)
        }

        // 6b. Tobii-grade C¹ nonlinear foveal fixation stabilizer:
        //     Suppresses micro-jitter smoothly inside a steady fixation while preserving
        //     zero steady-state bias (minAlpha > 0) and instant smooth release on pursuit or saccades.
        let finalPt: SIMD2<Double>
        if kalmanOut.didSnap || effectiveKalmanMode == .saccade || stabilizedPosition == nil {
            stabilizedPosition = oneEuroPt
            steadyFixationFrames = 0
            finalPt = oneEuroPt
        } else if classOut.event.type == .pursuit {
            stabilizedPosition = oneEuroPt
            steadyFixationFrames = 0
            finalPt = oneEuroPt
        } else {
            let prevStab = stabilizedPosition!
            steadyFixationFrames += 1
            let dist = simd_length(oneEuroPt - prevStab)
            let innerR = config.fixationLockInnerRadiusPoints
            let outerR = config.fixationLockOuterRadiusPoints
            let uDist = min(max((dist - innerR) / max(outerR - innerR, 1e-3), 0.0), 1.0)
            let ssDist = uDist * uDist * (3.0 - 2.0 * uDist)
            // Also smoothly open up during slow purposeful eye glides before full pursuit kicks in.
            let kalmanSpeed = simd_length(kalmanOut.velocity)
            let uVel = min(max((kalmanSpeed - 140.0) / 220.0, 0.0), 1.0)
            let smoothstep = max(ssDist, uVel * uVel * (3.0 - 2.0 * uVel))
            let baseAlpha33 = config.fixationLockMinAlpha
                + (config.fixationLockMaxAlpha - config.fixationLockMinAlpha) * smoothstep
            // Frame-rate invariant exponential equivalent so 30/60/120 Hz feel identical.
            let alpha = 1.0 - pow(max(1.0 - baseAlpha33, 1e-4), dtSeconds / (1.0 / 30.0))
            let nextStab = prevStab + alpha * (oneEuroPt - prevStab)
            stabilizedPosition = nextStab
            finalPt = nextStab
        }

        // Keep millimeter coordinates strictly aligned with the filtered screen points.
        let ptDelta = finalPt - rawPt
        let filteredMMX = rawMM.x + ptDelta.x / inferredPtPerMMX
        let filteredMMY = rawMM.y + ptDelta.y / inferredPtPerMMY
        let filteredSigma = Points(kalmanOut.positionSigma)

        let filteredPOR = PointOfRegard(
            displayID: rawPOR.displayID,
            pointsX: Points(finalPt.x),
            pointsY: Points(finalPt.y),
            millimetersX: Millimeters(filteredMMX),
            millimetersY: Millimeters(filteredMMY),
            sigma: filteredSigma
        )
        lastStabilizedPOR = filteredPOR
        lastStabilizedEvent = classOut.event

        // 7. Compute calibrated confidence & output tracking state.
        let sigmaFactor = max(0.0, min(1.0, 1.0 - (filteredSigma.value / max(config.maxActionableSigma.value * 1.5, 1.0))))
        let rawConf = rawSample.confidence > 0 ? rawSample.confidence : max(0.5, rawSample.quality.landmarkScore)
        var outConfidence = min(1.0, max(0.0, 0.7 * rawConf + 0.3 * sigmaFactor))
        if kalmanOut.wasOutlierRejected {
            outConfidence *= 0.8
        }

        let outState: TrackingState
        if rawSample.state == .lowConfidence
            || filteredSigma > config.maxActionableSigma
            || outConfidence < config.minActionableConfidence
        {
            outState = .lowConfidence
        } else {
            outState = .tracking
        }

        var outSample = rawSample
        outSample.state = outState
        outSample.pointOfRegard = filteredPOR
        outSample.event = classOut.event
        outSample.confidence = outConfidence

        // Store clean open frames for pre-blink lookback anchoring.
        if outState == .tracking && !kalmanOut.wasOutlierRejected && blinkOut.state == .open {
            cleanHistory.append(CleanAnchor(
                timestamp: rawSample.timestamp,
                pointOfRegard: filteredPOR,
                event: classOut.event,
                confidence: outConfidence
            ))
            let maxKeep = config.preBlinkLookbackFrames + 2
            if cleanHistory.count > maxKeep {
                cleanHistory.removeFirst(cleanHistory.count - maxKeep)
            }
        }

        return FilteredGazeOutput(
            sample: outSample,
            velocityPtPerSec: kalmanOut.velocity,
            blink: blinkOut,
            classification: classOut,
            wasOutlierRejected: kalmanOut.wasOutlierRejected
        )
    }

    /// Convenience wrapper returning only the filtered ``GazeSample``.
    public mutating func processSample(_ rawSample: GazeSample, blinkInput: BlinkInput? = nil) -> GazeSample {
        process(rawSample, blinkInput: blinkInput).sample
    }

    private func selectCleanPreBlinkAnchor() -> CleanAnchor? {
        guard !cleanHistory.isEmpty else { return nil }
        // Step back 1–2 frames prior to eyelid descent so early eyelid-drag bias never enters
        // the held fixation point.
        let lookbackIndex = max(0, cleanHistory.count - 1 - config.preBlinkLookbackFrames)
        return cleanHistory[lookbackIndex]
    }

    @inline(__always)
    private static func median3(_ a: Double, _ b: Double, _ c: Double) -> Double {
        if a <= b {
            if b <= c { return b }
            return a <= c ? c : a
        } else {
            if a <= c { return a }
            return b <= c ? c : b
        }
    }
}
