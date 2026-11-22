import Foundation
import simd
import FoveaCore

/// High-rate (60–120+ Hz ProMotion) gaze predictor & interpolator.
///
/// Bridges camera capture cadence (e.g. 30 Hz built-in FaceTime camera) to 60–120 Hz
/// display refresh cycles, and passes through natively with near-zero phase overhead when
/// fed by a native 60–120+ Hz external camera.
///
/// Motion model by eye-movement regime:
/// - **`.fixation`**: Smooth exponential convergence toward the fixation centroid — zero
///   velocity drift and silky 120 Hz stability.
/// - **`.pursuit`**: Constant-velocity kinematic lead bounded to `<= 40 ms` horizon with
///   closed-form exponential velocity decay so the reticle never overshoots.
/// - **`.saccade`**: Analytical critically-damped spring ease toward the landing target
///   (fastest mathematically possible settle with zero overshoot).
/// - **Stall protection**: Never extrapolates past `maxExtrapolation = 120 ms`; marks
///   `TrackingState.lowConfidence` if camera frames stop arriving.
public struct HighRatePredictor: Sendable {

    public struct Configuration: Sendable, Equatable, Codable {
        /// Hard ceiling on forward extrapolation; beyond this the predictor freezes position
        /// and marks `.lowConfidence`.
        public var maxExtrapolation: Seconds
        /// Maximum kinematic lead horizon during smooth `.pursuit` (`<= 40 ms`).
        public var maxPursuitLead: Seconds
        /// Exponential velocity decay time constant (`s`) during `.pursuit` lead.
        public var pursuitDecayTau: Seconds
        /// Convergence time constant (`s`) toward fixation centroid at display rate.
        public var fixationConvergenceTau: Seconds
        /// Blend weight (`0...1`) of fixation centroid vs latest filtered point during `.fixation`.
        public var fixationCentroidWeight: Double
        /// Natural frequency (`rad/s`) of the critically-damped spring during `.saccade`.
        public var saccadeSpringOmega: Double
        /// Inter-frame interval (`s`) at or below which the input camera is treated as native
        /// high-rate (`<= 18 ms` ≈ `>= 55 Hz`) for direct low-latency pass-through.
        public var nativeHighRateIntervalThreshold: Seconds
        /// Fallback `pt/mm` scale when keeping `millimetersX/Y` consistent with extrapolated points.
        public var fallbackDisplayScale: DisplayScale

        public init(
            maxExtrapolation: Seconds = .milliseconds(120),
            maxPursuitLead: Seconds = .milliseconds(40),
            pursuitDecayTau: Seconds = .milliseconds(35),
            fixationConvergenceTau: Seconds = .milliseconds(24),
            fixationCentroidWeight: Double = 0.0,
            saccadeSpringOmega: Double = 65.0,
            nativeHighRateIntervalThreshold: Seconds = .milliseconds(18),
            fallbackDisplayScale: DisplayScale = DisplayScale(pointsPerMillimeterX: 5.0197, pointsPerMillimeterY: 5.0197)
        ) {
            self.maxExtrapolation = maxExtrapolation
            self.maxPursuitLead = min(maxPursuitLead, maxExtrapolation)
            self.pursuitDecayTau = max(pursuitDecayTau, .milliseconds(5))
            self.fixationConvergenceTau = max(fixationConvergenceTau, .milliseconds(2))
            self.fixationCentroidWeight = min(max(fixationCentroidWeight, 0.0), 1.0)
            self.saccadeSpringOmega = max(saccadeSpringOmega, 10.0)
            self.nativeHighRateIntervalThreshold = nativeHighRateIntervalThreshold
            self.fallbackDisplayScale = fallbackDisplayScale
        }
    }

    public var config: Configuration

    private var latestSample: GazeSample?
    private var latestVelocity: SIMD2<Double> = .zero

    // Continuous display-rate state so 120 Hz output never steps discontinuously when a new
    // 30 Hz camera sample arrives.
    private var renderedPosition: SIMD2<Double>?
    private var renderedVelocity: SIMD2<Double> = .zero
    private var lastOutputTimestamp: Seconds?
    private var outputSequence: UInt64 = 0

    // Adaptive camera-cadence & display-scale estimation.
    private var estimatedCameraInterval: Double = 1.0 / 30.0
    private var hasEstimatedInterval = false
    private var inferredPtPerMMX: Double
    private var inferredPtPerMMY: Double

    public init(config: Configuration = Configuration()) {
        self.config = config
        self.inferredPtPerMMX = config.fallbackDisplayScale.pointsPerMillimeterX
        self.inferredPtPerMMY = -config.fallbackDisplayScale.pointsPerMillimeterY
    }

    /// Estimated camera capture frequency (`Hz`) derived from ingested PTS timestamps.
    public var estimatedCameraRate: Hertz {
        Hertz(1.0 / max(estimatedCameraInterval, 1e-4))
    }

    /// True when the incoming camera stream is already running at native 60–120+ Hz.
    public var isNativeHighRateInput: Bool {
        hasEstimatedInterval && estimatedCameraInterval <= config.nativeHighRateIntervalThreshold.value
    }

    public mutating func reset() {
        latestSample = nil
        latestVelocity = .zero
        renderedPosition = nil
        renderedVelocity = .zero
        lastOutputTimestamp = nil
        hasEstimatedInterval = false
        estimatedCameraInterval = 1.0 / 30.0
    }

    /// Ingests a filtered camera-rate ``GazeSample`` together with its 2D velocity (`pt/s`)
    /// from ``AdaptiveKalmanFilter2D``.
    public mutating func ingest(_ sample: GazeSample, velocity: SIMD2<Double> = .zero) {
        if let prev = latestSample {
            let dt = (sample.timestamp - prev.timestamp).value
            if dt > 0.001 && dt < 0.25 {
                if !hasEstimatedInterval {
                    estimatedCameraInterval = dt
                    hasEstimatedInterval = true
                } else {
                    estimatedCameraInterval = 0.85 * estimatedCameraInterval + 0.15 * dt
                }
            }
            // Dynamically track display scale & Y-sign from consecutive valid points.
            if let prevPOR = prev.pointOfRegard, let currPOR = sample.pointOfRegard,
               prevPOR.displayID == currPOR.displayID
            {
                let dPtX = currPOR.pointsX.value - prevPOR.pointsX.value
                let dPtY = currPOR.pointsY.value - prevPOR.pointsY.value
                let dMMX = currPOR.millimetersX.value - prevPOR.millimetersX.value
                let dMMY = currPOR.millimetersY.value - prevPOR.millimetersY.value
                if abs(dPtX) > 5.0 && abs(dMMX) > 0.5 {
                    let rx = dPtX / dMMX
                    if rx.isFinite && abs(rx) > 0.5 && abs(rx) < 30.0 {
                        inferredPtPerMMX = 0.8 * inferredPtPerMMX + 0.2 * rx
                    }
                }
                if abs(dPtY) > 5.0 && abs(dMMY) > 0.5 {
                    let ry = dPtY / dMMY
                    if ry.isFinite && abs(ry) > 0.5 && abs(ry) < 30.0 {
                        inferredPtPerMMY = 0.8 * inferredPtPerMMY + 0.2 * ry
                    }
                }
            } else if prev.pointOfRegard?.displayID != sample.pointOfRegard?.displayID {
                renderedPosition = nil
                renderedVelocity = .zero
            }
        }

        latestSample = sample
        latestVelocity = velocity

        if let por = sample.pointOfRegard, renderedPosition == nil {
            renderedPosition = SIMD2(por.pointsX.value, por.pointsY.value)
            renderedVelocity = velocity
            lastOutputTimestamp = sample.timestamp
        }
    }

    /// Convenience overload ingesting directly from ``GazeFilterPipeline``'s output.
    public mutating func ingest(_ output: FilteredGazeOutput) {
        ingest(output.sample, velocity: output.velocityPtPerSec)
    }

    /// Produces a smooth display-rate (60–120+ Hz) ``GazeSample`` evaluated at `timestamp`.
    ///
    /// Advances internal critically-damped / damped-convergence display state so consecutive
    /// calls stay C¹-smooth across 30 Hz camera arrivals.
    public mutating func sample(at timestamp: Seconds) -> GazeSample? {
        guard let base = latestSample else { return nil }
        outputSequence += 1

        // Non-tracking states pass through without spatial extrapolation.
        guard base.state == .tracking, let basePOR = base.pointOfRegard else {
            var out = base
            out.timestamp = timestamp
            out.sequence = outputSequence
            if base.state == .noFace || base.state == .blink || base.state == .paused {
                renderedPosition = nil
                renderedVelocity = .zero
            }
            lastOutputTimestamp = timestamp
            return out
        }

        let age = max(0.0, (timestamp - base.timestamp).value)
        let basePt = SIMD2<Double>(basePOR.pointsX.value, basePOR.pointsY.value)
        let stepDT: Double = {
            guard let prevOut = lastOutputTimestamp else { return 0.0 }
            let raw = (timestamp - prevOut).value
            return raw > 0 ? min(raw, config.maxExtrapolation.value) : 0.0
        }()

        // Hard stall guard: never extrapolate past `maxExtrapolation` (120 ms).
        let isStalled = age > config.maxExtrapolation.value
        let effectiveAge = min(age, config.maxExtrapolation.value)

        // Native 60–120+ Hz camera pass-through when queried right at/near the camera timestamp.
        if !isStalled && isNativeHighRateInput && effectiveAge <= 0.0025 {
            renderedPosition = basePt
            renderedVelocity = latestVelocity
            lastOutputTimestamp = timestamp
            var out = base
            out.timestamp = timestamp
            out.sequence = outputSequence
            return out
        }

        let currentRenderPos = renderedPosition ?? basePt
        let movementType = base.event?.type ?? .fixation
        let newPos: SIMD2<Double>
        let newVel: SIMD2<Double>

        switch movementType {
        case .fixation:
            // Smooth damped convergence toward fixation centroid (zero drift, silky 120 Hz).
            let target: SIMD2<Double> = {
                if let cx = base.event?.centroidX?.value, let cy = base.event?.centroidY?.value {
                    let centroid = SIMD2(cx, cy)
                    let w = config.fixationCentroidWeight
                    return (1.0 - w) * basePt + w * centroid
                }
                return basePt
            }()

            if stepDT <= 1e-6 || isStalled {
                newPos = isStalled ? currentRenderPos : target
                newVel = .zero
            } else {
                let alpha = 1.0 - exp(-stepDT / config.fixationConvergenceTau.value)
                newPos = currentRenderPos + alpha * (target - currentRenderPos)
                newVel = .zero
            }

        case .pursuit:
            // Constant-velocity kinematic lead clamped to <= 40 ms with exponential velocity decay.
            let h = min(effectiveAge, config.maxPursuitLead.value)
            let tau = config.pursuitDecayTau.value
            let decayFactor = 1.0 - exp(-h / tau)
            let kinematicTarget = basePt + latestVelocity * (tau * decayFactor)
            let decayedVel = latestVelocity * exp(-h / tau)

            if stepDT <= 1e-6 || isStalled {
                newPos = isStalled ? currentRenderPos : kinematicTarget
                newVel = isStalled ? .zero : decayedVel
            } else {
                // Fast blend eliminates micro-steps when a fresh 30 Hz camera frame lands.
                let blendAlpha = 1.0 - exp(-stepDT / 0.010)
                newPos = currentRenderPos + blendAlpha * (kinematicTarget - currentRenderPos)
                newVel = decayedVel
            }

        case .saccade:
            // Analytical critically-damped spring ease toward the saccade landing target:
            // zero overshoot and smooth 120 Hz motion between 30 Hz samples.
            if stepDT <= 1e-6 {
                newPos = currentRenderPos
                newVel = renderedVelocity
            } else if isStalled {
                newPos = currentRenderPos
                newVel = .zero
            } else {
                let omega = config.saccadeSpringOmega
                let x0 = currentRenderPos - basePt
                let v0 = renderedVelocity
                let expTerm = exp(-omega * stepDT)
                let c2 = v0 + omega * x0
                let xNext = (x0 + c2 * stepDT) * expTerm
                let vNext = (v0 - omega * c2 * stepDT) * expTerm
                newPos = basePt + xNext
                newVel = vNext
            }

        case .blink, .unknown:
            newPos = currentRenderPos
            newVel = .zero
        }

        renderedPosition = newPos
        renderedVelocity = newVel
        lastOutputTimestamp = timestamp

        // Update millimeter coordinates & sigma consistently.
        let ptDelta = newPos - basePt
        let mmX = basePOR.millimetersX.value + ptDelta.x / inferredPtPerMMX
        let mmY = basePOR.millimetersY.value + ptDelta.y / inferredPtPerMMY
        let ageSigmaGrowth = effectiveAge * 25.0
        let stallPenalty = isStalled ? 40.0 : 0.0
        let outPOR = PointOfRegard(
            displayID: basePOR.displayID,
            pointsX: Points(newPos.x),
            pointsY: Points(newPos.y),
            millimetersX: Millimeters(mmX),
            millimetersY: Millimeters(mmY),
            sigma: Points(basePOR.sigma.value + ageSigmaGrowth + stallPenalty)
        )

        var out = base
        out.timestamp = timestamp
        out.sequence = outputSequence
        out.pointOfRegard = outPOR
        if isStalled {
            out.state = .lowConfidence
            let excess = age - config.maxExtrapolation.value
            out.confidence = max(0.0, base.confidence * exp(-excess * 4.0) * 0.4)
        }
        return out
    }

    /// Stateless read-only preview at `timestamp` without advancing internal display state.
    public func peek(at timestamp: Seconds) -> GazeSample? {
        var copy = self
        return copy.sample(at: timestamp)
    }
}
