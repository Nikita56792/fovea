import Foundation
import simd
import FoveaCore

/// Detailed output of ``EyeEventClassifier`` for one gaze sample.
public struct EyeEventClassification: Sendable, Equatable {
    /// Standard FoveaCore eye-movement event (fixation/saccade/pursuit/blink/unknown).
    public let event: EyeMovementEvent
    /// Instantaneous angular velocity computed from PTS `dt` (`deg/s`).
    public let angularVelocityDegPerSec: Double
    /// Instantaneous screen-point velocity computed from PTS `dt` (`pt/s`).
    public let pointVelocityPtPerSec: Double
    /// Signed 2D point velocity vector (`pt/s`).
    public let velocityVectorPtPerSec: SIMD2<Double>
    /// Current sliding-window spatial dispersion in degrees (I-DT metric).
    public let dispersionDegrees: Double
    /// Straightness / directional coherence (`0...1`) over the pursuit window.
    public let directionalCoherence: Double

    public init(
        event: EyeMovementEvent,
        angularVelocityDegPerSec: Double,
        pointVelocityPtPerSec: Double,
        velocityVectorPtPerSec: SIMD2<Double>,
        dispersionDegrees: Double,
        directionalCoherence: Double
    ) {
        self.event = event
        self.angularVelocityDegPerSec = angularVelocityDegPerSec
        self.pointVelocityPtPerSec = pointVelocityPtPerSec
        self.velocityVectorPtPerSec = velocityVectorPtPerSec
        self.dispersionDegrees = dispersionDegrees
        self.directionalCoherence = directionalCoherence
    }
}

/// Hybrid I-VT (velocity threshold) + I-DT (dispersion threshold) eye-movement classifier
/// engineered to operate seamlessly across both 30 Hz built-in cameras and 60–120+ Hz
/// high-rate cameras.
///
/// Key properties:
/// - **Sub-frame saccade onset (`< 1 frame`)**: Immediate I-VT trigger with a minimum
///   spatial step guard so high-rate (120 Hz) differentiation noise cannot masquerade
///   as a saccade while genuine saccades trigger on the very first sample.
/// - **Monotonic fixation IDs & running centroids**: Stable across brief held blinks.
/// - **Smooth pursuit detection**: Time-windowed velocity + directional coherence test
///   so pursuit thresholds are frame-rate invariant.
public struct EyeEventClassifier: Sendable {

    public struct Configuration: Sendable, Equatable, Codable {
        /// Velocity threshold (`deg/s`) for immediate saccade onset (I-VT).
        public var saccadeVelocityThresholdDegPerSec: Double
        /// Hysteresis velocity threshold (`deg/s`) below which a saccade can terminate.
        public var saccadeExitVelocityDegPerSec: Double
        /// Minimum single-frame angular step (`deg`) required alongside high velocity so
        /// 120 Hz sub-pixel jitter does not false-trigger a saccade.
        public var minSaccadeStepDegrees: Double
        /// Distance (`deg`) from the active fixation centroid that immediately triggers a
        /// saccade even if instantaneous velocity was split across frame boundaries.
        public var saccadeCentroidBreakDegrees: Double
        /// Maximum bounding dispersion (`deg`) for an I-DT fixation window.
        public var fixationDispersionThresholdDegrees: Double
        /// Time duration of the I-DT / smooth-pursuit sliding window.
        public var windowDuration: Seconds
        /// Lower angular velocity bound (`deg/s`) for smooth pursuit.
        public var pursuitMinVelocityDegPerSec: Double
        /// Minimum path straightness (`netDisplacement / pathLength`) required for smooth pursuit.
        public var pursuitMinCoherence: Double
        /// Minimum number of samples in the window before declaring smooth pursuit.
        public var pursuitMinSamples: Int
        /// Fallback conversion (`pt/deg`) when neither `GazeRay` nor `millimeters` + distance
        /// is present (MacBook Pro 16" at 55 cm ≈ 48 pt/deg).
        public var fallbackPointsPerDegree: Double
        /// Default viewing distance (`mm`) when `HeadPose` is absent.
        public var fallbackViewingDistance: Millimeters
        /// Maximum timestamp gap before resetting history to `.unknown`.
        public var maxSampleGap: Seconds
        /// Maximum blink duration that preserves the current fixation ID upon reopening.
        public var preserveFixationAcrossBlinkLimit: Seconds

        public init(
            saccadeVelocityThresholdDegPerSec: Double = 55.0,
            saccadeExitVelocityDegPerSec: Double = 28.0,
            minSaccadeStepDegrees: Double = 0.65,
            saccadeCentroidBreakDegrees: Double = 2.1,
            fixationDispersionThresholdDegrees: Double = 1.8,
            windowDuration: Seconds = .milliseconds(120),
            pursuitMinVelocityDegPerSec: Double = 6.5,
            pursuitMinCoherence: Double = 0.72,
            pursuitMinSamples: Int = 3,
            fallbackPointsPerDegree: Double = 48.0,
            fallbackViewingDistance: Millimeters = Millimeters(550),
            maxSampleGap: Seconds = .milliseconds(500),
            preserveFixationAcrossBlinkLimit: Seconds = .milliseconds(250)
        ) {
            self.saccadeVelocityThresholdDegPerSec = saccadeVelocityThresholdDegPerSec
            self.saccadeExitVelocityDegPerSec = saccadeExitVelocityDegPerSec
            self.minSaccadeStepDegrees = minSaccadeStepDegrees
            self.saccadeCentroidBreakDegrees = saccadeCentroidBreakDegrees
            self.fixationDispersionThresholdDegrees = fixationDispersionThresholdDegrees
            self.windowDuration = windowDuration
            self.pursuitMinVelocityDegPerSec = pursuitMinVelocityDegPerSec
            self.pursuitMinCoherence = pursuitMinCoherence
            self.pursuitMinSamples = max(2, pursuitMinSamples)
            self.fallbackPointsPerDegree = fallbackPointsPerDegree
            self.fallbackViewingDistance = fallbackViewingDistance
            self.maxSampleGap = maxSampleGap
            self.preserveFixationAcrossBlinkLimit = preserveFixationAcrossBlinkLimit
        }
    }

    private struct WindowPoint: Sendable {
        let timestamp: Seconds
        let points: SIMD2<Double>
        let millimeters: SIMD2<Double>
        let ray: GazeRay?
        let viewingDistance: Millimeters
    }

    public var config: Configuration

    private var window: [WindowPoint] = []
    private var lastDisplayID: UInt32?
    private var currentType: EyeMovementType = .unknown
    private var currentEventID: UInt64 = 0
    private var eventStartTimestamp: Seconds?

    // Running fixation centroid state.
    private var fixationSum: SIMD2<Double> = .zero
    private var fixationCount: Int = 0
    private var fixationCentroid: SIMD2<Double>?
    private var lastFixationID: UInt64 = 0
    private var lastFixationStart: Seconds?
    private var blinkStartTimestamp: Seconds?

    public init(config: Configuration = Configuration()) {
        self.config = config
    }

    public mutating func reset() {
        window.removeAll(keepingCapacity: true)
        lastDisplayID = nil
        currentType = .unknown
        eventStartTimestamp = nil
        fixationSum = .zero
        fixationCount = 0
        fixationCentroid = nil
        blinkStartTimestamp = nil
    }

    /// Classifies a gaze observation using its PTS timestamp, screen point, optional 3D gaze
    /// ray, optional head pose (for viewing distance), and blink-gate flag.
    public mutating func classify(
        timestamp: Seconds,
        pointOfRegard: PointOfRegard?,
        gazeRay: GazeRay? = nil,
        headPose: HeadPose? = nil,
        isBlinkGated: Bool = false
    ) -> EyeEventClassification {
        if isBlinkGated {
            if currentType != .blink {
                blinkStartTimestamp = timestamp
                currentEventID += 1
                currentType = .blink
                eventStartTimestamp = timestamp
            }
            let dur = max(.zero, timestamp - (blinkStartTimestamp ?? timestamp))
            return EyeEventClassification(
                event: EyeMovementEvent(type: .blink, id: currentEventID, duration: dur),
                angularVelocityDegPerSec: 0,
                pointVelocityPtPerSec: 0,
                velocityVectorPtPerSec: .zero,
                dispersionDegrees: 0,
                directionalCoherence: 0
            )
        }

        guard let por = pointOfRegard else {
            reset()
            currentEventID += 1
            let event = EyeMovementEvent(type: .unknown, id: currentEventID, duration: .zero)
            return EyeEventClassification(
                event: event,
                angularVelocityDegPerSec: 0,
                pointVelocityPtPerSec: 0,
                velocityVectorPtPerSec: .zero,
                dispersionDegrees: 0,
                directionalCoherence: 0
            )
        }

        let currPt = SIMD2<Double>(por.pointsX.value, por.pointsY.value)
        let currMM = SIMD2<Double>(por.millimetersX.value, por.millimetersY.value)
        let viewingDist: Millimeters = {
            if let d = headPose?.distance, d.value > 150, d.value < 2000 {
                return d
            }
            return config.fallbackViewingDistance
        }()

        // Detect display jump, duplicate non-advancing timestamp, or large timestamp gap.
        let prevPoint = window.last
        let dt = prevPoint.map { (timestamp - $0.timestamp).value } ?? 0.0
        let switchedDisplay = (lastDisplayID != nil && lastDisplayID != por.displayID)

        // Duplicate / non-advancing timestamp on the same display: preserve active fixation/pursuit
        // state cleanly instead of wiping the sliding window and resetting the fixation ID.
        if prevPoint != nil && !switchedDisplay && dt <= 1e-6 {
            let dur = max(.zero, timestamp - (eventStartTimestamp ?? timestamp))
            let existingEvent: EyeMovementEvent = {
                switch currentType {
                case .fixation:
                    let c = fixationCentroid ?? currPt
                    return EyeMovementEvent(
                        type: .fixation,
                        id: currentEventID,
                        duration: dur,
                        centroidX: Points(c.x),
                        centroidY: Points(c.y)
                    )
                case .pursuit:
                    return EyeMovementEvent(
                        type: .pursuit,
                        id: currentEventID,
                        duration: dur,
                        centroidX: Points(currPt.x),
                        centroidY: Points(currPt.y)
                    )
                default:
                    return EyeMovementEvent(type: currentType, id: currentEventID, duration: dur)
                }
            }()
            return EyeEventClassification(
                event: existingEvent,
                angularVelocityDegPerSec: 0,
                pointVelocityPtPerSec: 0,
                velocityVectorPtPerSec: .zero,
                dispersionDegrees: 0,
                directionalCoherence: 0
            )
        }

        let hadLargeGap = prevPoint != nil && dt > config.maxSampleGap.value

        if switchedDisplay || hadLargeGap {
            window.removeAll(keepingCapacity: true)
            fixationSum = .zero
            fixationCount = 0
            fixationCentroid = nil
            blinkStartTimestamp = nil
        }
        lastDisplayID = por.displayID

        // Compute instantaneous point velocity and angular velocity from PTS `dt`.
        let velocityVector: SIMD2<Double>
        let pointVelocity: Double
        let deltaAngleDeg: Double
        let angularVelocity: Double

        if let prev = prevPoint, !switchedDisplay, !hadLargeGap, dt > 1e-5 {
            let deltaPt = currPt - prev.points
            velocityVector = deltaPt / dt
            pointVelocity = simd_length(velocityVector)
            deltaAngleDeg = angularDistanceDegrees(
                fromPoints: prev.points, fromMM: prev.millimeters, fromRay: prev.ray,
                toPoints: currPt, toMM: currMM, toRay: gazeRay,
                viewingDistance: viewingDist
            )
            angularVelocity = deltaAngleDeg / dt
        } else {
            velocityVector = .zero
            pointVelocity = 0.0
            deltaAngleDeg = 0.0
            angularVelocity = 0.0
        }

        // Update time-based sliding window (invariant to 30 / 60 / 120 Hz frame rate).
        let entry = WindowPoint(
            timestamp: timestamp,
            points: currPt,
            millimeters: currMM,
            ray: gazeRay,
            viewingDistance: viewingDist
        )
        window.append(entry)
        let cutoff = timestamp - config.windowDuration
        while window.count > 2, let first = window.first, first.timestamp < cutoff {
            window.removeFirst()
        }

        // Compute I-DT dispersion and smooth-pursuit directional coherence over window.
        let (dispersionDeg, coherence, windowMeanAngularVel) = windowMetrics(viewingDistance: viewingDist)

        // Check distance from active fixation centroid (handles sub-threshold multi-frame jumps).
        let distFromCentroidDeg: Double
        if let centroid = fixationCentroid {
            let dPt = simd_length(currPt - centroid)
            distFromCentroidDeg = dPt / max(pointsPerDegree(por: por, viewingDistance: viewingDist), 1.0)
        } else {
            distFromCentroidDeg = 0.0
        }

        // --- Hybrid I-VT + I-DT classification ---
        let nextType: EyeMovementType
        let isFastSaccadeOnset =
            (angularVelocity >= config.saccadeVelocityThresholdDegPerSec && deltaAngleDeg >= config.minSaccadeStepDegrees)
            || (currentType == .fixation && distFromCentroidDeg >= config.saccadeCentroidBreakDegrees)
        let isContinuingSaccade =
            currentType == .saccade && angularVelocity >= config.saccadeExitVelocityDegPerSec

        let isSmoothPursuit =
            window.count >= config.pursuitMinSamples
            && windowMeanAngularVel >= config.pursuitMinVelocityDegPerSec
            && windowMeanAngularVel < config.saccadeVelocityThresholdDegPerSec
            && coherence >= config.pursuitMinCoherence
            && dispersionDeg >= config.fixationDispersionThresholdDegrees * 0.55

        if isFastSaccadeOnset || isContinuingSaccade {
            nextType = .saccade
        } else if isSmoothPursuit {
            nextType = .pursuit
        } else if dispersionDeg <= config.fixationDispersionThresholdDegrees
            || (currentType == .fixation && angularVelocity < config.saccadeVelocityThresholdDegPerSec)
            || window.count < 2
        {
            nextType = .fixation
        } else {
            // High dispersion without coherent pursuit or high instantaneous velocity
            // (e.g., landing frame right after a saccade) — settle into a fresh fixation.
            nextType = .fixation
        }

        // --- State transition & monotonic ID bookkeeping ---
        switch nextType {
        case .fixation:
            let resumingShortBlink: Bool = {
                guard currentType == .blink,
                      let bStart = blinkStartTimestamp,
                      (timestamp - bStart) <= config.preserveFixationAcrossBlinkLimit,
                      let centroid = fixationCentroid
                else { return false }
                let dDeg = simd_length(currPt - centroid) / max(pointsPerDegree(por: por, viewingDistance: viewingDist), 1.0)
                return dDeg <= config.saccadeCentroidBreakDegrees
            }()

            if currentType == .fixation && !switchedDisplay && !hadLargeGap {
                // Continue existing fixation and update running centroid.
                fixationSum += currPt
                fixationCount += 1
                fixationCentroid = fixationSum / Double(fixationCount)
            } else if resumingShortBlink && lastFixationID > 0 {
                // Short blink ended on the same target: seamlessly resume fixation ID.
                currentType = .fixation
                currentEventID = lastFixationID
                eventStartTimestamp = lastFixationStart ?? timestamp
                blinkStartTimestamp = nil
                fixationSum += currPt
                fixationCount += 1
                fixationCentroid = fixationSum / Double(fixationCount)
            } else {
                // Start a brand-new fixation with a monotonic ID.
                currentEventID += 1
                currentType = .fixation
                eventStartTimestamp = timestamp
                lastFixationID = currentEventID
                lastFixationStart = timestamp
                blinkStartTimestamp = nil
                fixationSum = currPt
                fixationCount = 1
                fixationCentroid = currPt
                // Trim pre-saccade points from the dispersion window so the new fixation
                // starts with clean dispersion.
                window = [entry]
            }

            let dur = max(.zero, timestamp - (eventStartTimestamp ?? timestamp))
            let c = fixationCentroid ?? currPt
            return EyeEventClassification(
                event: EyeMovementEvent(
                    type: .fixation,
                    id: currentEventID,
                    duration: dur,
                    centroidX: Points(c.x),
                    centroidY: Points(c.y)
                ),
                angularVelocityDegPerSec: angularVelocity,
                pointVelocityPtPerSec: pointVelocity,
                velocityVectorPtPerSec: velocityVector,
                dispersionDegrees: dispersionDeg,
                directionalCoherence: coherence
            )

        case .saccade:
            if currentType != .saccade {
                currentEventID += 1
                currentType = .saccade
                eventStartTimestamp = timestamp
            }
            fixationSum = .zero
            fixationCount = 0
            fixationCentroid = nil
            blinkStartTimestamp = nil
            // Keep only the last 2 points during a saccade so landing settles promptly.
            if window.count > 2 {
                window = Array(window.suffix(2))
            }
            let dur = max(.zero, timestamp - (eventStartTimestamp ?? timestamp))
            return EyeEventClassification(
                event: EyeMovementEvent(type: .saccade, id: currentEventID, duration: dur),
                angularVelocityDegPerSec: angularVelocity,
                pointVelocityPtPerSec: pointVelocity,
                velocityVectorPtPerSec: velocityVector,
                dispersionDegrees: dispersionDeg,
                directionalCoherence: coherence
            )

        case .pursuit:
            if currentType != .pursuit {
                currentEventID += 1
                currentType = .pursuit
                eventStartTimestamp = timestamp
            }
            fixationSum = .zero
            fixationCount = 0
            fixationCentroid = nil
            blinkStartTimestamp = nil
            let dur = max(.zero, timestamp - (eventStartTimestamp ?? timestamp))
            return EyeEventClassification(
                event: EyeMovementEvent(
                    type: .pursuit,
                    id: currentEventID,
                    duration: dur,
                    centroidX: Points(currPt.x),
                    centroidY: Points(currPt.y)
                ),
                angularVelocityDegPerSec: angularVelocity,
                pointVelocityPtPerSec: pointVelocity,
                velocityVectorPtPerSec: velocityVector,
                dispersionDegrees: dispersionDeg,
                directionalCoherence: coherence
            )

        case .blink, .unknown:
            currentEventID += 1
            currentType = nextType
            eventStartTimestamp = timestamp
            let dur = Seconds.zero
            return EyeEventClassification(
                event: EyeMovementEvent(type: nextType, id: currentEventID, duration: dur),
                angularVelocityDegPerSec: angularVelocity,
                pointVelocityPtPerSec: pointVelocity,
                velocityVectorPtPerSec: velocityVector,
                dispersionDegrees: dispersionDeg,
                directionalCoherence: coherence
            )
        }
    }

    // MARK: - Geometry Helpers

    private func angularDistanceDegrees(
        fromPoints p0: SIMD2<Double>, fromMM mm0: SIMD2<Double>, fromRay r0: GazeRay?,
        toPoints p1: SIMD2<Double>, toMM mm1: SIMD2<Double>, toRay r1: GazeRay?,
        viewingDistance: Millimeters
    ) -> Double {
        if let r0, let r1 {
            return r0.angle(to: r1).value
        }
        let dMM = simd_length(mm1 - mm0)
        if dMM > 0 || (mm0 != .zero || mm1 != .zero) {
            return angularExtent(of: Millimeters(dMM), atDistance: viewingDistance).value
        }
        return simd_length(p1 - p0) / max(config.fallbackPointsPerDegree, 1.0)
    }

    private func pointsPerDegree(por: PointOfRegard, viewingDistance: Millimeters) -> Double {
        // Estimate local pt/deg from the point's own mm-to-pt ratio when available.
        if abs(por.millimetersX.value) > 10.0, abs(por.pointsX.value) > 10.0 {
            let mmPerDeg = linearExtent(of: Degrees(1.0), atDistance: viewingDistance).value
            // Infer pt/mm from recent window span if possible to avoid origin offset bias.
            if let first = window.first {
                let dPt = simd_length(SIMD2(por.pointsX.value, por.pointsY.value) - first.points)
                let dMM = simd_length(SIMD2(por.millimetersX.value, por.millimetersY.value) - first.millimeters)
                if dPt > 5.0 && dMM > 1.0 {
                    return (dPt / dMM) * mmPerDeg
                }
            }
        }
        return config.fallbackPointsPerDegree
    }

    private func windowMetrics(viewingDistance: Millimeters) -> (dispersionDeg: Double, coherence: Double, meanAngularVel: Double) {
        guard window.count >= 2, let first = window.first, let last = window.last else {
            return (0, 0, 0)
        }

        var minPt = first.points
        var maxPt = first.points
        var minMM = first.millimeters
        var maxMM = first.millimeters
        var pathLengthPt = 0.0

        for i in 1..<window.count {
            let prev = window[i - 1]
            let curr = window[i]
            minPt = simd_min(minPt, curr.points)
            maxPt = simd_max(maxPt, curr.points)
            minMM = simd_min(minMM, curr.millimeters)
            maxMM = simd_max(maxMM, curr.millimeters)
            pathLengthPt += simd_length(curr.points - prev.points)
        }

        // Classic I-DT dispersion: (maxX - minX) + (maxY - minY), converted to degrees.
        let mmSpan = (maxMM.x - minMM.x) + (maxMM.y - minMM.y)
        let ptSpan = (maxPt.x - minPt.x) + (maxPt.y - minPt.y)
        let hasMM = (first.millimeters != .zero || last.millimeters != .zero) && mmSpan > 0
        let dispersionDeg: Double = hasMM
            ? angularExtent(of: Millimeters(mmSpan), atDistance: viewingDistance).value
            : ptSpan / max(config.fallbackPointsPerDegree, 1.0)

        let netDispPt = simd_length(last.points - first.points)
        let coherence = pathLengthPt > 1e-6 ? min(1.0, netDispPt / pathLengthPt) : 0.0

        let spanDT = (last.timestamp - first.timestamp).value
        let netAngleDeg = angularDistanceDegrees(
            fromPoints: first.points, fromMM: first.millimeters, fromRay: first.ray,
            toPoints: last.points, toMM: last.millimeters, toRay: last.ray,
            viewingDistance: viewingDistance
        )
        let meanVel = spanDT > 1e-5 ? netAngleDeg / spanDT : 0.0

        return (dispersionDeg, coherence, meanVel)
    }
}
