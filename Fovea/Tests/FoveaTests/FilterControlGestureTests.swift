import Testing
import Foundation
import CoreGraphics
import simd
import FoveaCore
import FoveaFilter
import FoveaControl
import FoveaTestKit

// MARK: - Helpers

private func makeGazeSample(
    t: Double,
    seq: UInt64,
    x: Double,
    y: Double,
    sigmaPt: Double = 14.0,
    state: TrackingState = .tracking,
    event: EyeMovementEvent? = nil,
    confidence: Double = 0.95,
    leftOpenness: Double = 1.0,
    rightOpenness: Double = 1.0
) -> GazeSample {
    let ptPerMM = 5.0197
    let por: PointOfRegard? = (state == .tracking || state == .lowConfidence)
        ? PointOfRegard(
            displayID: 1,
            pointsX: Points(x),
            pointsY: Points(y),
            millimetersX: Millimeters(x / ptPerMM),
            millimetersY: Millimeters((1117.0 - y) / ptPerMM),
            sigma: Points(sigmaPt)
        )
        : nil
    let ray = GazeRay(origin: SIMD3(0, 0, 550), direction: SIMD3(0, 0, -1), sigma: Degrees(0.8))
    return GazeSample(
        timestamp: Seconds(t),
        sequence: seq,
        state: state,
        pointOfRegard: por,
        gaze: ray,
        leftEye: EyeObservation(ray: ray, openness: leftOpenness, isValid: leftOpenness > 0.2),
        rightEye: EyeObservation(ray: ray, openness: rightOpenness, isValid: rightOpenness > 0.2),
        head: SyntheticFaceRig.headPose(yaw: 0, pitch: 0, roll: 0, translationMM: SIMD3(0, 0, 550)),
        event: event,
        confidence: confidence,
        quality: FrameQuality(landmarkScore: 0.95, sharpness: 0.8, brightness: 0.5, poseInRange: true, isCalibrated: true)
    )
}

// MARK: - 1. BlinkDetector

@Suite("BlinkDetector")
struct BlinkDetectorTests {

    @Test("Fuses EAR & blendshapes, holds <= 200 ms, gates > 200 ms, suppresses eyelid-drag edges")
    func blinkLifecycleAndGatePolicy() {
        var detector = BlinkDetector()
        let dt = 1.0 / 60.0
        var t = 0.0

        // Warmup open frames
        for _ in 0..<20 {
            t += dt
            let out = detector.update(BlinkInput(
                timestamp: Seconds(t),
                leftEAR: 0.32, rightEAR: 0.32,
                leftBlendshape: 0.04, rightBlendshape: 0.04
            ))
            #expect(out.state == .open)
            #expect(out.policy == .passThrough)
            #expect(!out.isEyelidDragSuppressed)
        }

        // 1. Closing edge frame (fast descent) -> .closing, eyelid-drag suppressed, holdPreBlink
        t += dt
        let closing = detector.update(BlinkInput(
            timestamp: Seconds(t),
            leftEAR: 0.21, rightEAR: 0.21,
            leftBlendshape: 0.42, rightBlendshape: 0.42
        ))
        #expect(closing.state == .closing)
        #expect(closing.isEyelidDragSuppressed)
        #expect(closing.policy == .holdPreBlink)

        // 2. Short blink (<= 200 ms): 7 closed frames (~117 ms) stay holdPreBlink
        for _ in 0..<7 {
            t += dt
            let out = detector.update(BlinkInput(
                timestamp: Seconds(t),
                leftEAR: 0.07, rightEAR: 0.07,
                leftBlendshape: 0.92, rightBlendshape: 0.92
            ))
            if case .closed(let dur) = out.state {
                #expect(dur.milliseconds <= 200.0)
            } else {
                Issue.record("Expected .closed state, got \(out.state)")
            }
            #expect(out.policy == .holdPreBlink)
        }

        // 3. Reopening guard frames suppress post-blink eyelid drag
        t += dt
        let reopen1 = detector.update(BlinkInput(
            timestamp: Seconds(t),
            leftEAR: 0.28, rightEAR: 0.28,
            leftBlendshape: 0.14, rightBlendshape: 0.14
        ))
        #expect(reopen1.state == .reopening)
        #expect(reopen1.isEyelidDragSuppressed)
        #expect(reopen1.policy == .holdPreBlink)

        t += dt
        let reopen2 = detector.update(BlinkInput(
            timestamp: Seconds(t),
            leftEAR: 0.31, rightEAR: 0.31,
            leftBlendshape: 0.05, rightBlendshape: 0.05
        ))
        #expect(reopen2.state == .reopening)
        #expect(reopen2.isEyelidDragSuppressed)

        // Next clean open frame restores .open & .passThrough
        t += dt
        let recovered = detector.update(BlinkInput(
            timestamp: Seconds(t),
            leftEAR: 0.32, rightEAR: 0.32,
            leftBlendshape: 0.04, rightBlendshape: 0.04
        ))
        #expect(recovered.state == .open)
        #expect(recovered.policy == .passThrough)
        #expect(!recovered.isEyelidDragSuppressed)

        // 4. Prolonged closure (> 200 ms) switches policy to .gateBlink
        var sawGateBlink = false
        for _ in 0..<22 {
            t += dt
            let out = detector.update(BlinkInput(
                timestamp: Seconds(t),
                leftEAR: 0.06, rightEAR: 0.06,
                leftBlendshape: 0.95, rightBlendshape: 0.95
            ))
            if out.closureDuration.milliseconds > 200.0 {
                #expect(out.policy == .gateBlink)
                sawGateBlink = true
            }
        }
        #expect(sawGateBlink, "Prolonged closure > 200 ms must trigger .gateBlink")
    }

    @Test("Detects left wink and right wink separately")
    func winkDetection() {
        var detector = BlinkDetector()
        let dt = 1.0 / 60.0
        var t = 0.0

        for _ in 0..<10 {
            t += dt
            _ = detector.update(BlinkInput(timestamp: Seconds(t), leftEAR: 0.31, rightEAR: 0.31, leftBlendshape: 0.03, rightBlendshape: 0.03))
        }

        t += dt
        let leftWink = detector.update(BlinkInput(
            timestamp: Seconds(t),
            leftEAR: 0.08, rightEAR: 0.31,
            leftBlendshape: 0.90, rightBlendshape: 0.04
        ))
        #expect(leftWink.state == .leftWink)
        #expect(leftWink.policy == .holdPreBlink)

        // Reopen fully
        for _ in 0..<6 {
            t += dt
            _ = detector.update(BlinkInput(timestamp: Seconds(t), leftEAR: 0.31, rightEAR: 0.31, leftBlendshape: 0.03, rightBlendshape: 0.03))
        }

        t += dt
        let rightWink = detector.update(BlinkInput(
            timestamp: Seconds(t),
            leftEAR: 0.31, rightEAR: 0.08,
            leftBlendshape: 0.04, rightBlendshape: 0.92
        ))
        #expect(rightWink.state == .rightWink)
        #expect(rightWink.policy == .holdPreBlink)
    }

    @Test("GazeFilterPipeline holds clean pre-blink fixation and suppresses downward eyelid-drag spike")
    func eyelidDragSpikeSuppressedInPipeline() throws {
        var pipeline = GazeFilterPipeline()
        let dt = 1.0 / 60.0
        var t = 0.0
        var seq: UInt64 = 0

        // Stable fixation at (800, 600)
        for _ in 0..<25 {
            t += dt; seq += 1
            let s = makeGazeSample(t: t, seq: seq, x: 800, y: 600)
            let b = BlinkInput(timestamp: Seconds(t), leftEAR: 0.31, rightEAR: 0.31, leftBlendshape: 0.03, rightBlendshape: 0.03)
            _ = pipeline.process(s, blinkInput: b)
        }

        // Closing edge frame with a huge +250 pt downward eyelid-drag spike (AppKit Y drops by 250)
        t += dt; seq += 1
        let dragSample = makeGazeSample(t: t, seq: seq, x: 800, y: 350)
        let closingBlink = BlinkInput(timestamp: Seconds(t), leftEAR: 0.20, rightEAR: 0.20, leftBlendshape: 0.45, rightBlendshape: 0.45)
        let out = pipeline.process(dragSample, blinkInput: closingBlink)
        let por = try #require(out.sample.pointOfRegard)
        #expect(out.sample.state == .tracking)
        near(por.pointsY.value, 600.0, 5.0, "Eyelid-drag spike must be held at pre-blink anchor")
    }
}

// MARK: - 2. EyeEventClassifier

@Suite("EyeEventClassifier")
struct EyeEventClassifierTests {

    @Test("Classifies fixation with stable ID/centroid and triggers sub-frame (< 1 frame) saccade onset")
    func fixationAndSubFrameSaccade() throws {
        var classifier = EyeEventClassifier()
        let dt = 1.0 / 60.0
        var t = 0.0
        var firstFixID: UInt64?

        for i in 0..<20 {
            t += dt
            let jitterX = (i % 2 == 0) ? 1.5 : -1.5
            let s = makeGazeSample(t: t, seq: UInt64(i + 1), x: 500 + jitterX, y: 500)
            let c = classifier.classify(timestamp: Seconds(t), pointOfRegard: s.pointOfRegard, headPose: s.head)
            #expect(c.event.type == .fixation)
            if let existing = firstFixID {
                #expect(c.event.id == existing, "Fixation ID must remain stable during steady fixation")
            } else {
                firstFixID = c.event.id
            }
            let cx = try #require(c.event.centroidX)
            let cy = try #require(c.event.centroidY)
            near(cx.value, 500.0, 2.0)
            near(cy.value, 500.0, 2.0)
        }

        // Immediate jump of 480 pt (~10° in 16.7 ms -> ~600 deg/s) must classify as .saccade on frame 0!
        t += dt
        let jumpSample = makeGazeSample(t: t, seq: 21, x: 980, y: 500)
        let saccade = classifier.classify(timestamp: Seconds(t), pointOfRegard: jumpSample.pointOfRegard, headPose: jumpSample.head)
        #expect(saccade.event.type == .saccade, "Saccade onset must trigger in < 1 frame")
        #expect(saccade.event.id != firstFixID)
        #expect(saccade.angularVelocityDegPerSec > 100.0)
    }

    @Test("Classifies smooth pursuit at both 30 Hz and 60 Hz", arguments: [30.0, 60.0])
    func smoothPursuitAt30And60Hz(fps: Double) {
        var classifier = EyeEventClassifier()
        let dt = 1.0 / fps
        // 14 deg/s at 550 mm (~135 mm/s ≈ 678 pt/s): cleanly between pursuitMin (6.5) and saccade (35)
        let speedPtPerSec = 650.0
        var pursuitFrames = 0
        let totalFrames = Int(0.6 * fps)

        for i in 0..<totalFrames {
            let t = Double(i + 1) * dt
            let x = 300.0 + speedPtPerSec * t
            let s = makeGazeSample(t: t, seq: UInt64(i + 1), x: x, y: 500)
            let c = classifier.classify(timestamp: Seconds(t), pointOfRegard: s.pointOfRegard, headPose: s.head)
            if c.event.type == .pursuit {
                pursuitFrames += 1
                #expect(c.directionalCoherence >= 0.72)
            }
        }
        #expect(pursuitFrames >= Int(0.3 * fps), "Expected sustained smooth pursuit detection at \(fps) Hz, got \(pursuitFrames) frames")
    }
}

// MARK: - 3. AdaptiveGazeFilter

@Suite("AdaptiveGazeFilter")
struct AdaptiveGazeFilterTests {

    @Test("Fixation smoothing achieves SD <= 0.25° and saccade jump has near-zero lag")
    func fixationPrecisionAndZeroSaccadeLag() throws {
        var pipeline = GazeFilterPipeline()
        var rng = DeterministicRNG(seed: 12345)
        let dt = 1.0 / 30.0
        let ptPerDeg = 48.0 // MacBook Pro 16" @ 55 cm
        let rawNoisePt = 0.40 * ptPerDeg // 0.40° raw jitter per axis (~0.57° 2D RMS)

        var filteredXs: [Double] = []
        var filteredYs: [Double] = []
        var t = 0.0
        var seq: UInt64 = 0

        for step in 0..<180 {
            t += dt; seq += 1
            let rx = 700.0 + rng.nextGaussian() * rawNoisePt
            let ry = 500.0 + rng.nextGaussian() * rawNoisePt
            let sample = makeGazeSample(t: t, seq: seq, x: rx, y: ry, sigmaPt: rawNoisePt)
            let out = pipeline.process(sample)
            if step >= 30, let por = out.sample.pointOfRegard {
                filteredXs.append(por.pointsX.value)
                filteredYs.append(por.pointsY.value)
            }
        }

        let meanX = filteredXs.reduce(0, +) / Double(filteredXs.count)
        let meanY = filteredYs.reduce(0, +) / Double(filteredYs.count)
        let varX = filteredXs.map { ($0 - meanX) * ($0 - meanX) }.reduce(0, +) / Double(filteredXs.count)
        let varY = filteredYs.map { ($0 - meanY) * ($0 - meanY) }.reduce(0, +) / Double(filteredYs.count)
        let sdDeg = (0.5 * (varX + varY)).squareRoot() / ptPerDeg
        #expect(sdDeg <= 0.25, "Filtered fixation SD \(sdDeg)° must be <= 0.25°")

        // Saccade jump to (1250, 750) -> snaps immediately with near-zero lag!
        t += dt; seq += 1
        let jump = makeGazeSample(t: t, seq: seq, x: 1250.0, y: 750.0, sigmaPt: 14.0)
        let jumpOut = pipeline.process(jump)
        let jumpPOR = try #require(jumpOut.sample.pointOfRegard)
        #expect(jumpOut.classification.event.type == .saccade)
        near(jumpPOR.pointsX.value, 1250.0, 1.0, "Near-zero saccade jump lag X")
        near(jumpPOR.pointsY.value, 750.0, 1.0, "Near-zero saccade jump lag Y")
    }

    @Test("Mahalanobis single-outlier rejection + 2-strike recovery never gets stuck")
    func mahalanobisOutlierAndTwoStrikeRecovery() {
        var kalman = AdaptiveKalmanFilter2D()
        let dt = 1.0 / 60.0
        var t = 0.0

        // Settle tightly at (500, 500)
        for _ in 0..<30 {
            t += dt
            _ = kalman.update(measurement: SIMD2(500, 500), sigma: 10.0, timestamp: Seconds(t), mode: .fixation)
        }
        near(kalman.position, SIMD2(500, 500), 1.0)

        // Single-frame outlier spike at (750, 500) -> rejected!
        t += dt
        let spike = kalman.update(measurement: SIMD2(750, 500), sigma: 10.0, timestamp: Seconds(t), mode: .fixation)
        #expect(spike.wasOutlierRejected)
        #expect(!spike.didSnap)
        #expect(spike.mahalanobisDistanceSquared > kalman.config.mahalanobisGateSquared)
        near(spike.position, SIMD2(500, 500), 2.0)

        // Normal return clears streak
        t += dt
        let normal = kalman.update(measurement: SIMD2(501, 499), sigma: 10.0, timestamp: Seconds(t), mode: .fixation)
        #expect(!normal.wasOutlierRejected)
        #expect(kalman.outlierStreak == 0)

        // 2-strike consecutive relocation at (750, 500): strike 1 rejected, strike 2 snaps cleanly!
        t += dt
        let strike1 = kalman.update(measurement: SIMD2(750, 500), sigma: 10.0, timestamp: Seconds(t), mode: .fixation)
        #expect(strike1.wasOutlierRejected)
        #expect(!strike1.didSnap)

        t += dt
        let strike2 = kalman.update(measurement: SIMD2(750, 500), sigma: 10.0, timestamp: Seconds(t), mode: .fixation)
        #expect(!strike2.wasOutlierRejected)
        #expect(strike2.didSnap)
        near(strike2.position, SIMD2(750, 500), 1e-6)
        #expect(kalman.outlierStreak == 0)
    }

    @Test("Tobii-grade foveal stabilization crushes jitter <= 0.12°, blocks 1-frame fly-out spikes, and preserves subtle shifts")
    func tobiiFovealStabilizationAndSpikeRejection() throws {
        var pipeline = GazeFilterPipeline()
        var rng = DeterministicRNG(seed: 202607)
        let dt = 1.0 / 30.0
        let ptPerDeg = 48.0
        var t = 0.0
        var seq: UInt64 = 0

        // 1. Steady fixation at (800, 550) with realistic 0.35° webcam jitter + 4 isolated 2.2° (105 pt) fly-out spikes!
        var steadyPts: [SIMD2<Double>] = []
        var spikeDeviations: [Double] = []
        for step in 0..<120 {
            t += dt; seq += 1
            let isSpike = (step == 35 || step == 58 || step == 82 || step == 104)
            let rx = isSpike ? 905.0 : (800.0 + rng.nextGaussian() * 16.5)
            let ry = isSpike ? 575.0 : (550.0 + rng.nextGaussian() * 16.5)
            let out = pipeline.process(makeGazeSample(t: t, seq: seq, x: rx, y: ry, sigmaPt: 16.5))
            let por = try #require(out.sample.pointOfRegard)
            let pt = SIMD2(por.pointsX.value, por.pointsY.value)
            if isSpike {
                #expect(out.wasOutlierRejected, "Isolated 2.2° fly-out at step \(step) must be rejected")
                spikeDeviations.append(simd_length(pt - SIMD2(800.0, 550.0)))
            } else if step >= 20 {
                steadyPts.append(pt)
            }
        }

        let meanPt = steadyPts.reduce(SIMD2<Double>.zero, +) / Double(steadyPts.count)
        let rmsPt = (steadyPts.map { simd_length_squared($0 - meanPt) }.reduce(0, +) / Double(steadyPts.count)).squareRoot()
        let rmsDeg = rmsPt / ptPerDeg
        let maxSpikeDev = spikeDeviations.max() ?? 999.0
        #expect(rmsDeg <= 0.12, "Stabilized fixation RMS \(rmsDeg)° must be <= 0.12° (Tobii-grade)")
        #expect(maxSpikeDev < 18.0, "1-frame 105 pt fly-out must NOT leave fixation zone (max dev \(maxSpikeDev) pt)")

        // 2. Subtle deliberate eye shift by +30 pt (~0.62°): must converge accurately with zero deadzone bias!
        for _ in 0..<45 {
            t += dt; seq += 1
            let rx = 830.0 + rng.nextGaussian() * 4.0
            let ry = 550.0 + rng.nextGaussian() * 4.0
            _ = pipeline.process(makeGazeSample(t: t, seq: seq, x: rx, y: ry, sigmaPt: 14.0))
        }
        let afterSubtle = try #require(pipeline.process(makeGazeSample(t: t + dt, seq: seq + 1, x: 830.0, y: 550.0)).sample.pointOfRegard)
        t += dt; seq += 1
        near(afterSubtle.pointsX.value, 830.0, 4.0, "Subtle 30 pt eye shift must converge with zero accuracy loss")

        // 3. Confirmed 2.4° (115 pt) reading micro-saccade: frame 1 holds, frame 2 snaps cleanly!
        t += dt; seq += 1
        let m1 = pipeline.process(makeGazeSample(t: t, seq: seq, x: 945.0, y: 550.0))
        #expect(m1.wasOutlierRejected, "Frame 1 of 2.4° jump waits 1 frame for spike confirmation")
        t += dt; seq += 1
        let m2 = pipeline.process(makeGazeSample(t: t, seq: seq, x: 945.0, y: 550.0))
        let m2POR = try #require(m2.sample.pointOfRegard)
        #expect(!m2.wasOutlierRejected)
        near(m2POR.pointsX.value, 945.0, 2.0, "Frame 2 confirms 2.4° micro-saccade and snaps directly onto target")
    }

    @Test("Zero post-saccade overshoot and duplicate-PTS (dt == 0) resilience")
    func zeroPostSaccadeOvershootAndDuplicatePTSResilience() throws {
        var pipeline = GazeFilterPipeline()
        let dt = 1.0 / 30.0
        var t = 0.0
        var seq: UInt64 = 0

        // Establish steady fixation at (500, 500) with interleaved duplicate-PTS frames (dt == 0)
        var firstFixID: UInt64?
        for _ in 0..<15 {
            t += dt
            for _ in 0..<2 {
                seq += 1
                let out = pipeline.process(makeGazeSample(t: t, seq: seq, x: 500.0, y: 500.0))
                if let fid = firstFixID {
                    #expect(out.classification.event.id == fid, "Duplicate PTS (dt==0) must not reset fixation ID")
                } else if out.classification.event.type == .fixation {
                    firstFixID = out.classification.event.id
                }
            }
        }

        // Large saccade jump (+350 pt -> 850, 500): frame 0 lands directly, frame 1 has ZERO overshoot!
        t += dt; seq += 1
        let land0 = pipeline.process(makeGazeSample(t: t, seq: seq, x: 850.0, y: 500.0))
        let p0 = try #require(land0.sample.pointOfRegard)
        near(p0.pointsX.value, 850.0, 2.0, "Saccade frame 0 must snap onto target")
        near(land0.velocityPtPerSec.x, 0.0, 1e-6, "Saccade snap must not inject fake velocity")

        t += dt; seq += 1
        let land1 = pipeline.process(makeGazeSample(t: t, seq: seq, x: 850.0, y: 500.0))
        let p1 = try #require(land1.sample.pointOfRegard)
        #expect(!land1.wasOutlierRejected, "Landing frame +1 must NOT trigger false Mahalanobis rejection")
        near(p1.pointsX.value, 850.0, 2.0, "Landing frame +1 must have zero post-saccade overshoot")
    }
}

// MARK: - 4. HighRatePredictor

@Suite("HighRatePredictor")
struct HighRatePredictorTests {

    @Test("30 Hz input smoothly upsamples to 60 Hz and 120 Hz")
    func upsampling30To60And120Hz() throws {
        for displayHz in [60.0, 120.0] {
            var predictor = HighRatePredictor()
            let camDT = 1.0 / 30.0
            let dispDT = 1.0 / displayHz
            var camIdx = 0
            var positions: [SIMD2<Double>] = []

            for step in 0..<Int(0.5 * displayHz) {
                let t = Double(step) * dispDT
                while Double(camIdx) * camDT <= t + 1e-6 {
                    let ct = Double(camIdx) * camDT
                    let x = 400.0 + 300.0 * ct
                    let ev = EyeMovementEvent(type: .pursuit, id: 1, duration: Seconds(ct), centroidX: Points(x), centroidY: Points(500))
                    let sample = makeGazeSample(t: ct, seq: UInt64(camIdx + 1), x: x, y: 500, event: ev)
                    predictor.ingest(sample, velocity: SIMD2(300.0, 0.0))
                    camIdx += 1
                }
                let outOpt = predictor.sample(at: Seconds(t))
                let out = try #require(outOpt)
                #expect(out.state == .tracking)
                let por = try #require(out.pointOfRegard)
                positions.append(SIMD2(por.pointsX.value, por.pointsY.value))
            }

            #expect(!predictor.isNativeHighRateInput)
            // Verify monotonic forward progress without large steps
            for i in 1..<positions.count {
                let stepDist = simd_length(positions[i] - positions[i - 1])
                #expect(stepDist < 25.0, "Unexpected step discontinuity \(stepDist) pt at \(displayHz) Hz")
                #expect(positions[i].x >= positions[i - 1].x - 0.5)
            }
        }
    }

    @Test("Pursuit extrapolation clamps <= 40 ms and stall > 120 ms drops to .lowConfidence")
    func pursuitClampAndStallGuard() throws {
        var predictor = HighRatePredictor()
        let ev = EyeMovementEvent(type: .pursuit, id: 1, duration: Seconds(0.2), centroidX: Points(500), centroidY: Points(500))
        let s1 = makeGazeSample(t: 1.000, seq: 1, x: 500, y: 500, event: ev)
        predictor.ingest(s1, velocity: SIMD2(600.0, 0.0))

        // Stateless peek at +20 ms, +40 ms, +90 ms: lead must clamp strictly at 40 ms!
        let p20 = try #require(predictor.peek(at: Seconds(1.020))?.pointOfRegard)
        let p40 = try #require(predictor.peek(at: Seconds(1.040))?.pointOfRegard)
        let p90 = try #require(predictor.peek(at: Seconds(1.090))?.pointOfRegard)

        #expect(p20.pointsX.value > 500.0)
        #expect(p40.pointsX.value > p20.pointsX.value)
        // Hard kinematic upper bound: 600 pt/s * 0.040 s = 24 pt
        #expect(p40.pointsX.value - 500.0 <= 24.0 + 1e-6)
        // Beyond 40 ms (and <= 120 ms), kinematic target clamps at the 40 ms lead horizon
        #expect(p90.pointsX.value - 500.0 <= 24.0 + 1e-6)

        // Stall > 120 ms (e.g. +150 ms) drops to .lowConfidence and freezes position
        let stalledOpt = predictor.sample(at: Seconds(1.150))
        let stalled = try #require(stalledOpt)
        #expect(stalled.state == .lowConfidence)
        #expect(stalled.confidence < 0.5)
    }

    @Test("Native 60-120 Hz input passes through with zero lag")
    func nativeHighRatePassThrough() throws {
        var predictor = HighRatePredictor()
        let dt = 1.0 / 120.0
        for i in 0..<10 {
            let t = Double(i) * dt
            let x = 600.0 + Double(i) * 3.0
            let ev = EyeMovementEvent(type: .fixation, id: 1, duration: Seconds(t), centroidX: Points(600), centroidY: Points(400))
            let s = makeGazeSample(t: t, seq: UInt64(i + 1), x: x, y: 400.0, event: ev)
            predictor.ingest(s, velocity: .zero)
        }
        #expect(predictor.isNativeHighRateInput)
        #expect(predictor.estimatedCameraRate.value > 100.0)

        let tLatest = 9.0 * dt
        let outOpt = predictor.sample(at: Seconds(tLatest))
        let out = try #require(outOpt)
        let por = try #require(out.pointOfRegard)
        near(por.pointsX.value, 600.0 + 9.0 * 3.0, 1e-9, "Native high-rate pass-through must preserve exact coordinate")
    }
}

// MARK: - 5 & 6. GestureEngine Stress, Recall, Armed Window & Music Mode

@Suite("GestureEngine Anti-False-Positive & Recall")
struct GestureEngineTests {

    @Test("1-Hour Anti-False-Positive Stress Test in .standard and .music modes yields 0.00 / hour")
    func oneHourZeroFalsePositives() {
        let sim = GestureStressSimulator()

        let standardReport = sim.runFalsePositiveStressTest(
            durationSeconds: 3600,
            fps: 30,
            mode: .standard,
            strictness: .strict
        )
        #expect(standardReport.frameCount == 108_000)
        #expect(standardReport.naturalBlinkCount > 500)
        #expect(standardReport.talkingEpisodes > 20)
        #expect(standardReport.smilingEpisodes > 20)
        #expect(standardReport.falsePositiveCount == 0,
                "Expected 0 false positives in 1h .standard stress test, got \(standardReport.falsePositiveCount): \(standardReport.falseEvents)")
        near(standardReport.falsePositivesPerHour, 0.0, 1e-9)

        let musicReport = sim.runFalsePositiveStressTest(
            durationSeconds: 3600,
            fps: 30,
            mode: .music,
            strictness: .strict
        )
        #expect(musicReport.frameCount == 108_000)
        #expect(musicReport.falsePositiveCount == 0,
                "Expected 0 false positives in 1h .music stress test, got \(musicReport.falsePositiveCount): \(musicReport.falseEvents)")
        near(musicReport.falsePositivesPerHour, 0.0, 1e-9)
    }

    @Test("100% Intentional Recall across Standard Clicks, Triple-Blink Music Mode, and Music Controls")
    func intentionalRecallAndMusicMode() {
        let sim = GestureStressSimulator()
        let result = sim.runIntentionalRecallTest(fps: 60.0)
        #expect(result.injected == 7)
        #expect(result.detected == result.injected,
                "Expected 100% recall (7/7), got \(result.detected)/\(result.injected); fired=\(result.firedActions)")
    }

    @Test("Eyebrow raise hold arms window under .armedOnly strictness, headTilt controls music + MockMediaKeySender")
    func armedWindowHeadTiltAndMediaKeyDispatch() {
        let dt = 1.0 / 60.0
        var t = 0.0

        // Part A: .armedOnly strictness blocks leftWink until eyebrowRaiseHold arms the window
        var armedEngine = GestureEngine(mode: .standard, strictness: .armedOnly)

        func stepArmed(
            leftBlink: Double = 0.03,
            rightBlink: Double = 0.03,
            brow: Double = 0.04,
            duration: Double
        ) -> (events: [GestureEvent], last: GestureStepResult) {
            var allEvents: [GestureEvent] = []
            var last: GestureStepResult!
            let frames = max(1, Int((duration / dt).rounded()))
            for _ in 0..<frames {
                t += dt
                let res = armedEngine.step(GestureInput(
                    timestamp: Seconds(t),
                    leftBlink: leftBlink,
                    rightBlink: rightBlink,
                    browInnerUp: brow,
                    browOuterUpLeft: brow,
                    browOuterUpRight: brow,
                    headPose: SyntheticFaceRig.headPose(yaw: 0, pitch: 0, roll: 0),
                    gazeValid: true
                ))
                allEvents.append(contentsOf: res.events)
                last = res
            }
            return (allEvents, last)
        }

        _ = stepArmed(duration: 0.6)
        // Attempt intentional left wink while UNARMED -> must NOT fire
        let blockedHold = stepArmed(leftBlink: 0.92, rightBlink: 0.03, duration: 0.36)
        let blockedRel = stepArmed(duration: 0.4)
        #expect(blockedHold.events.isEmpty && blockedRel.events.isEmpty)
        #expect(blockedRel.last.normalizedLevels.inhibitionReason == .unarmed)

        // Hold eyebrow raise for 0.50 s -> fires .eyebrowRaiseHold / .toggleArmWindow and arms!
        let browRes = stepArmed(brow: 0.85, duration: 0.55)
        #expect(browRes.events.contains(where: { $0.kind == .eyebrowRaiseHold && $0.action == .toggleArmWindow }))
        #expect(browRes.last.isArmed)
        #expect(browRes.last.armRemainingSeconds > 2.0)

        // Release brows, then perform intentional left wink while ARMED -> fires .leftClick!
        _ = stepArmed(duration: 0.25)
        let armedWinkHold = stepArmed(leftBlink: 0.92, rightBlink: 0.03, duration: 0.36)
        let armedWinkRel = stepArmed(duration: 0.30)
        let combined = armedWinkHold.events + armedWinkRel.events
        #expect(combined.contains(where: { $0.kind == .leftWink && $0.action == .leftClick }))

        // Part B: Music Mode headTiltLeft / headTiltRight -> MockMediaKeySender dispatch
        var musicEngine = GestureEngine(mode: .music, strictness: .strict)
        let mockMedia = MockMediaKeySender()
        let mockInjector = MockEventInjector(initialMouseLocation: CGPoint(x: 500, y: 500))
        var controller = CursorController(eventInjector: mockInjector, accessibilityProvider: MockAccessibilityProvider())
        var tm = 0.0

        func stepMusic(rollDeg: Double, duration: Double) -> [GestureEvent] {
            var evs: [GestureEvent] = []
            let frames = max(1, Int((duration / dt).rounded()))
            for _ in 0..<frames {
                tm += dt
                let res = musicEngine.step(GestureInput(
                    timestamp: Seconds(tm),
                    leftBlink: 0.03,
                    rightBlink: 0.03,
                    headPose: SyntheticFaceRig.headPose(yaw: 0, pitch: 0, roll: Degrees(rollDeg)),
                    gazeValid: true
                ))
                evs.append(contentsOf: res.events)
            }
            return evs
        }

        _ = stepMusic(rollDeg: 0, duration: 0.5)
        // Smooth ramp to -22° left tilt (keeps head angular speed < 65°/s)
        for step in 1...15 {
            _ = stepMusic(rollDeg: -22.0 * Double(step) / 15.0, duration: dt)
        }
        let leftTiltEvents = stepMusic(rollDeg: -22.0, duration: 0.55)
        #expect(leftTiltEvents.contains(where: { $0.kind == .headTiltLeft && $0.action == .mediaPreviousTrack }))

        // Return smoothly to 0° then ramp to +22° right tilt
        for step in 1...15 {
            _ = stepMusic(rollDeg: -22.0 * Double(15 - step) / 15.0, duration: dt)
        }
        _ = stepMusic(rollDeg: 0, duration: 0.3)
        for step in 1...15 {
            _ = stepMusic(rollDeg: 22.0 * Double(step) / 15.0, duration: dt)
        }
        let rightTiltEvents = stepMusic(rollDeg: 22.0, duration: 0.55)
        #expect(rightTiltEvents.contains(where: { $0.kind == .headTiltRight && $0.action == .mediaNextTrack }))

        // Dispatch fired events + playPause through CursorController to MockMediaKeySender
        for ev in leftTiltEvents + rightTiltEvents {
            let dispatched = controller.executeGestureAction(ev.action, mediaKeys: mockMedia)
            #expect(dispatched)
        }
        let dispatchedPlay = controller.executeGestureAction(.mediaPlayPause, mediaKeys: mockMedia)
        #expect(dispatchedPlay)
        #expect(mockMedia.sentKeys == [.previousTrack, .nextTrack, .playPause])
    }

    @Test("Realistic MediaPipe blendshape levels at 30 FPS trigger wink, long blink, brow raise, and triple-blink music toggle")
    func realisticMediaPipeGestureRecallAt30FPS() {
        var engine = GestureEngine(mode: .standard, strictness: .strict)
        let dt = 1.0 / 30.0
        var t = 0.0
        var fired: [GestureAction] = []

        func step(
            left: Double = 0.04,
            right: Double = 0.04,
            browInner: Double = 0.04,
            browOuterL: Double = 0.04,
            browOuterR: Double = 0.04,
            smile: Double = 0.05,
            frames: Int
        ) {
            for _ in 0..<frames {
                t += dt
                let res = engine.step(GestureInput(
                    timestamp: Seconds(t),
                    leftBlink: left,
                    rightBlink: right,
                    browInnerUp: browInner,
                    browOuterUpLeft: browOuterL,
                    browOuterUpRight: browOuterR,
                    jawOpen: 0.03,
                    mouthSmileLeft: smile,
                    mouthSmileRight: smile,
                    headPose: SyntheticFaceRig.headPose(yaw: 0, pitch: 0, roll: 0),
                    gazeValid: true
                ))
                fired.append(contentsOf: res.events.map(\.action))
            }
        }

        // Warmup neutral baseline
        step(frames: 30)

        // 1. Realistic human left wink: left=0.66, contralateral eye narrows to 0.28, light cheek scrunch smile=0.38!
        step(left: 0.66, right: 0.28, smile: 0.38, frames: 10) // 333 ms
        step(frames: 25)
        #expect(fired.contains(.leftClick), "Realistic left wink (0.66 / 0.28 / smile 0.38) must trigger leftClick")

        // 2. Realistic eyebrow raise: inner=0.52, outer=0.36 (asymmetric inner/outer response!)
        step(browInner: 0.52, browOuterL: 0.36, browOuterR: 0.35, frames: 15) // 500 ms
        step(frames: 25)
        #expect(fired.contains(.toggleArmWindow), "Realistic eyebrow raise must trigger toggleArmWindow")

        // 3. Realistic 30 FPS triple-blink (3 crisp 100 ms blinks peaking at 0.68) -> toggles Music Mode ON!
        for _ in 0..<3 {
            step(left: 0.68, right: 0.67, frames: 4) // 133 ms
            step(frames: 6)                          // 200 ms open valley
        }
        step(frames: 20)
        #expect(engine.mode == .music, "30 FPS realistic triple-blink must switch to .music mode")
        #expect(fired.contains(.toggleMusicMode))

        // 4. Realistic deliberate long blink in Music Mode (0.68 for 500 ms) -> Play/Pause!
        step(left: 0.68, right: 0.66, frames: 16)
        step(frames: 25)
        #expect(fired.contains(.mediaPlayPause), "Realistic long blink (0.68) in .music mode must trigger mediaPlayPause")
    }

    @Test("Combined GazeFilterPipeline (.gateBlink > 200 ms) + GestureEngine fires .mediaPlayPause without accidental Music Mode OFF")
    func combinedBlinkGateAndMusicLongBlinkPlayPause() {
        var filterPipeline = GazeFilterPipeline()
        var gestureEngine = GestureEngine(mode: .music, strictness: .strict)
        let mockMedia = MockMediaKeySender()
        let dt = 1.0 / 30.0
        var t = 0.0
        var seq: UInt64 = 0
        var actions: [GestureAction] = []

        func stepCombined(earL: Double, earR: Double, bsL: Double, bsR: Double, frames: Int) {
            for _ in 0..<frames {
                t += dt; seq += 1
                let raw = makeGazeSample(t: t, seq: seq, x: 800, y: 500)
                let bIn = BlinkInput(timestamp: Seconds(t), leftEAR: earL, rightEAR: earR, leftBlendshape: bsL, rightBlendshape: bsR)
                let fOut = filterPipeline.process(raw, blinkInput: bIn)

                let openL = max(fOut.blink.baselineLeftEAR, 0.16)
                let openR = max(fOut.blink.baselineRightEAR, 0.16)
                let earCloseL = min(max((openL - earL) / max(openL * 0.70, 0.05), 0.0), 1.0)
                let earCloseR = min(max((openR - earR) / max(openR * 0.70, 0.05), 0.0), 1.0)
                let fusedL = min(1.0, max(bsL, 0.50 * bsL + 0.50 * earCloseL))
                let fusedR = min(1.0, max(bsR, 0.50 * bsR + 0.50 * earCloseR))

                let gRes = gestureEngine.step(GestureInput(
                    timestamp: Seconds(t),
                    leftBlink: fusedL,
                    rightBlink: fusedR,
                    headPose: raw.head,
                    gazeValid: fOut.sample.state == .tracking,
                    eyeMovement: fOut.sample.event?.type ?? .unknown
                ))
                for ev in gRes.events {
                    actions.append(ev.action)
                    if ev.action == .mediaPlayPause { _ = mockMedia.send(.playPause) }
                }
            }
        }

        // Warmup open eyes
        stepCombined(earL: 0.31, earR: 0.31, bsL: 0.04, bsR: 0.04, frames: 25)

        // 3 quick natural flutter blinks (90 ms each) must NOT accidentally turn Music Mode OFF!
        for _ in 0..<3 {
            stepCombined(earL: 0.10, earR: 0.10, bsL: 0.62, bsR: 0.62, frames: 3)
            stepCombined(earL: 0.31, earR: 0.31, bsL: 0.04, bsR: 0.04, frames: 5)
        }
        stepCombined(earL: 0.31, earR: 0.31, bsL: 0.04, bsR: 0.04, frames: 15)
        #expect(gestureEngine.mode == .music, "Quick 90 ms blinks must NOT accidentally exit Music Mode")
        #expect(!actions.contains(.toggleMusicMode))

        // Deliberate 530 ms long blink (even with modest blendshape 0.48 + strong EAR closure -> crosses .gateBlink at 200 ms!)
        stepCombined(earL: 0.08, earR: 0.08, bsL: 0.48, bsR: 0.48, frames: 16)
        stepCombined(earL: 0.31, earR: 0.31, bsL: 0.04, bsR: 0.04, frames: 15)

        #expect(gestureEngine.mode == .music, "Music Mode must remain ON after Play/Pause long blink")
        #expect(actions.contains(.mediaPlayPause), "Deliberate 530 ms long blink through BlinkDetector .gateBlink must fire .mediaPlayPause")
        #expect(mockMedia.sentKeys == [.playPause])
    }
}

// MARK: - 7. CursorController

@Suite("CursorController Safety & Interaction")
struct CursorControllerTests {

    @Test("Default .off on launch, MAGIC pointing teleport > 110 pt, and AXUIElement snapping")
    func defaultOffMagicAndAXSnapping() {
        let injector = MockEventInjector(initialMouseLocation: CGPoint(x: 200, y: 200))
        let button = AccessibilityTarget(
            frame: CGRect(x: 760, y: 480, width: 80, height: 40),
            role: "AXButton",
            title: "Play"
        )
        let axProvider = MockAccessibilityProvider(targets: [button])
        var controller = CursorController(eventInjector: injector, accessibilityProvider: axProvider)

        // 1. Default mode MUST be .off on launch
        #expect(controller.mode == .off)
        let offRes = controller.process(makeGazeSample(t: 0.1, seq: 1, x: 800, y: 500))
        #expect(!offRes.isActiveMovementEngaged)
        #expect(injector.events.isEmpty)

        // 2. MAGIC pointing: <= 110 pt does NOT teleport; > 110 pt teleports on mouse motion onset!
        controller.setMode(.magic)
        _ = controller.process(makeGazeSample(t: 1.0, seq: 2, x: 260, y: 200))
        injector.simulatePhysicalMouseMove(to: CGPoint(x: 210, y: 200))
        let closeRes = controller.process(makeGazeSample(t: 1.05, seq: 3, x: 260, y: 200))
        #expect(!closeRes.didTeleportMagic, "Distance 50 pt <= 110 pt must not MAGIC teleport")

        // Hand idles > 250 ms, then moves while gaze is on button at (790, 495) (> 110 pt away)
        _ = controller.process(makeGazeSample(t: 1.40, seq: 4, x: 790, y: 495))
        injector.simulatePhysicalMouseMove(to: CGPoint(x: 222, y: 200))
        let magicRes = controller.process(makeGazeSample(t: 1.42, seq: 5, x: 790, y: 495))
        #expect(magicRes.didTeleportMagic)
        #expect(magicRes.snappedTarget == button)
        #expect(magicRes.cursorPosition == button.center)

        // 3. Absolute mode AXUIElement snapping
        injector.reset()
        injector.simulatePhysicalMouseMove(to: CGPoint(x: 785, y: 495))
        controller.setMode(.absolute)
        let absRes = controller.process(makeGazeSample(t: 2.0, seq: 6, x: 790, y: 495))
        #expect(absRes.snappedTarget == button)
        #expect(absRes.cursorPosition == button.center)
    }

    @Test("Dwell click fires on target and enforces 900 ms refractory period")
    func dwellClickAndRefractory() {
        let button = AccessibilityTarget(
            frame: CGRect(x: 460, y: 380, width: 80, height: 40),
            role: "AXButton",
            title: "Submit"
        )
        let injector = MockEventInjector(initialMouseLocation: button.center)
        let axProvider = MockAccessibilityProvider(targets: [button])
        var cfg = CursorController.Configuration()
        cfg.dwellClickEnabled = true
        var controller = CursorController(config: cfg, eventInjector: injector, accessibilityProvider: axProvider)
        controller.setMode(.absolute)

        let dt = 1.0 / 30.0
        var t = 0.0
        var seq: UInt64 = 0
        var clickTimes: [Double] = []
        var sawRefractory = false

        // Gaze continuously on button for 1.55 s: should click ONCE at ~0.72 s, then stay refractory for 0.90 s
        for _ in 0..<47 {
            t += dt; seq += 1
            let res = controller.process(makeGazeSample(t: t, seq: seq, x: 502, y: 398))
            if res.didClick { clickTimes.append(t) }
            if res.dwellProgress?.isRefractory == true { sawRefractory = true }
        }
        #expect(clickTimes.count == 1, "Expected exactly 1 dwell click before refractory ends, got \(clickTimes)")
        #expect(sawRefractory, "Expected refractory state during 900 ms post-click window")
        #expect(injector.events.contains(.leftClick(button.center)))
    }

    @Test("Precision Zoom x4 maps loupe gaze to exact sub-pixel coordinate and closes on click")
    func precisionZoomSubPixelMapping() {
        let injector = MockEventInjector(initialMouseLocation: CGPoint(x: 500, y: 400))
        var controller = CursorController(
            eventInjector: injector,
            accessibilityProvider: MockAccessibilityProvider(),
            screenBounds: CGRect(x: 0, y: 0, width: 1728, height: 1117)
        )
        controller.setMode(.absolute)

        // Step 1: Fixate at (500, 400) and activate x4 Precision Zoom
        _ = controller.process(makeGazeSample(t: 1.0, seq: 1, x: 500, y: 400))
        let didToggleZoom = controller.executeGestureAction(.togglePrecisionZoom)
        #expect(didToggleZoom)
        #expect(controller.precisionZoom.isActive)
        #expect(controller.precisionZoom.state == .active(roiCenter: CGPoint(x: 500, y: 400), scale: 4.0))

        // Step 2: Look at (+40, -20) inside the magnified loupe -> maps to (500 + 40/4, 400 - 20/4) = (510, 395)
        let res = controller.process(makeGazeSample(t: 1.05, seq: 2, x: 540, y: 380))
        near(Double(res.cursorPosition?.x ?? 0), 510.0, 1e-6)
        near(Double(res.cursorPosition?.y ?? 0), 395.0, 1e-6)

        // Confirm left click closes loupe and clicks exact sub-pixel point
        let didConfirmClick = controller.executeGestureAction(.leftClick)
        #expect(didConfirmClick)
        #expect(!controller.precisionZoom.isActive)
        #expect(injector.events.contains(.leftClick(CGPoint(x: 510, y: 395))))
    }

    @Test("Physical mouse takeover 2.0 s pause, 1.5 s watchdog, max speed clamp, and triggerKillSwitch")
    func safetyInvariantsAndKillSwitch() throws {
        let injector = MockEventInjector(initialMouseLocation: CGPoint(x: 100, y: 100))
        var controller = CursorController(eventInjector: injector, accessibilityProvider: MockAccessibilityProvider())
        controller.setMode(.absolute)

        // 1. Max speed clamp (4000 pt/s -> max ~66.67 pt over 1/60 s)
        _ = controller.process(makeGazeSample(t: 1.000, seq: 1, x: 100, y: 100))
        let clamped = controller.process(makeGazeSample(t: 1.000 + 1.0 / 60.0, seq: 2, x: 1100, y: 100))
        let posAfterClamp = try #require(clamped.cursorPosition)
        near(Double(posAfterClamp.x), 100.0 + 4000.0 / 60.0, 0.5, "Cursor step must be clamped to 4000 pt/s")

        // 2. Physical mouse takeover immediately pauses for 2.0 s
        injector.reset()
        injector.simulatePhysicalMouseMove(to: CGPoint(x: 300, y: 300))
        let paused1 = controller.process(makeGazeSample(t: 2.00, seq: 3, x: 800, y: 600))
        #expect(paused1.isPausedByPhysicalMouse)
        #expect(!paused1.isActiveMovementEngaged)
        near(paused1.mouseCooldownRemaining.value, 2.0, 1e-6)
        #expect(injector.events.isEmpty)

        let pausedMid = controller.process(makeGazeSample(t: 3.50, seq: 4, x: 800, y: 600))
        #expect(pausedMid.isPausedByPhysicalMouse)
        #expect(injector.events.isEmpty)

        // Resumes after > 2.0 s cooldown
        let resumed = controller.process(makeGazeSample(t: 4.05, seq: 5, x: 320, y: 300))
        #expect(!resumed.isPausedByPhysicalMouse)
        #expect(resumed.isActiveMovementEngaged)

        // 3. 1.5 s watchdog auto-disengage on missing/non-actionable gaze
        let wdBefore = controller.process(makeGazeSample(t: 5.00, seq: 6, x: 320, y: 300, state: .noFace))
        #expect(!wdBefore.isWatchdogDisengaged)
        let wdAfter = controller.process(makeGazeSample(t: 5.60, seq: 7, x: 320, y: 300, state: .noFace))
        #expect(wdAfter.isWatchdogDisengaged)
        #expect(!wdAfter.isActiveMovementEngaged)

        // Valid gaze restores tracking
        let restored = controller.process(makeGazeSample(t: 5.70, seq: 8, x: 330, y: 300))
        #expect(!restored.isWatchdogDisengaged)
        #expect(restored.isActiveMovementEngaged)

        // 4. Kill-switch immediately switches to .off and cancels precision zoom
        _ = controller.executeGestureAction(.togglePrecisionZoom)
        #expect(controller.precisionZoom.isActive)
        controller.triggerKillSwitch()
        #expect(controller.mode == .off)
        #expect(!controller.precisionZoom.isActive)
        #expect(controller.totalKillSwitchActivations == 1)

        injector.reset()
        let afterKill = controller.process(makeGazeSample(t: 5.80, seq: 9, x: 900, y: 700))
        #expect(afterKill.mode == .off)
        #expect(!afterKill.isActiveMovementEngaged)
        #expect(injector.events.isEmpty)
    }
}
