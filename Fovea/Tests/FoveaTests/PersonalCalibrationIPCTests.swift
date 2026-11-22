import Testing
import Foundation
import CoreGraphics
import CoreVideo
import simd
import FoveaCore
import FoveaGeometry
import FoveaCalibration
import FoveaCapture
import FoveaIPC
import FoveaTestKit

// MARK: - Helpers

private func median(_ values: [Double]) -> Double {
    guard !values.isEmpty else { return 0 }
    let s = values.sorted()
    let mid = s.count / 2
    return s.count % 2 == 0 ? 0.5 * (s[mid - 1] + s[mid]) : s[mid]
}

private func makeBGRAPixelBuffer(width: Int, height: Int, fill: (_ x: Int, _ y: Int) -> (r: UInt8, g: UInt8, b: UInt8)) throws -> CVPixelBuffer {
    var pb: CVPixelBuffer?
    let attrs: [CFString: Any] = [
        kCVPixelBufferCGImageCompatibilityKey: true,
        kCVPixelBufferCGBitmapContextCompatibilityKey: true,
    ]
    let status = CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb)
    #expect(status == kCVReturnSuccess)
    let buffer = try #require(pb)
    CVPixelBufferLockBaseAddress(buffer, [])
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
    let base = try #require(CVPixelBufferGetBaseAddress(buffer)).assumingMemoryBound(to: UInt8.self)
    let bpr = CVPixelBufferGetBytesPerRow(buffer)
    for y in 0..<height {
        let row = base + y * bpr
        for x in 0..<width {
            let c = fill(x, y)
            let off = x * 4
            row[off + 0] = c.b
            row[off + 1] = c.g
            row[off + 2] = c.r
            row[off + 3] = 255
        }
    }
    return buffer
}

// MARK: - 1. PersonalCalibrator End-to-End (T1 & Protocol 3.2), ImplicitBiasAdapter & ProfileStore

@Suite("PersonalCalibrator, ImplicitBiasAdapter & ProfileStore")
struct PersonalCalibrationSuiteTests {

    @Test("End-to-end calibration recovers T1 <= 1.0° and Protocol 3.2 yaw shift <= 0.6° across ±30°")
    func endToEndCalibrationT1AndProtocol32() throws {
        let rig = SyntheticFaceRig(
            leftKappaYaw: Degrees(4.5),
            leftKappaPitch: Degrees(-1.8),
            rightKappaYaw: Degrees(-4.2),
            rightKappaPitch: Degrees(-1.6),
            trueFaceScale: 1.04
        )
        let screenSizeMM = SIMD2(rig.display.physicalWidth.value, rig.display.physicalHeight.value)
        let plan = CalibrationPlan(preset: .precision)
        let solver = HeadPoseSolver()
        var rng = DeterministicRNG(seed: 20261121)

        var samples: [PersonalCalibrationSample] = []
        var coverage = CoverageMap()
        var prevPnPPose: HeadPose?

        // Sample the 4-phase Precision CalibrationPlan (anchor + smoothPursuit + headPose + distance)
        let sampleRateHz = 6.0
        let dt = 1.0 / sampleRateHz
        var elapsed = 0.0
        while elapsed < plan.totalDuration.value {
            if let target = plan.targetPosition(at: Seconds(elapsed), screenSizeMM: screenSizeMM),
               !target.isSettling {
                let yawDeg: Double
                let pitchDeg: Double
                let rollDeg: Double
                let distMM: Double

                switch target.phase {
                case .anchor:
                    yawDeg = rng.nextGaussian() * 1.5
                    pitchDeg = rng.nextGaussian() * 1.0
                    rollDeg = rng.nextGaussian() * 1.0
                    distMM = 550.0 + rng.nextGaussian() * 5.0
                case .smoothPursuit:
                    yawDeg = 10.0 * sin(elapsed * 0.7)
                    pitchDeg = 6.0 * cos(elapsed * 0.5)
                    rollDeg = 3.0 * sin(elapsed * 0.4)
                    distMM = 550.0 + 25.0 * sin(elapsed * 0.3)
                case .headPose:
                    // Reach wide yaw/pitch excursions (±28° yaw, ±16° pitch) around plan guidance
                    let baseYaw = target.desiredHeadYawDegrees ?? 0.0
                    let basePitch = target.desiredHeadPitchDegrees ?? 0.0
                    yawDeg = baseYaw * 1.45
                    pitchDeg = basePitch * 1.25
                    rollDeg = 0.15 * yawDeg
                    distMM = 550.0
                case .distance:
                    yawDeg = rng.nextGaussian() * 2.0
                    pitchDeg = rng.nextGaussian() * 1.5
                    rollDeg = rng.nextGaussian() * 1.0
                    distMM = target.desiredDistanceMM ?? 550.0
                }

                let truePose = SyntheticFaceRig.headPose(
                    yaw: Degrees(yawDeg),
                    pitch: Degrees(pitchDeg),
                    roll: Degrees(rollDeg),
                    translationMM: SIMD3(0.4 * yawDeg, 18.0 + 0.3 * pitchDeg, distMM)
                )
                let obs = rig.observe(
                    headPose: truePose,
                    targetScreenMM: target.positionMM,
                    landmarkNoisePixels: 0.25,
                    gazeNoiseDegrees: 0.4,
                    poseDependentBiasDegrees: 1.2,
                    rng: &rng
                )

                // Solve unscaled PnP (faceScale = 1.0) just like live runtime before calibration
                let undistorted = obs.landmarks2D.map { rig.intrinsics.undistortPixel($0) }
                if let est = solver.solve(
                    allUndistortedLandmarks: undistorted,
                    intrinsics: rig.intrinsics,
                    faceScale: 1.0,
                    previousPose: prevPnPPose
                ) {
                    prevPnPPose = est.pose
                    let unscaledEyes = CanonicalFaceMesh.eyeballCentersCCS(headPose: est.pose, scale: 1.0)
                    let calSample = PersonalCalibrationSample(
                        timestamp: Seconds(elapsed),
                        targetDisplayID: rig.display.displayID,
                        targetMillimeters: target.positionMM,
                        targetGroupID: target.targetGroupID,
                        phase: target.phase,
                        headPose: est.pose,
                        leftEyeOriginCCS: unscaledEyes.left,
                        rightEyeOriginCCS: unscaledEyes.right,
                        leftRawDirectionCCS: obs.leftOpticalAxisCCS,
                        rightRawDirectionCCS: obs.rightOpticalAxisCCS,
                        normalizedPitch: obs.normalizedOpticalPitch.value,
                        normalizedYaw: obs.normalizedOpticalYaw.value,
                        confidence: 1.0
                    )
                    samples.append(calSample)
                    coverage.record(calSample, screenSizeMM: screenSizeMM)
                }
            }
            elapsed += dt
        }

        #expect(samples.count >= 250)
        #expect(coverage.overallCoverage > 0.75)

        let profile = try PersonalCalibrator.calibrate(
            samples: samples,
            baseExtrinsics: rig.extrinsics,
            displaySizeMM: screenSizeMM,
            displayScale: rig.display.scale,
            cameraUniqueID: "Mac16,5-built-in",
            displayKey: "built-in-1",
            profileName: "SyntheticUser"
        )

        // Verify Layer A physiological recovery and Layer B activation
        #expect(profile.residualModel != nil, "Layer B Ridge residual model must activate to remove 1.2° pose bias")
        near(profile.leftKappaYaw.degrees.value, 4.5, 0.8)
        near(profile.leftKappaPitch.degrees.value, -1.8, 0.8)
        near(profile.rightKappaYaw.degrees.value, -4.2, 0.8)
        near(profile.rightKappaPitch.degrees.value, -1.6, 0.8)
        near(profile.faceScale, 1.04, 0.08)

        // Hold-out report checks
        #expect(profile.validation.usedLayerB)
        #expect(profile.validation.medianErrorDegrees.value <= 1.0,
                "Hold-out median error \(profile.validation.medianErrorDegrees.value)° > 1.0°")

        // Independent T1 Evaluation: 15 unseen screen grid points across natural poses
        var t1ErrorsDeg: [Double] = []
        let evalCols = [0.12, 0.31, 0.50, 0.69, 0.88]
        let evalRows = [0.15, 0.50, 0.85]
        for r in evalRows {
            for c in evalCols {
                let targetMM = SIMD2(c * screenSizeMM.x, r * screenSizeMM.y)
                for trial in 0..<3 {
                    let yaw = Double(trial - 1) * 12.0
                    let truePose = SyntheticFaceRig.headPose(
                        yaw: Degrees(yaw),
                        pitch: Degrees(Double(trial - 1) * -4.0),
                        roll: Degrees(Double(trial - 1) * 2.0),
                        translationMM: SIMD3(0, 18, 550)
                    )
                    let obs = rig.observe(
                        headPose: truePose,
                        targetScreenMM: targetMM,
                        landmarkNoisePixels: 0.25,
                        gazeNoiseDegrees: 0.4,
                        poseDependentBiasDegrees: 1.2,
                        rng: &rng
                    )
                    let undistorted = obs.landmarks2D.map { rig.intrinsics.undistortPixel($0) }
                    let pnp = try #require(solver.solve(allUndistortedLandmarks: undistorted, intrinsics: rig.intrinsics, faceScale: 1.0))
                    let eyes = CanonicalFaceMesh.eyeballCentersCCS(headPose: pnp.pose, scale: 1.0)
                    let out = PersonalCalibrator.apply(
                        profile: profile,
                        to: RawGazeInput(
                            headPose: pnp.pose,
                            leftEyeOriginCCS: eyes.left,
                            leftRawDirectionCCS: obs.leftOpticalAxisCCS,
                            rightEyeOriginCCS: eyes.right,
                            rightRawDirectionCCS: obs.rightOpticalAxisCCS,
                            normalizedPitch: obs.normalizedOpticalPitch.value,
                            normalizedYaw: obs.normalizedOpticalYaw.value,
                            baseExtrinsics: rig.extrinsics
                        )
                    )
                    let hitMM = try #require(out.screenMillimeters)
                    let errMM = simd_length(hitMM - targetMM)
                    let errDeg = angularExtent(of: Millimeters(errMM), atDistance: Millimeters(550)).value
                    t1ErrorsDeg.append(errDeg)
                }
            }
        }
        let t1Median = median(t1ErrorsDeg)
        #expect(t1Median <= 1.0, "T1 median error \(String(format: "%.3f", t1Median))° exceeded 1.0°")

        // Protocol 3.2: Head-Pose Invariance across yaw = -30° .. +30° (step 10°)
        let yawGrid: [Double] = [-30, -20, -10, 0, 10, 20, 30]
        var yawBinMedians: [Double] = []
        let p32Targets = [
            SIMD2(0.50 * screenSizeMM.x, 0.50 * screenSizeMM.y),
            SIMD2(0.25 * screenSizeMM.x, 0.35 * screenSizeMM.y),
            SIMD2(0.75 * screenSizeMM.x, 0.65 * screenSizeMM.y),
        ]

        for yaw in yawGrid {
            var binErrors: [Double] = []
            for targetMM in p32Targets {
                for _ in 0..<5 {
                    let truePose = SyntheticFaceRig.headPose(
                        yaw: Degrees(yaw),
                        pitch: Degrees(0),
                        roll: Degrees(0),
                        translationMM: SIMD3(0, 18, 550)
                    )
                    let obs = rig.observe(
                        headPose: truePose,
                        targetScreenMM: targetMM,
                        landmarkNoisePixels: 0.25,
                        gazeNoiseDegrees: 0.4,
                        poseDependentBiasDegrees: 1.2,
                        rng: &rng
                    )
                    let undistorted = obs.landmarks2D.map { rig.intrinsics.undistortPixel($0) }
                    let pnp = try #require(solver.solve(allUndistortedLandmarks: undistorted, intrinsics: rig.intrinsics, faceScale: 1.0))
                    let eyes = CanonicalFaceMesh.eyeballCentersCCS(headPose: pnp.pose, scale: 1.0)
                    let out = PersonalCalibrator.apply(
                        profile: profile,
                        to: RawGazeInput(
                            headPose: pnp.pose,
                            leftEyeOriginCCS: eyes.left,
                            leftRawDirectionCCS: obs.leftOpticalAxisCCS,
                            rightEyeOriginCCS: eyes.right,
                            rightRawDirectionCCS: obs.rightOpticalAxisCCS,
                            normalizedPitch: obs.normalizedOpticalPitch.value,
                            normalizedYaw: obs.normalizedOpticalYaw.value,
                            baseExtrinsics: rig.extrinsics
                        )
                    )
                    let hitMM = try #require(out.screenMillimeters)
                    let errMM = simd_length(hitMM - targetMM)
                    binErrors.append(angularExtent(of: Millimeters(errMM), atDistance: Millimeters(550)).value)
                }
            }
            yawBinMedians.append(median(binErrors))
        }

        let yawBiasShift = (yawBinMedians.max() ?? 0) - (yawBinMedians.min() ?? 0)
        print(String(
            format: "[PersonalCalibrationMetrics] holdoutMedian=%.3f° holdoutP95=%.3f° T1Median=%.3f° P3.2YawShift=%.3f° faceScale=%.4f",
            profile.validation.medianErrorDegrees.value,
            profile.validation.p95ErrorDegrees.value,
            t1Median,
            yawBiasShift,
            profile.faceScale
        ))
        #expect(yawBiasShift <= 0.6,
                "Protocol 3.2 yaw bias shift \(String(format: "%.3f", yawBiasShift))° exceeded 0.6° (bins: \(yawBinMedians))")
    }

    @Test("ImplicitBiasAdapter absorbs 1.0° drift from stable clicks and rejects > 5° outliers")
    func implicitBiasAdapterDriftAndOutlierRejection() {
        let rig = SyntheticFaceRig()
        let headPose = SyntheticFaceRig.headPose(yaw: 0, pitch: 0, roll: 0, translationMM: SIMD3(0, 15, 550))
        let headR = simd_matrix3x3(headPose.rotation)
        let origin = SIMD3(0.0, 15.0, 550.0)
        let targetMM = SIMD2(172.0, 111.0)
        let targetCCS = rig.extrinsics.rotation * SIMD3(targetMM.x, targetMM.y, 0) + rig.extrinsics.translation
        let trueDirCCS = simd_normalize(targetCCS - origin)

        // Inject a constant 1.0° drift (+0.8° yaw, -0.6° pitch) into the base ray
        let driftYaw = Degrees(0.8).radians.value
        let driftPitch = Degrees(-0.6).radians.value
        let baseDriftedDir = PersonalCalibrator.applyKappaInHCS(
            directionCCS: trueDirCCS,
            headRotation: headR,
            kappaYaw: -driftYaw,
            kappaPitch: -driftPitch
        )

        var adapter = ImplicitBiasAdapter(alpha: 0.05)

        // 1. Reject > 5° outlier clicks (click 85 mm away ≈ 8.8°)
        let outlierClickMM = SIMD2(targetMM.x + 85.0, targetMM.y)
        for _ in 0..<10 {
            let ray = GazeRay(origin: origin, direction: baseDriftedDir)
            let accepted = adapter.observe(
                predictedRay: ray,
                headPose: headPose,
                clickPointMM: outlierClickMM,
                extrinsics: rig.extrinsics
            )
            #expect(!accepted)
        }
        #expect(adapter.rejectedCount == 10)
        #expect(adapter.sampleCount == 0)
        near(adapter.biasYaw.value, 0.0, 1e-12)
        near(adapter.biasPitch.value, 0.0, 1e-12)

        // 2. Stable clicks gradually absorb the 1.0° drift
        for _ in 0..<120 {
            let correctedDir = PersonalCalibrator.applyKappaInHCS(
                directionCCS: baseDriftedDir,
                headRotation: headR,
                kappaYaw: adapter.biasYaw.value,
                kappaPitch: adapter.biasPitch.value
            )
            let accepted = adapter.observe(
                predictedRay: GazeRay(origin: origin, direction: correctedDir),
                headPose: headPose,
                clickPointMM: targetMM,
                extrinsics: rig.extrinsics
            )
            #expect(accepted)
        }

        near(adapter.biasYaw.degrees.value, 0.8, 0.1)
        near(adapter.biasPitch.degrees.value, -0.6, 0.1)
        #expect(adapter.sampleCount == 120)
    }

    @Test("ProfileStore atomic save, load, samples, active pointer, and delete round-trip")
    func profileStoreRoundTrip() throws {
        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("fovea-profile-store-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let store = ProfileStore(rootDirectory: tempRoot)
        let now = Date(timeIntervalSince1970: 1_760_000_000)
        let report = CalibrationValidationReport(
            medianErrorDegrees: Degrees(0.65),
            p95ErrorDegrees: Degrees(1.45),
            medianErrorMillimeters: Millimeters(6.2),
            medianErrorPoints: Points(31.1),
            headPoseBiasShiftDegrees: Degrees(0.28),
            usedLayerB: true,
            verdict: .excellent
        )
        let profile = PersonalProfile(
            name: "TestProfile",
            cameraUniqueID: "cam-01",
            displayKey: "disp-01",
            createdAt: now,
            updatedAt: now,
            leftKappaYaw: Degrees(4.5).radians,
            leftKappaPitch: Degrees(-1.8).radians,
            rightKappaYaw: Degrees(-4.2).radians,
            rightKappaPitch: Degrees(-1.6).radians,
            faceScale: 1.04,
            implicitBiasYaw: Degrees(0.2).radians,
            implicitBiasPitch: Degrees(-0.1).radians,
            implicitSampleCount: 15,
            validation: report
        )
        let sample = PersonalCalibrationSample(
            timestamp: Seconds(1.5),
            targetDisplayID: 1,
            targetMillimeters: SIMD2(170, 110),
            targetGroupID: 0,
            phase: .anchor,
            headPose: SyntheticFaceRig.headPose(yaw: 0, pitch: 0),
            leftEyeOriginCCS: SIMD3(31, 20, 550),
            rightEyeOriginCCS: SIMD3(-31, 20, 550),
            leftRawDirectionCCS: SIMD3(0, 0, -1),
            rightRawDirectionCCS: SIMD3(0, 0, -1),
            normalizedPitch: 0.01,
            normalizedYaw: -0.02
        )

        try store.save(profile, samples: [sample], setActive: true)

        let loaded = try #require(try store.loadProfile(id: profile.id))
        #expect(loaded == profile)
        let loadedSamples = try store.loadSamples(id: profile.id)
        #expect(loadedSamples == [sample])
        #expect(try store.activeProfileID() == profile.id)
        #expect(try store.loadActiveProfile() == profile)
        #expect(try store.listProfiles().count == 1)

        try store.deleteProfile(id: profile.id)
        #expect(try store.loadProfile(id: profile.id) == nil)
        #expect(try store.activeProfileID() == nil)

        // Legacy v1 profiles (recorded under mirrored-X schema) must be safely ignored on load.
        var legacy = profile
        legacy.schemaVersion = 1
        try store.save(legacy, samples: [sample], setActive: true)
        #expect(try store.loadProfile(id: legacy.id) == nil)
        #expect(try store.loadActiveProfile() == nil)
    }

    @Test("CalibrationPlan provides phase briefings and step reading pauses with isSettling=true")
    func calibrationPlanBriefingsAndStepPauses() throws {
        let screenSizeMM = SIMD2(344.245, 222.524)
        let plan = CalibrationPlan(preset: .standard)

        // Start of every phase must begin with a reading briefing pause (`isPhaseBriefing && isSettling`).
        for spec in plan.phases {
            let atStart = try #require(plan.targetPosition(at: Seconds(spec.startSeconds + 0.1), screenSizeMM: screenSizeMM))
            #expect(atStart.phase == spec.phase)
            #expect(atStart.isPhaseBriefing, "Phase \(spec.phase) must start with a briefing pause")
            #expect(atStart.isSettling, "Phase \(spec.phase) briefing must suppress sample recording")
            #expect(atStart.pauseRemainingSeconds > 1.0)
        }

        // In headPose phase, right after briefing, step 0 must start with >= 1.5 s reading/head-turn pause before recording.
        let headSpec = try #require(plan.phases.first(where: { $0.phase == .headPose }))
        let afterBrief = try #require(plan.targetPosition(at: Seconds(headSpec.startSeconds + plan.phaseBriefingDuration.value + 0.2), screenSizeMM: screenSizeMM))
        #expect(!afterBrief.isPhaseBriefing)
        #expect(afterBrief.isSettling, "headPose step must pause before capturing samples")
        #expect(afterBrief.pauseRemainingSeconds >= 1.2)

        let duringCapture = try #require(plan.targetPosition(at: Seconds(headSpec.startSeconds + plan.phaseBriefingDuration.value + plan.headPosePauseDuration.value + 0.3), screenSizeMM: screenSizeMM))
        #expect(!duringCapture.isSettling)
        #expect(duringCapture.pauseRemainingSeconds == 0.0)
    }

    @Test("PersonalCalibrator resists 20% gross glance-away outliers and generalizes from stationary Quick calibration")
    func outlierResilienceAndQuickGeneralization() throws {
        let rig = SyntheticFaceRig(
            leftKappaYaw: Degrees(3.2),
            leftKappaPitch: Degrees(-2.1),
            rightKappaYaw: Degrees(-3.0),
            rightKappaPitch: Degrees(-1.9),
            trueFaceScale: 1.0
        )
        let screenSizeMM = SIMD2(rig.display.physicalWidth.value, rig.display.physicalHeight.value)
        let plan = CalibrationPlan(preset: .quick)
        var rng = DeterministicRNG(seed: 99123)

        var samples: [PersonalCalibrationSample] = []
        var elapsed = 0.0
        var idx = 0
        while elapsed < plan.totalDuration.value {
            if let target = plan.targetPosition(at: Seconds(elapsed), screenSizeMM: screenSizeMM),
               !target.isSettling {
                // Stationary head with tiny natural jitter (typical Quick calibration)
                let pose = SyntheticFaceRig.headPose(
                    yaw: Degrees(-2.0 + rng.nextGaussian() * 0.6),
                    pitch: Degrees(-12.0 + rng.nextGaussian() * 0.5),
                    roll: Degrees(1.0 + rng.nextGaussian() * 0.4),
                    translationMM: SIMD3(rng.nextGaussian() * 2.0, 110.0 + rng.nextGaussian() * 2.0, 540.0 + rng.nextGaussian() * 3.0)
                )
                // Inject 20% gross glance-away outliers (looking 18° away at top banner!)
                let isOutlier = (idx % 5 == 0)
                let effectiveTarget = isOutlier ? SIMD2(screenSizeMM.x * 0.5, -180.0) : target.positionMM
                let obs = rig.observe(
                    headPose: pose,
                    targetScreenMM: effectiveTarget,
                    gazeNoiseDegrees: 0.35,
                    rng: &rng
                )
                let eyes = CanonicalFaceMesh.eyeballCentersCCS(headPose: pose, scale: 1.0)
                samples.append(PersonalCalibrationSample(
                    timestamp: Seconds(elapsed),
                    targetDisplayID: rig.display.displayID,
                    targetMillimeters: target.positionMM,
                    targetGroupID: target.targetGroupID,
                    phase: target.phase,
                    headPose: pose,
                    leftEyeOriginCCS: eyes.left,
                    rightEyeOriginCCS: eyes.right,
                    leftRawDirectionCCS: obs.leftOpticalAxisCCS,
                    rightRawDirectionCCS: obs.rightOpticalAxisCCS,
                    normalizedPitch: obs.normalizedOpticalPitch.value,
                    normalizedYaw: obs.normalizedOpticalYaw.value,
                    confidence: 1.0
                ))
                idx += 1
            }
            elapsed += 1.0 / 12.0
        }

        let profile = try PersonalCalibrator.calibrate(
            samples: samples,
            baseExtrinsics: rig.extrinsics,
            displaySizeMM: screenSizeMM,
            displayScale: rig.display.scale,
            cameraUniqueID: "Mac16,5-built-in",
            displayKey: "built-in-1",
            profileName: "QuickOutlierTest"
        )

        // Screen tilt must remain tightly bounded within rigid built-in display tolerance (never exploding to 40°)
        #expect(abs(profile.screenTiltPitchOffset.degrees.value) <= 2.51)
        #expect(abs(profile.screenTiltYawOffset.degrees.value) <= 2.51)

        // Evaluate under LIVE head movement (±20° yaw, ±10° pitch, ±60 mm translation) — must NOT blow up!
        var liveErrorsDeg: [Double] = []
        for yaw in [-20.0, 0.0, 20.0] {
            for pitch in [-18.0, -12.0, -4.0] {
                let livePose = SyntheticFaceRig.headPose(
                    yaw: Degrees(yaw),
                    pitch: Degrees(pitch),
                    roll: Degrees(yaw * 0.15),
                    translationMM: SIMD3(yaw * 1.5, 110.0, 560.0)
                )
                for targetMM in [SIMD2(40.0, 30.0), SIMD2(172.0, 111.0), SIMD2(305.0, 195.0)] {
                    let obs = rig.observe(headPose: livePose, targetScreenMM: targetMM, gazeNoiseDegrees: 0.3, rng: &rng)
                    let eyes = CanonicalFaceMesh.eyeballCentersCCS(headPose: livePose, scale: 1.0)
                    let out = PersonalCalibrator.apply(
                        profile: profile,
                        to: RawGazeInput(
                            headPose: livePose,
                            leftEyeOriginCCS: eyes.left,
                            leftRawDirectionCCS: obs.leftOpticalAxisCCS,
                            rightEyeOriginCCS: eyes.right,
                            rightRawDirectionCCS: obs.rightOpticalAxisCCS,
                            normalizedPitch: obs.normalizedOpticalPitch.value,
                            normalizedYaw: obs.normalizedOpticalYaw.value,
                            baseExtrinsics: rig.extrinsics
                        )
                    )
                    let hit = try #require(out.screenMillimeters)
                    let errMM = simd_length(hit - targetMM)
                    liveErrorsDeg.append(angularExtent(of: Millimeters(errMM), atDistance: Millimeters(560)).value)
                }
            }
        }
        let medLive = median(liveErrorsDeg)
        #expect(medLive < 1.0, "Quick profile trained with 20% outliers must generalize cleanly to ±20° live head turns, got \(medLive)°")
    }
}

// MARK: - 2. FoveaCapture Upgrades

@Suite("FoveaCapture FormatSelector, FrameQualityEvaluator & SessionFormat")
struct CaptureUpgradesTests {

    @Test("FormatSelector picks 60/120fps on high-rate cameras and keeps 1760x1328@30 on built-in MacBook")
    func formatSelectorHighRateAndBuiltIn() throws {
        let selector = FormatSelector(preferHighFrameRate: true)

        // MacBook built-in camera (all 30 fps): must keep native 4:3 1760x1328
        let builtInFormats = [
            CameraFormatInfo(width: 1760, height: 1328, minFrameRate: 15, maxFrameRate: 30, pixelFormat: "420v", supportsCenterStage: true),
            CameraFormatInfo(width: 1920, height: 1080, minFrameRate: 15, maxFrameRate: 30, pixelFormat: "420v", supportsCenterStage: true),
            CameraFormatInfo(width: 1280, height: 720, minFrameRate: 15, maxFrameRate: 30, pixelFormat: "420v", supportsCenterStage: false),
            CameraFormatInfo(width: 1080, height: 1080, minFrameRate: 15, maxFrameRate: 30, pixelFormat: "420v", supportsCenterStage: true),
        ]
        let bestBuiltIn = try #require(selector.best(from: builtInFormats))
        #expect(bestBuiltIn.width == 1760 && bestBuiltIn.height == 1328)

        // External/Continuity camera offering 60 fps and 120 fps
        let highRateFormats = [
            CameraFormatInfo(width: 1760, height: 1328, minFrameRate: 15, maxFrameRate: 30, pixelFormat: "420v", supportsCenterStage: false),
            CameraFormatInfo(width: 1920, height: 1080, minFrameRate: 30, maxFrameRate: 60, pixelFormat: "420v", supportsCenterStage: false),
            CameraFormatInfo(width: 1280, height: 720, minFrameRate: 30, maxFrameRate: 120, pixelFormat: "420v", supportsCenterStage: false),
        ]
        let bestHighRate = try #require(selector.best(from: highRateFormats))
        #expect(bestHighRate.maxFrameRate >= 60.0, "High-rate selector must prefer 60/120 fps over 30 fps")

        let only60Vs30 = [
            CameraFormatInfo(width: 1760, height: 1328, minFrameRate: 15, maxFrameRate: 30, pixelFormat: "420v", supportsCenterStage: false),
            CameraFormatInfo(width: 1920, height: 1080, minFrameRate: 30, maxFrameRate: 60, pixelFormat: "420v", supportsCenterStage: false),
        ]
        let best60 = try #require(selector.best(from: only60Vs30))
        #expect(best60.maxFrameRate == 60.0)

        let noBoostSelector = FormatSelector(preferHighFrameRate: false)
        let bestNoBoost = try #require(noBoostSelector.best(from: only60Vs30))
        #expect(bestNoBoost.width == 1760 && bestNoBoost.height == 1328)
    }

    @Test("FrameQualityEvaluator cleanly separates sharp vs blurry BGRA pixel buffers")
    func frameQualitySharpVsBlurry() throws {
        // High-contrast crisp 2-pixel checkerboard with balanced brightness
        let sharpBuffer = try makeBGRAPixelBuffer(width: 256, height: 192) { x, y in
            let v: UInt8 = (((x / 2) + (y / 2)) % 2 == 0) ? 210 : 50
            return (v, v, v)
        }
        // Smooth low-frequency blurry gradient
        let blurryBuffer = try makeBGRAPixelBuffer(width: 256, height: 192) { x, y in
            let v = UInt8(110 + (x * 40) / 256 + (y * 20) / 192)
            return (v, v, v)
        }

        let sharp = FrameQualityEvaluator.evaluate(pixelBuffer: sharpBuffer)
        let blurry = FrameQualityEvaluator.evaluate(pixelBuffer: blurryBuffer)

        #expect(sharp.isSharp)
        #expect(!blurry.isSharp)
        #expect(sharp.laplacianVariance > blurry.laplacianVariance * 10.0)
        #expect(sharp.sharpness > blurry.sharpness)
        #expect(sharp.exposureHealth == .good)
        #expect(sharp.sampledPoints > 100)
    }

    @Test("SessionRecorder and SessionReader .fvs JSONL round-trip preserves header and records")
    func sessionRecorderReaderRoundTrip() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("fovea-session-\(UUID().uuidString).fvs")
        defer { try? FileManager.default.removeItem(at: url) }

        let header = SessionHeader(
            createdAt: Date(timeIntervalSince1970: 1_760_000_000),
            protocolName: "eval-static-9pt",
            displayID: 1,
            displayName: "Built-in Retina Display",
            displayWidthMillimeters: 344.245,
            displayHeightMillimeters: 222.524,
            displayWidthPoints: 1728,
            displayHeightPoints: 1117,
            notes: "unit-test",
            metadata: ["env": "test"]
        )

        let recorder = try SessionRecorder(url: url, header: header)
        for i in 1...5 {
            let por = PointOfRegard(
                displayID: 1,
                pointsX: Points(Double(i) * 100),
                pointsY: Points(Double(i) * 50),
                millimetersX: Millimeters(Double(i) * 20),
                millimetersY: Millimeters(Double(i) * 10),
                sigma: Points(8.5)
            )
            let sample = GazeSample(
                timestamp: Seconds(Double(i) * 0.033),
                sequence: UInt64(i),
                state: .tracking,
                pointOfRegard: por,
                confidence: 0.92
            )
            let rec = SessionRecord(
                timestamp: Seconds(Double(i) * 0.033),
                sequence: UInt64(i),
                sample: sample,
                target: SessionTarget(displayID: 1, millimeters: SIMD2(170, 110), groupID: i),
                landmarks2D: [SIMD2(100.5, 200.25), SIMD2(300.0, 200.0)],
                blendshapes: ["eyeBlinkLeft": 0.05, "jawOpen": 0.02],
                normalizedPitch: -0.04,
                normalizedYaw: 0.08
            )
            try recorder.append(rec)
        }
        #expect(recorder.recordCount == 5)
        try recorder.close()

        let reader = try SessionReader(url: url)
        #expect(reader.header == header)
        let records = try reader.readAllRecords()
        #expect(records.count == 5)
        for (idx, rec) in records.enumerated() {
            #expect(rec.sequence == UInt64(idx + 1))
            near(rec.sample.pointOfRegard?.pointsX.value ?? -1, Double(idx + 1) * 100.0, 1e-6)
            #expect(rec.target?.groupID == idx + 1)
            #expect(rec.landmarks2D?.count == 2)
            near(rec.blendshapes?["eyeBlinkLeft"] ?? -1, 0.05, 1e-9)
            near(rec.normalizedYaw ?? -1, 0.08, 1e-9)
        }
    }
}

// MARK: - 3. FoveaIPC: BinaryFrame, IPCTokenValidator, FoveaServer + FoveaClient

@Suite("FoveaIPC BinaryFrame, Auth & Loopback WebSocket")
struct FoveaIPCTests {

    @Test("BinaryFrame FVG1 exact 128-byte layout and encode/decode round-trip")
    func binaryFrame128ByteLayoutAndRoundTrip() throws {
        let quat = simd_normalize(simd_quatd(angle: 0.25, axis: simd_normalize(SIMD3(0.2, 0.9, -0.1))))
        let sample = GazeSample(
            timestamp: Seconds(12345.67890123),
            sequence: 42_007,
            state: .tracking,
            pointOfRegard: PointOfRegard(
                displayID: 7,
                pointsX: Points(812.25),
                pointsY: Points(543.75),
                millimetersX: Millimeters(160),
                millimetersY: Millimeters(114),
                sigma: Points(9.5)
            ),
            gaze: GazeRay(origin: SIMD3(12.5, -8.25, 540.0), direction: SIMD3(0.1, -0.05, -0.99), sigma: Degrees(1.15)),
            head: HeadPose(rotation: quat, translation: SIMD3(15.0, -10.0, 560.0)),
            event: EyeMovementEvent(type: .fixation, id: 999, duration: Seconds(0.25)),
            confidence: 0.91,
            quality: FrameQuality(poseInRange: true, isCalibrated: true)
        )

        let data = BinaryFrame.encode(sample)
        #expect(data.count == 128)
        let bytes = [UInt8](data)

        // Exact byte layout checks: magic "FVG1" = [0x46, 0x56, 0x47, 0x31], version = 1 (LE), reserved 100..<128 = 0
        #expect(String(bytes: bytes[0..<4], encoding: .ascii) == "FVG1")
        #expect(bytes[4] == 1 && bytes[5] == 0)
        for i in 100..<128 {
            #expect(bytes[i] == 0, "Reserved byte \(i) must be zero")
        }

        let decoded = try BinaryFrame.decode(data)
        #expect(decoded.version == 1)
        #expect(decoded.state == .tracking)
        #expect(decoded.flags.contains(.hasPointOfRegard))
        #expect(decoded.flags.contains(.hasGazeRay))
        #expect(decoded.flags.contains(.hasHeadPose))
        #expect(decoded.flags.contains(.hasEvent))
        #expect(decoded.flags.contains(.isCalibrated))
        #expect(decoded.flags.contains(.poseInRange))
        near(decoded.timestamp, 12345.67890123, 1e-12)
        #expect(decoded.sequence == 42_007)
        #expect(decoded.displayID == 7)
        near(Double(decoded.porXPt), 812.25, 1e-4)
        near(Double(decoded.porYPt), 543.75, 1e-4)
        near(Double(decoded.sigmaPt), 9.5, 1e-4)
        near(Double(decoded.confidence), 0.91, 1e-5)
        #expect(decoded.eventType == .fixation)
        #expect(decoded.eventID == 999)

        let restored = decoded.toGazeSample()
        #expect(restored.state == .tracking)
        #expect(restored.sequence == 42_007)
        near(restored.pointOfRegard?.pointsX.value ?? 0, 812.25, 1e-3)
        near(restored.head?.translation ?? .zero, SIMD3(15.0, -10.0, 560.0), 1e-3)

        // Invalid frames throw exact errors
        #expect(throws: BinaryFrameError.invalidSize(expected: 128, actual: 64)) {
            _ = try BinaryFrame.decode(Data(count: 64))
        }
        var badMagic = bytes
        badMagic[0] = 0x00
        #expect(throws: BinaryFrameError.self) {
            _ = try BinaryFrame.decode(Data(badMagic))
        }
        var badVer = bytes
        badVer[4] = 99
        #expect(throws: BinaryFrameError.unsupportedVersion(99)) {
            _ = try BinaryFrame.decode(Data(badVer))
        }
    }

    @Test("IPCTokenValidator enforces read/control scopes and loopback policies")
    func tokenValidatorScopes() {
        let validator = IPCTokenValidator(
            readTokens: ["read-secret"],
            controlTokens: ["ctrl-secret"],
            allowUnauthenticatedLoopbackRead: true,
            allowUnauthenticatedLoopbackControl: false
        )

        #expect(validator.scope(forToken: "read-secret", isLoopback: true) == .read)
        #expect(validator.scope(forToken: "read-secret", isLoopback: false) == .read)
        #expect(validator.scope(forToken: "ctrl-secret", isLoopback: true) == .control)
        #expect(validator.scope(forToken: "ctrl-secret", isLoopback: false) == .control)
        #expect(validator.scope(forToken: "wrong-token", isLoopback: true) == nil)
        #expect(validator.scope(forToken: nil, isLoopback: true) == .read)
        #expect(validator.scope(forToken: nil, isLoopback: false) == nil)

        #expect(IPCTokenValidator.extractBearerToken(fromAuthorizationHeader: "Bearer ctrl-secret") == "ctrl-secret")
        #expect(IPCTokenValidator.extractBearerToken(fromAuthorizationHeader: "bearer  read-secret ") == "read-secret")
        #expect(IPCTokenValidator.extractBearerToken(fromAuthorizationHeader: "Basic abc") == nil)
        #expect(IPCTokenValidator.extractBearerToken(fromAuthorizationHeader: "Bearer ") == nil)
    }

    @Test("FoveaServer + FoveaClient loopback WebSocket handshake and binary FVG1 streaming")
    func loopbackWebSocketHandshakeAndBinaryStreaming() async throws {
        let validator = IPCTokenValidator(
            readTokens: ["rd-token"],
            controlTokens: ["ctl-token"],
            allowUnauthenticatedLoopbackRead: true,
            allowUnauthenticatedLoopbackControl: false
        )
        let config = FoveaServerConfig(
            host: "127.0.0.1",
            port: 0, // Ephemeral free port
            tokenValidator: validator,
            maxStreamRateHz: 120,
            sessionInfo: IPCSessionInfo(serverName: "FoveaTestServer", nominalFrameRate: 60)
        )
        let server = FoveaServer(config: config)
        try await server.start()
        defer { server.stop() }

        let port = try #require(server.listeningPort)
        #expect(port > 0)

        let url = try #require(URL(string: "ws://127.0.0.1:\(port)"))
        let client = FoveaClient(url: url, bearerToken: "ctl-token")
        defer { client.disconnect() }

        // 1. WebSocket handshake returns HelloMessage with .control scope
        let hello = try await client.connect()
        #expect(hello.op == "hello")
        #expect(hello.version == IPCProtocolVersion.current)
        #expect(hello.scope == .control)
        #expect(hello.session.serverName == "FoveaTestServer")

        // 2. Subscribe to binary FVG1 gaze stream
        try await client.subscribe(streams: [.gaze], rate: 120, format: .binary)

        // Start reading samples in background while publishing binary frames
        let receiverTask = Task<[GazeSample], Never> {
            var collected: [GazeSample] = []
            for await sample in client.samples() {
                collected.append(sample)
                if collected.count >= 3 {
                    break
                }
            }
            return collected
        }

        // Wait briefly for server to process subscribe frame before publishing
        try await Task.sleep(for: .milliseconds(80))

        for i in 1...10 {
            let s = GazeSample(
                timestamp: Seconds(10.0 + Double(i) * 0.02),
                sequence: UInt64(100 + i),
                state: .tracking,
                pointOfRegard: PointOfRegard(
                    displayID: 1,
                    pointsX: Points(500.0 + Double(i) * 10.0),
                    pointsY: Points(400.0),
                    millimetersX: Millimeters(100),
                    millimetersY: Millimeters(80),
                    sigma: Points(6.0)
                ),
                confidence: 0.96,
                quality: FrameQuality(poseInRange: true, isCalibrated: true)
            )
            server.publish(sample: s)
            try await Task.sleep(for: .milliseconds(20))
        }

        // Guard against hangs with a bounded wait
        let received: [GazeSample] = await withTaskGroup(of: [GazeSample]?.self) { group in
            group.addTask { await receiverTask.value }
            group.addTask {
                try? await Task.sleep(for: .seconds(3))
                return nil
            }
            let first = await group.next() ?? nil
            group.cancelAll()
            receiverTask.cancel()
            return first ?? []
        }

        #expect(received.count >= 3, "Expected at least 3 streamed binary FVG1 frames, got \(received.count)")
        for sample in received {
            #expect(sample.state == .tracking)
            #expect(sample.sequence >= 101 && sample.sequence <= 110)
            #expect(sample.pointOfRegard?.displayID == 1)
            #expect(sample.quality.isCalibrated)
            near(sample.confidence, 0.96, 1e-4)
        }
    }
}
