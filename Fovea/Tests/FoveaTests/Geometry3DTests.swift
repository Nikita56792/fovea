import Testing
import Foundation
import CoreGraphics
import simd
import FoveaCore
import FoveaGeometry
import FoveaTestKit

// MARK: - Helpers

private func rotationAngleDegrees(_ a: simd_quatd, _ b: simd_quatd) -> Double {
    let q = simd_normalize(a) * simd_normalize(b).inverse
    let w = min(1.0, max(-1.0, abs(q.real)))
    return 2.0 * acos(w) * (180.0 / .pi)
}

private func angleBetweenDegrees(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> Double {
    let d = simd_clamp(simd_dot(simd_normalize(a), simd_normalize(b)), -1.0, 1.0)
    return acos(d) * (180.0 / .pi)
}

private func mac165Display() -> DisplayGeometry {
    DisplayGeometry(
        displayID: 1,
        name: "Built-in Retina Display",
        frameInPoints: CGRect(x: 0, y: 0, width: 1728, height: 1117),
        physicalWidth: Millimeters(344.245),
        physicalHeight: Millimeters(222.524),
        backingScaleFactor: 2.0,
        isMain: true,
        physicalSizeIsTrustworthy: true
    )
}

private func classicLaptopDisplay() -> DisplayGeometry {
    DisplayGeometry(
        displayID: 2,
        name: "Color LCD",
        frameInPoints: CGRect(x: 0, y: 0, width: 1440, height: 900),
        physicalWidth: Millimeters(286.4),
        physicalHeight: Millimeters(179.0),
        backingScaleFactor: 2.0,
        isMain: true,
        physicalSizeIsTrustworthy: true
    )
}

private func studioExternalDisplay() -> DisplayGeometry {
    DisplayGeometry(
        displayID: 3,
        name: "Studio Display",
        frameInPoints: CGRect(x: 0, y: 0, width: 2560, height: 1440),
        physicalWidth: Millimeters(597.0),
        physicalHeight: Millimeters(336.0),
        backingScaleFactor: 2.0,
        isMain: false,
        physicalSizeIsTrustworthy: true
    )
}

// MARK: - 1. DeviceOpticsCatalog

@Suite("DeviceOpticsCatalog")
struct DeviceOpticsCatalogTests {

    @Test("Mac16,5 lookup returns notched M4 Center Stage profile")
    func mac165Lookup() throws {
        let profile = try #require(DeviceOpticsCatalog.profile(forModelIdentifier: "Mac16,5"))
        #expect(profile.modelIdentifier == "Mac16,5")
        #expect(profile.formFactor == .macBookNotched)
        #expect(profile.hasNotch)
        #expect(profile.hasLidAngleSensor)
        near(profile.cameraHorizontalFOV.value, 74.0, 1e-9)
        #expect(profile.nativeCameraWidth == 1760)
        #expect(profile.nativeCameraHeight == 1328)
        #expect(profile.screenTopOffsetFromCameraY.value < 0)
        near(profile.screenTopOffsetFromCameraY.value, DeviceOpticsCatalog.notchedCameraTopOffsetY.value, 1e-9)

        // Family fallbacks
        let mac16Family = try #require(DeviceOpticsCatalog.profile(forModelIdentifier: "Mac16,99"))
        #expect(mac16Family.formFactor == .macBookNotched)
        let classicFallback = try #require(DeviceOpticsCatalog.profile(forModelIdentifier: "MacBookPro16,1"))
        #expect(classicFallback.formFactor == .macBookClassic)
        #expect(!classicFallback.hasNotch)
        let imacFallback = try #require(DeviceOpticsCatalog.profile(forModelIdentifier: "iMac20,1"))
        #expect(imacFallback.formFactor == .iMac)
    }

    @Test("Built-in notched display extrinsics use right-handed SO(3) R_cs = diag(-1, 1, -1) and physically correct X direction")
    func notchedExtrinsics() throws {
        let display = mac165Display()
        let extrinsics = DeviceOpticsCatalog.builtInScreenExtrinsics(
            for: display,
            modelIdentifier: "Mac16,5",
            safeAreaInsetsTopPoints: 32.0
        )

        let expectedNotchMM = 32.0 / display.scale.pointsPerMillimeterY
        near(extrinsics.translation.x, display.physicalWidth.value / 2.0, 1e-6)
        #expect(extrinsics.translation.y < 0, "Notched camera sits inside notch below top of NSScreen.frame")
        near(extrinsics.translation.y, -expectedNotchMM / 2.0, 1e-6)
        near(extrinsics.translation.z, 0.0, 1e-9)

        // Right-handed 180° Y-rotation: R_cs == diag(-1, 1, -1), det(R_cs) == +1
        let expectedDiag = [-1.0, 1.0, -1.0]
        for c in 0..<3 {
            for r in 0..<3 {
                near(extrinsics.rotation[c][r], c == r ? expectedDiag[c] : 0.0, 1e-12, "R_cs[\(r),\(c)]")
            }
        }
        near(simd_determinant(extrinsics.rotation), 1.0, 1e-12, "det(R_cs) must be +1 (proper SO(3))")

        // Physical left/right sanity check in OpenCV CCS (+X = image right = user's left, -X = user's right):
        // User centered in front of screen at (0, 110, 550):
        // - Looking toward +X_ccs (user's left) must hit LEFT half of screen (mm.x < W/2)
        // - Looking toward -X_ccs (user's right) must hit RIGHT half of screen (mm.x > W/2)
        let resolver = ScreenResolver(targets: [.init(display: display, extrinsics: extrinsics)])
        let eyeOrigin = SIMD3(0.0, 110.0, 550.0)
        let lookUserLeft = try #require(resolver.resolve(GazeRay(origin: eyeOrigin, direction: SIMD3(0.20, 0.0, -1.0))))
        let lookUserRight = try #require(resolver.resolve(GazeRay(origin: eyeOrigin, direction: SIMD3(-0.20, 0.0, -1.0))))
        #expect(lookUserLeft.millimeters.x < display.physicalWidth.value * 0.30,
                "Looking toward +X_ccs (user's left) must hit left side of screen, got \(lookUserLeft.millimeters.x) mm")
        #expect(lookUserRight.millimeters.x > display.physicalWidth.value * 0.70,
                "Looking toward -X_ccs (user's right) must hit right side of screen, got \(lookUserRight.millimeters.x) mm")
        #expect(lookUserLeft.globalPoint.x < display.frameInPoints.midX)
        #expect(lookUserRight.globalPoint.x > display.frameInPoints.midX)

        // Small factory tilt keeps R_cs strictly orthonormal (SO(3)) and tilts plane normal by ~0.58°
        let tilted = DeviceOpticsCatalog.builtInScreenExtrinsics(
            for: display,
            modelIdentifier: "Mac16,5",
            safeAreaInsetsTopPoints: 32.0,
            factoryTiltPitch: Degrees(0.5),
            factoryTiltYaw: Degrees(-0.3)
        )
        let ortho = tilted.rotation.transpose * tilted.rotation
        for c in 0..<3 {
            for r in 0..<3 {
                near(ortho[c][r], c == r ? 1.0 : 0.0, 1e-12)
            }
        }
        near(simd_determinant(tilted.rotation), 1.0, 1e-12)
        let normalAngle = angleBetweenDegrees(tilted.rotation * SIMD3(0, 0, 1), SIMD3(0, 0, -1))
        #expect(normalAngle > 0.4 && normalAngle < 0.7)
    }

    @Test("Non-notch bezel fallback chooses positive top offset for laptop vs desktop displays")
    func nonNotchedBezelFallback() {
        let classic = classicLaptopDisplay()
        let extZeroSafe = DeviceOpticsCatalog.builtInScreenExtrinsics(
            for: classic,
            modelIdentifier: "Mac16,5",
            safeAreaInsetsTopPoints: 0.0
        )
        #expect(extZeroSafe.translation.y > 0)
        near(extZeroSafe.translation.y, DeviceOpticsCatalog.classicMacBookBezelOffsetY.value, 1e-9)

        let studio = studioExternalDisplay()
        let extStudio = DeviceOpticsCatalog.builtInScreenExtrinsics(
            for: studio,
            modelIdentifier: "Mac16,5",
            safeAreaInsetsTopPoints: nil
        )
        near(extStudio.translation.y, DeviceOpticsCatalog.studioDisplayBezelOffsetY.value, 1e-9)

        let extClassicModel = DeviceOpticsCatalog.builtInScreenExtrinsics(
            for: classic,
            modelIdentifier: "Mac14,7",
            safeAreaInsetsTopPoints: nil
        )
        near(extClassicModel.translation.y, DeviceOpticsCatalog.classicMacBookBezelOffsetY.value, 1e-9)

        // Unknown model fallback uses aspect ratio: notched aspect > 0.638 vs classic 16:10 = 0.625
        let extUnknownNotched = DeviceOpticsCatalog.builtInScreenExtrinsics(
            for: mac165Display(),
            modelIdentifier: nil,
            safeAreaInsetsTopPoints: nil
        )
        #expect(extUnknownNotched.translation.y < 0)

        let extUnknownClassic = DeviceOpticsCatalog.builtInScreenExtrinsics(
            for: classic,
            modelIdentifier: nil,
            safeAreaInsetsTopPoints: nil
        )
        #expect(extUnknownClassic.translation.y > 0)
    }

    @Test("Aspect scaling preserves horizontal FOV and square pixels across resolutions")
    func aspectScaling() throws {
        let profile = try #require(DeviceOpticsCatalog.profile(forModelIdentifier: "Mac16,5"))
        let native = profile.cameraIntrinsics(width: 1760, height: 1328)
        let hd1080 = profile.cameraIntrinsics(width: 1920, height: 1080)
        let hd720 = profile.cameraIntrinsics(width: 1280, height: 720)

        for k in [native, hd1080, hd720] {
            near(k.horizontalFieldOfView.value, 74.0, 1e-9)
            near(k.fx, k.fy, 1e-9, "square pixels")
            #expect(k.distortion == DeviceOpticsCatalog.centerStageDistortionPrior)
        }
        #expect(hd1080.verticalFieldOfView.value < native.verticalFieldOfView.value)

        // Unknown hardware fallback selects 74° for 4:3 and 69° for 16:9
        let unknown43 = DeviceOpticsCatalog.cameraIntrinsicsPrior(forModelIdentifier: "UnknownMac1,1", width: 1760, height: 1328)
        let unknown169 = DeviceOpticsCatalog.cameraIntrinsicsPrior(forModelIdentifier: "UnknownMac1,1", width: 1920, height: 1080)
        near(unknown43.horizontalFieldOfView.value, 74.0, 1e-9)
        near(unknown169.horizontalFieldOfView.value, 69.0, 1e-9)
    }
}

// MARK: - 2. LidAngleSensor

@Suite("LidAngleSensor")
struct LidAngleSensorTests {

    @Test("LidAngleReading gravity vector matches physics at 90°, 130°, and 180°")
    func gravityVectors() {
        let r90 = LidAngleReading(angle: Degrees(90))
        near(r90.tiltFromVertical.value, 0.0, 1e-12)
        near(r90.gravityInCamera, SIMD3(0.0, 1.0, 0.0), 1e-12)

        let r130 = LidAngleReading(angle: Degrees(130))
        near(r130.tiltFromVertical.value, 40.0, 1e-12)
        let tilt40 = Degrees(40).radians.value
        near(r130.gravityInCamera, SIMD3(0.0, cos(tilt40), -sin(tilt40)), 1e-12)
        near(simd_length(r130.gravityInCamera), 1.0, 1e-12)

        let r180 = LidAngleReading(angle: Degrees(180))
        near(r180.tiltFromVertical.value, 90.0, 1e-12)
        near(r180.gravityInCamera, SIMD3(0.0, 0.0, -1.0), 1e-12)
    }

    @Test("Live LidAngleSensor.readCurrent() returns nil or a valid 0°...180° reading")
    func liveReadGraceful() {
        if let reading = LidAngleSensor.readCurrent() {
            #expect(reading.angle.value >= 0.0 && reading.angle.value <= 180.0)
            near(simd_length(reading.gravityInCamera), 1.0, 1e-9)
        }
        let sensor = LidAngleSensor()
        if let reading = sensor.read() {
            #expect(reading.angle.value >= 0.0 && reading.angle.value <= 180.0)
        }
    }
}

// MARK: - 3. CanonicalFaceMesh

@Suite("CanonicalFaceMesh")
struct CanonicalFaceMeshTests {

    @Test("468 canonical vertices, anatomical IPD ≈ 63 mm, and left/right sign convention")
    func meshGeometryAndIPD() {
        #expect(CanonicalFaceMesh.faceVertexCount == 468)
        #expect(CanonicalFaceMesh.verticesHCS.count == 468)
        #expect(CanonicalFaceMesh.totalLandmarkCount == 478)
        near(CanonicalFaceMesh.canonicalInterPupillaryDistanceMM.value, 63.02, 1.0)
        #expect(CanonicalFaceMesh.rightEyeballCenterHCS.x < 0, "Subject right eye sits at x < 0 in HCS")
        #expect(CanonicalFaceMesh.leftEyeballCenterHCS.x > 0, "Subject left eye sits at x > 0 in HCS")
    }

    @Test("Rigid PnP subset has normalized weights and zero lip, jaw, or brow landmarks")
    func rigidSubsetExcludesNonRigidRegions() {
        let indices = CanonicalFaceMesh.rigidPnPIndices
        let weights = CanonicalFaceMesh.rigidPnPWeights
        #expect(indices.count == weights.count)
        #expect(Set(indices).count == indices.count, "No duplicate indices")
        for idx in indices {
            #expect(idx >= 0 && idx < CanonicalFaceMesh.faceVertexCount)
        }
        let weightSum = weights.reduce(0.0) { $0 + $1.weight }
        near(weightSum, 1.0, 1e-12)

        // Lip, jaw/chin, and eyebrow MediaPipe landmark indices must be strictly excluded
        let lipIndices: Set<Int> = [
            0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95,
            146, 178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314,
            317, 318, 321, 324, 375, 402, 405, 409, 415
        ]
        let jawIndices: Set<Int> = [
            58, 132, 136, 148, 149, 150, 152, 172, 176,
            288, 361, 365, 377, 378, 379, 397, 400
        ]
        let browIndices: Set<Int> = [
            46, 52, 53, 55, 63, 65, 66, 70, 105, 107,
            276, 282, 283, 285, 293, 295, 296, 300, 334, 336
        ]
        let forbidden = lipIndices.union(jawIndices).union(browIndices)
        let overlap = Set(indices).intersection(forbidden)
        #expect(overlap.isEmpty, "Rigid PnP must contain zero lip/jaw/brow points, found: \(overlap)")
    }

    @Test("EAR cleanly separates open eyes from closed eyes")
    func earDistinguishesOpenAndClosed() {
        let rig = SyntheticFaceRig(trueFaceScale: 1.0)
        var rng = DeterministicRNG(seed: 101)
        let pose = SyntheticFaceRig.headPose(yaw: 0, pitch: 0, roll: 0, translationMM: SIMD3(0, 10, 550))
        let obs = rig.observe(headPose: pose, targetScreenMM: SIMD2(172, 111), rng: &rng)

        let openEAR = CanonicalFaceMesh.eyeAspectRatio(landmarks2D: obs.landmarks2D)
        #expect(openEAR.right > 0.18, "Open right eye EAR should be > 0.18, got \(openEAR.right)")
        #expect(openEAR.left > 0.18, "Open left eye EAR should be > 0.18, got \(openEAR.left)")

        // Collapse upper & lower eyelids onto the horizontal eye midline to simulate blink
        var closedLandmarks = obs.landmarks2D
        for contour in [CanonicalFaceMesh.rightEyeEARIndices, CanonicalFaceMesh.leftEyeEARIndices] {
            let p0 = closedLandmarks[contour[0]]
            let p3 = closedLandmarks[contour[3]]
            let midY = 0.5 * (p0.y + p3.y)
            for k in [1, 2, 4, 5] {
                closedLandmarks[contour[k]].y = midY
            }
        }
        let closedEAR = CanonicalFaceMesh.eyeAspectRatio(landmarks2D: closedLandmarks)
        #expect(closedEAR.right < 0.05)
        #expect(closedEAR.left < 0.05)
        #expect(openEAR.right > closedEAR.right * 4.0)
        #expect(openEAR.left > closedEAR.left * 4.0)
    }
}

// MARK: - 4. HeadPoseSolver & HeadPoseESKF

@Suite("HeadPoseSolver and HeadPoseESKF")
struct HeadPoseSolverTests {

    @Test("Exact PnP recovery across yaw ±30°, pitch ±20°, roll ±15°, distance 400..800 mm")
    func exactPnPRecovery() throws {
        let intrinsics = DeviceOpticsCatalog.cameraIntrinsicsPrior(
            forModelIdentifier: "Mac16,5",
            width: 1760,
            height: 1328,
            includeDistortionPrior: true
        )
        let rig = SyntheticFaceRig(intrinsics: intrinsics, trueFaceScale: 1.0)
        let solver = HeadPoseSolver()
        var rng = DeterministicRNG(seed: 2026)

        let testCases: [(yaw: Double, pitch: Double, roll: Double, tx: Double, ty: Double, tz: Double)] = [
            (0, 0, 0, 0, 15, 550),
            (-30, 0, 0, -40, 20, 400),
            (30, 0, 0, 45, -10, 800),
            (0, -20, 0, 10, 30, 500),
            (0, 20, 0, -20, -25, 650),
            (-25, 15, -15, -35, 10, 450),
            (25, -15, 15, 35, 25, 750),
            (30, 20, -15, 0, 0, 600),
            (-30, -20, 15, 25, -15, 800),
        ]

        var maxRotErr = 0.0
        var maxTransErr = 0.0

        for tc in testCases {
            let gt = SyntheticFaceRig.headPose(
                yaw: Degrees(tc.yaw),
                pitch: Degrees(tc.pitch),
                roll: Degrees(tc.roll),
                translationMM: SIMD3(tc.tx, tc.ty, tc.tz)
            )
            let obs = rig.observe(headPose: gt, targetScreenMM: SIMD2(170, 110), rng: &rng)
            let undistorted = obs.landmarks2D.map { intrinsics.undistortPixel($0) }

            let est = try #require(solver.solve(allUndistortedLandmarks: undistorted, intrinsics: intrinsics, faceScale: 1.0))
            #expect(est.converged)
            let rotErr = rotationAngleDegrees(est.pose.rotation, gt.rotation)
            let transErr = simd_length(est.pose.translation - gt.translation)
            maxRotErr = max(maxRotErr, rotErr)
            maxTransErr = max(maxTransErr, transErr)

            #expect(rotErr < 0.1, "Pose \(tc) rotation error \(rotErr)° >= 0.1°")
            #expect(transErr < 1.0, "Pose \(tc) translation error \(transErr) mm >= 1.0 mm")
            #expect(est.reprojectionRMS.value < 0.05)
            near(est.inlierRatio, 1.0, 1e-9)
        }
        #expect(maxRotErr < 0.1)
        #expect(maxTransErr < 1.0)
    }

    @Test("PnP with 0.3 px landmark noise + 25 px outlier stays < 1.0° via Huber loss")
    func noisyAndOutlierResilientPnP() throws {
        let intrinsics = DeviceOpticsCatalog.cameraIntrinsicsPrior(
            forModelIdentifier: "Mac16,5",
            width: 1760,
            height: 1328,
            includeDistortionPrior: false
        )
        let rig = SyntheticFaceRig(intrinsics: intrinsics, trueFaceScale: 1.0)
        let solver = HeadPoseSolver()
        var rng = DeterministicRNG(seed: 777)

        let poses: [HeadPose] = [
            SyntheticFaceRig.headPose(yaw: Degrees(-20), pitch: Degrees(10), roll: Degrees(-8), translationMM: SIMD3(-25, 15, 520)),
            SyntheticFaceRig.headPose(yaw: Degrees(22), pitch: Degrees(-12), roll: Degrees(10), translationMM: SIMD3(30, -10, 640)),
            SyntheticFaceRig.headPose(yaw: Degrees(0), pitch: Degrees(5), roll: Degrees(0), translationMM: SIMD3(0, 20, 580)),
        ]

        for gt in poses {
            let obs = rig.observe(headPose: gt, targetScreenMM: SIMD2(170, 110), landmarkNoisePixels: 0.3, rng: &rng)
            var perturbed = obs.landmarks2D
            // Inject a gross 25 px outlier on one rigid landmark (index 129, nose wing)
            perturbed[129] += SIMD2(20.0, 15.0) // length = 25 px

            let est = try #require(solver.solve(allUndistortedLandmarks: perturbed, intrinsics: intrinsics, faceScale: 1.0))
            let rotErr = rotationAngleDegrees(est.pose.rotation, gt.rotation)
            #expect(rotErr < 1.0, "Rotation error with 0.3 px noise + 25 px outlier: \(rotErr)°")
            #expect(est.inlierRatio >= 22.0 / 24.0, "Huber should reject the single 25 px outlier")
        }
    }

    @Test("HeadPoseESKF tracks smooth rotation/translation, reduces jitter, and resets cleanly")
    func eskfTrackingAndReset() throws {
        var eskf = HeadPoseESKF()
        #expect(eskf.currentPose == nil)
        #expect(eskf.predict(by: .milliseconds(16)) == nil)

        var rng = DeterministicRNG(seed: 42)
        let dt = Seconds(1.0 / 60.0)
        var rawPosErrors: [Double] = []
        var filtPosErrors: [Double] = []
        var filtRotErrors: [Double] = []

        for step in 0..<180 {
            let t = Double(step) * dt.value
            let trueYaw = 18.0 * sin(1.5 * t)
            let truePitch = 8.0 * cos(1.1 * t)
            let trueRoll = 5.0 * sin(0.8 * t)
            let truePos = SIMD3(40.0 * sin(1.2 * t), 15.0 * cos(0.9 * t), 550.0 + 35.0 * sin(0.7 * t))
            let gt = SyntheticFaceRig.headPose(
                yaw: Degrees(trueYaw),
                pitch: Degrees(truePitch),
                roll: Degrees(trueRoll),
                translationMM: truePos
            )

            let noisyPos = truePos + SIMD3(
                rng.nextGaussian() * 1.5,
                rng.nextGaussian() * 1.5,
                rng.nextGaussian() * 6.0
            )
            let noiseAxis = SIMD3(rng.nextGaussian(), rng.nextGaussian(), rng.nextGaussian())
            let noiseQuat = simd_quatd(angle: 0.5 * .pi / 180.0, axis: simd_normalize(noiseAxis))
            let meas = HeadPose(rotation: simd_normalize(noiseQuat * gt.rotation), translation: noisyPos)

            let est = eskf.update(measurement: meas, dt: dt, reprojectionRMS: Pixels(1.0))

            if step >= 30 {
                rawPosErrors.append(simd_length(noisyPos - truePos))
                filtPosErrors.append(simd_length(est.translation - truePos))
                filtRotErrors.append(rotationAngleDegrees(est.rotation, gt.rotation))
            }
        }

        let rawRMS = (rawPosErrors.map { $0 * $0 }.reduce(0, +) / Double(rawPosErrors.count)).squareRoot()
        let filtRMS = (filtPosErrors.map { $0 * $0 }.reduce(0, +) / Double(filtPosErrors.count)).squareRoot()
        let maxRotErr = filtRotErrors.max() ?? 999

        #expect(filtRMS < rawRMS, "ESKF should reduce position jitter (\(filtRMS) mm vs raw \(rawRMS) mm)")
        #expect(filtRMS < 6.0)
        #expect(maxRotErr < 2.0)

        let predicted = try #require(eskf.predict(by: .milliseconds(16)))
        #expect(predicted.translation.z.isFinite)

        // Reset clears state cleanly
        eskf.reset()
        #expect(eskf.currentPose == nil)

        // Large time gap (> maxGapSeconds) cleanly re-initializes without velocity blow-up
        let jumpPose = SyntheticFaceRig.headPose(yaw: Degrees(10), pitch: Degrees(-5), translationMM: SIMD3(50, -20, 620))
        let afterGap = eskf.update(measurement: jumpPose, dt: Seconds(1.0))
        near(afterGap.translation, jumpPose.translation, 1e-6)
        near(afterGap.linearVelocity, .zero, 1e-9)
    }
}

// MARK: - 5. IrisScaleEstimator

@Suite("IrisScaleEstimator")
struct IrisScaleEstimatorTests {

    @Test("MediaPipe 5-point iris fit handles rotated ellipses and upper-eyelid occlusion")
    func mediaPipeIrisFit() throws {
        let center = SIMD2(420.0, 310.0)
        let a = 14.0
        let b = 10.5
        let phi = Degrees(20).radians.value
        let uAxis = SIMD2(cos(phi), sin(phi)) * a
        let vAxis = SIMD2(-sin(phi), cos(phi)) * b

        // Clean 4 limb points: [+u, -v (top), -u, +v (bottom)]
        let cleanLimb = [
            center + uAxis,
            center - vAxis,
            center - uAxis,
            center + vAxis,
        ]
        let clean = try #require(IrisEllipse.fitMediaPipe(center: center, limbPoints: cleanLimb))
        near(clean.center, center, 1e-6)
        near(clean.majorRadius.value, a, 1e-6)
        near(clean.minorRadius.value, b, 1e-6)
        near(clean.inlierRatio, 1.0, 1e-9)

        // Partial upper eyelid occlusion: push top limb point halfway toward center
        let occludedLimb = [
            center + uAxis,
            center - vAxis * 0.40,
            center - uAxis,
            center + vAxis,
        ]
        let occluded = try #require(IrisEllipse.fitMediaPipe(center: center, limbPoints: occludedLimb))
        near(occluded.inlierRatio, 0.75, 1e-9, "Top limb point should be flagged as occluded")
        near(occluded.majorRadius.value, a, 0.25)
        near(occluded.minorRadius.value, b, 0.25)
    }

    @Test("General RANSAC + Huber ellipse fit recovers major/minor axes under partial eyelid occlusion")
    func ransacHuberEllipseFit() throws {
        let trueCenter = SIMD2(600.0, 400.0)
        let a = 15.0
        let b = 11.5
        let angle = -0.35
        let c = cos(angle), s = sin(angle)

        var points: [SIMD2<Double>] = []
        let total = 16
        for i in 0..<total {
            let theta = (Double(i) / Double(total)) * 2.0 * .pi
            let lx = a * cos(theta)
            let ly = b * sin(theta)
            var pt = SIMD2(
                trueCenter.x + c * lx - s * ly,
                trueCenter.y + s * lx + c * ly
            )
            // Corrupt 3 upper-eyelid points by +7 px downward occlusion
            if i == 11 || i == 12 || i == 13 {
                pt.y += 7.0
            }
            points.append(pt)
        }

        let fit = try #require(IrisEllipse.fit(limbPoints: points))
        near(fit.center, trueCenter, 0.5, "center under eyelid occlusion")
        near(fit.majorRadius.value, a, 0.5, "major radius under eyelid occlusion")
        near(fit.minorRadius.value, b, 0.5, "minor radius under eyelid occlusion")
        #expect(fit.inlierRatio >= 12.0 / 16.0 && fit.inlierRatio <= 14.0 / 16.0)
    }

    @Test("11.7 mm iris depth estimation, Kalman fusion, and >15% discrepancyWarning")
    func irisDepthFusionAndDiscrepancyWarning() throws {
        let intrinsics = DeviceOpticsCatalog.cameraIntrinsicsPrior(
            forModelIdentifier: "Mac16,5",
            width: 1760,
            height: 1328,
            includeDistortionPrior: false
        )
        let trueDepth = Millimeters(550.0)
        let expectedDiameterPx = Pixels(intrinsics.fx * 11.7 / trueDepth.value)
        let directDepth = try #require(IrisScaleEstimator.irisDepth(diameterPixels: expectedDiameterPx, intrinsics: intrinsics))
        near(directDepth.value, 550.0, 1e-6)

        // Consistent PnP & iris over 10 frames -> no warning, fused ≈ 550 mm
        var estimator = IrisScaleEstimator()
        let dt = Seconds(1.0 / 30.0)
        var lastEst: IrisScaleEstimator.Estimate?
        for _ in 0..<10 {
            lastEst = estimator.update(
                pnpDepth: Millimeters(550.0),
                rightIrisDiameterPixels: expectedDiameterPx,
                leftIrisDiameterPixels: expectedDiameterPx,
                intrinsics: intrinsics,
                dt: dt
            )
        }
        let consistent = try #require(lastEst)
        #expect(!consistent.discrepancyWarning)
        near(consistent.fusedDepth.value, 550.0, 1.0)
        near(consistent.scaleRatio, 1.0, 0.01)

        // PnP = 500 mm while iris says 620 mm (24% discrepancy > 15%)
        estimator.reset()
        let iris620Px = Pixels(intrinsics.fx * 11.7 / 620.0)
        let discrepant = estimator.update(
            pnpDepth: Millimeters(500.0),
            rightIrisDiameterPixels: iris620Px,
            leftIrisDiameterPixels: iris620Px,
            intrinsics: intrinsics,
            dt: dt
        )
        #expect(discrepant.discrepancyWarning, "24% discrepancy must set discrepancyWarning")
        let rel = try #require(discrepant.relativeDiscrepancy)
        near(rel, 120.0 / 500.0, 1e-3)
        #expect(discrepant.fusedDepth.value > 500.0 && discrepant.fusedDepth.value < 620.0)
    }
}

// MARK: - 6. GazeNormalizer, GeometricIrisGaze & BinocularFusion

@Suite("GazeNormalizer, GeometricIrisGaze, and BinocularFusion")
struct GazeNormalizerAndFusionTests {

    @Test("Zhang 2018 normalization round-trip < 1e-6 rad and camera-looking gaze == (0, 0, -1)")
    func zhangNormalizationRoundTrip() throws {
        // Looking straight at camera in both conventions yields (0, 0, -1)
        for conv in GazeConvention.allCases {
            near(conv.pitchYawToVector(pitch: Radians(0), yaw: Radians(0)), SIMD3(0, 0, -1), 1e-12)
            for pDeg in stride(from: -35.0, through: 35.0, by: 17.5) {
                for yDeg in stride(from: -40.0, through: 40.0, by: 20.0) {
                    let v = conv.pitchYawToVector(pitch: Degrees(pDeg).radians, yaw: Degrees(yDeg).radians)
                    let (pOut, yOut) = conv.vectorToPitchYaw(v)
                    near(pOut.value, Degrees(pDeg).radians.value, 1e-12)
                    near(yOut.value, Degrees(yDeg).radians.value, 1e-12)
                }
            }
        }

        let intrinsics = DeviceOpticsCatalog.cameraIntrinsicsPrior(
            forModelIdentifier: "Mac16,5",
            width: 1760,
            height: 1328,
            includeDistortionPrior: false
        )

        // Test across non-virtual distances (400, 600, 800 mm) and non-zero head roll (±25°)
        let headPoses: [HeadPose] = [
            SyntheticFaceRig.headPose(yaw: Degrees(-25), pitch: Degrees(12), roll: Degrees(-20), translationMM: SIMD3(-60, 25, 400)),
            SyntheticFaceRig.headPose(yaw: Degrees(0), pitch: Degrees(0), roll: Degrees(0), translationMM: SIMD3(0, 0, 600)),
            SyntheticFaceRig.headPose(yaw: Degrees(28), pitch: Degrees(-15), roll: Degrees(25), translationMM: SIMD3(75, -30, 800)),
        ]

        let directions: [SIMD3<Double>] = [
            simd_normalize(SIMD3(0.0, 0.0, -1.0)),
            simd_normalize(SIMD3(0.25, -0.15, -0.95)),
            simd_normalize(SIMD3(-0.30, 0.22, -0.92)),
        ]

        for pose in headPoses {
            let norm = try #require(NormalizationTransform.forFace(headPose: pose, intrinsics: intrinsics))

            // Verify head roll is zeroed in NCS (head +X lies in horizontal XZ plane of NCS)
            let headX = simd_matrix3x3(pose.rotation).columns.0
            let headXInNCS = norm.rotation * headX
            near(headXInNCS.y, 0.0, 1e-12, "Zhang normalization must eliminate head roll")

            // Gaze vector round-trip (must NOT apply scale S!)
            for g in directions {
                let gn = norm.normalize(gazeDirectionInCamera: g)
                let gBack = norm.denormalize(gazeDirectionInNormalized: gn)
                let errRad = acos(simd_clamp(simd_dot(g, gBack), -1.0, 1.0))
                #expect(errRad < 1e-6, "Vector round-trip error \(errRad) rad >= 1e-6")

                let (p, y) = norm.normalizeToPitchYaw(gazeDirectionInCamera: g, convention: .uniGaze)
                let gBackPY = norm.denormalize(pitch: p, yaw: y, convention: .uniGaze)
                let errPY = acos(simd_clamp(simd_dot(g, gBackPY), -1.0, 1.0))
                #expect(errPY < 1e-6, "Pitch/yaw round-trip error \(errPY) rad >= 1e-6")
            }

            // Image homography warp <-> unwarp round-trip
            let px = SIMD2(890.0, 640.0)
            let unwarped = norm.unwarpPoint(norm.warpPoint(px))
            near(unwarped, px, 1e-6)
        }
    }

    @Test("GeometricIrisGaze recovers exact 3D gaze rays on SyntheticFaceRig")
    func geometricIrisRayRecovery() throws {
        let rig = SyntheticFaceRig(
            leftKappaYaw: Degrees(0),
            leftKappaPitch: Degrees(0),
            rightKappaYaw: Degrees(0),
            rightKappaPitch: Degrees(0),
            trueFaceScale: 1.0
        )
        var rng = DeterministicRNG(seed: 314)

        let cases: [(HeadPose, SIMD2<Double>)] = [
            (SyntheticFaceRig.headPose(yaw: Degrees(0), pitch: Degrees(0), roll: Degrees(0), translationMM: SIMD3(0, 15, 550)), SIMD2(172, 111)),
            (SyntheticFaceRig.headPose(yaw: Degrees(-20), pitch: Degrees(10), roll: Degrees(-8), translationMM: SIMD3(-30, 20, 500)), SIMD2(60, 45)),
            (SyntheticFaceRig.headPose(yaw: Degrees(22), pitch: Degrees(-8), roll: Degrees(10), translationMM: SIMD3(35, -10, 650)), SIMD2(290, 180)),
        ]

        for (pose, targetMM) in cases {
            let obs = rig.observe(headPose: pose, targetScreenMM: targetMM, rng: &rng)
            let rays = GeometricIrisGaze.binocularRays(
                headPose: pose,
                rightIrisPixel: obs.landmarks2D[CanonicalFaceMesh.rightIrisCenter],
                leftIrisPixel: obs.landmarks2D[CanonicalFaceMesh.leftIrisCenter],
                intrinsics: rig.intrinsics,
                faceScale: rig.trueFaceScale,
                pixelIsUndistorted: false
            )
            let rightRes = try #require(rays.right)
            let leftRes = try #require(rays.left)
            #expect(!rightRes.clampedToSphere)
            #expect(!leftRes.clampedToSphere)

            let rightErrDeg = angleBetweenDegrees(rightRes.ray.direction, obs.rightVisualAxisCCS)
            let leftErrDeg = angleBetweenDegrees(leftRes.ray.direction, obs.leftVisualAxisCCS)
            #expect(rightErrDeg < 0.05, "Right geometric iris ray error \(rightErrDeg)°")
            #expect(leftErrDeg < 0.05, "Left geometric iris ray error \(leftErrDeg)°")
        }
    }

    @Test("BinocularFusion inverse-variance downweights noisy/occluded eye and flags > 2° disparity")
    func binocularFusionWeightingAndDisparity() throws {
        let display = mac165Display()
        let extrinsics = DeviceOpticsCatalog.builtInScreenExtrinsics(
            for: display,
            modelIdentifier: "Mac16,5",
            safeAreaInsetsTopPoints: 32.0
        )
        let resolver = ScreenResolver(targets: [.init(display: display, extrinsics: extrinsics)])
        let fusion = BinocularFusion()

        let leftOrigin = SIMD3(31.5, 20.0, 550.0)
        let rightOrigin = SIMD3(-31.5, 20.0, 550.0)
        let centerScreenCCS = extrinsics.rotation * SIMD3(172.0, 111.0, 0.0) + extrinsics.translation

        // 1. Symmetric clean eyes
        let cleanLeft = BinocularFusion.EyeInput(
            ray: GazeRay(origin: leftOrigin, direction: centerScreenCCS - leftOrigin, sigma: Degrees(1.0)),
            openness: 1.0
        )
        let cleanRight = BinocularFusion.EyeInput(
            ray: GazeRay(origin: rightOrigin, direction: centerScreenCCS - rightOrigin, sigma: Degrees(1.0)),
            openness: 1.0
        )
        let sym = try #require(fusion.fuse(left: cleanLeft, right: cleanRight, resolver: resolver))
        #expect(sym.isInsideBounds)
        near(sym.leftWeight, 0.5, 0.02)
        near(sym.rightWeight, 0.5, 0.02)
        #expect(!sym.hasHighDisparity)
        near(sym.pointOfRegard.millimetersX.value, 172.0, 0.5)
        near(sym.pointOfRegard.millimetersY.value, 111.0, 0.5)

        // 2. Noisy + partially occluded right eye gets strongly downweighted
        let shiftedTargetCCS = extrinsics.rotation * SIMD3(220.0, 111.0, 0.0) + extrinsics.translation
        let noisyRight = BinocularFusion.EyeInput(
            ray: GazeRay(origin: rightOrigin, direction: shiftedTargetCCS - rightOrigin, sigma: Degrees(6.0)),
            openness: 0.30,
            visibilityWeight: 0.4
        )
        let weighted = try #require(fusion.fuse(left: cleanLeft, right: noisyRight, resolver: resolver))
        #expect(weighted.leftWeight > 0.95, "Clean left eye should dominate weight, got \(weighted.leftWeight)")
        #expect(weighted.rightWeight < 0.05)
        near(weighted.pointOfRegard.millimetersX.value, 172.0, 3.0)

        // 3. Disparity > 2° triggers hasHighDisparity flag (48 mm at 550 mm ≈ 5°)
        let displacedRight = BinocularFusion.EyeInput(
            ray: GazeRay(origin: rightOrigin, direction: shiftedTargetCCS - rightOrigin, sigma: Degrees(1.0)),
            openness: 1.0
        )
        let highDisp = try #require(fusion.fuse(left: cleanLeft, right: displacedRight, resolver: resolver))
        #expect(highDisp.hasHighDisparity)
        let dispDeg = try #require(highDisp.disparity)
        #expect(dispDeg.value > 2.0)
        #expect(highDisp.pointOfRegard.sigma.value > sym.pointOfRegard.sigma.value)

        // 4. Yaw visibility attenuation favors near eye when head turns
        let yawWeightsPos = BinocularFusion.yawVisibilityWeights(headYaw: Degrees(35))
        #expect(yawWeightsPos.left < yawWeightsPos.right)
        let yawWeightsNeg = BinocularFusion.yawVisibilityWeights(headYaw: Degrees(-35))
        #expect(yawWeightsNeg.right < yawWeightsNeg.left)
    }
}
