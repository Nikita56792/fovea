import Foundation
import simd
import CoreGraphics
import FoveaCore
import FoveaGeometry

/// Ground-truth 3D virtual human face + eyeballs rig for deterministic accuracy,
/// head-pose invariance, metric depth, and calibration verification without live user input.
public struct SyntheticFaceRig: Sendable {
    public var intrinsics: CameraIntrinsics
    public var display: DisplayGeometry
    public var extrinsics: ScreenExtrinsics

    /// True personal physiology (applied strictly in Head Coordinate System HCS!).
    public var leftKappaYaw: Radians
    public var leftKappaPitch: Radians
    public var rightKappaYaw: Radians
    public var rightKappaPitch: Radians
    /// True metric scale of the user's face relative to canonical MediaPipe mesh.
    public var trueFaceScale: Double
    /// True horizontal iris diameter in mm (individual variation around 11.7 mm).
    public var trueIrisDiameterMM: Double

    public init(
        intrinsics: CameraIntrinsics = DeviceOpticsCatalog.cameraIntrinsicsPrior(
            forModelIdentifier: "Mac16,5", width: 1760, height: 1328
        ),
        display: DisplayGeometry = DisplayGeometry(
            displayID: 1,
            name: "Built-in Retina Display",
            frameInPoints: CGRect(x: 0, y: 0, width: 1728, height: 1117),
            physicalWidth: Millimeters(344.245),
            physicalHeight: Millimeters(222.524),
            backingScaleFactor: 2.0,
            isMain: true,
            physicalSizeIsTrustworthy: true
        ),
        extrinsics: ScreenExtrinsics? = nil,
        leftKappaYaw: Degrees = Degrees(4.5),
        leftKappaPitch: Degrees = Degrees(-1.8),
        rightKappaYaw: Degrees = Degrees(-4.2),
        rightKappaPitch: Degrees = Degrees(-1.6),
        trueFaceScale: Double = 1.03,
        trueIrisDiameterMM: Double = 11.7
    ) {
        self.intrinsics = intrinsics
        self.display = display
        self.extrinsics = extrinsics ?? ScreenExtrinsics.builtInDisplay(
            display: display,
            safeAreaInsetsTopPoints: 32.0
        )
        self.leftKappaYaw = leftKappaYaw.radians
        self.leftKappaPitch = leftKappaPitch.radians
        self.rightKappaYaw = rightKappaYaw.radians
        self.rightKappaPitch = rightKappaPitch.radians
        self.trueFaceScale = trueFaceScale
        self.trueIrisDiameterMM = trueIrisDiameterMM
    }

    public struct SyntheticObservation: Sendable {
        public let headPose: HeadPose
        public let targetScreenMM: SIMD2<Double>
        public let targetPointCCS: SIMD3<Double>
        /// All 478 projected 2D landmarks (0..<468 face mesh, 468..<473 right iris, 473..<478 left iris).
        public let landmarks2D: [SIMD2<Double>]
        /// True 3D eyeball centers in CCS (mm).
        public let rightEyeballCenterCCS: SIMD3<Double>
        public let leftEyeballCenterCCS: SIMD3<Double>
        /// True visual axes (pointing exactly at targetPointCCS).
        public let rightVisualAxisCCS: SIMD3<Double>
        public let leftVisualAxisCCS: SIMD3<Double>
        /// Optical axes (visual axis minus personal kappa in HCS) — what an uncalibrated GazeNet sees!
        public let rightOpticalAxisCCS: SIMD3<Double>
        public let leftOpticalAxisCCS: SIMD3<Double>
        /// Binocular optical direction from mid-eyeball center in normalized space.
        public let normalizedOpticalPitch: Radians
        public let normalizedOpticalYaw: Radians
    }

    /// Synthesizes a complete geometrically exact observation of a person at `headPose`
    /// fixating on `targetScreenMM` on the display, with optional Gaussian noise.
    public func observe(
        headPose: HeadPose,
        targetScreenMM: SIMD2<Double>,
        landmarkNoisePixels: Double = 0.0,
        gazeNoiseDegrees: Double = 0.0,
        poseDependentBiasDegrees: Double = 0.0,
        rng: inout DeterministicRNG
    ) -> SyntheticObservation {
        let rH = simd_matrix3x3(headPose.rotation)
        let tH = headPose.translation

        // Target point in CCS (mm)
        let targetCCS = extrinsics.rotation * SIMD3(targetScreenMM.x, targetScreenMM.y, 0) + extrinsics.translation

        // True eyeball centers in CCS
        let eyeCenters = CanonicalFaceMesh.eyeballCentersCCS(headPose: headPose, scale: trueFaceScale)
        let rEyeCCS = eyeCenters.right
        let lEyeCCS = eyeCenters.left

        // Visual axes (pointing straight at target)
        let rVisualCCS = simd_normalize(targetCCS - rEyeCCS)
        let lVisualCCS = simd_normalize(targetCCS - lEyeCCS)

        // Optical axes = visual axis rotated by inverse kappa in HCS!
        // Because calibration applies R_y(kappa_yaw) * R_x(kappa_pitch) in HCS to turn optical -> visual.
        let rVisualHCS = rH.transpose * rVisualCCS
        let lVisualHCS = rH.transpose * lVisualCCS

        let rKappaMat = kappaRotation(yaw: rightKappaYaw.value, pitch: rightKappaPitch.value)
        let lKappaMat = kappaRotation(yaw: leftKappaYaw.value, pitch: leftKappaPitch.value)

        var rOpticalHCS = simd_normalize(rKappaMat.transpose * rVisualHCS)
        var lOpticalHCS = simd_normalize(lKappaMat.transpose * lVisualHCS)

        // Optional realistic pose-dependent model systematic bias (simulates appearance model error across yaw/pitch)
        if abs(poseDependentBiasDegrees) > 0 {
            let euler = headPose.eulerAngles
            let biasYaw = (poseDependentBiasDegrees * (euler.yaw.value / 30.0)) * .pi / 180.0
            let biasPitch = (poseDependentBiasDegrees * 0.6 * (euler.pitch.value / 20.0)) * .pi / 180.0
            let biasRot = kappaRotation(yaw: biasYaw, pitch: biasPitch)
            rOpticalHCS = simd_normalize(biasRot * rOpticalHCS)
            lOpticalHCS = simd_normalize(biasRot * lOpticalHCS)
        }

        // Optional random angular noise
        if gazeNoiseDegrees > 0 {
            let sig = gazeNoiseDegrees * .pi / 180.0
            let nr = kappaRotation(yaw: rng.nextGaussian() * sig, pitch: rng.nextGaussian() * sig)
            let nl = kappaRotation(yaw: rng.nextGaussian() * sig, pitch: rng.nextGaussian() * sig)
            rOpticalHCS = simd_normalize(nr * rOpticalHCS)
            lOpticalHCS = simd_normalize(nl * lOpticalHCS)
        }

        let rOpticalCCS = simd_normalize(rH * rOpticalHCS)
        let lOpticalCCS = simd_normalize(rH * lOpticalHCS)

        // Project all 468 canonical face landmarks
        var pts2D = [SIMD2<Double>](repeating: .zero, count: CanonicalFaceMesh.totalLandmarkCount)
        let scaled = CanonicalFaceMesh.scaledMesh(scale: trueFaceScale)
        for i in 0..<CanonicalFaceMesh.faceVertexCount {
            let pCCS = rH * scaled[i] + tH
            if var px = intrinsics.project(pCCS) {
                if landmarkNoisePixels > 0 {
                    px.x += rng.nextGaussian() * landmarkNoisePixels
                    px.y += rng.nextGaussian() * landmarkNoisePixels
                }
                pts2D[i] = px
            }
        }

        // Project 5 right iris landmarks (468..472) & 5 left iris landmarks (473..477) on eyeball sphere!
        let rIris = projectIrisPoints(
            eyeballCenterCCS: rEyeCCS,
            opticalAxisCCS: rOpticalCCS,
            headRotation: rH,
            noisePixels: landmarkNoisePixels,
            rng: &rng
        )
        let lIris = projectIrisPoints(
            eyeballCenterCCS: lEyeCCS,
            opticalAxisCCS: lOpticalCCS,
            headRotation: rH,
            noisePixels: landmarkNoisePixels,
            rng: &rng
        )
        for k in 0..<5 {
            pts2D[468 + k] = rIris[k]
            pts2D[473 + k] = lIris[k]
        }

        // Normalized binocular optical direction for GazeNet simulation
        let normTransform = NormalizationTransform.forFace(
            headPose: headPose,
            intrinsics: intrinsics,
            faceScale: trueFaceScale
        )!
        let midOpticalCCS = simd_normalize(0.5 * (rOpticalCCS + lOpticalCCS))
        let (normPitch, normYaw) = normTransform.normalizeToPitchYaw(gazeDirectionInCamera: midOpticalCCS, convention: .uniGaze)

        return SyntheticObservation(
            headPose: headPose,
            targetScreenMM: targetScreenMM,
            targetPointCCS: targetCCS,
            landmarks2D: pts2D,
            rightEyeballCenterCCS: rEyeCCS,
            leftEyeballCenterCCS: lEyeCCS,
            rightVisualAxisCCS: rVisualCCS,
            leftVisualAxisCCS: lVisualCCS,
            rightOpticalAxisCCS: rOpticalCCS,
            leftOpticalAxisCCS: lOpticalCCS,
            normalizedOpticalPitch: normPitch,
            normalizedOpticalYaw: normYaw
        )
    }

    private func projectIrisPoints(
        eyeballCenterCCS: SIMD3<Double>,
        opticalAxisCCS: SIMD3<Double>,
        headRotation: simd_double3x3,
        noisePixels: Double,
        rng: inout DeterministicRNG
    ) -> [SIMD2<Double>] {
        let eyeRadius = CanonicalFaceMesh.eyeballRadiusMM.value * trueFaceScale
        let irisRadius = 0.5 * trueIrisDiameterMM
        let irisCenter3D = eyeballCenterCCS + opticalAxisCCS * eyeRadius

        // Build tangent basis around optical axis
        let upHint = headRotation * SIMD3(0, 1, 0)
        let tangentX = simd_normalize(simd_cross(upHint, opticalAxisCCS))
        let tangentY = simd_normalize(simd_cross(opticalAxisCCS, tangentX))

        let points3D: [SIMD3<Double>] = [
            irisCenter3D,
            irisCenter3D + tangentX * irisRadius,
            irisCenter3D - tangentY * irisRadius,
            irisCenter3D - tangentX * irisRadius,
            irisCenter3D + tangentY * irisRadius,
        ]
        return points3D.map { p in
            var px = intrinsics.project(p) ?? .zero
            if noisePixels > 0 {
                px.x += rng.nextGaussian() * noisePixels
                px.y += rng.nextGaussian() * noisePixels
            }
            return px
        }
    }

    public static func headPose(
        yaw: Degrees,
        pitch: Degrees,
        roll: Degrees = Degrees(0),
        translationMM: SIMD3<Double> = SIMD3(0, 20, 550)
    ) -> HeadPose {
        let cy = cos(yaw.radians.value), sy = sin(yaw.radians.value)
        let cp = cos(pitch.radians.value), sp = sin(pitch.radians.value)
        let cr = cos(roll.radians.value), sr = sin(roll.radians.value)
        let ry = simd_double3x3(SIMD3(cy, 0, -sy), SIMD3(0, 1, 0), SIMD3(sy, 0, cy))
        let rx = simd_double3x3(SIMD3(1, 0, 0), SIMD3(0, cp, sp), SIMD3(0, -sp, cp))
        let rz = simd_double3x3(SIMD3(cr, sr, 0), SIMD3(-sr, cr, 0), SIMD3(0, 0, 1))
        let r = ry * rx * rz
        return HeadPose(rotation: simd_quatd(r), translation: translationMM)
    }

    private func kappaRotation(yaw: Double, pitch: Double) -> simd_double3x3 {
        let cy = cos(yaw), sy = sin(yaw)
        let cp = cos(pitch), sp = sin(pitch)
        let ry = simd_double3x3(SIMD3(cy, 0, -sy), SIMD3(0, 1, 0), SIMD3(sy, 0, cy))
        let rx = simd_double3x3(SIMD3(1, 0, 0), SIMD3(0, cp, sp), SIMD3(0, -sp, cp))
        return ry * rx
    }
}

/// Deterministic Xoshiro256** + Box-Muller Gaussian PRNG for reproducible tests.
public struct DeterministicRNG: Sendable {
    private var state: UInt64

    public init(seed: UInt64 = 0xF0FEA_2026) {
        self.state = seed == 0 ? 1 : seed
    }

    public mutating func nextUInt64() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }

    public mutating func nextUniform() -> Double {
        let v = nextUInt64() >> 11
        return Double(v) * (1.0 / Double(1 << 53))
    }

    public mutating func nextGaussian() -> Double {
        let u1 = max(1e-12, nextUniform())
        let u2 = nextUniform()
        return (-2.0 * log(u1)).squareRoot() * cos(2.0 * .pi * u2)
    }
}
