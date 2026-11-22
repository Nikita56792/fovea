import Foundation
import simd
import FoveaCore
import FoveaGeometry

// MARK: - Ошибки и опции персональной калибровки

public enum PersonalCalibrationError: Error, CustomStringConvertible {
    case insufficientSamples(have: Int, need: Int)
    case insufficientTargets(have: Int, need: Int)
    case optimizationFailed(String)

    public var description: String {
        switch self {
        case .insufficientSamples(let have, let need):
            return "Недостаточно сэмплов для персональной калибровки: \(have) (минимум \(need))"
        case .insufficientTargets(let have, let need):
            return "Недостаточно различных целевых точек: \(have) (минимум \(need))"
        case .optimizationFailed(let reason):
            return "Не удалось оптимизировать персональный профиль: \(reason)"
        }
    }
}

/// Вход рантайм-инференса для применения персонального профиля (слой A + слой B + неявный сдвиг).
public struct RawGazeInput: Sendable {
    public var headPose: HeadPose
    public var leftEyeOriginCCS: SIMD3<Double>?
    public var leftRawDirectionCCS: SIMD3<Double>?
    public var leftConfidence: Double
    public var rightEyeOriginCCS: SIMD3<Double>?
    public var rightRawDirectionCCS: SIMD3<Double>?
    public var rightConfidence: Double
    public var normalizedPitch: Double
    public var normalizedYaw: Double
    public var baseExtrinsics: ScreenExtrinsics

    public init(headPose: HeadPose,
                leftEyeOriginCCS: SIMD3<Double>? = nil,
                leftRawDirectionCCS: SIMD3<Double>? = nil,
                leftConfidence: Double = 1.0,
                rightEyeOriginCCS: SIMD3<Double>? = nil,
                rightRawDirectionCCS: SIMD3<Double>? = nil,
                rightConfidence: Double = 1.0,
                normalizedPitch: Double,
                normalizedYaw: Double,
                baseExtrinsics: ScreenExtrinsics) {
        self.headPose = headPose
        self.leftEyeOriginCCS = leftEyeOriginCCS
        self.leftRawDirectionCCS = leftRawDirectionCCS
        self.leftConfidence = leftConfidence
        self.rightEyeOriginCCS = rightEyeOriginCCS
        self.rightRawDirectionCCS = rightRawDirectionCCS
        self.rightConfidence = rightConfidence
        self.normalizedPitch = normalizedPitch
        self.normalizedYaw = normalizedYaw
        self.baseExtrinsics = baseExtrinsics
    }
}

/// Результат применения персонального профиля на одном кадре.
public struct CalibratedGazeOutput: Sendable {
    public var cyclopeanRay: GazeRay
    public var leftRay: GazeRay?
    public var rightRay: GazeRay?
    public var refinedExtrinsics: ScreenExtrinsics
    /// Пересечение итогового луча с плоскостью экрана в мм (SCS), если луч направлен к экрану.
    public var screenMillimeters: SIMD2<Double>?
    /// Угловое расхождение между откалиброванными лучами левого и правого глаза.
    public var binocularDisparity: Degrees?
    public var layerBDeltaPitch: Radians
    public var layerBDeltaYaw: Radians
}

// MARK: - Решатель персональной калибровки (Layer A + Layer B + Hold-Out Validation)

public enum PersonalCalibrator {

    public struct Options: Sendable {
        public var huberDeltaMillimeters: Double = 15.0
        /// Разрешить оптимизацию `faceScale`, если разброс дистанций достаточен.
        public var optimizeFaceScale: Bool = true
        /// Минимальный разброс дистанций (мм), при котором `faceScale` идентифицируем.
        public var minimumDistanceSpreadMM: Double = 60.0
        /// Кандидаты регуляризации `λ` для Ridge-слоя B (выбираются через LOTO-CV).
        public var ridgeLambdaCandidates: [Double] = [0.05, 0.2, 0.5, 1.0, 3.0, 10.0, 30.0, 100.0]
        /// Минимальный выигрыш LOTO-CV (в градусах), чтобы активировать слой B.
        public var minimumLayerBImprovementDegrees: Double = 0.02
        /// Доля пространственно разнесённых целевых групп для честного hold-out.
        public var holdoutFraction: Double = 0.20
        /// Тихоновская регуляризация на поправку угла экрана (мм/рад на √N сэмплов).
        /// Встроенный дисплей жёстко связан с камерой, поэтому удерживаем наклон в заводских пределах
        /// и не даём слою A искривлять плоскость экрана вместо линейного масштаба взгляда в слое B.
        public var screenTiltPriorWeight: Double = 120.0
        /// Жёсткий физический предел поправки наклона экрана в слое A (радианы; по умолчанию ±2.5°).
        public var maxScreenTiltOffsetRadians: Double = Degrees(2.5).radians.value
        /// Физический предел угла каппа в слое A (радианы; по умолчанию ±15°).
        public var maxKappaRadians: Double = Degrees(15.0).radians.value
        /// Включить 2-этапную MAD-фильтрацию выбросов (случайные отведения взгляда) перед обучением слоя B.
        public var enableOutlierTrimming: Bool = true
        /// Мягкая Тихоновская регуляризация на каппу (мм/рад).
        public var kappaPriorWeight: Double = 5.0
        /// Мягкая Тихоновская регуляризация на `(faceScale - 1)` (мм).
        public var faceScalePriorWeight: Double = 30.0
        public var maxLMIterations: Int = 60

        public init() {}
    }

    // MARK: - Базовая геометрия поворотов (правая система, совместима с HeadPose.eulerAngles)

    @inline(__always)
    public static func rotationX(_ angle: Double) -> simd_double3x3 {
        let c = cos(angle), s = sin(angle)
        return simd_double3x3(
            SIMD3(1, 0, 0),
            SIMD3(0, c, s),
            SIMD3(0, -s, c))
    }

    @inline(__always)
    public static func rotationY(_ angle: Double) -> simd_double3x3 {
        let c = cos(angle), s = sin(angle)
        return simd_double3x3(
            SIMD3(c, 0, -s),
            SIMD3(0, 1, 0),
            SIMD3(s, 0, c))
    }

    /// Применяет угол каппа строго **в системе координат головы (HCS)**:
    /// `g_hcs = R_hᵀ · g_ccs`, `g_hcs' = Ry(κ_yaw) · Rx(κ_pitch) · g_hcs`, `g_ccs' = R_h · g_hcs'`.
    @inline(__always)
    public static func applyKappaInHCS(directionCCS: SIMD3<Double>,
                                       headRotation: simd_double3x3,
                                       kappaYaw: Double,
                                       kappaPitch: Double) -> SIMD3<Double> {
        let gHCS = headRotation.transpose * simd_normalize(directionCCS)
        let gCorrHCS = rotationY(kappaYaw) * (rotationX(kappaPitch) * gHCS)
        return simd_normalize(headRotation * gCorrHCS)
    }

    /// Точное разложение перехода между единичными векторами `a → b` в HCS в виде
    /// `b = Ry(deltaYaw) · Rx(deltaPitch) · a`. Не зависит от знака `z` и обратимо до машинной точности.
    public static func decomposeHCSRotation(from a: SIMD3<Double>,
                                            to b: SIMD3<Double>) -> (deltaPitch: Double, deltaYaw: Double) {
        let aUnit = simd_normalize(a)
        let bUnit = simd_normalize(b)

        // Rx(dp) сохраняет y² + z² и приводит a.y к b.y (Ry(dy) затем не меняет y).
        let rYZ2 = aUnit.y * aUnit.y + aUnit.z * aUnit.z
        let deltaPitch: Double
        if rYZ2 > 1e-12 {
            let maxY = rYZ2.squareRoot()
            let uy = min(max(bUnit.y, -maxY), maxY)
            let uzMag = max(0.0, rYZ2 - uy * uy).squareRoot()
            let uz = aUnit.z >= 0 ? uzMag : -uzMag
            let sinDP = aUnit.y * uz - aUnit.z * uy
            let cosDP = aUnit.y * uy + aUnit.z * uz
            deltaPitch = atan2(sinDP, cosDP)
        } else {
            deltaPitch = 0
        }

        let u = rotationX(deltaPitch) * aUnit
        let rXZ2 = u.x * u.x + u.z * u.z
        let deltaYaw: Double
        if rXZ2 > 1e-12 {
            let sinDY = u.z * bUnit.x - u.x * bUnit.z
            let cosDY = u.x * bUnit.x + u.z * bUnit.z
            deltaYaw = atan2(sinDY, cosDY)
        } else {
            deltaYaw = 0
        }

        return (deltaPitch, deltaYaw)
    }

    /// 8-мерный сырой вектор признаков слоя B.
    @inline(__always)
    public static func rawFeatureVector(normalizedPitch: Double,
                                        normalizedYaw: Double,
                                        headPose: HeadPose,
                                        cyclopeanOriginCCS: SIMD3<Double>) -> SIMD8<Double> {
        let euler = headPose.eulerAngles
        return SIMD8(
            normalizedPitch,
            normalizedYaw,
            euler.yaw.radians.value,
            euler.pitch.radians.value,
            euler.roll.radians.value,
            cyclopeanOriginCCS.x / 100.0,
            cyclopeanOriginCCS.y / 100.0,
            (cyclopeanOriginCCS.z - 550.0) / 150.0
        )
    }

    // MARK: - Основная точка входа калибровки

    /// Выполняет полную персональную калибровку:
    /// 1. Выделяет 20% пространственно разнесённых целевых групп в честный hold-out.
    /// 2. На оставшихся 80% обучает слой A (LM с потерей Хьюбера в HCS) и слой B (Ridge + LOTO-CV).
    /// 3. Строит честный `CalibrationValidationReport` на отложенных группах.
    /// 4. Дообучает финальные параметры (слой A + слой B) на 100% данных для максимальной точности в рантайме.
    public static func calibrate(samples: [PersonalCalibrationSample],
                                 baseExtrinsics: ScreenExtrinsics,
                                 displaySizeMM: SIMD2<Double>,
                                 displayScale: DisplayScale = DisplayScale(pointsPerMillimeterX: 5.0, pointsPerMillimeterY: 5.0),
                                 cameraUniqueID: String,
                                 displayKey: String,
                                 profileName: String = "Default",
                                 options: Options = Options()) throws -> PersonalProfile {
        let validSamples = samples.filter { $0.confidence > 0.05 }
        guard validSamples.count >= 5 else {
            throw PersonalCalibrationError.insufficientSamples(have: validSamples.count, need: 5)
        }

        let groups = Dictionary(grouping: validSamples, by: \.targetGroupID)
        guard groups.count >= 3 else {
            throw PersonalCalibrationError.insufficientTargets(have: groups.count, need: 3)
        }

        // 1. Пространственный hold-out 20% целевых групп (для честного отчёта).
        let (trainSplit, holdoutSplit, holdoutGroupCount) = spatialHoldoutSplit(
            samples: validSamples,
            groups: groups,
            holdoutFraction: options.holdoutFraction)

        // 2. Обучение на train-сплите и оценка на hold-out (или на полном наборе, если групп < 5).
        let evalModel = fitFullModel(samples: trainSplit, baseExtrinsics: baseExtrinsics, options: options)
        let evalSet = holdoutSplit.isEmpty ? validSamples : holdoutSplit
        let validationReport = evaluate(
            model: evalModel,
            samples: evalSet,
            totalSampleCount: validSamples.count,
            holdoutGroupCount: holdoutGroupCount,
            baseExtrinsics: baseExtrinsics,
            displaySizeMM: displaySizeMM,
            displayScale: displayScale)

        // 3. Финальная подгонка на всех 100% валидных сэмплов для боевого профиля.
        let finalModel = holdoutSplit.isEmpty
            ? evalModel
            : fitFullModel(samples: validSamples, baseExtrinsics: baseExtrinsics, options: options)

        let now = Date()
        return PersonalProfile(
            name: profileName,
            cameraUniqueID: cameraUniqueID,
            displayKey: displayKey,
            createdAt: now,
            updatedAt: now,
            leftKappaYaw: Radians(finalModel.layerA.leftKappaYaw),
            leftKappaPitch: Radians(finalModel.layerA.leftKappaPitch),
            rightKappaYaw: Radians(finalModel.layerA.rightKappaYaw),
            rightKappaPitch: Radians(finalModel.layerA.rightKappaPitch),
            faceScale: finalModel.layerA.faceScale,
            screenTiltPitchOffset: Radians(finalModel.layerA.screenTiltPitchOffset),
            screenTiltYawOffset: Radians(finalModel.layerA.screenTiltYawOffset),
            residualModel: finalModel.layerB,
            implicitBiasYaw: Radians(0),
            implicitBiasPitch: Radians(0),
            implicitSampleCount: 0,
            validation: validationReport)
    }

    // MARK: - Быстрое применение профиля в рантайме (< 0.05 мс)

    public static func apply(profile: PersonalProfile, to input: RawGazeInput) -> CalibratedGazeOutput {
        let headR = simd_matrix3x3(input.headPose.rotation)
        let scale = profile.faceScale
        let refined = profile.refinedExtrinsics(from: input.baseExtrinsics)

        let leftRayA: GazeRay? = {
            guard let o = input.leftEyeOriginCCS, let d = input.leftRawDirectionCCS, input.leftConfidence > 0 else {
                return nil
            }
            let dir = applyKappaInHCS(directionCCS: d,
                                      headRotation: headR,
                                      kappaYaw: profile.leftKappaYaw.value,
                                      kappaPitch: profile.leftKappaPitch.value)
            return GazeRay(origin: o * scale, direction: dir)
        }()

        let rightRayA: GazeRay? = {
            guard let o = input.rightEyeOriginCCS, let d = input.rightRawDirectionCCS, input.rightConfidence > 0 else {
                return nil
            }
            let dir = applyKappaInHCS(directionCCS: d,
                                      headRotation: headR,
                                      kappaYaw: profile.rightKappaYaw.value,
                                      kappaPitch: profile.rightKappaPitch.value)
            return GazeRay(origin: o * scale, direction: dir)
        }()

        let baseOrigin: SIMD3<Double>
        let baseDir: SIMD3<Double>
        let disparity: Degrees?

        switch (leftRayA, rightRayA) {
        case (let l?, let r?):
            let wL = max(input.leftConfidence, 1e-3)
            let wR = max(input.rightConfidence, 1e-3)
            let wSum = wL + wR
            baseOrigin = (l.origin * wL + r.origin * wR) / wSum
            baseDir = simd_normalize(l.direction * wL + r.direction * wR)
            disparity = l.angle(to: r)
        case (let l?, nil):
            baseOrigin = l.origin
            baseDir = l.direction
            disparity = nil
        case (nil, let r?):
            baseOrigin = r.origin
            baseDir = r.direction
            disparity = nil
        case (nil, nil):
            baseOrigin = input.headPose.translation * scale
            baseDir = SIMD3(0, 0, -1)
            disparity = nil
        }

        // Слой B + неявная адаптация смещения (обе поправки применяются в HCS).
        let (layerBPitch, layerBYaw): (Radians, Radians)
        if let residualModel = profile.residualModel {
            let features = rawFeatureVector(normalizedPitch: input.normalizedPitch,
                                            normalizedYaw: input.normalizedYaw,
                                            headPose: input.headPose,
                                            cyclopeanOriginCCS: baseOrigin)
            (layerBPitch, layerBYaw) = residualModel.predict(rawFeatures: features)
        } else {
            (layerBPitch, layerBYaw) = (Radians(0), Radians(0))
        }

        let totalDeltaPitch = layerBPitch.value + profile.implicitBiasPitch.value
        let totalDeltaYaw = layerBYaw.value + profile.implicitBiasYaw.value

        let finalDir: SIMD3<Double>
        if abs(totalDeltaPitch) > 1e-12 || abs(totalDeltaYaw) > 1e-12 {
            finalDir = applyKappaInHCS(directionCCS: baseDir,
                                       headRotation: headR,
                                       kappaYaw: totalDeltaYaw,
                                       kappaPitch: totalDeltaPitch)
        } else {
            finalDir = baseDir
        }

        let finalLeft: GazeRay? = leftRayA.map { ray in
            guard abs(totalDeltaPitch) > 1e-12 || abs(totalDeltaYaw) > 1e-12 else { return ray }
            let d = applyKappaInHCS(directionCCS: ray.direction,
                                    headRotation: headR,
                                    kappaYaw: totalDeltaYaw,
                                    kappaPitch: totalDeltaPitch)
            return GazeRay(origin: ray.origin, direction: d, sigma: ray.sigma)
        }

        let finalRight: GazeRay? = rightRayA.map { ray in
            guard abs(totalDeltaPitch) > 1e-12 || abs(totalDeltaYaw) > 1e-12 else { return ray }
            let d = applyKappaInHCS(directionCCS: ray.direction,
                                    headRotation: headR,
                                    kappaYaw: totalDeltaYaw,
                                    kappaPitch: totalDeltaPitch)
            return GazeRay(origin: ray.origin, direction: d, sigma: ray.sigma)
        }

        let cyclopean = GazeRay(origin: baseOrigin, direction: finalDir)
        let screenMM: SIMD2<Double>? = refined.plane.intersection(with: cyclopean).map { hit in
            refined.screenCoordinates(of: hit.point)
        }

        return CalibratedGazeOutput(
            cyclopeanRay: cyclopean,
            leftRay: finalLeft,
            rightRay: finalRight,
            refinedExtrinsics: refined,
            screenMillimeters: screenMM,
            binocularDisparity: disparity,
            layerBDeltaPitch: layerBPitch,
            layerBDeltaYaw: layerBYaw)
    }

    // MARK: - Внутренний решатель слоя A и слоя B

    private struct LayerAResult {
        var leftKappaYaw: Double
        var leftKappaPitch: Double
        var rightKappaYaw: Double
        var rightKappaPitch: Double
        var screenTiltPitchOffset: Double
        var screenTiltYawOffset: Double
        var faceScale: Double
        var conditionNumber: Double
        var converged: Bool
    }

    private struct FittedModel {
        var layerA: LayerAResult
        var layerB: RidgeResidualModel?
    }

    private static func fitFullModel(samples: [PersonalCalibrationSample],
                                     baseExtrinsics: ScreenExtrinsics,
                                     options: Options) -> FittedModel {
        var layerA = fitLayerA(samples: samples, baseExtrinsics: baseExtrinsics, options: options)
        var cleanSamples = samples

        // Двухэтапная робастная MAD-фильтрация: отсеивает кадры, где пользователь на мгновение
        // отвёл взгляд (например, на чтение текста или моргание), чтобы они не портили L2-Ridge слоя B.
        if options.enableOutlierTrimming && samples.count >= 20 {
            let deltaScrR = rotationY(layerA.screenTiltYawOffset) * rotationX(layerA.screenTiltPitchOffset)
            let rCS = deltaScrR * baseExtrinsics.rotation
            let tCS = baseExtrinsics.translation

            let errorsDeg: [Double] = samples.map { s in
                let rH = simd_matrix3x3(s.headPose.rotation)
                let gL = applyKappaInHCS(directionCCS: s.leftRawDirectionCCS,
                                         headRotation: rH,
                                         kappaYaw: layerA.leftKappaYaw,
                                         kappaPitch: layerA.leftKappaPitch)
                let gR = applyKappaInHCS(directionCCS: s.rightRawDirectionCCS,
                                         headRotation: rH,
                                         kappaYaw: layerA.rightKappaYaw,
                                         kappaPitch: layerA.rightKappaPitch)
                let gA = simd_normalize(gL + gR)
                let eyeOrigin = 0.5 * (s.leftEyeOriginCCS + s.rightEyeOriginCCS) * layerA.faceScale
                let targetCCS = rCS * SIMD3(s.targetMillimeters.x, s.targetMillimeters.y, 0) + tCS
                let ideal = simd_normalize(targetCCS - eyeOrigin)
                let cosA = simd_clamp(simd_dot(gA, ideal), -1.0, 1.0)
                return Radians(acos(cosA)).degrees.value
            }

            let med = median(errorsDeg)
            let mad = median(errorsDeg.map { abs($0 - med) })
            let threshold = max(4.5, med + 2.5 * 1.4826 * mad)

            var trimmed: [PersonalCalibrationSample] = []
            trimmed.reserveCapacity(samples.count)
            for (sample, err) in zip(samples, errorsDeg) where err <= threshold {
                trimmed.append(sample)
            }

            let minKeep = max(12, Int(Double(samples.count) * 0.60))
            let trimmedGroups = Set(trimmed.map(\.targetGroupID)).count
            if trimmed.count < samples.count && trimmed.count >= minKeep && trimmedGroups >= 3 {
                cleanSamples = trimmed
                layerA = fitLayerA(samples: cleanSamples, baseExtrinsics: baseExtrinsics, options: options)
            }
        }

        let layerB = fitLayerB(samples: cleanSamples,
                               layerA: layerA,
                               baseExtrinsics: baseExtrinsics,
                               options: options)
        return FittedModel(layerA: layerA, layerB: layerB)
    }

    private static func fitLayerA(samples: [PersonalCalibrationSample],
                                  baseExtrinsics: ScreenExtrinsics,
                                  options: Options) -> LayerAResult {
        let distances = samples.map { $0.headPose.distance.value }
        let distSpread = (distances.max() ?? 0) - (distances.min() ?? 0)
        let useScale = options.optimizeFaceScale && distSpread >= options.minimumDistanceSpreadMM

        // Предвычисляем R_h и R_hᵀ для каждого сэмпла (ускоряет LM в разы).
        struct PreparedSample {
            let targetMM: SIMD2<Double>
            let headR: simd_double3x3
            let headRT: simd_double3x3
            let leftOrigin: SIMD3<Double>
            let rightOrigin: SIMD3<Double>
            let leftDirHCS: SIMD3<Double>
            let rightDirHCS: SIMD3<Double>
            let weight: Double
        }

        let prepared: [PreparedSample] = samples.map { s in
            let rH = simd_matrix3x3(s.headPose.rotation)
            let rHT = rH.transpose
            return PreparedSample(
                targetMM: s.targetMillimeters,
                headR: rH,
                headRT: rHT,
                leftOrigin: s.leftEyeOriginCCS,
                rightOrigin: s.rightEyeOriginCCS,
                leftDirHCS: rHT * simd_normalize(s.leftRawDirectionCCS),
                rightDirHCS: rHT * simd_normalize(s.rightRawDirectionCCS),
                weight: max(s.confidence, 0.05).squareRoot())
        }

        let dataResidualCount = prepared.count * 4
        let regResidualCount = useScale ? 7 : 6
        let totalResidualCount = dataResidualCount + regResidualCount

        func evaluateDataResiduals(_ p: [Double]) -> [Double] {
            let kLimit = options.maxKappaRadians
            let tLimit = options.maxScreenTiltOffsetRadians
            let kYawL = min(max(p[0], -kLimit), kLimit)
            let kPitchL = min(max(p[1], -kLimit), kLimit)
            let kYawR = min(max(p[2], -kLimit), kLimit)
            let kPitchR = min(max(p[3], -kLimit), kLimit)
            let scrPitch = min(max(p[4], -tLimit), tLimit)
            let scrYaw = min(max(p[5], -tLimit), tLimit)
            let faceScale = useScale ? min(max(p[6], 0.65), 1.5) : 1.0

            let rotL = rotationY(kYawL) * rotationX(kPitchL)
            let rotR = rotationY(kYawR) * rotationX(kPitchR)

            let deltaScrR = rotationY(scrYaw) * rotationX(scrPitch)
            let rCS = deltaScrR * baseExtrinsics.rotation
            let rCST = rCS.transpose
            let tCS = baseExtrinsics.translation
            let normal = rCS * SIMD3(0, 0, 1)

            var out = [Double](repeating: 0, count: dataResidualCount)
            for i in 0..<prepared.count {
                let s = prepared[i]
                let baseIdx = i * 4

                let gL = simd_normalize(s.headR * (rotL * s.leftDirHCS))
                let gR = simd_normalize(s.headR * (rotR * s.rightDirHCS))
                let oL = s.leftOrigin * faceScale
                let oR = s.rightOrigin * faceScale

                let errL = projectedScreenErrorMM(origin: oL, dir: gL,
                                                  planeOrigin: tCS, planeNormal: normal,
                                                  rCST: rCST, targetMM: s.targetMM)
                let errR = projectedScreenErrorMM(origin: oR, dir: gR,
                                                  planeOrigin: tCS, planeNormal: normal,
                                                  rCST: rCST, targetMM: s.targetMM)

                out[baseIdx] = s.weight * errL.x
                out[baseIdx + 1] = s.weight * errL.y
                out[baseIdx + 2] = s.weight * errR.x
                out[baseIdx + 3] = s.weight * errR.y
            }
            return out
        }

        let regScale = Double(max(1, prepared.count)).squareRoot()

        func evaluateAllResiduals(_ p: [Double]) -> [Double] {
            var r = evaluateDataResiduals(p)
            r.reserveCapacity(totalResidualCount)
            // Мягкая Тихоновская регуляризация: предотвращает вырождение параметров при бедном покрытии.
            // Штраф на наклон экрана масштабируется на √N, чтобы не проигрывать сумме из 4·N невязок.
            r.append(options.kappaPriorWeight * p[0])
            r.append(options.kappaPriorWeight * p[1])
            r.append(options.kappaPriorWeight * p[2])
            r.append(options.kappaPriorWeight * p[3])
            r.append(options.screenTiltPriorWeight * regScale * p[4])
            r.append(options.screenTiltPriorWeight * regScale * p[5])
            if useScale {
                r.append(options.faceScalePriorWeight * (p[6] - 1.0))
            }
            return r
        }

        var initial = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        if useScale { initial.append(1.0) }

        var lmOptions = LevenbergMarquardt.Options()
        lmOptions.maxIterations = options.maxLMIterations
        lmOptions.loss = .huber(delta: options.huberDeltaMillimeters)
        lmOptions.functionTolerance = 1e-10
        lmOptions.parameterTolerance = 1e-10

        let report = LevenbergMarquardt(options: lmOptions).minimize(
            initial: initial,
            residualCount: totalResidualCount,
            residuals: evaluateAllResiduals)

        let p = report.parameters
        let kLimit = options.maxKappaRadians
        let tLimit = options.maxScreenTiltOffsetRadians
        let clampedP: [Double] = {
            var arr = [
                min(max(p[0], -kLimit), kLimit),
                min(max(p[1], -kLimit), kLimit),
                min(max(p[2], -kLimit), kLimit),
                min(max(p[3], -kLimit), kLimit),
                min(max(p[4], -tLimit), tLimit),
                min(max(p[5], -tLimit), tLimit),
            ]
            if useScale {
                arr.append(min(max(p[6], 0.65), 1.5))
            }
            return arr
        }()
        let finalScale = useScale ? clampedP[6] : 1.0

        // Проверка идентифицируемости: число обусловленности нормальной матрицы J_dataᵀ W J_data.
        let condNumber = computeIdentifiabilityConditionNumber(
            parameters: clampedP,
            dataResidualCount: dataResidualCount,
            huberDelta: options.huberDeltaMillimeters,
            evaluateDataResiduals: evaluateDataResiduals)

        return LayerAResult(
            leftKappaYaw: clampedP[0],
            leftKappaPitch: clampedP[1],
            rightKappaYaw: clampedP[2],
            rightKappaPitch: clampedP[3],
            screenTiltPitchOffset: clampedP[4],
            screenTiltYawOffset: clampedP[5],
            faceScale: finalScale,
            conditionNumber: condNumber,
            converged: report.converged)
    }

    /// Проекция луча на экран в мм с гладким фоллбэком, если луч на пробном шаге LM почти параллелен экрану.
    @inline(__always)
    private static func projectedScreenErrorMM(origin: SIMD3<Double>,
                                               dir: SIMD3<Double>,
                                               planeOrigin: SIMD3<Double>,
                                               planeNormal: SIMD3<Double>,
                                               rCST: simd_double3x3,
                                               targetMM: SIMD2<Double>) -> SIMD2<Double> {
        let denom = simd_dot(dir, planeNormal)
        if abs(denom) > 1e-4 {
            let t = simd_dot(planeOrigin - origin, planeNormal) / denom
            if t > 10.0 && t < 5000.0 {
                let hit = origin + dir * t
                let local = rCST * (hit - planeOrigin)
                return SIMD2(local.x - targetMM.x, local.y - targetMM.y)
            }
        }
        // Гладкая угловая невязка в мм, если луч смотрит мимо плоскости.
        let targetCCS = rCST.transpose * SIMD3(targetMM.x, targetMM.y, 0) + planeOrigin
        let toTarget = targetCCS - origin
        let dist = max(simd_length(toTarget), 100.0)
        let idealDir = toTarget / dist
        let diff = rCST * ((dir - idealDir) * dist)
        return SIMD2(diff.x, diff.y)
    }

    private static func computeIdentifiabilityConditionNumber(parameters: [Double],
                                                              dataResidualCount: Int,
                                                              huberDelta: Double,
                                                              evaluateDataResiduals: ([Double]) -> [Double]) -> Double {
        let paramCount = parameters.count
        guard dataResidualCount >= paramCount, paramCount > 0 else { return .infinity }

        let base = evaluateDataResiduals(parameters)
        var weights = [Double](repeating: 1.0, count: dataResidualCount)
        for i in 0..<dataResidualCount {
            let a = abs(base[i])
            weights[i] = a <= huberDelta ? 1.0 : huberDelta / a
        }

        var J = Matrix(rows: dataResidualCount, columns: paramCount)
        var perturbed = parameters
        let eps = 1e-6
        for j in 0..<paramCount {
            let h = eps * max(abs(parameters[j]), 1.0)
            perturbed[j] = parameters[j] + h
            let plus = evaluateDataResiduals(perturbed)
            perturbed[j] = parameters[j] - h
            let minus = evaluateDataResiduals(perturbed)
            perturbed[j] = parameters[j]
            let inv2h = 1.0 / (2.0 * h)
            for i in 0..<dataResidualCount {
                J[i, j] = (plus[i] - minus[i]) * inv2h
            }
        }

        // H = Jᵀ W J
        var H = Matrix(rows: paramCount, columns: paramCount)
        for i in 0..<paramCount {
            for j in i..<paramCount {
                var sum = 0.0
                for k in 0..<dataResidualCount {
                    sum += weights[k] * J[k, i] * J[k, j]
                }
                H[i, j] = sum
                H[j, i] = sum
            }
        }

        let eigen = SymmetricEigen.decompose(H)
        guard let minEv = eigen.values.first, let maxEv = eigen.values.last, maxEv > 0 else {
            return .infinity
        }
        guard minEv > 1e-12 else { return 1e9 }
        return (maxEv / minEv).squareRoot()
    }

    // MARK: - Слой B: Ridge-регрессия с Leave-One-Target-Out кросс-валидацией

    private struct LayerBTrainingRow {
        let groupID: Int
        let rawFeatures: [Double]       // 8
        let targetDeltaPitch: Double    // rad
        let targetDeltaYaw: Double      // rad
        let headR: simd_double3x3
        let gAHCS: SIMD3<Double>
        let gTrueCCS: SIMD3<Double>
        let weight: Double
    }

    private static func fitLayerB(samples: [PersonalCalibrationSample],
                                  layerA: LayerAResult,
                                  baseExtrinsics: ScreenExtrinsics,
                                  options: Options) -> RidgeResidualModel? {
        let uniqueGroups = Set(samples.map(\.targetGroupID))
        guard uniqueGroups.count >= 4, samples.count >= 12 else { return nil }

        let deltaScrR = rotationY(layerA.screenTiltYawOffset) * rotationX(layerA.screenTiltPitchOffset)
        let rCS = deltaScrR * baseExtrinsics.rotation
        let tCS = baseExtrinsics.translation

        // Вычисляем остатки после слоя A в HCS.
        let rows: [LayerBTrainingRow] = samples.map { s in
            let rH = simd_matrix3x3(s.headPose.rotation)
            let gL = applyKappaInHCS(directionCCS: s.leftRawDirectionCCS,
                                     headRotation: rH,
                                     kappaYaw: layerA.leftKappaYaw,
                                     kappaPitch: layerA.leftKappaPitch)
            let gR = applyKappaInHCS(directionCCS: s.rightRawDirectionCCS,
                                     headRotation: rH,
                                     kappaYaw: layerA.rightKappaYaw,
                                     kappaPitch: layerA.rightKappaPitch)
            let gA = simd_normalize(gL + gR)
            let eyeOrigin = 0.5 * (s.leftEyeOriginCCS + s.rightEyeOriginCCS) * layerA.faceScale

            let pTargetCCS = rCS * SIMD3(s.targetMillimeters.x, s.targetMillimeters.y, 0) + tCS
            let gTrueCCS = simd_normalize(pTargetCCS - eyeOrigin)

            let gAHCS = rH.transpose * gA
            let gTrueHCS = rH.transpose * gTrueCCS
            let (dp, dy) = decomposeHCSRotation(from: gAHCS, to: gTrueHCS)

            let f8 = rawFeatureVector(normalizedPitch: s.normalizedPitch,
                                      normalizedYaw: s.normalizedYaw,
                                      headPose: s.headPose,
                                      cyclopeanOriginCCS: eyeOrigin)
            let raw = [f8[0], f8[1], f8[2], f8[3], f8[4], f8[5], f8[6], f8[7]]

            return LayerBTrainingRow(
                groupID: s.targetGroupID,
                rawFeatures: raw,
                targetDeltaPitch: dp,
                targetDeltaYaw: dy,
                headR: rH,
                gAHCS: gAHCS,
                gTrueCCS: gTrueCCS,
                weight: max(s.confidence, 0.1))
        }

        // Базовая ошибка слоя A (нулевая поправка) на всех сэмплах.
        let layerAErrorsDeg = rows.map { row -> Double in
            let gACCS = simd_normalize(row.headR * row.gAHCS)
            let d = simd_clamp(simd_dot(gACCS, row.gTrueCCS), -1.0, 1.0)
            return Radians(acos(d)).degrees.value
        }
        let baselineMedianDeg = median(layerAErrorsDeg)

        let sortedGroupIDs = uniqueGroups.sorted()
        var bestLambda: Double?
        var bestCVError = Double.infinity

        for lambda in options.ridgeLambdaCandidates {
            var oofErrors: [Double] = []
            oofErrors.reserveCapacity(rows.count)
            var allFoldsSucceeded = true

            for heldOutGroup in sortedGroupIDs {
                let trainRows = rows.filter { $0.groupID != heldOutGroup }
                let valRows = rows.filter { $0.groupID == heldOutGroup }
                guard trainRows.count >= 4,
                      let foldModel = solveRidge(rows: trainRows, lambda: lambda) else {
                    allFoldsSucceeded = false
                    break
                }

                for row in valRows {
                    let f8 = SIMD8(row.rawFeatures[0], row.rawFeatures[1], row.rawFeatures[2], row.rawFeatures[3],
                                   row.rawFeatures[4], row.rawFeatures[5], row.rawFeatures[6], row.rawFeatures[7])
                    let (dp, dy) = foldModel.predict(rawFeatures: f8)
                    let gCorrHCS = rotationY(dy.value) * (rotationX(dp.value) * row.gAHCS)
                    let gCorrCCS = simd_normalize(row.headR * gCorrHCS)
                    let d = simd_clamp(simd_dot(gCorrCCS, row.gTrueCCS), -1.0, 1.0)
                    oofErrors.append(Radians(acos(d)).degrees.value)
                }
            }

            guard allFoldsSucceeded, !oofErrors.isEmpty else { continue }
            let cvError = median(oofErrors)
            if cvError < bestCVError {
                bestCVError = cvError
                bestLambda = lambda
            }
        }

        // Активируем слой B ТОЛЬКО если LOTO-CV действительно улучшает результат поверх слоя A.
        guard let chosenLambda = bestLambda,
              bestCVError < baselineMedianDeg - options.minimumLayerBImprovementDegrees,
              var finalModel = solveRidge(rows: rows, lambda: chosenLambda) else {
            return nil
        }

        finalModel.crossValidationErrorDegrees = bestCVError
        finalModel.layerAErrorDegrees = baselineMedianDeg
        return finalModel
    }

    /// Физические нижние границы СКО признаков для стандартизации слоя B:
    /// не дают стационарной позе при «Быстрой» калибровке делить на ≈ 0.005 и «взрывать»
    /// квадратичные члены при последующих естественных движениях головы.
    private static let minimumRidgeFeatureStds: [Double] = [
        0.15, // normPitch (rad, ~8.6°)
        0.15, // normYaw   (rad, ~8.6°)
        0.25, // headYaw   (rad, ~14.3°)
        0.25, // headPitch (rad, ~14.3°)
        0.20, // headRoll  (rad, ~11.5°)
        0.50, // eyeX / 100 mm
        0.50, // eyeY / 100 mm
        0.50, // (eyeZ - 550) / 150 mm
    ]

    /// Минимальный реальный разброс (СКО) по осям позы/позиции, при котором признак
    /// действительно варьировался в калибровке и безопасно включается в регрессию слоя B.
    private static let minimumPoseVariationStds: [Double] = [
        0.0,                          // normPitch — всегда активен
        0.0,                          // normYaw   — всегда активен
        Degrees(5.0).radians.value,   // headYaw   (нужен ≥ 5° СКО, например фаза .headPose)
        Degrees(3.5).radians.value,   // headPitch (нужен ≥ 3.5° СКО)
        Degrees(3.5).radians.value,   // headRoll  (нужен ≥ 3.5° СКО)
        0.22,                         // eyeX (≥ 22 мм СКО)
        0.22,                         // eyeY (≥ 22 мм СКО)
        0.22,                         // eyeZ (≥ 33 мм СКО)
    ]

    private static func solveRidge(rows: [LayerBTrainingRow], lambda: Double) -> RidgeResidualModel? {
        let n = rows.count
        let dRaw = RidgeResidualModel.rawFeatureCount
        let pDim = RidgeResidualModel.polynomialFeatureCount
        guard n > 0 else { return nil }

        // Стандартизация на обучающем фолде с физическим полом СКО.
        var means = [Double](repeating: 0, count: dRaw)
        for row in rows {
            for i in 0..<dRaw { means[i] += row.rawFeatures[i] }
        }
        for i in 0..<dRaw { means[i] /= Double(n) }

        var rawStds = [Double](repeating: 0, count: dRaw)
        for row in rows {
            for i in 0..<dRaw {
                let diff = row.rawFeatures[i] - means[i]
                rawStds[i] += diff * diff
            }
        }
        var stds = [Double](repeating: 0, count: dRaw)
        var active = [Bool](repeating: true, count: dRaw)
        for i in 0..<dRaw {
            rawStds[i] = (rawStds[i] / Double(n)).squareRoot()
            stds[i] = max(rawStds[i], minimumRidgeFeatureStds[i])
            if i >= 2 {
                active[i] = rawStds[i] >= minimumPoseVariationStds[i]
            }
        }

        // Формируем нормальные уравнения (ΦᵀWΦ + diag(penalties)) w = ΦᵀW y.
        var normal = Matrix(rows: pDim, columns: pDim)
        var rhsPitch = [Double](repeating: 0, count: pDim)
        var rhsYaw = [Double](repeating: 0, count: pDim)

        for row in rows {
            var z = [Double](repeating: 0, count: dRaw)
            for i in 0..<dRaw {
                z[i] = min(max((row.rawFeatures[i] - means[i]) / stds[i], -5.0), 5.0)
            }
            let phi = RidgeResidualModel.expandPolynomial(z)
            let w = row.weight
            for i in 0..<pDim {
                let wPhiI = w * phi[i]
                rhsPitch[i] += wPhiI * row.targetDeltaPitch
                rhsYaw[i] += wPhiI * row.targetDeltaYaw
                for j in i..<pDim {
                    normal[i, j] += wPhiI * phi[j]
                }
            }
        }

        // Анизотропная регуляризация:
        // - intercept: 1e-8
        // - линейный масштаб взгляда (normPitch/normYaw): 0.25·λ (компенсирует FOV/gain камеры и модели)
        // - активные линейные признаки позы/позиции: 1.5·λ (неактивные зануляются штрафом 1e6)
        // - активные квадратичные члены взгляда: 2.0·λ; позы/кросс-члены: 5.0·λ (неактивные: 1e6).
        var penalties = [Double](repeating: lambda, count: pDim)
        penalties[0] = 1e-8
        for i in 0..<dRaw {
            if i < 2 {
                penalties[1 + i] = 0.25 * lambda
            } else {
                penalties[1 + i] = active[i] ? (1.5 * lambda) : 1e6
            }
        }
        var idx = 1 + dRaw
        for i in 0..<dRaw {
            for j in i..<dRaw {
                if active[i] && active[j] {
                    penalties[idx] = (i < 2 && j < 2) ? (2.0 * lambda) : (5.0 * lambda)
                } else {
                    penalties[idx] = 1e6
                }
                idx += 1
            }
        }

        for i in 0..<pDim {
            for j in (i + 1)..<pDim {
                normal[j, i] = normal[i, j]
            }
            normal[i, i] += penalties[i]
        }

        guard let wPitch = Cholesky.solve(normal, rhsPitch),
              let wYaw = Cholesky.solve(normal, rhsYaw) else {
            return nil
        }

        return RidgeResidualModel(
            featureMeans: means,
            featureStds: stds,
            pitchWeights: wPitch,
            yawWeights: wYaw,
            lambda: lambda,
            crossValidationErrorDegrees: .nan,
            layerAErrorDegrees: .nan,
            maxDeltaRadians: Degrees(8.0).radians.value)
    }

    // MARK: - Пространственный Hold-Out и отчёт валидации

    /// Выделяет ~20% пространственно разнесённых `targetGroupID`, сохраняя крайние углы в train.
    private static func spatialHoldoutSplit(
        samples: [PersonalCalibrationSample],
        groups: [Int: [PersonalCalibrationSample]],
        holdoutFraction: Double
    ) -> (train: [PersonalCalibrationSample], holdout: [PersonalCalibrationSample], holdoutGroupCount: Int) {
        let groupCount = groups.count
        guard groupCount >= 5, holdoutFraction > 0 else {
            return (samples, [], 0)
        }

        // Центроид каждой целевой группы на экране.
        let centroids: [(id: Int, pos: SIMD2<Double>)] = groups.map { (id, list) in
            let sum = list.reduce(SIMD2<Double>.zero) { $0 + $1.targetMillimeters }
            return (id, sum / Double(list.count))
        }.sorted { $0.id < $1.id }

        // Оставляем крайние по X/Y группы в обучении (если групп ≥ 6), чтобы не экстраполировать на hold-out.
        var protectedIDs = Set<Int>()
        if groupCount >= 6 {
            if let minX = centroids.min(by: { $0.pos.x < $1.pos.x }) { protectedIDs.insert(minX.id) }
            if let maxX = centroids.max(by: { $0.pos.x < $1.pos.x }) { protectedIDs.insert(maxX.id) }
            if let minY = centroids.min(by: { $0.pos.y < $1.pos.y }) { protectedIDs.insert(minY.id) }
            if let maxY = centroids.max(by: { $0.pos.y < $1.pos.y }) { protectedIDs.insert(maxY.id) }
        }

        let candidates = centroids.filter { !protectedIDs.contains($0.id) }
        let pool = candidates.isEmpty ? centroids : candidates
        let desiredHoldout = min(pool.count, max(1, Int((Double(groupCount) * holdoutFraction).rounded())))

        // Farthest-point sampling для максимального пространственного разнесения hold-out групп.
        let meanPos = pool.reduce(SIMD2<Double>.zero) { $0 + $1.pos } / Double(pool.count)
        guard let first = pool.min(by: { simd_length_squared($0.pos - meanPos) < simd_length_squared($1.pos - meanPos) }) else {
            return (samples, [], 0)
        }

        var selected: [(id: Int, pos: SIMD2<Double>)] = [first]
        var remaining = pool.filter { $0.id != first.id }

        while selected.count < desiredHoldout, !remaining.isEmpty {
            var bestIndex = 0
            var bestMinDistSq = -1.0
            for (idx, cand) in remaining.enumerated() {
                let minDistSq = selected.map { simd_length_squared(cand.pos - $0.pos) }.min() ?? 0
                if minDistSq > bestMinDistSq {
                    bestMinDistSq = minDistSq
                    bestIndex = idx
                }
            }
            selected.append(remaining.remove(at: bestIndex))
        }

        let holdoutIDs = Set(selected.map(\.id))
        let train = samples.filter { !holdoutIDs.contains($0.targetGroupID) }
        let holdout = samples.filter { holdoutIDs.contains($0.targetGroupID) }
        return (train, holdout, holdoutIDs.count)
    }

    private static func evaluate(model: FittedModel,
                                 samples: [PersonalCalibrationSample],
                                 totalSampleCount: Int,
                                 holdoutGroupCount: Int,
                                 baseExtrinsics: ScreenExtrinsics,
                                 displaySizeMM: SIMD2<Double>,
                                 displayScale: DisplayScale) -> CalibrationValidationReport {
        let dummyReport = CalibrationValidationReport(
            medianErrorDegrees: Degrees(0),
            p95ErrorDegrees: Degrees(0),
            medianErrorMillimeters: Millimeters(0),
            medianErrorPoints: Points(0),
            headPoseBiasShiftDegrees: Degrees(0),
            verdict: .needsRecalibration)
        let tempProfile = PersonalProfile(
            name: "eval",
            cameraUniqueID: "",
            displayKey: "",
            leftKappaYaw: Radians(model.layerA.leftKappaYaw),
            leftKappaPitch: Radians(model.layerA.leftKappaPitch),
            rightKappaYaw: Radians(model.layerA.rightKappaYaw),
            rightKappaPitch: Radians(model.layerA.rightKappaPitch),
            faceScale: model.layerA.faceScale,
            screenTiltPitchOffset: Radians(model.layerA.screenTiltPitchOffset),
            screenTiltYawOffset: Radians(model.layerA.screenTiltYawOffset),
            residualModel: model.layerB,
            validation: dummyReport)

        let refined = tempProfile.refinedExtrinsics(from: baseExtrinsics)

        var angularErrors: [Double] = []
        var mmErrors: [Double] = []
        var ptErrors: [Double] = []
        var absErrX: [Double] = []
        var absErrY: [Double] = []
        var signedErrX: [Double] = []
        var signedErrY: [Double] = []

        var regionBuckets = [[Double]](repeating: [], count: CoverageMap.screenColumns * CoverageMap.screenRows)
        var yawBuckets = [[Double]](repeating: [], count: 3)  // left (<-10°), center ([-10°,10°]), right (>10°)
        var distBuckets = [[Double]](repeating: [], count: 3) // near (<480), mid (480..620), far (>620)
        var centerErrors: [Double] = []
        var edgeErrors: [Double] = []

        for s in samples {
            let input = RawGazeInput(
                headPose: s.headPose,
                leftEyeOriginCCS: s.leftEyeOriginCCS,
                leftRawDirectionCCS: s.leftRawDirectionCCS,
                leftConfidence: s.confidence,
                rightEyeOriginCCS: s.rightEyeOriginCCS,
                rightRawDirectionCCS: s.rightRawDirectionCCS,
                rightConfidence: s.confidence,
                normalizedPitch: s.normalizedPitch,
                normalizedYaw: s.normalizedYaw,
                baseExtrinsics: baseExtrinsics)
            let out = apply(profile: tempProfile, to: input)

            let targetCCS = refined.rotation * SIMD3(s.targetMillimeters.x, s.targetMillimeters.y, 0) + refined.translation
            let idealRay = GazeRay(origin: out.cyclopeanRay.origin, direction: targetCCS - out.cyclopeanRay.origin)
            let angDeg = out.cyclopeanRay.angle(to: idealRay).value
            angularErrors.append(angDeg)

            let mmErr: Double
            let dxMM: Double
            let dyMM: Double
            if let hitMM = out.screenMillimeters {
                dxMM = hitMM.x - s.targetMillimeters.x
                dyMM = hitMM.y - s.targetMillimeters.y
                mmErr = hypot(dxMM, dyMM)
            } else {
                let d = max(simd_length(targetCCS - out.cyclopeanRay.origin), 400.0)
                mmErr = linearExtent(of: Degrees(angDeg), atDistance: Millimeters(d)).value
                dxMM = mmErr * 0.707
                dyMM = mmErr * 0.707
            }
            mmErrors.append(mmErr)
            absErrX.append(abs(dxMM))
            absErrY.append(abs(dyMM))
            signedErrX.append(dxMM)
            signedErrY.append(dyMM)

            let ptErr = hypot(dxMM * displayScale.pointsPerMillimeterX,
                              dyMM * displayScale.pointsPerMillimeterY)
            ptErrors.append(ptErr)

            if displaySizeMM.x > 0 && displaySizeMM.y > 0 {
                let u = min(max(s.targetMillimeters.x / displaySizeMM.x, 0.0), 0.9999)
                let v = min(max(s.targetMillimeters.y / displaySizeMM.y, 0.0), 0.9999)
                let col = min(CoverageMap.screenColumns - 1, max(0, Int(u * Double(CoverageMap.screenColumns))))
                let row = min(CoverageMap.screenRows - 1, max(0, Int(v * Double(CoverageMap.screenRows))))
                regionBuckets[row * CoverageMap.screenColumns + col].append(angDeg)

                if u >= 0.25 && u <= 0.75 && v >= 0.25 && v <= 0.75 {
                    centerErrors.append(angDeg)
                } else {
                    edgeErrors.append(angDeg)
                }
            }

            let yawDeg = s.headPose.eulerAngles.yaw.value
            if yawDeg < -10 { yawBuckets[0].append(angDeg) }
            else if yawDeg <= 10 { yawBuckets[1].append(angDeg) }
            else { yawBuckets[2].append(angDeg) }

            let distMM = s.headPose.distance.value
            distBuckets[CoverageMap.distanceBinIndex(distMM)].append(angDeg)
        }

        let medDeg = Degrees(median(angularErrors))
        let p95Deg = Degrees(percentile(angularErrors, 0.95))
        let medMM = Millimeters(median(mmErrors))
        let medPt = Points(median(ptErrors))

        let yawLabels = ["yaw < -10°", "-10° ≤ yaw ≤ +10°", "yaw > +10°"]
        let perYawBins: [PoseBinError] = zip(yawLabels, yawBuckets).compactMap { label, vals in
            guard !vals.isEmpty else { return nil }
            return PoseBinError(label: label, sampleCount: vals.count, medianErrorDegrees: Degrees(median(vals)))
        }

        let distLabels = ["< 480 mm", "480–620 mm", "> 620 mm"]
        let perDistBins: [PoseBinError] = zip(distLabels, distBuckets).compactMap { label, vals in
            guard !vals.isEmpty else { return nil }
            return PoseBinError(label: label, sampleCount: vals.count, medianErrorDegrees: Degrees(median(vals)))
        }

        let yawMedians = perYawBins.map(\.medianErrorDegrees.value)
        let poseShift = Degrees((yawMedians.max() ?? 0) - (yawMedians.min() ?? 0))

        var regionErrors: [RegionError] = []
        for row in 0..<CoverageMap.screenRows {
            for col in 0..<CoverageMap.screenColumns {
                let bucket = regionBuckets[row * CoverageMap.screenColumns + col]
                guard !bucket.isEmpty else { continue }
                regionErrors.append(RegionError(
                    column: col,
                    row: row,
                    sampleCount: bucket.count,
                    medianErrorDegrees: Degrees(median(bucket))))
            }
        }

        let verdict = CalibrationValidationReport.classify(median: medDeg, p95: p95Deg)

        // Диагностические подсказки из таблицы «симптом → причина» (docs/CALIBRATION.md).
        var hints: [CalibrationDiagnosticHint] = []
        let biasMM = hypot(median(signedErrX), median(signedErrY))
        if biasMM > 12.0 {
            hints.append(CalibrationDiagnosticHint(
                symptom: "Constant gaze offset across the screen (\(String(format: "%.1f", biasMM)) mm)",
                likelyCause: "Residual kappa or display extrinsics (lid tilt angle) offset",
                recommendedAction: "Run quick anchor recalibration keeping head steady"))
        }
        if poseShift.value > 0.6 {
            hints.append(CalibrationDiagnosticHint(
                symptom: "Accuracy degrades with head yaw (\(String(format: "%.2f", poseShift.value))° shift)",
                likelyCause: "Insufficient head-pose coverage for Layer B residual model",
                recommendedAction: "Run Standard or Precision calibration and complete the head-pose turns"))
        }
        let medX = median(absErrX), medY = median(absErrY)
        if medY > 10.0 && medY > medX * 1.6 {
            hints.append(CalibrationDiagnosticHint(
                symptom: "Vertical error significantly exceeds horizontal error",
                likelyCause: "Screen lid angle or camera vertical tilt mismatch",
                recommendedAction: "Re-run calibration without moving display angle afterward"))
        }
        if !centerErrors.isEmpty && !edgeErrors.isEmpty {
            let cMed = median(centerErrors), eMed = median(edgeErrors)
            if eMed > 1.2 && eMed > cMed * 1.6 {
                hints.append(CalibrationDiagnosticHint(
                    symptom: "Error grows near screen edges (\(String(format: "%.2f", eMed))° vs \(String(format: "%.2f", cMed))° center)",
                    likelyCause: "Uncalibrated lens distortion or incomplete edge pursuit coverage",
                    recommendedAction: "Follow the smooth-pursuit target all the way into screen corners"))
            }
        }
        if perDistBins.count >= 2 {
            let dMeds = perDistBins.map(\.medianErrorDegrees.value)
            if (dMeds.max() ?? 0) - (dMeds.min() ?? 0) > 0.6 {
                hints.append(CalibrationDiagnosticHint(
                    symptom: "Gaze drifts when leaning closer or farther",
                    likelyCause: "Metric face scale s is under-constrained",
                    recommendedAction: "Run Precision calibration including the distance variation phase"))
            }
        }
        if model.layerA.conditionNumber > 500 {
            hints.append(CalibrationDiagnosticHint(
                symptom: "Poorly conditioned Layer A calibration (cond = \(String(format: "%.0f", model.layerA.conditionNumber)))",
                likelyCause: "Target positions or head poses were too clustered",
                recommendedAction: "Cover all screen regions and vary head orientation during calibration"))
        }

        return CalibrationValidationReport(
            medianErrorDegrees: medDeg,
            p95ErrorDegrees: p95Deg,
            medianErrorMillimeters: medMM,
            medianErrorPoints: medPt,
            headPoseBiasShiftDegrees: poseShift,
            perRegionError: regionErrors,
            perYawBinError: perYawBins,
            perDistanceBinError: perDistBins,
            identifiabilityConditionNumber: model.layerA.conditionNumber,
            holdoutGroupCount: holdoutGroupCount,
            holdoutSampleCount: samples.count,
            totalSampleCount: totalSampleCount,
            usedLayerB: model.layerB != nil,
            verdict: verdict,
            diagnosticHints: hints)
    }

    // MARK: - Статистики

    private static func median(_ values: [Double]) -> Double {
        percentile(values, 0.5)
    }

    private static func percentile(_ values: [Double], _ p: Double) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        if sorted.count == 1 { return sorted[0] }
        let pos = min(max(p, 0.0), 1.0) * Double(sorted.count - 1)
        let lo = Int(pos.rounded(.down))
        let hi = min(lo + 1, sorted.count - 1)
        let frac = pos - Double(lo)
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

// MARK: - Онлайн неявная адаптация смещения (ImplicitBiasAdapter)

/// Медленный робастный онлайн-адаптер смещения (Huber-clipped EMA, `alpha = 0.03`, clamp `±2.0°`).
///
/// Принимает «бесплатные» пары фиксации при клике мышью `(predictedRay, clickPointMM)` и
/// мягко устраняет постепенный сессионный дрейф (посадка, смещение крышки, усталость),
/// никогда не ломая базовый профиль на одиночных ложных кликах.
public struct ImplicitBiasAdapter: Sendable, Codable, Equatable {
    public var alpha: Double
    public var huberDeltaRadians: Double
    public var maxBiasRadians: Double
    /// Клики, отстоящие от предсказанного взгляда дальше этого порога, отбрасываются как «смотрел мимо».
    public var maxAcceptanceErrorRadians: Double

    public private(set) var biasYaw: Radians
    public private(set) var biasPitch: Radians
    public private(set) var sampleCount: Int
    public private(set) var rejectedCount: Int

    public init(alpha: Double = 0.03,
                huberDelta: Degrees = Degrees(1.5),
                maxBias: Degrees = Degrees(2.0),
                maxAcceptanceError: Degrees = Degrees(5.0),
                initialBiasYaw: Radians = Radians(0),
                initialBiasPitch: Radians = Radians(0),
                initialSampleCount: Int = 0) {
        self.alpha = alpha
        self.huberDeltaRadians = huberDelta.radians.value
        self.maxBiasRadians = maxBias.radians.value
        self.maxAcceptanceErrorRadians = maxAcceptanceError.radians.value
        self.biasYaw = initialBiasYaw
        self.biasPitch = initialBiasPitch
        self.sampleCount = initialSampleCount
        self.rejectedCount = 0
    }

    public init(from profile: PersonalProfile,
                alpha: Double = 0.03,
                huberDelta: Degrees = Degrees(1.5),
                maxBias: Degrees = Degrees(2.0),
                maxAcceptanceError: Degrees = Degrees(5.0)) {
        self.init(alpha: alpha,
                  huberDelta: huberDelta,
                  maxBias: maxBias,
                  maxAcceptanceError: maxAcceptanceError,
                  initialBiasYaw: profile.implicitBiasYaw,
                  initialBiasPitch: profile.implicitBiasPitch,
                  initialSampleCount: profile.implicitSampleCount)
    }

    /// Предлагает пользователю быструю докалибровку, если накопленный дрейф превышает 1°.
    public var shouldSuggestRecalibration: Bool {
        sampleCount >= 20 && hypot(biasYaw.degrees.value, biasPitch.degrees.value) > 1.0
    }

    /// Обрабатывает пару `(предсказанный луч с учётом текущего bias, точка клика на экране в мм)`.
    /// Возвращает `true`, если наблюдение принято (не отброшено как выброс).
    @discardableResult
    public mutating func observe(predictedRay: GazeRay,
                                 headPose: HeadPose,
                                 clickPointMM: SIMD2<Double>,
                                 extrinsics: ScreenExtrinsics) -> Bool {
        let targetCCS = extrinsics.rotation * SIMD3(clickPointMM.x, clickPointMM.y, 0) + extrinsics.translation
        let toTarget = targetCCS - predictedRay.origin
        guard simd_length_squared(toTarget) > 1e-6 else {
            rejectedCount += 1
            return false
        }

        let gTrueCCS = simd_normalize(toTarget)
        let rHT = simd_matrix3x3(headPose.rotation).transpose
        let gPredHCS = rHT * predictedRay.direction
        let gTrueHCS = rHT * gTrueCCS

        let (errPitch, errYaw) = PersonalCalibrator.decomposeHCSRotation(from: gPredHCS, to: gTrueHCS)
        let errNorm = hypot(errPitch, errYaw)

        guard errNorm.isFinite, errNorm <= maxAcceptanceErrorRadians else {
            rejectedCount += 1
            return false
        }

        // Huber-клиппинг шага обновления: выбросы в пределах acceptance window ограничиваются линейно.
        let scale = errNorm <= huberDeltaRadians ? 1.0 : (huberDeltaRadians / errNorm)
        let stepPitch = alpha * errPitch * scale
        let stepYaw = alpha * errYaw * scale

        let newPitch = min(max(biasPitch.value + stepPitch, -maxBiasRadians), maxBiasRadians)
        let newYaw = min(max(biasYaw.value + stepYaw, -maxBiasRadians), maxBiasRadians)

        biasPitch = Radians(newPitch)
        biasYaw = Radians(newYaw)
        sampleCount += 1
        return true
    }

    /// Записывает текущее накопленное смещение в профиль (не затрагивая базовые слои A и B).
    public func apply(to profile: inout PersonalProfile) {
        profile.implicitBiasYaw = biasYaw
        profile.implicitBiasPitch = biasPitch
        profile.implicitSampleCount = sampleCount
        profile.updatedAt = Date()
    }

    public mutating func reset() {
        biasYaw = Radians(0)
        biasPitch = Radians(0)
        sampleCount = 0
        rejectedCount = 0
    }
}
