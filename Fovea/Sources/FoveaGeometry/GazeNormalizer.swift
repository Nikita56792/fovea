import Foundation
import simd
import FoveaCore

// MARK: - Конвенции кодирования направления взгляда (pitch, yaw) ↔ 3D-вектор

/// Конвенция преобразования углов `(pitch, yaw)` в единичный 3D-вектор взгляда в нормализованной
/// системе координат камеры (NCS: `+X` вправо в кадре, `+Y` вниз, `+Z` от камеры к пользователю).
///
/// Во всех конвенциях взгляд строго в объектив камеры (`pitch = 0, yaw = 0`) даёт `(0, 0, −1)`.
/// Знаки фиксируются один раз и проверяются round-trip тестом (`vectorToPitchYaw(pitchYawToVector(p, y)) == (p, y)`).
public enum GazeConvention: String, Codable, Sendable, CaseIterable {
    /// Конвенция ETH-XGaze / MPIIFaceGaze / UniGaze (Zhang et al. 2018, docs/GEOMETRY.md §5):
    /// ```
    /// g = ( −cos(pitch)·sin(yaw),  −sin(pitch),  −cos(pitch)·cos(yaw) )ᵀ
    /// ```
    /// - `pitch > 0` — взгляд вверх (`g.y < 0`, к `-Y` кадра);
    /// - `yaw > 0` — взгляд вправо с точки зрения субъекта (`g.x < 0`, влево в незеркалённом кадре).
    case uniGaze

    /// Конвенция Gaze360 / L2CS (в координатах OpenCV CCS `+X` вправо, `+Y` вниз, `+Z` к лицу):
    /// ```
    /// g = ( +cos(pitch)·sin(yaw),  −sin(pitch),  −cos(pitch)·cos(yaw) )ᵀ
    /// ```
    /// - `pitch > 0` — взгляд вверх (`g.y < 0`);
    /// - `yaw > 0` — взгляд вправо в кадре (`g.x > 0`, влево с точки зрения субъекта).
    case gaze360

    /// Преобразует углы `(pitch, yaw)` в единичный 3D-вектор взгляда в NCS.
    public func pitchYawToVector(pitch: Radians, yaw: Radians) -> SIMD3<Double> {
        let p = pitch.value
        let y = yaw.value
        let cp = cos(p)
        switch self {
        case .uniGaze:
            return simd_normalize(SIMD3<Double>(-cp * sin(y), -sin(p), -cp * cos(y)))
        case .gaze360:
            return simd_normalize(SIMD3<Double>(cp * sin(y), -sin(p), -cp * cos(y)))
        }
    }

    /// Обратное преобразование: 3D-вектор взгляда в NCS → `(pitch, yaw)`.
    /// Строго обратно `pitchYawToVector` с точностью `< 1e-12` рад для `|pitch| < π/2`.
    public func vectorToPitchYaw(_ vector: SIMD3<Double>) -> (pitch: Radians, yaw: Radians) {
        let g = simd_normalize(vector)
        let pitch = asin(max(-1.0, min(1.0, -g.y)))
        let yaw: Double
        switch self {
        case .uniGaze:
            yaw = atan2(-g.x, -g.z)
        case .gaze360:
            yaw = atan2(g.x, -g.z)
        }
        return (Radians(pitch), Radians(yaw))
    }
}

// MARK: - Нормализация камеры и изображения (Zhang–Sugano–Bulling, ETRA 2018)

/// Спецификация виртуальной нормализованной камеры для кропа лица или одного глаза.
public struct NormalizationSpec: Codable, Sendable, Equatable {
    public let outputWidth: Int
    public let outputHeight: Int
    public let focalLength: Double
    public let virtualDistance: Millimeters

    public init(outputWidth: Int, outputHeight: Int, focalLength: Double, virtualDistance: Millimeters) {
        self.outputWidth = outputWidth
        self.outputHeight = outputHeight
        self.focalLength = focalLength
        self.virtualDistance = virtualDistance
    }

    /// Стандартный кроп полного лица для UniGaze / ETH-XGaze: `224×224`, `f_n = 960`, `d_n = 600 мм`.
    public static let uniGazeFace = NormalizationSpec(
        outputWidth: 224,
        outputHeight: 224,
        focalLength: 960.0,
        virtualDistance: Millimeters(600.0)
    )

    /// Стандартный кроп одного глаза: `128×96`, `f_n = 1600`, `d_n = 600 мм`.
    public static let singleEye = NormalizationSpec(
        outputWidth: 128,
        outputHeight: 96,
        focalLength: 1600.0,
        virtualDistance: Millimeters(600.0)
    )

    /// Каноническая матрица интринсик `K_n`.
    public var normalizedIntrinsics: simd_double3x3 {
        let cx = Double(outputWidth) * 0.5
        let cy = Double(outputHeight) * 0.5
        return simd_double3x3(SIMD3(focalLength, 0.0, 0.0),
                              SIMD3(0.0, focalLength, 0.0),
                              SIMD3(cx, cy, 1.0))
    }
}

/// Преобразование нормализации Zhang–Sugano–Bulling (ревизия ETRA 2018).
///
/// Ключевая математика ревизии 2018:
/// - **Варп изображения** использует масштабирование `S = diag(1, 1, d_n / ‖e‖)` для приведения
///   лица/глаза к единой виртуальной дистанции `d_n`:
///   `W = K_n · S · R_n · K⁻¹` (и точная обратная `W⁻¹ = K · R_nᵀ · S⁻¹ · K_n⁻¹` для сэмплинга).
/// - **Нормализация / денормализация вектора взгляда** НЕ применяет `S`:
///   `g_n = R_n · g_c`, `g_c = R_nᵀ · g_n`.
///   Это устраняет нелинейное искажение углов взгляда на дистанциях `d ≠ d_n`.
public struct NormalizationTransform: Sendable, Equatable {
    /// Матрица поворота CCS → NCS (`R_n = [x̂ ŷ ẑ]ᵀ`).
    public let rotation: simd_double3x3
    /// Диагональная матрица приведения дистанции `S = diag(1, 1, d_n / ‖e‖)` (только для варпа!).
    public let scaleMatrix: simd_double3x3
    /// Гомография прямого варпа: раздисторсированный пиксель реальной камеры → пиксель кропа (`W = K_n · S · R_n · K⁻¹`).
    public let warp: simd_double3x3
    /// Обратная гомография для обратного билинейного варпа: пиксель кропа → раздисторсированный пиксель камеры.
    public let inverseWarp: simd_double3x3
    /// Канонические интринсики виртуальной камеры `K_n`.
    public let normalizedIntrinsics: simd_double3x3
    /// Виртуальная дистанция нормализации `d_n`, мм.
    public let virtualDistance: Millimeters
    /// 3D-центр нормализации `e` в CCS, мм.
    public let origin: SIMD3<Double>
    /// Реальная дистанция `‖e‖` до центра нормализации, мм.
    public let distance: Millimeters
    public let outputWidth: Int
    public let outputHeight: Int

    /// Строит преобразование нормализации для 3D-точки `origin` (`e` в CCS), поворота головы `headRotation`
    /// (`R_h`, HCS → CCS) и реальных интринсик камеры `intrinsics`.
    public init?(origin: SIMD3<Double>,
                 headRotation: simd_double3x3,
                 intrinsics: CameraIntrinsics,
                 spec: NormalizationSpec = .uniGazeFace) {
        let dist = simd_length(origin)
        guard dist.isFinite, dist > 1e-6,
              intrinsics.fx > 1e-6, intrinsics.fy > 1e-6,
              spec.focalLength > 1e-6, spec.virtualDistance.value > 1e-6 else {
            return nil
        }

        // 1. Ось Z виртуальной камеры направлена на точку e.
        let zHat = origin / dist

        // 2. Ось X головы (первый столбец R_h) ортогонализуется относительно zHat → обнуляется roll.
        let headX = headRotation.columns.0
        var yRaw = simd_cross(zHat, headX)
        if simd_length_squared(yRaw) < 1e-12 {
            yRaw = simd_cross(zHat, SIMD3(1.0, 0.0, 0.0))
            if simd_length_squared(yRaw) < 1e-12 {
                yRaw = SIMD3(0.0, 1.0, 0.0)
            }
        }
        let yHat = simd_normalize(yRaw)
        let xHat = simd_normalize(simd_cross(yHat, zHat))

        let rn = simd_double3x3(rows: [xHat, yHat, zHat])

        // 3. Масштаб дистанции S = diag(1, 1, d_n / ‖e‖) — ТОЛЬКО для image warp!
        let sz = spec.virtualDistance.value / dist
        let sMat = simd_double3x3(diagonal: SIMD3(1.0, 1.0, sz))
        let sInv = simd_double3x3(diagonal: SIMD3(1.0, 1.0, 1.0 / sz))

        let kReal = intrinsics.matrix
        let kRealInv = simd_double3x3(
            SIMD3(1.0 / intrinsics.fx, 0.0, 0.0),
            SIMD3(0.0, 1.0 / intrinsics.fy, 0.0),
            SIMD3(-intrinsics.cx / intrinsics.fx, -intrinsics.cy / intrinsics.fy, 1.0)
        )
        let kn = spec.normalizedIntrinsics
        let cxN = Double(spec.outputWidth) * 0.5
        let cyN = Double(spec.outputHeight) * 0.5
        let knInv = simd_double3x3(
            SIMD3(1.0 / spec.focalLength, 0.0, 0.0),
            SIMD3(0.0, 1.0 / spec.focalLength, 0.0),
            SIMD3(-cxN / spec.focalLength, -cyN / spec.focalLength, 1.0)
        )

        self.rotation = rn
        self.scaleMatrix = sMat
        self.warp = kn * sMat * rn * kRealInv
        self.inverseWarp = kReal * rn.transpose * sInv * knInv
        self.normalizedIntrinsics = kn
        self.virtualDistance = spec.virtualDistance
        self.origin = origin
        self.distance = Millimeters(dist)
        self.outputWidth = spec.outputWidth
        self.outputHeight = spec.outputHeight
    }

    /// Удобный конструктор для полного лица (UniGaze 224×224, `f_n = 960`, `d_n = 600 мм`)
    /// по `HeadPose` (центр нормализации — середина между глазами в CCS).
    public static func forFace(headPose: HeadPose,
                               intrinsics: CameraIntrinsics,
                               faceScale: Double = 1.0,
                               spec: NormalizationSpec = .uniGazeFace) -> NormalizationTransform? {
        let r = simd_matrix3x3(simd_normalize(headPose.rotation))
        let centerCCS = r * (CanonicalFaceMesh.midEyeballOriginHCS * faceScale) + headPose.translation
        return NormalizationTransform(origin: centerCCS,
                                      headRotation: r,
                                      intrinsics: intrinsics,
                                      spec: spec)
    }

    /// Удобный конструктор для одного глаза (`128×96`, `f_n = 1600`, `d_n = 600 мм`).
    public static func forEye(eyeballCenterCCS: SIMD3<Double>,
                              headPose: HeadPose,
                              intrinsics: CameraIntrinsics,
                              spec: NormalizationSpec = .singleEye) -> NormalizationTransform? {
        let r = simd_matrix3x3(simd_normalize(headPose.rotation))
        return NormalizationTransform(origin: eyeballCenterCCS,
                                      headRotation: r,
                                      intrinsics: intrinsics,
                                      spec: spec)
    }

    /// Проективное преобразование пикселя реального (раздисторсированного) кадра в нормализованный кроп.
    public func warpPoint(_ pixel: SIMD2<Double>) -> SIMD2<Double> {
        let h = warp * SIMD3(pixel.x, pixel.y, 1.0)
        return SIMD2(h.x / h.z, h.y / h.z)
    }

    /// Обратное проективное преобразование пикселя нормализованного кропа в раздисторсированный кадр.
    public func unwarpPoint(_ normalizedPixel: SIMD2<Double>) -> SIMD2<Double> {
        let h = inverseWarp * SIMD3(normalizedPixel.x, normalizedPixel.y, 1.0)
        return SIMD2(h.x / h.z, h.y / h.z)
    }

    /// Нормализация 3D-вектора взгляда CCS → NCS: `g_n = R_n · g_c` (без `S`!).
    public func normalize(gazeDirectionInCamera g: SIMD3<Double>) -> SIMD3<Double> {
        simd_normalize(rotation * g)
    }

    /// Нормализация 3D-вектора взгляда в CCS напрямую в углы `(pitch, yaw)` по выбранной конвенции.
    public func normalizeToPitchYaw(gazeDirectionInCamera g: SIMD3<Double>,
                                    convention: GazeConvention = .uniGaze) -> (pitch: Radians, yaw: Radians) {
        convention.vectorToPitchYaw(normalize(gazeDirectionInCamera: g))
    }

    /// Денормализация 3D-вектора взгляда NCS → CCS: `g_c = R_nᵀ · g_n` (без `S`!).
    public func denormalize(gazeDirectionInNormalized g: SIMD3<Double>) -> SIMD3<Double> {
        simd_normalize(rotation.transpose * g)
    }

    /// Денормализация предсказанных сетью `(pitch, yaw)` в единичный 3D-вектор взгляда в CCS:
    /// `g_c = R_nᵀ · g_n` (чистый поворот, без `S`!).
    public func denormalize(pitch: Radians,
                            yaw: Radians,
                            convention: GazeConvention = .uniGaze) -> SIMD3<Double> {
        let gn = convention.pitchYawToVector(pitch: pitch, yaw: yaw)
        return simd_normalize(rotation.transpose * gn)
    }

    /// Денормализует `(pitch, yaw)` сразу в `GazeRay` в CCS с началом в `self.origin`.
    public func denormalizeRay(pitch: Radians,
                               yaw: Radians,
                               sigma: Degrees = Degrees(0),
                               convention: GazeConvention = .uniGaze) -> GazeRay {
        GazeRay(origin: origin,
                direction: denormalize(pitch: pitch, yaw: yaw, convention: convention),
                sigma: sigma)
    }
}

// MARK: - Геометрический 3D-луч взгляда по центру глазного яблока и радужке

/// Прямой геометрический расчёт оптической оси глаза в CCS:
/// пересечение обратного луча через центр радужки со сферой глазного яблока
/// (`R = 12.0 мм`) вокруг 3D-центра вращения `c_eye` в CCS.
public enum GeometricIrisGaze {

    public struct EyeRayResult: Sendable, Equatable {
        /// Оптический луч глаза в CCS (`origin = c_eye`, `direction = normalize(p_iris − c_eye)`).
        public let ray: GazeRay
        /// 3D-точка центра радужки на передней поверхности сферы глазного яблока в CCS, мм.
        public let irisSurfacePointCCS: SIMD3<Double>
        /// `true`, если луч камеры слегка прошёл по касательной мимо сферы и был прижат к её границе.
        public let clampedToSphere: Bool

        public init(ray: GazeRay, irisSurfacePointCCS: SIMD3<Double>, clampedToSphere: Bool) {
            self.ray = ray
            self.irisSurfacePointCCS = irisSurfacePointCCS
            self.clampedToSphere = clampedToSphere
        }
    }

    /// Вычисляет 3D оптический луч одного глаза по центру глазного яблока `eyeballCenterCCS`
    /// и 2D-пикселю центра радужки `irisCenterPixel`.
    ///
    /// - Parameters:
    ///   - eyeballCenterCCS: 3D-центр вращения глазного яблока в CCS, мм (`c_eye.z > 0`).
    ///   - irisCenterPixel: 2D-координаты центра радужки в кадре, пиксели.
    ///   - intrinsics: интринсики камеры.
    ///   - pixelIsUndistorted: `true`, если `irisCenterPixel` уже раздисторсирован;
    ///     `false` — вызвать `intrinsics.unproject` с полным устранением дисторсии.
    ///   - eyeballRadius: радиус глазного яблока (по умолчанию 12.0 мм).
    ///   - baseSigma: базовая угловая неопределённость луча, градусы.
    ///   - maxMissRadiusFactor: максимальное отношение промаха луча `h / R`, допускающее прижатие к сфере.
    public static func opticalRay(eyeballCenterCCS center: SIMD3<Double>,
                                  irisCenterPixel: SIMD2<Double>,
                                  intrinsics: CameraIntrinsics,
                                  pixelIsUndistorted: Bool = false,
                                  eyeballRadius: Millimeters = CanonicalFaceMesh.eyeballRadiusMM,
                                  baseSigma: Degrees = Degrees(2.5),
                                  maxMissRadiusFactor: Double = 1.15) -> EyeRayResult? {
        guard center.z > eyeballRadius.value,
              irisCenterPixel.x.isFinite, irisCenterPixel.y.isFinite,
              eyeballRadius.value > 1e-3 else {
            return nil
        }

        let camRayDir: SIMD3<Double>
        if pixelIsUndistorted {
            let nx = (irisCenterPixel.x - intrinsics.cx) / intrinsics.fx
            let ny = (irisCenterPixel.y - intrinsics.cy) / intrinsics.fy
            camRayDir = simd_normalize(SIMD3(nx, ny, 1.0))
        } else {
            camRayDir = intrinsics.unproject(irisCenterPixel)
        }

        let r = eyeballRadius.value
        let b = simd_dot(camRayDir, center)
        guard b > 0 else { return nil }

        let c2 = simd_length_squared(center)
        let discriminant = b * b - (c2 - r * r)

        if discriminant >= 0 {
            // Ближнее пересечение — передняя (обращённая к камере) полусфера глаза.
            let tNear = b - discriminant.squareRoot()
            guard tNear > 0 else { return nil }
            let iris3D = camRayDir * tNear
            let dir = simd_normalize(iris3D - center)
            let ray = GazeRay(origin: center, direction: dir, sigma: baseSigma)
            return EyeRayResult(ray: ray, irisSurfacePointCCS: iris3D, clampedToSphere: false)
        }

        // Луч слегка не попал в сферу (шум лендмарка радужки на большом угле взгляда):
        // при малом промахе проецируем ближайшую точку луча на поверхность сферы с повышенной σ.
        let closestOnRay = camRayDir * b
        let radialVec = closestOnRay - center
        let missDist = simd_length(radialVec)
        guard missDist > 1e-9, missDist <= r * maxMissRadiusFactor else { return nil }

        let dir = radialVec / missDist
        let iris3D = center + dir * r
        let inflatedSigma = Degrees(baseSigma.value * 2.5)
        let ray = GazeRay(origin: center, direction: dir, sigma: inflatedSigma)
        return EyeRayResult(ray: ray, irisSurfacePointCCS: iris3D, clampedToSphere: true)
    }

    /// Вычисляет бинокулярные оптические лучи для правого и левого глаза по `HeadPose`
    /// и 2D-центрам радужек.
    public static func binocularRays(headPose: HeadPose,
                                     rightIrisPixel: SIMD2<Double>?,
                                     leftIrisPixel: SIMD2<Double>?,
                                     intrinsics: CameraIntrinsics,
                                     faceScale: Double = 1.0,
                                     pixelIsUndistorted: Bool = false,
                                     eyeballRadius: Millimeters = CanonicalFaceMesh.eyeballRadiusMM,
                                     baseSigma: Degrees = Degrees(2.5)) -> (right: EyeRayResult?, left: EyeRayResult?) {
        let centers = CanonicalFaceMesh.eyeballCentersCCS(headPose: headPose, scale: faceScale)
        let rightResult = rightIrisPixel.flatMap {
            opticalRay(eyeballCenterCCS: centers.right,
                       irisCenterPixel: $0,
                       intrinsics: intrinsics,
                       pixelIsUndistorted: pixelIsUndistorted,
                       eyeballRadius: eyeballRadius,
                       baseSigma: baseSigma)
        }
        let leftResult = leftIrisPixel.flatMap {
            opticalRay(eyeballCenterCCS: centers.left,
                       irisCenterPixel: $0,
                       intrinsics: intrinsics,
                       pixelIsUndistorted: pixelIsUndistorted,
                       eyeballRadius: eyeballRadius,
                       baseSigma: baseSigma)
        }
        return (rightResult, leftResult)
    }
}

// MARK: - Бинокулярное слияние попаданий на экран (inverse-variance + occlusion-aware)

/// Бинокулярное слияние лучей левого и правого глаза на плоскости дисплея.
///
/// Вес каждого глаза: `w_i = visibility_i · opennessFactor_i / (σ_rad,i · d_i)²`,
/// где `σ_rad,i` — угловая неопределённость луча (рад), а `d_i` — длина луча до экрана (мм).
/// Помечает высокое расхождение между глазами (`disparity > 2°`) для детекции окклюзии,
/// сбоя лендмарков или несогласованного взгляда (docs/GEOMETRY.md §7).
public struct BinocularFusion: Sendable {

    public struct EyeInput: Sendable, Equatable {
        public let ray: GazeRay
        /// Открытость глаза `[0, 1]` (0 — закрыт/моргание, 1 — полностью открыт).
        public let openness: Double
        /// Дополнительный вес видимости `[0, 1]` (например, ослабление дальнего глаза при сильном yaw).
        public let visibilityWeight: Double
        public let isValid: Bool

        public init(ray: GazeRay,
                    openness: Double = 1.0,
                    visibilityWeight: Double = 1.0,
                    isValid: Bool = true) {
            self.ray = ray
            self.openness = openness
            self.visibilityWeight = visibilityWeight
            self.isValid = isValid
        }

        public init(observation: EyeObservation, visibilityWeight: Double = 1.0) {
            self.ray = observation.ray
            self.openness = observation.openness
            self.visibilityWeight = visibilityWeight
            self.isValid = observation.isValid
        }
    }

    public struct Result: Sendable, Equatable {
        public let pointOfRegard: PointOfRegard
        public let fusedRay: GazeRay
        public let isInsideBounds: Bool
        /// Итоговый нормированный вклад левого глаза субъекта `[0, 1]`.
        public let leftWeight: Double
        /// Итоговый нормированный вклад правого глаза субъекта `[0, 1]`.
        public let rightWeight: Double
        /// Угловое расхождение между точками попадания двух глаз на экране (`nil` в монокулярном режиме).
        public let disparity: Degrees?
        /// `true`, если `disparity > disparityWarningThreshold` (по умолчанию 2°).
        public let hasHighDisparity: Bool

        public init(pointOfRegard: PointOfRegard,
                    fusedRay: GazeRay,
                    isInsideBounds: Bool,
                    leftWeight: Double,
                    rightWeight: Double,
                    disparity: Degrees?,
                    hasHighDisparity: Bool) {
            self.pointOfRegard = pointOfRegard
            self.fusedRay = fusedRay
            self.isInsideBounds = isInsideBounds
            self.leftWeight = leftWeight
            self.rightWeight = rightWeight
            self.disparity = disparity
            self.hasHighDisparity = hasHighDisparity
        }
    }

    /// Порог бинокулярного расхождения (docs/GEOMETRY.md §7: 2°).
    public var disparityWarningThreshold: Degrees
    /// Порог закрытия глаза (ниже — нулевой вес, моргание).
    public var minimumOpenness: Double
    /// Уровень открытости, начиная с которого глаз получает полный вес 1.0.
    public var fullOpenness: Double
    /// Нижний пол для `σ` луча, чтобы нулевая `sigma` не давала деления на ноль.
    public var minimumAngularSigma: Degrees

    public init(disparityWarningThreshold: Degrees = Degrees(2.0),
                minimumOpenness: Double = 0.15,
                fullOpenness: Double = 0.6,
                minimumAngularSigma: Degrees = Degrees(0.25)) {
        self.disparityWarningThreshold = disparityWarningThreshold
        self.minimumOpenness = minimumOpenness
        self.fullOpenness = fullOpenness
        self.minimumAngularSigma = minimumAngularSigma
    }

    /// Сливает наблюдения `EyeObservation` напрямую из доменной модели `FoveaCore`.
    public func fuse(left: EyeObservation?,
                     right: EyeObservation?,
                     resolver: ScreenResolver,
                     headYaw: Degrees? = nil) -> Result? {
        let vis = Self.yawVisibilityWeights(headYaw: headYaw)
        return fuse(left: left.map { EyeInput(observation: $0, visibilityWeight: vis.left) },
                    right: right.map { EyeInput(observation: $0, visibilityWeight: vis.right) },
                    resolver: resolver)
    }

    /// Выполняет обратновзвешенное (1 / (σ_rad · rayDistance)²) и окклюзионно-осведомлённое слияние.
    public func fuse(left: EyeInput?,
                     right: EyeInput?,
                     resolver: ScreenResolver) -> Result? {
        let leftResolved = resolveWeighted(left, resolver: resolver)
        let rightResolved = resolveWeighted(right, resolver: resolver)

        switch (leftResolved, rightResolved) {
        case (nil, nil):
            return nil

        case let (l?, nil):
            return monocularResult(l, isLeft: true)

        case let (nil, r?):
            return monocularResult(r, isLeft: false)

        case let (l?, r?):
            let hitL3D = l.ray.point(at: l.resolution.rayDistance.value)
            let hitR3D = r.ray.point(at: r.resolution.rayDistance.value)
            let meanDist = Millimeters(0.5 * (l.resolution.rayDistance.value + r.resolution.rayDistance.value))
            let sepMM = Millimeters(simd_length(hitL3D - hitR3D))
            let disparity = angularExtent(of: sepMM, atDistance: meanDist)
            let highDisparity = disparity > disparityWarningThreshold

            // Если лучи пробили разные дисплеи — выбираем более уверенный (или тот, что в границах).
            if l.resolution.display.displayID != r.resolution.display.displayID {
                let pickLeft: Bool
                if l.resolution.isInsideBounds != r.resolution.isInsideBounds {
                    pickLeft = l.resolution.isInsideBounds
                } else {
                    pickLeft = l.weight >= r.weight
                }
                let chosen = pickLeft ? l : r
                return singleDisplayResult(chosen,
                                           leftWeight: pickLeft ? 1.0 : 0.0,
                                           rightWeight: pickLeft ? 0.0 : 1.0,
                                           disparity: disparity,
                                           hasHighDisparity: highDisparity)
            }

            let totalWeight = l.weight + r.weight
            guard totalWeight > 0 else { return nil }
            let wL = l.weight / totalWeight
            let wR = r.weight / totalWeight

            let display = l.resolution.display
            let fusedMM = l.resolution.millimeters * wL + r.resolution.millimeters * wR
            let fusedGlobal = display.globalPoint(fromScreenMillimeters: fusedMM)
            let inside = display.contains(screenMillimeters: fusedMM, tolerance: resolver.edgeTolerance)

            // Пространственная неопределённость слитой точки (в мм), с учётом расхождения глаз.
            var fusedSigmaMM = (wL * wL * l.spatialSigmaMM * l.spatialSigmaMM
                                + wR * wR * r.spatialSigmaMM * r.spatialSigmaMM).squareRoot()
            if highDisparity {
                fusedSigmaMM = max(fusedSigmaMM, 0.5 * sepMM.value)
            }
            let meanPtPerMM = 0.5 * (display.scale.pointsPerMillimeterX + display.scale.pointsPerMillimeterY)
            let fusedSigmaPt = Points(fusedSigmaMM * meanPtPerMM)

            let fusedOrigin = l.ray.origin * wL + r.ray.origin * wR
            let fusedHit3D = hitL3D * wL + hitR3D * wR
            let fusedDist = Millimeters(max(1.0, simd_length(fusedHit3D - fusedOrigin)))
            let fusedAngularSigma = angularExtent(of: Millimeters(fusedSigmaMM), atDistance: fusedDist)
            let fusedRay = GazeRay(origin: fusedOrigin,
                                   direction: fusedHit3D - fusedOrigin,
                                   sigma: fusedAngularSigma)

            let por = PointOfRegard(displayID: display.displayID,
                                    pointsX: Points(Double(fusedGlobal.x)),
                                    pointsY: Points(Double(fusedGlobal.y)),
                                    millimetersX: Millimeters(fusedMM.x),
                                    millimetersY: Millimeters(fusedMM.y),
                                    sigma: fusedSigmaPt)

            return Result(pointOfRegard: por,
                          fusedRay: fusedRay,
                          isInsideBounds: inside,
                          leftWeight: wL,
                          rightWeight: wR,
                          disparity: disparity,
                          hasHighDisparity: highDisparity)
        }
    }

    /// Окклюзионные веса по повороту головы (yaw): при сильном повороте головы в сторону
    /// дальний от камеры глаз частично перекрывается переносицей.
    ///
    /// Конвенция `HeadPose.eulerAngles.yaw`:
    /// - при `yaw > 0` ось `+Z` головы смещается к `+X` камеры, правый глаз (`x < 0`) выдвигается
    ///   вперёд к камере, а левый (`x > 0`) уходит вдаль за переносицу;
    /// - при `yaw < 0` — наоборот.
    public static func yawVisibilityWeights(headYaw: Degrees?) -> (left: Double, right: Double) {
        guard let yaw = headYaw, yaw.isFinite else { return (1.0, 1.0) }
        let absYaw = abs(yaw.value)
        guard absYaw > 15.0 else { return (1.0, 1.0) }
        // Плавное затухание дальнего глаза от 1.0 на 15° до 0.25 на 45°.
        let attenuation = max(0.25, 1.0 - 0.75 * ((absYaw - 15.0) / 30.0))
        return yaw.value > 0 ? (left: attenuation, right: 1.0) : (left: 1.0, right: attenuation)
    }

    // MARK: - Внутренние хелперы

    private struct ResolvedEye {
        let ray: GazeRay
        let resolution: ScreenResolver.Resolution
        let spatialSigmaMM: Double
        let weight: Double
    }

    private func resolveWeighted(_ input: EyeInput?, resolver: ScreenResolver) -> ResolvedEye? {
        guard let eye = input, eye.isValid else { return nil }
        let vis = max(0.0, min(1.0, eye.visibilityWeight))
        guard vis > 1e-6 else { return nil }

        let openSpan = max(1e-6, fullOpenness - minimumOpenness)
        let opennessFactor = max(0.0, min(1.0, (eye.openness - minimumOpenness) / openSpan))
        guard opennessFactor > 1e-6 else { return nil }

        guard let res = resolver.resolve(eye.ray) else { return nil }

        let effSigma = max(eye.ray.sigma, minimumAngularSigma)
        let sigmaRad = effSigma.radians.value
        let spatialSigmaMM = max(1e-6, sigmaRad * res.rayDistance.value)
        let invVar = 1.0 / (spatialSigmaMM * spatialSigmaMM)
        let weight = invVar * opennessFactor * vis

        return ResolvedEye(ray: eye.ray,
                           resolution: res,
                           spatialSigmaMM: spatialSigmaMM,
                           weight: weight)
    }

    private func monocularResult(_ eye: ResolvedEye, isLeft: Bool) -> Result {
        singleDisplayResult(eye,
                            leftWeight: isLeft ? 1.0 : 0.0,
                            rightWeight: isLeft ? 0.0 : 1.0,
                            disparity: nil,
                            hasHighDisparity: false)
    }

    private func singleDisplayResult(_ eye: ResolvedEye,
                                     leftWeight: Double,
                                     rightWeight: Double,
                                     disparity: Degrees?,
                                     hasHighDisparity: Bool) -> Result {
        let display = eye.resolution.display
        let meanPtPerMM = 0.5 * (display.scale.pointsPerMillimeterX + display.scale.pointsPerMillimeterY)
        let sigmaPt = Points(eye.spatialSigmaMM * meanPtPerMM)
        let por = PointOfRegard(displayID: display.displayID,
                                pointsX: Points(Double(eye.resolution.globalPoint.x)),
                                pointsY: Points(Double(eye.resolution.globalPoint.y)),
                                millimetersX: Millimeters(eye.resolution.millimeters.x),
                                millimetersY: Millimeters(eye.resolution.millimeters.y),
                                sigma: sigmaPt)
        return Result(pointOfRegard: por,
                      fusedRay: eye.ray,
                      isInsideBounds: eye.resolution.isInsideBounds,
                      leftWeight: leftWeight,
                      rightWeight: rightWeight,
                      disparity: disparity,
                      hasHighDisparity: hasHighDisparity)
    }
}
