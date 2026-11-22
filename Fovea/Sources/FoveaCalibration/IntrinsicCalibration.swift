import Foundation
import simd
import FoveaCore
import FoveaGeometry

/// Один ракурс плоской мишени.
public struct CalibrationView: Sendable {
    public var correspondences: [PlanarCorrespondence]

    public init(correspondences: [PlanarCorrespondence]) {
        self.correspondences = correspondences
    }
}

/// Поза мишени относительно камеры: поворот в виде вектора Родрига и перенос в мм.
public struct TargetPose: Sendable, Equatable {
    public var rotationVector: SIMD3<Double>
    public var translation: SIMD3<Double>

    public init(rotationVector: SIMD3<Double>, translation: SIMD3<Double>) {
        self.rotationVector = rotationVector
        self.translation = translation
    }

    public var rotationMatrix: simd_double3x3 { Rodrigues.matrix(from: rotationVector) }
}

/// Результат калибровки интринсик.
public struct IntrinsicCalibrationResult: Sendable {
    public let intrinsics: CameraIntrinsics
    public let poses: [TargetPose]
    /// RMS ошибки репроекции по всем точкам всех ракурсов, пиксели.
    public let reprojectionRMS: Double
    /// Максимальная ошибка репроекции — ловит одиночные промахи детектора.
    public let maximumError: Double
    /// Медиана RMS по ракурсам: сильный разброс означает, что один ракурс испорчен.
    public let perViewRMS: [Double]
    public let converged: Bool

    /// Критерий приёмки из docs/CALIBRATION.md: RMS < 0.35 px.
    public var isAcceptable: Bool { reprojectionRMS < 0.35 && converged }
}

public enum CalibrationError: Error, CustomStringConvertible {
    case notEnoughViews(have: Int, need: Int)
    case degenerateView(index: Int)
    case singularIntrinsics

    public var description: String {
        switch self {
        case .notEnoughViews(let have, let need):
            return "Недостаточно ракурсов: \(have), нужно минимум \(need)"
        case .degenerateView(let index):
            return "Вырожденный ракурс №\(index): гомография не восстанавливается"
        case .singularIntrinsics:
            return "Замкнутое решение для интринсик вырождено — ракурсы слишком похожи"
        }
    }
}

/// Калибровка камеры по плоской мишени (метод Чжана).
///
/// Три шага: гомографии по ракурсам → замкнутое решение для `K` из ограничений на
/// абсолютную конику → нелинейное уточнение всего вместе (`K`, дисторсия, все позы)
/// по реальной ошибке репроекции.
///
/// Метод обязателен, потому что macOS не предоставляет ни матрицу камеры, ни поле зрения
/// (docs/HARDWARE_FINDINGS.md §3): без собственной калибровки метрическая геометрия
/// взгляда невозможна в принципе.
public enum IntrinsicCalibration {

    /// Минимум ракурсов. Теоретически хватает трёх (каждый даёт два уравнения на пять
    /// неизвестных `K`), но на реальных данных ниже 8–10 оценка неустойчива, а
    /// дисторсия не отделяется от фокусного расстояния.
    public static let minimumViews = 3
    public static let recommendedViews = 12

    public static func calibrate(views: [CalibrationView],
                                 imageWidth: Int,
                                 imageHeight: Int,
                                 estimateDistortion: Bool = true,
                                 loss: RobustLoss = .huber(delta: 2.0)) throws -> IntrinsicCalibrationResult {

        guard views.count >= minimumViews else {
            throw CalibrationError.notEnoughViews(have: views.count, need: minimumViews)
        }

        // Шаг 1. Гомографии.
        var homographies: [Homography] = []
        for (index, view) in views.enumerated() {
            guard let h = Homography.estimate(from: view.correspondences) else {
                throw CalibrationError.degenerateView(index: index)
            }
            homographies.append(h)
        }

        // Шаг 2. Замкнутое решение для K.
        let initialK = try closedFormIntrinsics(homographies: homographies,
                                                width: imageWidth, height: imageHeight)

        // Шаг 3. Начальные позы из гомографий.
        var poses = homographies.map { pose(from: $0, intrinsics: initialK) }

        // Шаг 4. Совместное нелинейное уточнение.
        let distortionCount = estimateDistortion ? 5 : 0
        var parameters: [Double] = [initialK.fx, initialK.fy, initialK.cx, initialK.cy]
        parameters.append(contentsOf: [Double](repeating: 0, count: distortionCount))
        for p in poses {
            parameters.append(contentsOf: [p.rotationVector.x, p.rotationVector.y, p.rotationVector.z,
                                           p.translation.x, p.translation.y, p.translation.z])
        }

        let residualCount = 2 * views.reduce(0) { $0 + $1.correspondences.count }
        var options = LevenbergMarquardt.Options()
        options.loss = loss
        options.maxIterations = 200

        func unpack(_ p: [Double]) -> (CameraIntrinsics, [TargetPose]) {
            var k = CameraIntrinsics(fx: p[0], fy: p[1], cx: p[2], cy: p[3],
                                     imageWidth: imageWidth, imageHeight: imageHeight,
                                     provenance: .calibrated)
            if estimateDistortion {
                k.distortion = SIMD5(p[4], p[5], p[6], p[7], p[8])
            }
            let base = 4 + distortionCount
            var out: [TargetPose] = []
            out.reserveCapacity(views.count)
            for i in 0..<views.count {
                let o = base + 6 * i
                out.append(TargetPose(rotationVector: SIMD3(p[o], p[o + 1], p[o + 2]),
                                      translation: SIMD3(p[o + 3], p[o + 4], p[o + 5])))
            }
            return (k, out)
        }

        let report = LevenbergMarquardt(options: options).minimize(
            initial: parameters,
            residualCount: residualCount,
            residuals: { p in
                let (k, viewPoses) = unpack(p)
                var out = [Double](repeating: 0, count: residualCount)
                var cursor = 0
                for (viewIndex, view) in views.enumerated() {
                    let r = viewPoses[viewIndex].rotationMatrix
                    let t = viewPoses[viewIndex].translation
                    for c in view.correspondences {
                        let inCamera = r * SIMD3(c.target.x, c.target.y, 0) + t
                        if let projected = k.project(inCamera) {
                            out[cursor] = projected.x - c.image.x
                            out[cursor + 1] = projected.y - c.image.y
                        } else {
                            // Точка ушла за камеру: большая, но конечная невязка —
                            // бесконечность сломала бы шаг LM.
                            out[cursor] = 1e4
                            out[cursor + 1] = 1e4
                        }
                        cursor += 2
                    }
                }
                return out
            })

        let (finalK, finalPoses) = unpack(report.parameters)
        poses = finalPoses

        // Итоговые метрики считаем квадратичной потерей, без робастных весов:
        // пользователю показывается честная ошибка, а не та, в которой выбросы
        // приглушены.
        var squaredSum = 0.0
        var maximum = 0.0
        var pointCount = 0
        var perView: [Double] = []
        for (viewIndex, view) in views.enumerated() {
            let r = poses[viewIndex].rotationMatrix
            let t = poses[viewIndex].translation
            var viewSquared = 0.0
            for c in view.correspondences {
                let inCamera = r * SIMD3(c.target.x, c.target.y, 0) + t
                guard let projected = finalK.project(inCamera) else { continue }
                let error = simd_length(projected - c.image)
                viewSquared += error * error
                maximum = max(maximum, error)
            }
            squaredSum += viewSquared
            pointCount += view.correspondences.count
            perView.append((viewSquared / Double(view.correspondences.count)).squareRoot())
        }

        var calibrated = finalK
        let rms = (squaredSum / Double(pointCount)).squareRoot()
        calibrated.reprojectionRMS = rms

        return IntrinsicCalibrationResult(intrinsics: calibrated,
                                          poses: poses,
                                          reprojectionRMS: rms,
                                          maximumError: maximum,
                                          perViewRMS: perView,
                                          converged: report.converged)
    }

    // MARK: - Замкнутое решение

    /// Ограничения Чжана на образ абсолютной коники.
    ///
    /// Для каждой гомографии `H = [h₁ h₂ h₃]` ортонормированность столбцов поворота даёт
    /// два уравнения на симметричную `B = K⁻ᵀK⁻¹`:
    ///   `h₁ᵀ B h₂ = 0` и `h₁ᵀ B h₁ = h₂ᵀ B h₂`.
    /// Шесть неизвестных `B` находятся как нуль-пространство собранной системы.
    static func closedFormIntrinsics(homographies: [Homography],
                                     width: Int, height: Int) throws -> CameraIntrinsics {

        func constraint(_ h: simd_double3x3, _ i: Int, _ j: Int) -> [Double] {
            let hi = h.columns(i), hj = h.columns(j)
            return [hi.x * hj.x,
                    hi.x * hj.y + hi.y * hj.x,
                    hi.y * hj.y,
                    hi.z * hj.x + hi.x * hj.z,
                    hi.z * hj.y + hi.y * hj.z,
                    hi.z * hj.z]
        }

        var v = Matrix(rows: 2 * homographies.count, columns: 6)
        for (index, homography) in homographies.enumerated() {
            let h = homography.matrix
            let v12 = constraint(h, 0, 1)
            let v11 = constraint(h, 0, 0)
            let v22 = constraint(h, 1, 1)
            for k in 0..<6 {
                v[2 * index, k] = v12[k]
                v[2 * index + 1, k] = v11[k] - v22[k]
            }
        }

        let b = SymmetricEigen.nullSpaceVector(of: v)
        // b = [B11, B12, B22, B13, B23, B33]
        let b11 = b[0], b12 = b[1], b22 = b[2], b13 = b[3], b23 = b[4], b33 = b[5]

        let denominator = b11 * b22 - b12 * b12
        guard abs(denominator) > 1e-18 else { throw CalibrationError.singularIntrinsics }

        let cy = (b12 * b13 - b11 * b23) / denominator
        let lambda = b33 - (b13 * b13 + cy * (b12 * b13 - b11 * b23)) / b11
        guard lambda / b11 > 0 else { throw CalibrationError.singularIntrinsics }

        let fx = (lambda / b11).squareRoot()
        let fySquared = lambda * b11 / denominator
        guard fySquared > 0 else { throw CalibrationError.singularIntrinsics }
        let fy = fySquared.squareRoot()
        // Перекос (skew) считаем нулевым: у всех современных сенсоров он неотличим
        // от нуля, а его оценка только ухудшает обусловленность задачи.
        let cx = -b13 * fx * fx / lambda

        guard fx.isFinite, fy.isFinite, cx.isFinite, cy.isFinite, fx > 0, fy > 0 else {
            throw CalibrationError.singularIntrinsics
        }

        return CameraIntrinsics(fx: fx, fy: fy, cx: cx, cy: cy,
                                imageWidth: width, imageHeight: height,
                                provenance: .calibrated)
    }

    /// Поза мишени из гомографии и известных интринсик.
    static func pose(from homography: Homography, intrinsics: CameraIntrinsics) -> TargetPose {
        let inverseK = intrinsics.matrix.inverse
        let h = homography.matrix
        let h1 = inverseK * h.columns(0)
        let h2 = inverseK * h.columns(1)
        let h3 = inverseK * h.columns(2)

        // Масштаб восстанавливается из условия единичной длины столбцов поворота.
        // Берём среднее геометрическое по двум столбцам — устойчивее, чем по одному.
        let scale = 1 / ((simd_length(h1) * simd_length(h2)).squareRoot())
        var r1 = h1 * scale
        var r2 = h2 * scale
        let t = h3 * scale

        // Ортонормализация Грама–Шмидта: из-за шума r1 и r2 не строго ортогональны,
        // а неортогональная «матрица поворота» ломает и позу, и последующий LM.
        r1 = simd_normalize(r1)
        r2 = simd_normalize(r2 - r1 * simd_dot(r1, r2))
        let r3 = simd_cross(r1, r2)
        var rotation = simd_double3x3(r1, r2, r3)

        // Мишень должна быть перед камерой.
        var translation = t
        if translation.z < 0 {
            rotation = simd_double3x3(-r1, -r2, r3)
            translation = -translation
        }

        return TargetPose(rotationVector: Rodrigues.vector(from: rotation), translation: translation)
    }
}

/// Преобразование «вектор поворота ↔ матрица поворота».
///
/// Вектор Родрига используется как параметризация в оптимизации: три числа без
/// связей, в отличие от кватерниона (нужна нормировка) и матрицы (девять чисел
/// с шестью связями).
public enum Rodrigues {

    public static func matrix(from vector: SIMD3<Double>) -> simd_double3x3 {
        let theta = simd_length(vector)
        guard theta > 1e-12 else { return matrix_identity_double3x3 }
        let axis = vector / theta
        let c = cos(theta), s = sin(theta)
        let k = simd_double3x3(rows: [SIMD3(0, -axis.z, axis.y),
                                      SIMD3(axis.z, 0, -axis.x),
                                      SIMD3(-axis.y, axis.x, 0)])
        return matrix_identity_double3x3 + k * s + (k * k) * (1 - c)
    }

    public static func vector(from matrix: simd_double3x3) -> SIMD3<Double> {
        let trace = matrix[0][0] + matrix[1][1] + matrix[2][2]
        let cosTheta = ((trace - 1) / 2).clampedToUnitRange
        let theta = acos(cosTheta)
        guard theta > 1e-12 else { return .zero }

        // Вблизи π формула через синус вырождается: sin(θ) → 0. Там угол извлекается
        // из диагонали. Для нас это край рабочего диапазона, но выбросы трекинга
        // туда попадают, и NaN оттуда расходится по всему пайплайну.
        if abs(.pi - theta) < 1e-6 {
            let d = SIMD3((matrix[0][0] + 1) / 2, (matrix[1][1] + 1) / 2, (matrix[2][2] + 1) / 2)
            var axis = SIMD3(max(d.x, 0).squareRoot(), max(d.y, 0).squareRoot(), max(d.z, 0).squareRoot())
            if matrix[1][0] < 0 { axis.y = -axis.y }
            if matrix[2][0] < 0 { axis.z = -axis.z }
            return simd_normalize(axis) * theta
        }

        let s = sin(theta)
        let axis = SIMD3((matrix[1][2] - matrix[2][1]) / (2 * s),
                         (matrix[2][0] - matrix[0][2]) / (2 * s),
                         (matrix[0][1] - matrix[1][0]) / (2 * s))
        return axis * theta
    }
}

extension simd_double3x3 {
    /// Столбец по индексу — в simd это и есть `self[i]`, но явное имя убирает
    /// самый частый источник путаницы «строка или столбец».
    func columns(_ index: Int) -> SIMD3<Double> { self[index] }
}

extension Double {
    var clampedToUnitRange: Double { Swift.max(-1, Swift.min(1, self)) }
}
