import Foundation
import simd
import FoveaCore

/// Соответствие «точка на плоской мишени ↔ пиксель кадра».
///
/// Мишень плоская, поэтому её точка задаётся двумя координатами в миллиметрах
/// (Z ≡ 0 в системе координат мишени).
public struct PlanarCorrespondence: Sendable, Equatable {
    /// Координаты на мишени, мм.
    public var target: SIMD2<Double>
    /// Координаты в кадре, пиксели.
    public var image: SIMD2<Double>

    public init(target: SIMD2<Double>, image: SIMD2<Double>) {
        self.target = target
        self.image = image
    }
}

/// Гомография плоскость → изображение.
public struct Homography: Sendable, Equatable {
    /// Матрица 3×3, нормированная так, что `h[2][2] == 1` (если это возможно).
    public var matrix: simd_double3x3

    public init(matrix: simd_double3x3) {
        self.matrix = matrix
    }

    public func apply(_ p: SIMD2<Double>) -> SIMD2<Double> {
        let v = matrix * SIMD3(p.x, p.y, 1)
        return SIMD2(v.x / v.z, v.y / v.z)
    }

    /// Оценка по методу DLT с нормализацией Хартли и последующим уточнением.
    ///
    /// Нормализация Хартли (сдвиг центроида в начало координат и масштаб до среднего
    /// расстояния √2) — не косметика: без неё матрица DLT обусловлена на порядки хуже,
    /// потому что в одной системе оказываются пиксели (~10³) и единицы (~10⁰), и решение
    /// заметно уезжает. Это классическая и самая частая ошибка в реализациях.
    public static func estimate(from correspondences: [PlanarCorrespondence],
                                refine: Bool = true) -> Homography? {
        guard correspondences.count >= 4 else { return nil }

        guard let targetNorm = Normalization(points: correspondences.map(\.target)),
              let imageNorm = Normalization(points: correspondences.map(\.image))
        else { return nil }

        var a = Matrix(rows: 2 * correspondences.count, columns: 9)
        for (index, c) in correspondences.enumerated() {
            let t = targetNorm.apply(c.target)
            let i = imageNorm.apply(c.image)
            let row = 2 * index

            a[row, 0] = -t.x; a[row, 1] = -t.y; a[row, 2] = -1
            a[row, 6] = i.x * t.x; a[row, 7] = i.x * t.y; a[row, 8] = i.x

            a[row + 1, 3] = -t.x; a[row + 1, 4] = -t.y; a[row + 1, 5] = -1
            a[row + 1, 6] = i.y * t.x; a[row + 1, 7] = i.y * t.y; a[row + 1, 8] = i.y
        }

        let h = SymmetricEigen.nullSpaceVector(of: a)
        let normalized = simd_double3x3(rows: [SIMD3(h[0], h[1], h[2]),
                                               SIMD3(h[3], h[4], h[5]),
                                               SIMD3(h[6], h[7], h[8])])

        // Возврат из нормализованных координат: H = T_image⁻¹ · Ĥ · T_target
        var matrix = imageNorm.inverseMatrix * normalized * targetNorm.matrix
        guard abs(matrix[2][2]) > 1e-15 else { return nil }
        matrix = matrix * (1 / matrix[2][2])

        var result = Homography(matrix: matrix)
        if refine { result = result.refined(with: correspondences) ?? result }
        return result
    }

    /// Нелинейное уточнение по геометрической ошибке репроекции.
    ///
    /// DLT минимизирует алгебраическую невязку, которая не имеет физического смысла.
    /// Уточнение по реальной ошибке в пикселях обычно снижает RMS в полтора-два раза
    /// и, что важнее, делает оценку несмещённой.
    public func refined(with correspondences: [PlanarCorrespondence]) -> Homography? {
        let optimizer = LevenbergMarquardt()
        // Параметризация восемью числами: h22 фиксирован единицей, что снимает
        // масштабную вырожденность гомографии.
        let initial = [matrix[0][0], matrix[1][0], matrix[2][0],
                       matrix[0][1], matrix[1][1], matrix[2][1],
                       matrix[0][2], matrix[1][2]]

        func build(_ p: [Double]) -> simd_double3x3 {
            simd_double3x3(rows: [SIMD3(p[0], p[1], p[2]),
                                  SIMD3(p[3], p[4], p[5]),
                                  SIMD3(p[6], p[7], 1)])
        }

        let report = optimizer.minimize(
            initial: initial,
            residualCount: 2 * correspondences.count,
            residuals: { p in
                let h = Homography(matrix: build(p))
                var out = [Double](repeating: 0, count: 2 * correspondences.count)
                for (index, c) in correspondences.enumerated() {
                    let projected = h.apply(c.target)
                    out[2 * index] = projected.x - c.image.x
                    out[2 * index + 1] = projected.y - c.image.y
                }
                return out
            })

        guard report.finalCost.isFinite else { return nil }
        return Homography(matrix: build(report.parameters))
    }

    /// RMS ошибки репроекции в пикселях.
    public func reprojectionRMS(_ correspondences: [PlanarCorrespondence]) -> Double {
        guard !correspondences.isEmpty else { return .nan }
        var sum = 0.0
        for c in correspondences {
            let d = apply(c.target) - c.image
            sum += simd_length_squared(d)
        }
        return (sum / Double(correspondences.count)).squareRoot()
    }
}

/// Нормализация Хартли: центроид в начало координат, среднее расстояние до него √2.
struct Normalization {
    let matrix: simd_double3x3
    let inverseMatrix: simd_double3x3

    init?(points: [SIMD2<Double>]) {
        guard !points.isEmpty else { return nil }
        let n = Double(points.count)
        let centroid = points.reduce(SIMD2<Double>.zero, +) / n
        let meanDistance = points.reduce(0.0) { $0 + simd_length($1 - centroid) } / n
        guard meanDistance > 1e-12 else { return nil }

        let scale = 2.0.squareRoot() / meanDistance
        matrix = simd_double3x3(rows: [SIMD3(scale, 0, -scale * centroid.x),
                                       SIMD3(0, scale, -scale * centroid.y),
                                       SIMD3(0, 0, 1)])
        inverseMatrix = simd_double3x3(rows: [SIMD3(1 / scale, 0, centroid.x),
                                              SIMD3(0, 1 / scale, centroid.y),
                                              SIMD3(0, 0, 1)])
    }

    func apply(_ p: SIMD2<Double>) -> SIMD2<Double> {
        let v = matrix * SIMD3(p.x, p.y, 1)
        return SIMD2(v.x, v.y)
    }
}
