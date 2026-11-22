import Foundation
import simd
import FoveaCore

/// Модель камеры: pinhole + радиально-тангенциальная дисторсия (Brown–Conrady).
///
/// macOS не предоставляет ни матрицу камеры, ни поле зрения, ни аттачмент интринсик на
/// кадрах (проверено, см. docs/HARDWARE_FINDINGS.md §3), поэтому эти параметры — всегда
/// результат нашей калибровки либо явно помеченный априор.
public struct CameraIntrinsics: Codable, Sendable, Equatable {
    public var fx: Double
    public var fy: Double
    public var cx: Double
    public var cy: Double
    /// (k1, k2, p1, p2, k3)
    public var distortion: SIMD5<Double>
    /// Размер кадра, для которого справедливы параметры.
    public var imageWidth: Int
    public var imageHeight: Int
    /// Откуда взяты параметры — это определяет, можно ли доверять метрике.
    public var provenance: Provenance
    /// RMS ошибки репроекции при калибровке, пиксели. `nil` для априора.
    public var reprojectionRMS: Double?

    public enum Provenance: String, Codable, Sendable {
        /// Априор из предполагаемого поля зрения. Метрическая точность не гарантируется.
        case fieldOfViewPrior
        /// Результат калибровки ChArUco.
        case calibrated
    }

    public init(fx: Double, fy: Double, cx: Double, cy: Double,
                distortion: SIMD5<Double> = .zero,
                imageWidth: Int, imageHeight: Int,
                provenance: Provenance, reprojectionRMS: Double? = nil) {
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.distortion = distortion
        self.imageWidth = imageWidth
        self.imageHeight = imageHeight
        self.provenance = provenance
        self.reprojectionRMS = reprojectionRMS
    }

    /// Априор по горизонтальному полю зрения. Используется до калибровки; профиль,
    /// построенный на нём, обязан помечаться в UI как неоткалиброванный.
    ///
    /// Для встроенной камеры MacBook Pro горизонтальное FOV ≈ 74°.
    public static func prior(horizontalFieldOfView fov: Degrees, width: Int, height: Int) -> CameraIntrinsics {
        let f = Double(width) / (2 * tan(fov.radians.value / 2))
        return CameraIntrinsics(fx: f, fy: f,
                                cx: Double(width) / 2, cy: Double(height) / 2,
                                imageWidth: width, imageHeight: height,
                                provenance: .fieldOfViewPrior)
    }

    public var matrix: simd_double3x3 {
        simd_double3x3(SIMD3(fx, 0, 0), SIMD3(0, fy, 0), SIMD3(cx, cy, 1))
    }

    public var horizontalFieldOfView: Degrees {
        Radians(2 * atan(Double(imageWidth) / (2 * fx))).degrees
    }

    public var verticalFieldOfView: Degrees {
        Radians(2 * atan(Double(imageHeight) / (2 * fy))).degrees
    }

    /// Пересчёт под другое разрешение того же сенсора с тем же кропом.
    /// Обязателен при смене формата захвата — иначе вся метрика уезжает на множитель.
    public func scaled(toWidth w: Int, height h: Int) -> CameraIntrinsics {
        let sx = Double(w) / Double(imageWidth)
        let sy = Double(h) / Double(imageHeight)
        var out = self
        out.fx = fx * sx; out.fy = fy * sy
        out.cx = cx * sx; out.cy = cy * sy
        out.imageWidth = w; out.imageHeight = h
        return out
    }

    // MARK: - Проекция

    /// Проекция 3D-точки в CCS (мм) в пиксели, с учётом дисторсии.
    public func project(_ p: SIMD3<Double>) -> SIMD2<Double>? {
        guard p.z > 1e-9 else { return nil }
        let n = SIMD2(p.x / p.z, p.y / p.z)
        let d = distort(n)
        return SIMD2(fx * d.x + cx, fy * d.y + cy)
    }

    /// Обратная операция: пиксель → единичный луч в CCS (с устранением дисторсии).
    public func unproject(_ pixel: SIMD2<Double>) -> SIMD3<Double> {
        let n = SIMD2((pixel.x - cx) / fx, (pixel.y - cy) / fy)
        let u = undistort(n)
        return simd_normalize(SIMD3(u.x, u.y, 1))
    }

    // MARK: - Дисторсия

    /// Прямая модель дисторсии в нормализованных координатах.
    public func distort(_ n: SIMD2<Double>) -> SIMD2<Double> {
        let k1 = distortion[0], k2 = distortion[1]
        let p1 = distortion[2], p2 = distortion[3], k3 = distortion[4]
        let x = n.x, y = n.y
        let r2 = x * x + y * y
        let radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        let dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        let dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        return SIMD2(x * radial + dx, y * radial + dy)
    }

    /// Якобиан прямой модели дисторсии. Нужен для обращения методом Ньютона.
    ///
    /// Матрица симметрична: перекрёстные производные тангенциальной части совпадают.
    func distortionJacobian(_ n: SIMD2<Double>) -> simd_double2x2 {
        let k1 = distortion[0], k2 = distortion[1]
        let p1 = distortion[2], p2 = distortion[3], k3 = distortion[4]
        let x = n.x, y = n.y
        let r2 = x * x + y * y
        let radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        // Производная радиального множителя по r².
        let g = k1 + 2 * k2 * r2 + 3 * k3 * r2 * r2

        let dudx = radial + 2 * x * x * g + 2 * p1 * y + 6 * p2 * x
        let dvdy = radial + 2 * y * y * g + 6 * p1 * y + 2 * p2 * x
        let cross = 2 * x * y * g + 2 * p1 * x + 2 * p2 * y

        return simd_double2x2(SIMD2(dudx, cross), SIMD2(cross, dvdy))
    }

    /// Обратная модель дисторсии. Аналитической обратной у Brown–Conrady нет, поэтому
    /// решаем `distort(x) = d` численно.
    ///
    /// Здесь именно **метод Ньютона**, а не популярная простая итерация
    /// `x ← x − (distort(x) − d)`: последняя опирается на то, что якобиан близок к
    /// единичному, и на краях кадра при заметной дисторсии не сходится — остаточная
    /// ошибка достигает 2·10⁻⁴ в нормализованных координатах (≈0.3 px). Это в точности
    /// те области кадра, куда попадает лицо при смещении головы вбок, то есть ошибка
    /// пришлась бы на самый нагруженный сценарий. Ньютон с аналитическим якобианом
    /// сходится квадратично и даёт машинную точность за 3–4 итерации.
    ///
    /// `tolerance` — квадрат нормы невязки **в нормализованных координатах**, не в пикселях.
    /// Значение по умолчанию соответствует ~10⁻¹² нормализованных единиц, то есть ~10⁻⁹ px
    /// при типичном `fx ≈ 1200`. Задавать его «по-пиксельному» (1e-14) — ошибка: выход из
    /// цикла случится на 1.2·10⁻⁴ px, что уже заметно на краю кадра.
    public func undistort(_ d: SIMD2<Double>, iterations: Int = 10, tolerance: Double = 1e-24) -> SIMD2<Double> {
        if distortion == .zero { return d }
        var x = d
        for _ in 0..<iterations {
            let residual = distort(x) - d
            if simd_length_squared(residual) < tolerance { break }
            let jacobian = distortionJacobian(x)
            let determinant = jacobian.determinant
            // Вырожденный якобиан означает выход за область обратимости модели
            // (за «складку» дисторсии). Дальше итерировать бессмысленно.
            guard abs(determinant) > 1e-12 else { break }
            x -= jacobian.inverse * residual
        }
        return x
    }

    /// Устранение дисторсии для пикселя. Применяется к лендмаркам, а не к изображению:
    /// дешевле и точнее (нет интерполяции).
    public func undistortPixel(_ pixel: SIMD2<Double>) -> SIMD2<Double> {
        let n = SIMD2((pixel.x - cx) / fx, (pixel.y - cy) / fy)
        let u = undistort(n)
        return SIMD2(fx * u.x + cx, fy * u.y + cy)
    }

    /// Оценка дистанции до объекта известного метрического размера.
    /// Основной способ получить метрический масштаб без датчика глубины —
    /// применяется к горизонтальному диаметру радужки (docs/GEOMETRY.md §4).
    public func distance(knownSize: Millimeters, apparentSize: Pixels) -> Millimeters? {
        guard apparentSize.value > 1e-6 else { return nil }
        return Millimeters(fx * knownSize.value / apparentSize.value)
    }
}

/// SIMD5 в стандартной библиотеке нет — минимальная обёртка для коэффициентов дисторсии.
public struct SIMD5<Scalar: Codable & Sendable & Hashable & AdditiveArithmetic>: Codable, Sendable, Hashable {
    public var values: [Scalar]

    public init(_ a: Scalar, _ b: Scalar, _ c: Scalar, _ d: Scalar, _ e: Scalar) {
        values = [a, b, c, d, e]
    }

    public subscript(i: Int) -> Scalar { get { values[i] } set { values[i] = newValue } }
    public static var zero: SIMD5<Scalar> { SIMD5(.zero, .zero, .zero, .zero, .zero) }
}
