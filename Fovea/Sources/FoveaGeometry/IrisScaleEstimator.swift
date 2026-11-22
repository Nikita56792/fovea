import Foundation
import simd
import FoveaCore

// MARK: - Подгонка эллипса лимба радужки

/// Подогнанный эллипс лимба радужки в раздисторсированных пикселях кадра.
///
/// При повороте головы или глаза круглый лимб (Ø ≈ 11.7 мм) проецируется в эллипс,
/// у которого **большая ось** (`majorDiameter = 2 · majorRadius`) остаётся инвариантной
/// к ракурсному сжатию (foreshortening), а малая ось сжимается пропорционально `cos φ`.
public struct IrisEllipse: Sendable, Equatable {
    public let center: SIMD2<Double>
    /// Большая полуось `a`, пиксели.
    public let majorRadius: Pixels
    /// Малая полуось `b`, пиксели (`b <= a`).
    public let minorRadius: Pixels
    /// Угол наклона большой оси в плоскости кадра, радианы `(-π/2, π/2]`.
    public let orientation: Radians
    /// Доля точек лимба, попавших в инлайеры.
    public let inlierRatio: Double
    /// RMS геометрической (Sampson) невязки точек до контура эллипса, пиксели.
    public let fitResidualRMS: Pixels

    /// Большой диаметр эллипса (`2a`) — инвариантная к ракурсу оценка видимого диаметра радужки.
    public var majorDiameter: Pixels { Pixels(2.0 * majorRadius.value) }

    /// Коэффициент ракурсного сжатия `b / a ∈ (0, 1]`. Низкое значение (< 0.6) сигнализирует
    /// о сильном повороте глаза/головы и повышенной неопределённости.
    public var aspectRatio: Double {
        majorRadius.value > 1e-9 ? minorRadius.value / majorRadius.value : 0.0
    }

    public init(center: SIMD2<Double>,
                majorRadius: Pixels,
                minorRadius: Pixels,
                orientation: Radians,
                inlierRatio: Double = 1.0,
                fitResidualRMS: Pixels = Pixels(0)) {
        self.center = center
        self.majorRadius = majorRadius
        self.minorRadius = minorRadius
        self.orientation = orientation
        self.inlierRatio = inlierRatio
        self.fitResidualRMS = fitResidualRMS
    }

    /// Подгонка эллипса по 5 точкам MediaPipe: центр (`468`/`473`) и 4 точки лимба
    /// `[right/medial, top, left/lateral, bottom]`.
    ///
    /// Использует точное разложение матрицы сопряжённых полудиаметров `M = v_h v_hᵀ + v_v v_vᵀ`:
    /// собственные значения `M` строго равны `(a², b²)` при любом крене головы и любом
    /// 3D-ракурсном сжатии. Если верхнее веко перекрыло верхнюю точку лимба (её радиус
    /// аномально меньше нижней/горизонтальной хорды), вертикальный полудиаметр берётся
    /// по неперекрытой нижней дуге.
    public static func fitMediaPipe(center: SIMD2<Double>,
                                    limbPoints: [SIMD2<Double>]) -> IrisEllipse? {
        guard limbPoints.count == 4, center.x.isFinite, center.y.isFinite else { return nil }
        for p in limbPoints where !p.x.isFinite || !p.y.isFinite { return nil }

        // Порядок точек MediaPipe: [0] +x, [1] -y (верх), [2] -x, [3] +y (низ).
        let d0 = limbPoints[0] - center
        let d1 = limbPoints[1] - center
        let d2 = limbPoints[2] - center
        let d3 = limbPoints[3] - center

        let r0 = simd_length(d0), r1 = simd_length(d1)
        let r2 = simd_length(d2), r3 = simd_length(d3)
        guard max(r0, r1, r2, r3) > 0.5 else { return nil }

        // Горизонтальный полудиаметр (наименее подвержен перекрытию веками).
        let vh = 0.5 * (d0 - d2)
        let rh = simd_length(vh)
        guard rh > 0.5 else { return nil }

        // Детектируем перекрытие верхнего века: верхняя точка заметно прижата к центру
        // относительно нижней (или наоборот).
        var vv: SIMD2<Double>
        var inliers = 4
        if r1 < 0.72 * r3 && r3 >= 0.45 * rh {
            vv = d3
            inliers = 3
        } else if r3 < 0.72 * r1 && r1 >= 0.45 * rh {
            vv = -d1
            inliers = 3
        } else {
            vv = 0.5 * (d3 - d1)
        }

        // Собственные значения 2×2 симметричной матрицы M = vh vhᵀ + vv vvᵀ дают (a², b²).
        let m00 = vh.x * vh.x + vv.x * vv.x
        let m01 = vh.x * vh.y + vv.x * vv.y
        let m11 = vh.y * vh.y + vv.y * vv.y
        let trace = m00 + m11
        let diff = m00 - m11
        let disc = (diff * diff + 4.0 * m01 * m01).squareRoot()
        let lam1 = max(0.0, 0.5 * (trace + disc))
        let lam2 = max(0.0, 0.5 * (trace - disc))

        let a = lam1.squareRoot()
        let b = max(lam2.squareRoot(), 0.25 * a)
        guard a.isFinite, a > 0.5 else { return nil }

        let angle = 0.5 * atan2(2.0 * m01, diff)

        // Уточняем центр как середину противоположных точек (если веко не срезало вертикаль).
        let horizCenter = 0.5 * (limbPoints[0] + limbPoints[2])
        let refinedCenter = (inliers == 4)
            ? 0.5 * (horizCenter + 0.5 * (limbPoints[1] + limbPoints[3]))
            : 0.5 * (center + horizCenter)

        let residuals = limbPoints.map { algebraicDistance(point: $0, center: refinedCenter, a: a, b: b, angle: angle) }
        let rms = (residuals.reduce(0.0) { $0 + $1 * $1 } / Double(residuals.count)).squareRoot()

        return IrisEllipse(center: refinedCenter,
                           majorRadius: Pixels(a),
                           minorRadius: Pixels(b),
                           orientation: Radians(angle),
                           inlierRatio: Double(inliers) / 4.0,
                           fitResidualRMS: Pixels(rms))
    }

    /// Универсальная робастная подгонка эллипса по произвольному набору точек лимба (N ≥ 3).
    ///
    /// - Для `N == 4` с `centerHint` использует `fitMediaPipe`.
    /// - Для `N ≥ 5` применяет детерминированный RANSAC по 5-точечным подмножествам +
    ///   IRLS с потерей Хьюбера (отсекает выбросы век и бликов роговицы).
    /// - При вырожденной короткой дуге (когда общий коник превращается в гиперболу)
    ///   аккуратно откатывается к робастной окружности.
    public static func fit(limbPoints: [SIMD2<Double>],
                           centerHint: SIMD2<Double>? = nil,
                           huberDelta: Pixels = Pixels(1.0),
                           inlierThreshold: Pixels = Pixels(1.5)) -> IrisEllipse? {
        let valid = limbPoints.filter { $0.x.isFinite && $0.y.isFinite }
        let n = valid.count
        guard n >= 3 else { return nil }

        if n == 4 {
            let c = centerHint ?? (valid.reduce(.zero, +) / 4.0)
            return fitMediaPipe(center: c, limbPoints: valid)
        }
        if n == 3 {
            return fitCircle(points: valid)
        }

        // N >= 5: RANSAC + Huber IRLS по нормированным координатам.
        let huber = max(0.25, huberDelta.value)
        let thresh = max(0.5, inlierThreshold.value)

        var bestEllipse: IrisEllipse?
        var bestScore = Double.infinity

        // Кандидат №1: подгонка по всем точкам сразу.
        if let full = fitConicIRLS(points: valid, huberDelta: huber, inlierThreshold: thresh) {
            bestEllipse = full
            bestScore = msacScore(points: valid, ellipse: full, threshold: thresh)
        }

        // Кандидаты RANSAC (детерминированные 5-точечные выборки — воспроизводимо в тестах).
        // Оцениваем гипотезы по MSAC (усечённая квадратичная потеря): дальние выбросы дают
        // постоянный штраф и не перетягивают гипотезу к себе, в отличие от линейного хвоста Huber.
        if n >= 6 {
            let subsets = deterministicSubsets(count: n, sampleSize: 5, maxSubsets: 60)
            for subset in subsets {
                let sample = subset.map { valid[$0] }
                guard let candidate = fitConicExact(points: sample, weights: [Double](repeating: 1, count: 5)),
                      isPlausibleIris(candidate, relativeTo: valid) else { continue }
                let score = msacScore(points: valid, ellipse: candidate, threshold: thresh)
                if score < bestScore {
                    bestScore = score
                    bestEllipse = candidate
                }
            }
        }

        // Уточняем лучшую гипотезу Huber IRLS по её инлайерам.
        if let best = bestEllipse {
            let inliers = valid.filter {
                algebraicDistance(point: $0,
                                  center: best.center,
                                  a: best.majorRadius.value,
                                  b: best.minorRadius.value,
                                  angle: best.orientation.value) <= thresh
            }
            if inliers.count >= 5,
               let refined = fitConicIRLS(points: inliers, huberDelta: huber, inlierThreshold: thresh),
               isPlausibleIris(refined, relativeTo: valid) {
                return recomputeMetrics(refined, against: valid, inlierThreshold: thresh)
            }
            return recomputeMetrics(best, against: valid, inlierThreshold: thresh)
        }

        // Фоллбэк: робастная окружность (если дуга слишком коротка для 5-параметрического эллипса).
        return fitCircle(points: valid, centerHint: centerHint, inlierThreshold: thresh)
    }

    // MARK: - Внутренняя геометрия эллипса

    /// Приближённое геометрическое (радиальное) расстояние точки до контура эллипса в пикселях.
    static func algebraicDistance(point: SIMD2<Double>,
                                  center: SIMD2<Double>,
                                  a: Double,
                                  b: Double,
                                  angle: Double) -> Double {
        let d = point - center
        let c = cos(angle), s = sin(angle)
        let u = d.x * c + d.y * s
        let v = -d.x * s + d.y * c
        let normR = ((u * u) / (a * a) + (v * v) / (b * b)).squareRoot()
        guard normR > 1e-9 else { return min(a, b) }
        // Проекция по лучу из центра на контур эллипса: точна для малых и умеренных невязок.
        let distFromCenter = (u * u + v * v).squareRoot()
        return abs(distFromCenter * (1.0 - 1.0 / normR))
    }

    private static func msacScore(points: [SIMD2<Double>], ellipse: IrisEllipse, threshold: Double) -> Double {
        let threshSq = threshold * threshold
        var total = 0.0
        for p in points {
            let r = algebraicDistance(point: p,
                                      center: ellipse.center,
                                      a: ellipse.majorRadius.value,
                                      b: ellipse.minorRadius.value,
                                      angle: ellipse.orientation.value)
            total += min(r * r, threshSq)
        }
        return total
    }

    private static func isPlausibleIris(_ e: IrisEllipse, relativeTo points: [SIMD2<Double>]) -> Bool {
        guard e.majorRadius.isFinite, e.minorRadius.isFinite,
              e.majorRadius.value > 0.5, e.minorRadius.value > 0.25 else { return false }
        // Исключаем вытянутые «иглы» и гигантские эллипсы, улетающие за пределы кадра.
        let ratio = e.minorRadius.value / e.majorRadius.value
        guard ratio >= 0.35 else { return false }
        var minP = points[0], maxP = points[0]
        for p in points {
            minP = simd_min(minP, p)
            maxP = simd_max(maxP, p)
        }
        let span = max(1.0, simd_length(maxP - minP))
        return e.majorRadius.value <= span * 3.0
    }

    private static func recomputeMetrics(_ e: IrisEllipse,
                                         against points: [SIMD2<Double>],
                                         inlierThreshold: Double) -> IrisEllipse {
        var sqSum = 0.0
        var inliers = 0
        for p in points {
            let d = algebraicDistance(point: p,
                                      center: e.center,
                                      a: e.majorRadius.value,
                                      b: e.minorRadius.value,
                                      angle: e.orientation.value)
            if d <= inlierThreshold {
                inliers += 1
                sqSum += d * d
            }
        }
        let rms = inliers > 0 ? (sqSum / Double(inliers)).squareRoot() : e.fitResidualRMS.value
        return IrisEllipse(center: e.center,
                           majorRadius: e.majorRadius,
                           minorRadius: e.minorRadius,
                           orientation: e.orientation,
                           inlierRatio: Double(inliers) / Double(points.count),
                           fitResidualRMS: Pixels(rms))
    }

    private static func fitConicIRLS(points: [SIMD2<Double>],
                                     huberDelta: Double,
                                     inlierThreshold: Double) -> IrisEllipse? {
        var weights = [Double](repeating: 1.0, count: points.count)
        var current: IrisEllipse?

        for _ in 0..<6 {
            guard let fit = fitConicExact(points: points, weights: weights) else { break }
            current = fit
            var changed = false
            for i in 0..<points.count {
                let r = algebraicDistance(point: points[i],
                                          center: fit.center,
                                          a: fit.majorRadius.value,
                                          b: fit.minorRadius.value,
                                          angle: fit.orientation.value)
                let newW = r <= huberDelta ? 1.0 : (huberDelta / r)
                if abs(newW - weights[i]) > 1e-3 { changed = true }
                weights[i] = newW
            }
            if !changed { break }
        }
        guard let result = current else { return nil }
        return recomputeMetrics(result, against: points, inlierThreshold: inlierThreshold)
    }

    /// Нормированная алгебраическая подгонка общего коника `A x² + B xy + C y² + D x + E y + F = 0`
    /// через нуль-пространство взвешенной матрицы плана (`SymmetricEigen.nullSpaceVector`),
    /// с проверкой эллиптичности `4AC - B² > 0`.
    private static func fitConicExact(points: [SIMD2<Double>], weights: [Double]) -> IrisEllipse? {
        let n = points.count
        guard n >= 5 else { return nil }

        // Хартли-нормировка координат для численной устойчивости.
        var mean = SIMD2<Double>.zero
        var wSum = 0.0
        for i in 0..<n {
            mean += points[i] * weights[i]
            wSum += weights[i]
        }
        guard wSum > 1e-12 else { return nil }
        mean /= wSum

        var avgDist = 0.0
        for i in 0..<n { avgDist += weights[i] * simd_length(points[i] - mean) }
        avgDist /= wSum
        guard avgDist > 1e-6 else { return nil }
        let scale = avgDist

        var design = Matrix(rows: n, columns: 6)
        for i in 0..<n {
            let sw = weights[i].squareRoot()
            let x = (points[i].x - mean.x) / scale
            let y = (points[i].y - mean.y) / scale
            design[i, 0] = sw * x * x
            design[i, 1] = sw * x * y
            design[i, 2] = sw * y * y
            design[i, 3] = sw * x
            design[i, 4] = sw * y
            design[i, 5] = sw
        }

        let coeffs = SymmetricEigen.nullSpaceVector(of: design)
        var A = coeffs[0], B = coeffs[1], C = coeffs[2]
        var D = coeffs[3], E = coeffs[4], F = coeffs[5]

        let disc = 4.0 * A * C - B * B
        guard disc > 1e-10 else { return nil }
        if A < 0 {
            A = -A; B = -B; C = -C; D = -D; E = -E; F = -F
        }

        // Центр эллипса в нормированных координатах.
        let cxNorm = (B * E - 2.0 * C * D) / disc
        let cyNorm = (B * D - 2.0 * A * E) / disc
        let fCenter = A * cxNorm * cxNorm + B * cxNorm * cyNorm + C * cyNorm * cyNorm
            + D * cxNorm + E * cyNorm + F
        let rhs = -fCenter
        guard rhs > 1e-12 else { return nil }

        // Собственные значения симметричной 2×2 формы [A, B/2; B/2, C] / rhs = [1/a², 1/b²].
        let halfB = 0.5 * B
        let trace = A + C
        let diff = A - C
        let root = (diff * diff + 4.0 * halfB * halfB).squareRoot()
        let lamMin = 0.5 * (trace - root)
        let lamMax = 0.5 * (trace + root)
        guard lamMin > 1e-12, lamMax > 1e-12 else { return nil }

        let aNorm = (rhs / lamMin).squareRoot()
        let bNorm = (rhs / lamMax).squareRoot()
        // Собственный вектор для λ_min = 1/a² (большой оси):
        // cos(2φ) ∝ C − A, sin(2φ) ∝ −B ⇒ φ = ½·atan2(−B, C − A) ∈ (−π/2, π/2].
        let normAngle = 0.5 * atan2(-B, C - A)

        let center = SIMD2(cxNorm * scale + mean.x, cyNorm * scale + mean.y)
        return IrisEllipse(center: center,
                           majorRadius: Pixels(aNorm * scale),
                           minorRadius: Pixels(bNorm * scale),
                           orientation: Radians(normAngle))
    }

    private static func fitCircle(points: [SIMD2<Double>],
                                  centerHint: SIMD2<Double>? = nil,
                                  inlierThreshold: Double = 1.5) -> IrisEllipse? {
        let n = points.count
        guard n >= 3 else { return nil }

        // Метод Каса (Kåsa): x² + y² = 2 c_x x + 2 c_y y + (r² - c_x² - c_y²).
        let mean = points.reduce(.zero, +) / Double(n)
        var ata = Matrix(rows: 3, columns: 3)
        var atb = [0.0, 0.0, 0.0]
        for p in points {
            let u = p.x - mean.x
            let v = p.y - mean.y
            let row = [2.0 * u, 2.0 * v, 1.0]
            let rhs = u * u + v * v
            for i in 0..<3 {
                atb[i] += row[i] * rhs
                for j in 0..<3 { ata[i, j] += row[i] * row[j] }
            }
        }
        ata[0, 0] += 1e-9; ata[1, 1] += 1e-9; ata[2, 2] += 1e-9
        let center: SIMD2<Double>
        let radius: Double
        if let sol = Cholesky.solve(ata, atb) {
            let cu = sol[0], cv = sol[1]
            let r2 = sol[2] + cu * cu + cv * cv
            guard r2 > 0.25 else { return nil }
            center = SIMD2(cu + mean.x, cv + mean.y)
            radius = r2.squareRoot()
        } else if let hint = centerHint {
            center = hint
            radius = points.map { simd_length($0 - hint) }.reduce(0.0, +) / Double(n)
        } else {
            return nil
        }

        let base = IrisEllipse(center: center,
                               majorRadius: Pixels(radius),
                               minorRadius: Pixels(radius),
                               orientation: Radians(0))
        return recomputeMetrics(base, against: points, inlierThreshold: inlierThreshold)
    }

    /// Детерминированный генератор равномерных 5-точечных подмножеств для RANSAC.
    private static func deterministicSubsets(count n: Int, sampleSize k: Int, maxSubsets: Int) -> [[Int]] {
        var result: [[Int]] = []
        var state: UInt64 = 0x517C_C1B7_2722_0A95
        var seen = Set<[Int]>()
        let maxAttempts = maxSubsets * 4
        for _ in 0..<maxAttempts {
            if result.count >= maxSubsets { break }
            var pick: [Int] = []
            pick.reserveCapacity(k)
            while pick.count < k {
                state = state &* 6364136223846793005 &+ 1442695040888963407
                let idx = Int((state >> 33) % UInt64(n))
                if !pick.contains(idx) { pick.append(idx) }
            }
            pick.sort()
            if seen.insert(pick).inserted {
                result.append(pick)
            }
        }
        return result
    }
}

// MARK: - 1D фильтр Калмана для слияния глубин Z_pnp и Z_iris

/// 1D-фильтр Калмана (глубина `Z` и скорость изменения глубины `v_Z`) для согласования
/// дистанции из PnP и метрической дистанции по диаметру радужки.
public struct DepthFusionFilter: Sendable {
    public struct Configuration: Sendable {
        /// Дисперсия ускорения по глубине, (мм/с²)^2 / Гц.
        public var accelVariance: Double = 2500.0
        /// Базовая σ измерения глубины из PnP, мм.
        public var pnpSigmaMM: Double = 15.0
        /// Базовая σ измерения глубины из радужки, мм (~4% на 600 мм ≈ 24 мм + пиксельный шум).
        public var irisSigmaMM: Double = 28.0
        /// Максимальный разрыв `dt` до автосброса, с.
        public var maxGapSeconds: Double = 0.5

        public init() {}
    }

    public var config: Configuration
    private var isInitialized = false
    private var depth: Double = 0.0
    private var velocity: Double = 0.0
    // Симметричная 2×2 ковариация [p00, p01; p01, p11].
    private var p00: Double = 0.0
    private var p01: Double = 0.0
    private var p11: Double = 0.0

    public init(config: Configuration = Configuration()) {
        self.config = config
    }

    public var currentDepth: Millimeters? {
        isInitialized ? Millimeters(depth) : nil
    }

    public var currentVelocityMMPerSecond: Double? {
        isInitialized ? velocity : nil
    }

    public mutating func reset() {
        isInitialized = false
        depth = 0.0
        velocity = 0.0
        p00 = 0.0; p01 = 0.0; p11 = 0.0
    }

    /// Последовательное обновление фильтра измерениями `pnpDepth` и опционально `irisDepth`.
    @discardableResult
    public mutating func update(pnpDepth: Millimeters,
                                irisDepth: Millimeters?,
                                dt: Seconds,
                                pnpSigmaOverride: Millimeters? = nil,
                                irisSigmaOverride: Millimeters? = nil) -> Millimeters {
        let rPnp = (pnpSigmaOverride?.value ?? config.pnpSigmaMM)
        let rIris = (irisSigmaOverride?.value ?? config.irisSigmaMM)
        let rPnp2 = max(1.0, rPnp * rPnp)
        let rIris2 = max(1.0, rIris * rIris)

        if !isInitialized || dt.value <= 0 || dt.value > config.maxGapSeconds {
            if let zIris = irisDepth, zIris.isFinite, zIris.value > 50 {
                // Инициализация обратновзвешенным средним обоих источников.
                let wP = 1.0 / rPnp2
                let wI = 1.0 / rIris2
                depth = (wP * pnpDepth.value + wI * zIris.value) / (wP + wI)
                p00 = 1.0 / (wP + wI)
            } else {
                depth = pnpDepth.value
                p00 = rPnp2
            }
            velocity = 0.0
            p01 = 0.0
            p11 = 900.0
            isInitialized = true
            return Millimeters(depth)
        }

        // Прогноз.
        let d = dt.value
        let damp = exp(-1.5 * d)
        depth += velocity * d
        velocity *= damp

        let q = config.accelVariance
        let n00 = p00 + 2.0 * d * p01 + d * d * p11 + (d * d * d / 3.0) * q
        let n01 = damp * (p01 + d * p11) + (d * d / 2.0) * q
        let n11 = damp * damp * p11 + d * q
        p00 = n00; p01 = n01; p11 = n11

        // Обновление 1: глубина PnP.
        if pnpDepth.isFinite && pnpDepth.value > 50 {
            scalarUpdate(measurement: pnpDepth.value, variance: rPnp2)
        }
        // Обновление 2: глубина по радужке (если доступна).
        if let zIris = irisDepth, zIris.isFinite && zIris.value > 50 {
            scalarUpdate(measurement: zIris.value, variance: rIris2)
        }

        return Millimeters(depth)
    }

    private mutating func scalarUpdate(measurement z: Double, variance r: Double) {
        let s = p00 + r
        guard s > 1e-12 else { return }
        let k0 = p00 / s
        let k1 = p01 / s
        let innov = z - depth
        depth += k0 * innov
        velocity += k1 * innov

        let np00 = (1.0 - k0) * p00
        let np01 = (1.0 - k0) * p01
        let np11 = p11 - k1 * p01
        p00 = max(1e-6, np00)
        p01 = np01
        p11 = max(1e-6, np11)
    }
}

// MARK: - Оценщик метрического масштаба по радужке

/// Оценивает метрическую глубину по видимому диаметру радужки (`Z_iris = fx · 11.7 / d_iris_px`),
/// объединяет её с глубиной PnP через `DepthFusionFilter`, вычисляет масштабный коэффициент
/// лица `s = Z_fused / Z_pnp` и формирует флаг расхождения (> 15%).
public struct IrisScaleEstimator: Sendable {

    public struct Estimate: Sendable, Equatable {
        /// Метрическая глубина, оцененная исключительно по радужке(ам), мм.
        public let irisDepth: Millimeters?
        /// Исходная глубина из PnP, мм.
        public let pnpDepth: Millimeters
        /// Слитая (отфильтрованная Калманом) глубина, мм.
        public let fusedDepth: Millimeters
        /// Отношение масштаба `s = Z_fused / Z_pnp`.
        public let scaleRatio: Double
        /// Относительное расхождение `|Z_pnp − Z_iris| / Z_pnp`.
        public let relativeDiscrepancy: Double?
        /// `true`, если `|Z_pnp − Z_iris| / Z_pnp > discrepancyThreshold` (по умолчанию 15%).
        public let discrepancyWarning: Bool
        public let rightEllipse: IrisEllipse?
        public let leftEllipse: IrisEllipse?

        public init(irisDepth: Millimeters?,
                    pnpDepth: Millimeters,
                    fusedDepth: Millimeters,
                    scaleRatio: Double,
                    relativeDiscrepancy: Double?,
                    discrepancyWarning: Bool,
                    rightEllipse: IrisEllipse?,
                    leftEllipse: IrisEllipse?) {
            self.irisDepth = irisDepth
            self.pnpDepth = pnpDepth
            self.fusedDepth = fusedDepth
            self.scaleRatio = scaleRatio
            self.relativeDiscrepancy = relativeDiscrepancy
            self.discrepancyWarning = discrepancyWarning
            self.rightEllipse = rightEllipse
            self.leftEllipse = leftEllipse
        }
    }

    public var irisDiameter: Millimeters
    public var discrepancyThreshold: Double
    public var depthFilter: DepthFusionFilter

    public init(irisDiameter: Millimeters = CanonicalFaceMesh.irisDiameterMM,
                discrepancyThreshold: Double = 0.15,
                depthFilter: DepthFusionFilter = DepthFusionFilter()) {
        self.irisDiameter = irisDiameter
        self.discrepancyThreshold = discrepancyThreshold
        self.depthFilter = depthFilter
    }

    /// Прямая оценка глубины по диаметру радужки в пикселях: `Z_iris = fx · D_iris / d_iris_px`.
    public static func irisDepth(diameterPixels: Pixels,
                                 intrinsics: CameraIntrinsics,
                                 irisDiameter: Millimeters = CanonicalFaceMesh.irisDiameterMM) -> Millimeters? {
        guard diameterPixels.isFinite, diameterPixels.value > 1.0 else { return nil }
        return intrinsics.distance(knownSize: irisDiameter, apparentSize: diameterPixels)
    }

    /// Обновляет оценку по подогнанным эллипсам радужек (с учётом качества и ракурсного сжатия).
    @discardableResult
    public mutating func update(pnpDepth: Millimeters,
                                rightIris: IrisEllipse?,
                                leftIris: IrisEllipse?,
                                intrinsics: CameraIntrinsics,
                                dt: Seconds) -> Estimate {
        var weightedDepthSum = 0.0
        var weightSum = 0.0
        var bestAspect = 0.0

        for ellipse in [rightIris, leftIris].compactMap({ $0 }) {
            guard let z = Self.irisDepth(diameterPixels: ellipse.majorDiameter,
                                         intrinsics: intrinsics,
                                         irisDiameter: irisDiameter),
                  z.value >= 150.0, z.value <= 2500.0 else { continue }
            // Доверяем глазу тем больше, чем выше inlierRatio и меньше ракурсное сжатие.
            let quality = max(0.1, ellipse.inlierRatio * max(0.35, ellipse.aspectRatio))
            weightedDepthSum += quality * z.value
            weightSum += quality
            bestAspect = max(bestAspect, ellipse.aspectRatio)
        }

        let irisDepthEstimate: Millimeters? = weightSum > 0 ? Millimeters(weightedDepthSum / weightSum) : nil

        // При сильном ракурсном сжатии (aspectRatio < 0.7) увеличиваем σ измерения радужки.
        let irisSigmaOverride: Millimeters? = bestAspect > 0
            ? Millimeters(depthFilter.config.irisSigmaMM / max(0.45, bestAspect))
            : nil

        let fused = depthFilter.update(pnpDepth: pnpDepth,
                                       irisDepth: irisDepthEstimate,
                                       dt: dt,
                                       irisSigmaOverride: irisSigmaOverride)

        let scaleRatio = pnpDepth.value > 1e-6 ? fused.value / pnpDepth.value : 1.0
        let relDiscrepancy: Double?
        let warning: Bool
        if let zIris = irisDepthEstimate, pnpDepth.value > 1e-6 {
            let d = abs(pnpDepth.value - zIris.value) / pnpDepth.value
            relDiscrepancy = d
            warning = d > discrepancyThreshold
        } else {
            relDiscrepancy = nil
            warning = false
        }

        return Estimate(irisDepth: irisDepthEstimate,
                        pnpDepth: pnpDepth,
                        fusedDepth: fused,
                        scaleRatio: scaleRatio,
                        relativeDiscrepancy: relDiscrepancy,
                        discrepancyWarning: warning,
                        rightEllipse: rightIris,
                        leftEllipse: leftIris)
    }

    /// Удобный вариант: напрямую по измеренным диаметрам радужки в пикселях.
    @discardableResult
    public mutating func update(pnpDepth: Millimeters,
                                rightIrisDiameterPixels: Pixels?,
                                leftIrisDiameterPixels: Pixels?,
                                intrinsics: CameraIntrinsics,
                                dt: Seconds) -> Estimate {
        let rEllipse = rightIrisDiameterPixels.map {
            IrisEllipse(center: .zero, majorRadius: $0 * 0.5, minorRadius: $0 * 0.5, orientation: Radians(0))
        }
        let lEllipse = leftIrisDiameterPixels.map {
            IrisEllipse(center: .zero, majorRadius: $0 * 0.5, minorRadius: $0 * 0.5, orientation: Radians(0))
        }
        return update(pnpDepth: pnpDepth,
                      rightIris: rEllipse,
                      leftIris: lEllipse,
                      intrinsics: intrinsics,
                      dt: dt)
    }

    public mutating func reset() {
        depthFilter.reset()
    }
}
