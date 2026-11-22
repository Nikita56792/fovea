import Foundation
import simd
import FoveaCore

// MARK: - Внутренние утилиты SO(3) (без конфликта имён с FoveaCalibration.Rodrigues)

enum SO3 {
    static func skew(_ v: SIMD3<Double>) -> simd_double3x3 {
        simd_double3x3(rows: [
            SIMD3(0.0, -v.z, v.y),
            SIMD3(v.z, 0.0, -v.x),
            SIMD3(-v.y, v.x, 0.0),
        ])
    }

    static func matrix(fromRotationVector v: SIMD3<Double>) -> simd_double3x3 {
        let theta = simd_length(v)
        guard theta > 1e-12 else { return matrix_identity_double3x3 }
        let axis = v / theta
        let c = cos(theta)
        let s = sin(theta)
        let k = skew(axis)
        return matrix_identity_double3x3 + k * s + (k * k) * (1.0 - c)
    }

    static func quaternion(fromRotationVector v: SIMD3<Double>) -> simd_quatd {
        let theta = simd_length(v)
        guard theta > 1e-12 else { return simd_quatd(ix: 0, iy: 0, iz: 0, r: 1) }
        return simd_quatd(angle: theta, axis: v / theta)
    }

    static func rotationVector(from matrix: simd_double3x3) -> SIMD3<Double> {
        let trace = matrix[0][0] + matrix[1][1] + matrix[2][2]
        let cosTheta = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
        let theta = acos(cosTheta)
        guard theta > 1e-12 else { return .zero }

        if abs(.pi - theta) < 1e-6 {
            let d = SIMD3(max((matrix[0][0] + 1.0) * 0.5, 0.0).squareRoot(),
                          max((matrix[1][1] + 1.0) * 0.5, 0.0).squareRoot(),
                          max((matrix[2][2] + 1.0) * 0.5, 0.0).squareRoot())
            var axis = d
            if matrix[1][0] < 0 { axis.y = -axis.y }
            if matrix[2][0] < 0 { axis.z = -axis.z }
            let len = simd_length(axis)
            return len > 1e-12 ? (axis / len) * theta : SIMD3(theta, 0, 0)
        }

        let s = 2.0 * sin(theta)
        // В simd matrix[col][row] = R[row][col], поэтому:
        // R[2][1] - R[1][2] = matrix[1][2] - matrix[2][1], и т.д.
        let axis = SIMD3((matrix[1][2] - matrix[2][1]) / s,
                         (matrix[2][0] - matrix[0][2]) / s,
                         (matrix[0][1] - matrix[1][0]) / s)
        return axis * theta
    }

    static func rotationVector(from quaternion: simd_quatd) -> SIMD3<Double> {
        var q = simd_normalize(quaternion)
        // Выбираем кратчайшую дугу (q и -q задают один и тот же поворот).
        if q.real < 0 {
            q = simd_quatd(ix: -q.imag.x, iy: -q.imag.y, iz: -q.imag.z, r: -q.real)
        }
        let imagNorm = simd_length(q.imag)
        guard imagNorm > 1e-12 else { return 2.0 * q.imag }
        let angle = 2.0 * atan2(imagNorm, q.real)
        return (q.imag / imagNorm) * angle
    }

    /// Левый якобиан SO(3): `exp([ω + δω]×) ≈ exp([J_l(ω) δω]×) · exp([ω]×)`.
    static func leftJacobian(_ omega: SIMD3<Double>) -> simd_double3x3 {
        let theta2 = simd_length_squared(omega)
        let k = skew(omega)
        if theta2 < 1e-10 {
            return matrix_identity_double3x3 + k * 0.5 + (k * k) * (1.0 / 6.0)
        }
        let theta = theta2.squareRoot()
        let c1 = (1.0 - cos(theta)) / theta2
        let c2 = (theta - sin(theta)) / (theta2 * theta)
        return matrix_identity_double3x3 + k * c1 + (k * k) * c2
    }
}

// MARK: - Результат решения PnP

/// Оценка 6DoF позы головы по 2D-лендмаркам и 3D-модели лица.
public struct HeadPoseEstimate: Sendable, Equatable {
    public let pose: HeadPose
    /// Невзвешенная RMS-ошибка репроекции по всем переданным лендмаркам, пиксели.
    public let reprojectionRMS: Pixels
    /// Доля лендмарков с ошибкой репроекции не выше `inlierThreshold`.
    public let inlierRatio: Double
    public let converged: Bool

    public init(pose: HeadPose, reprojectionRMS: Pixels, inlierRatio: Double, converged: Bool) {
        self.pose = pose
        self.reprojectionRMS = reprojectionRMS
        self.inlierRatio = inlierRatio
        self.converged = converged
    }
}

/// Наблюдение одного 2D-лендмарка лица для решателя позы головы.
public struct LandmarkObservation: Sendable, Equatable {
    public let index: Int
    public let pixel: SIMD2<Double>
    public let weight: Double

    public init(index: Int, pixel: SIMD2<Double>, weight: Double = 1.0) {
        self.index = index
        self.pixel = pixel
        self.weight = weight
    }
}

// MARK: - Решатель 6DoF позы головы (POSIT + взвешенный LM с потерей Хьюбера)

/// Решает 6DoF позу головы `(R_h, t_h)` (HCS → CCS, мм) из раздисторсированных 2D-лендмарков
/// и канонического 3D-меша лица.
///
/// Двухэтапный алгоритм:
/// 1. **Инициализация:** при наличии `previousPose` — тёплый старт; иначе — итеративный
///    взвешенный POSIT (слабая перспектива + ортогональный Прокруст), устойчивый к
///    фронтальным и повёрнутым лицам без планарного вырождения.
/// 2. **Нелинейное уточнение:** взвешенный Левенберг–Марквардт (`FoveaCore.LevenbergMarquardt`)
///    с потерей Хьюбера (`delta = 2.0 px`) и точным аналитическим якобианом по `(rx, ry, rz, tx, ty, tz)`.
public struct HeadPoseSolver: Sendable {
    public struct Options: Sendable {
        public var huberDelta: Pixels = Pixels(2.0)
        public var inlierThreshold: Pixels = Pixels(4.0)
        public var maxIterations: Int = 25
        public var positIterations: Int = 6
        public var minDepthMM: Double = 100.0
        public var maxDepthMM: Double = 3000.0

        public init() {}
    }

    public var options: Options

    public init(options: Options = Options()) {
        self.options = options
    }

    /// Основной вход: кортежи `(index, pixel, weight)` с уже раздисторсированными 2D-пикселями.
    public func solve(landmarks: [(index: Int, pixel: SIMD2<Double>, weight: Double)],
                      intrinsics: CameraIntrinsics,
                      faceScale: Double = 1.0,
                      previousPose: HeadPose? = nil) -> HeadPoseEstimate? {
        let observations = landmarks.map { LandmarkObservation(index: $0.index, pixel: $0.pixel, weight: $0.weight) }
        return solve(observations: observations,
                     intrinsics: intrinsics,
                     faceScale: faceScale,
                     previousPose: previousPose)
    }

    /// Удобный вход: полный массив раздисторсированных 2D-лендмарков (468 или 478 точек);
    /// автоматически выбирает строго жёсткий набор `CanonicalFaceMesh.rigidPnPWeights`.
    public func solve(allUndistortedLandmarks landmarks2D: [SIMD2<Double>],
                      intrinsics: CameraIntrinsics,
                      faceScale: Double = 1.0,
                      previousPose: HeadPose? = nil) -> HeadPoseEstimate? {
        guard landmarks2D.count >= CanonicalFaceMesh.faceVertexCount else { return nil }
        let obs = CanonicalFaceMesh.rigidPnPWeights.map { item in
            LandmarkObservation(index: item.index, pixel: landmarks2D[item.index], weight: item.weight)
        }
        return solve(observations: obs,
                     intrinsics: intrinsics,
                     faceScale: faceScale,
                     previousPose: previousPose)
    }

    /// Решает 6DoF позу по массиву `LandmarkObservation` (раздисторсированные пиксели).
    public func solve(observations: [LandmarkObservation],
                      intrinsics: CameraIntrinsics,
                      faceScale: Double = 1.0,
                      previousPose: HeadPose? = nil) -> HeadPoseEstimate? {
        guard faceScale.isFinite, faceScale > 1e-3 else { return nil }

        // Отфильтровываем некорректные индексы и невалидные координаты.
        let vertices = CanonicalFaceMesh.verticesHCS
        var points3D: [SIMD3<Double>] = []
        var pixels: [SIMD2<Double>] = []
        var rawWeights: [Double] = []
        points3D.reserveCapacity(observations.count)
        pixels.reserveCapacity(observations.count)
        rawWeights.reserveCapacity(observations.count)

        for obs in observations {
            guard obs.index >= 0, obs.index < vertices.count,
                  obs.weight.isFinite, obs.weight > 0,
                  obs.pixel.x.isFinite, obs.pixel.y.isFinite else { continue }
            points3D.append(vertices[obs.index] * faceScale)
            pixels.append(obs.pixel)
            rawWeights.append(obs.weight)
        }

        let count = points3D.count
        guard count >= 4 else { return nil }

        // Нормируем веса так, чтобы:
        // - sumWeights = 1.0 (для взвешенного центроида POSIT),
        // - meanWeight = 1.0 (чтобы взвешенные невязки оставались в масштабе пикселей для Huber(delta = 2 px)!).
        let weightSum = rawWeights.reduce(0.0, +)
        guard weightSum > 0 else { return nil }
        let sumNormWeights = rawWeights.map { $0 / weightSum }
        let meanWeight = weightSum / Double(count)
        let sqrtPixelWeights = rawWeights.map { ($0 / meanWeight).squareRoot() }

        // Шаг 1. Начальное приближение: POSIT или тёплый старт.
        let initialPose: (rotation: simd_double3x3, translation: SIMD3<Double>)
        if let prev = previousPose,
           prev.translation.z.isFinite,
           prev.translation.z >= options.minDepthMM,
           prev.translation.z <= options.maxDepthMM {
            let prevR = simd_matrix3x3(simd_normalize(prev.rotation))
            let prevT = prev.translation
            let prevCost = meanSquaredReprojectionError(rotation: prevR, translation: prevT,
                                                        points3D: points3D, pixels: pixels,
                                                        intrinsics: intrinsics)
            // Если тёплый старт слишком далеко от текущих лендмарков (например, резкий скачок
            // после пропуска кадров), подстраховываемся холодным POSIT и берём лучший старт.
            if prevCost > 2500.0,
               let posit = initializePOSIT(points3D: points3D, pixels: pixels,
                                           weights: sumNormWeights, intrinsics: intrinsics) {
                let positCost = meanSquaredReprojectionError(rotation: posit.rotation,
                                                             translation: posit.translation,
                                                             points3D: points3D, pixels: pixels,
                                                             intrinsics: intrinsics)
                initialPose = positCost < prevCost ? posit : (prevR, prevT)
            } else {
                initialPose = (prevR, prevT)
            }
        } else {
            initialPose = initializePOSIT(points3D: points3D, pixels: pixels,
                                          weights: sumNormWeights, intrinsics: intrinsics)
                ?? frontalFallback(points3D: points3D, pixels: pixels,
                                   weights: sumNormWeights, intrinsics: intrinsics)
        }

        // Шаг 2. Нелинейное уточнение LM в параметризации (rx, ry, rz, tx, ty, tz).
        let r0 = SO3.rotationVector(from: initialPose.rotation)
        let t0 = initialPose.translation
        let initialParams: [Double] = [r0.x, r0.y, r0.z, t0.x, t0.y, t0.z]

        var lmOptions = LevenbergMarquardt.Options()
        lmOptions.maxIterations = options.maxIterations
        lmOptions.loss = .huber(delta: options.huberDelta.value)
        lmOptions.functionTolerance = 1e-10
        lmOptions.parameterTolerance = 1e-10

        let fx = intrinsics.fx
        let fy = intrinsics.fy
        let cx = intrinsics.cx
        let cy = intrinsics.cy
        let residualCount = 2 * count

        let report = LevenbergMarquardt(options: lmOptions).minimize(
            initial: initialParams,
            residualCount: residualCount,
            residuals: { p in
                let omega = SIMD3(p[0], p[1], p[2])
                let t = SIMD3(p[3], p[4], p[5])
                let R = SO3.matrix(fromRotationVector: omega)
                var out = [Double](repeating: 0.0, count: residualCount)
                for i in 0..<count {
                    let q = R * points3D[i]
                    let pc = q + t
                    let sw = sqrtPixelWeights[i]
                    if pc.z > 1.0 {
                        let u = fx * (pc.x / pc.z) + cx
                        let v = fy * (pc.y / pc.z) + cy
                        out[2 * i] = sw * (u - pixels[i].x)
                        out[2 * i + 1] = sw * (v - pixels[i].y)
                    } else {
                        out[2 * i] = sw * 1e4
                        out[2 * i + 1] = sw * 1e4
                    }
                }
                return out
            },
            jacobian: { p in
                let omega = SIMD3(p[0], p[1], p[2])
                let t = SIMD3(p[3], p[4], p[5])
                let R = SO3.matrix(fromRotationVector: omega)
                let jl = SO3.leftJacobian(omega)
                var J = Matrix(rows: residualCount, columns: 6)

                for i in 0..<count {
                    let q = R * points3D[i]
                    let pc = q + t
                    guard pc.z > 1.0 else { continue }

                    let sw = sqrtPixelWeights[i]
                    let invZ = 1.0 / pc.z
                    let invZ2 = invZ * invZ

                    // ∂(u, v)/∂P_c
                    let dudx = sw * fx * invZ
                    let dudz = -sw * fx * pc.x * invZ2
                    let dvdy = sw * fy * invZ
                    let dvdz = -sw * fy * pc.y * invZ2

                    // ∂P_c/∂t = I_3
                    let rowU = 2 * i
                    let rowV = 2 * i + 1
                    J[rowU, 3] = dudx
                    J[rowU, 4] = 0.0
                    J[rowU, 5] = dudz
                    J[rowV, 3] = 0.0
                    J[rowV, 4] = dvdy
                    J[rowV, 5] = dvdz

                    // ∂P_c/∂ω = -[q]× · J_l(ω)
                    let dPdOmega = (-SO3.skew(q)) * jl
                    for c in 0..<3 {
                        let col = dPdOmega[c] // столбец c = ∂P_c / ∂ω_c
                        J[rowU, c] = dudx * col.x + dudz * col.z
                        J[rowV, c] = dvdy * col.y + dvdz * col.z
                    }
                }
                return J
            }
        )

        let finalOmega = SIMD3(report.parameters[0], report.parameters[1], report.parameters[2])
        let finalT = SIMD3(report.parameters[3], report.parameters[4], report.parameters[5])
        guard finalT.x.isFinite, finalT.y.isFinite, finalT.z.isFinite,
              finalT.z >= options.minDepthMM, finalT.z <= options.maxDepthMM else {
            return nil
        }

        let finalR = SO3.matrix(fromRotationVector: finalOmega)
        let finalQuat = simd_normalize(simd_quatd(finalR))

        // Итоговые невзвешенные метрики качества в пикселях.
        var sqSum = 0.0
        var inliers = 0
        let inlierThreshSq = options.inlierThreshold.value * options.inlierThreshold.value
        for i in 0..<count {
            let pc = finalR * points3D[i] + finalT
            guard pc.z > 1.0 else { continue }
            let dx = (fx * (pc.x / pc.z) + cx) - pixels[i].x
            let dy = (fy * (pc.y / pc.z) + cy) - pixels[i].y
            let e2 = dx * dx + dy * dy
            sqSum += e2
            if e2 <= inlierThreshSq { inliers += 1 }
        }

        let rms = (sqSum / Double(count)).squareRoot()
        let pose = HeadPose(rotation: finalQuat, translation: finalT)
        return HeadPoseEstimate(pose: pose,
                                reprojectionRMS: Pixels(rms),
                                inlierRatio: Double(inliers) / Double(count),
                                converged: report.converged)
    }

    // MARK: - Инициализация POSIT (DeMenthon & Davis) + ортогональный Прокруст

    private func initializePOSIT(points3D: [SIMD3<Double>],
                                 pixels: [SIMD2<Double>],
                                 weights: [Double],
                                 intrinsics: CameraIntrinsics) -> (rotation: simd_double3x3,
                                                                   translation: SIMD3<Double>)? {
        let count = points3D.count

        // Переводим 2D в нормализованные координаты камеры u = (x - cx)/fx, v = (y - cy)/fy.
        var normalized = [SIMD2<Double>](repeating: .zero, count: count)
        var centroid3D = SIMD3<Double>.zero
        for i in 0..<count {
            normalized[i] = SIMD2((pixels[i].x - intrinsics.cx) / intrinsics.fx,
                                  (pixels[i].y - intrinsics.cy) / intrinsics.fy)
            centroid3D += points3D[i] * weights[i]
        }

        var centered3D = [SIMD3<Double>](repeating: .zero, count: count)
        var cov = Matrix(rows: 3, columns: 3)
        for i in 0..<count {
            let y = points3D[i] - centroid3D
            centered3D[i] = y
            let w = weights[i]
            cov[0, 0] += w * y.x * y.x
            cov[0, 1] += w * y.x * y.y
            cov[0, 2] += w * y.x * y.z
            cov[1, 1] += w * y.y * y.y
            cov[1, 2] += w * y.y * y.z
            cov[2, 2] += w * y.z * y.z
        }
        cov[1, 0] = cov[0, 1]
        cov[2, 0] = cov[0, 2]
        cov[2, 1] = cov[1, 2]
        // Лёгкая регуляризация защищает от вырождения при почти плоском наборе точек.
        cov[0, 0] += 1e-4
        cov[1, 1] += 1e-4
        cov[2, 2] += 1e-4

        var epsilons = [Double](repeating: 0.0, count: count)
        var bestR = matrix_identity_double3x3
        var bestT = SIMD3<Double>(0, 0, 600)

        for _ in 0..<max(1, options.positIterations) {
            var meanU = 0.0
            var meanV = 0.0
            for i in 0..<count {
                let factor = 1.0 + epsilons[i]
                meanU += weights[i] * normalized[i].x * factor
                meanV += weights[i] * normalized[i].y * factor
            }

            var rhsU = [0.0, 0.0, 0.0]
            var rhsV = [0.0, 0.0, 0.0]
            for i in 0..<count {
                let factor = 1.0 + epsilons[i]
                let du = normalized[i].x * factor - meanU
                let dv = normalized[i].y * factor - meanV
                let y = centered3D[i]
                let w = weights[i]
                rhsU[0] += w * du * y.x; rhsU[1] += w * du * y.y; rhsU[2] += w * du * y.z
                rhsV[0] += w * dv * y.x; rhsV[1] += w * dv * y.y; rhsV[2] += w * dv * y.z
            }

            guard let m1Arr = Cholesky.solve(cov, rhsU),
                  let m2Arr = Cholesky.solve(cov, rhsV) else {
                return nil
            }
            let m1 = SIMD3(m1Arr[0], m1Arr[1], m1Arr[2])
            let m2 = SIMD3(m2Arr[0], m2Arr[1], m2Arr[2])
            let s1 = simd_length(m1)
            let s2 = simd_length(m2)
            guard s1 > 1e-9, s2 > 1e-9 else { return nil }

            // Ближайшая ортонормированная пара (r1, r2) в норме Фробениуса (симметричная ортогонализация).
            let a = m1 / s1
            let b = m2 / s2
            let sumAB = a + b
            let diffAB = a - b
            guard simd_length(sumAB) > 1e-9, simd_length(diffAB) > 1e-9 else { return nil }
            let pVec = simd_normalize(sumAB)
            let qVec = simd_normalize(diffAB)
            let invSqrt2 = 0.7071067811865476
            var r1 = (pVec + qVec) * invSqrt2
            var r2 = (pVec - qVec) * invSqrt2
            let r3 = simd_cross(r1, r2)

            // Защита от ортографической инверсии (Necker flip): лицо смотрит в сторону камеры,
            // поэтому при нормальном угле обзора r3.z > 0; если знак перевёрнут, пересчитаем на fallback ниже.
            r1 = simd_normalize(r1)
            r2 = simd_normalize(simd_cross(r3, r1))

            let scale = (s1 * s2).squareRoot()
            let tzPrime = 1.0 / scale
            guard tzPrime.isFinite, tzPrime > 10.0, tzPrime < 10000.0 else { return nil }

            let R = simd_double3x3(rows: [r1, r2, r3])
            let tPrime = SIMD3(meanU * tzPrime, meanV * tzPrime, tzPrime)
            bestR = R
            bestT = tPrime - R * centroid3D

            for i in 0..<count {
                epsilons[i] = simd_dot(r3, centered3D[i]) / tzPrime
            }
        }

        // Сверяем POSIT с простым фронтальным априором и берём вариант с меньшей ошибкой репроекции
        // (страхует от редкого Necker-переворота на сильно плоском подмножестве точек).
        let fallback = frontalFallback(points3D: points3D, pixels: pixels,
                                       weights: weights, intrinsics: intrinsics)
        let positErr = meanSquaredReprojectionError(rotation: bestR, translation: bestT,
                                                    points3D: points3D, pixels: pixels,
                                                    intrinsics: intrinsics)
        let fallbackErr = meanSquaredReprojectionError(rotation: fallback.rotation,
                                                       translation: fallback.translation,
                                                       points3D: points3D, pixels: pixels,
                                                       intrinsics: intrinsics)
        if bestT.z < options.minDepthMM || bestT.z > options.maxDepthMM || fallbackErr < positErr {
            return fallback
        }
        return (bestR, bestT)
    }

    private func frontalFallback(points3D: [SIMD3<Double>],
                                 pixels: [SIMD2<Double>],
                                 weights: [Double],
                                 intrinsics: CameraIntrinsics) -> (rotation: simd_double3x3,
                                                                   translation: SIMD3<Double>) {
        var c3 = SIMD3<Double>.zero
        var c2 = SIMD2<Double>.zero
        for i in 0..<points3D.count {
            c3 += points3D[i] * weights[i]
            c2 += pixels[i] * weights[i]
        }
        var var3 = 0.0
        var var2 = 0.0
        for i in 0..<points3D.count {
            let d3 = points3D[i] - c3
            let d2 = pixels[i] - c2
            var3 += weights[i] * (d3.x * d3.x + d3.y * d3.y)
            var2 += weights[i] * (d2.x * d2.x + d2.y * d2.y)
        }
        let zEst: Double
        if var2 > 1e-6 && var3 > 1e-6 {
            zEst = max(options.minDepthMM,
                       min(options.maxDepthMM, intrinsics.fx * (var3 / var2).squareRoot()))
        } else {
            zEst = 600.0
        }
        let tx = ((c2.x - intrinsics.cx) / intrinsics.fx) * zEst - c3.x
        let ty = ((c2.y - intrinsics.cy) / intrinsics.fy) * zEst - c3.y
        let tz = zEst - c3.z
        return (matrix_identity_double3x3, SIMD3(tx, ty, tz))
    }

    private func meanSquaredReprojectionError(rotation R: simd_double3x3,
                                              translation t: SIMD3<Double>,
                                              points3D: [SIMD3<Double>],
                                              pixels: [SIMD2<Double>],
                                              intrinsics: CameraIntrinsics) -> Double {
        var sum = 0.0
        for i in 0..<points3D.count {
            let pc = R * points3D[i] + t
            guard pc.z > 1.0 else { return .infinity }
            let dx = (intrinsics.fx * (pc.x / pc.z) + intrinsics.cx) - pixels[i].x
            let dy = (intrinsics.fy * (pc.y / pc.z) + intrinsics.cy) - pixels[i].y
            sum += dx * dx + dy * dy
        }
        return sum / Double(points3D.count)
    }
}

// MARK: - 6DoF Error-State Kalman Filter (ESKF) для сглаживания позы головы

/// 6DoF адаптивный фильтр Калмана в пространстве ошибок (ESKF) для позы головы.
///
/// Отслеживает ориентацию (`simd_quatd`), позицию (`SIMD3<Double>` мм), линейную
/// скорость (`мм/с`) и угловую скорость (`рад/с`), поддерживает переменный шаг `dt`
/// (от 30 Гц до 120+ Гц), анизотропный шум измерений (глубина `Z` в монокулярном PnP
/// в 3–4× шумнее `X, Y`), адаптивный отклик на быстрые повороты головы и чистый сброс
/// при потере лица.
public struct HeadPoseESKF: Sendable {
    public struct Configuration: Sendable {
        /// Плотность шума линейного ускорения (мм/с²)^2 / Гц.
        public var linearAccelVariance: Double = 2500.0
        /// Плотность шума углового ускорения (рад/с²)^2 / Гц.
        public var angularAccelVariance: Double = 4.0
        /// Базовая σ измерения позиции по X и Y, мм.
        public var measurementSigmaXY: Double = 1.5
        /// Базовая σ измерения глубины Z, мм (выше из-за монокулярной проекции).
        public var measurementSigmaZ: Double = 6.0
        /// Базовая σ измерения ориентации, радианы (~0.5°).
        public var measurementSigmaAngleRad: Double = 0.0087
        /// Порог разрыва времени, после которого фильтр сбрасывается (потеря лица), с.
        public var maxGapSeconds: Double = 0.5
        /// Порог нормированной инновации (NIS) для адаптивного усиления отклика на резкое движение.
        public var adaptiveInnovationThreshold: Double = 9.0
        /// Затухание скорости на шаг (1/с) для предотвращения «вылета» при редких кадрах.
        public var velocityDampingPerSecond: Double = 1.5

        public init() {}
    }

    public var config: Configuration

    private var isInitialized = false
    private var position = SIMD3<Double>.zero
    private var linearVelocity = SIMD3<Double>.zero
    private var rotation = simd_quatd(ix: 0, iy: 0, iz: 0, r: 1)
    private var angularVelocity = SIMD3<Double>.zero

    // Блочно-диагональные ковариации 6×6: [δp, δv] и [δθ, δω].
    private var covTranslation = Matrix.identity(6)
    private var covRotation = Matrix.identity(6)

    public init(config: Configuration = Configuration()) {
        self.config = config
    }

    /// Текущая сглаженная поза головы (`nil` до первого валидного обновления или после `reset()`).
    public var currentPose: HeadPose? {
        guard isInitialized else { return nil }
        return HeadPose(rotation: rotation,
                        translation: position,
                        linearVelocity: linearVelocity,
                        angularVelocity: angularVelocity)
    }

    /// Полный сброс состояния фильтра (вызывать при потере лица / `noFace`).
    public mutating func reset() {
        isInitialized = false
        position = .zero
        linearVelocity = .zero
        rotation = simd_quatd(ix: 0, iy: 0, iz: 0, r: 1)
        angularVelocity = .zero
        covTranslation = Matrix.identity(6)
        covRotation = Matrix.identity(6)
    }

    /// Немутирующий прогноз состояния вперёд на `dt` секунд (для компенсации транспортной задержки).
    public func predict(by dt: Seconds) -> HeadPose? {
        guard isInitialized else { return nil }
        let d = max(0.0, dt.value)
        let predPos = position + linearVelocity * d
        let predRot = simd_normalize(SO3.quaternion(fromRotationVector: angularVelocity * d) * rotation)
        return HeadPose(rotation: predRot,
                        translation: predPos,
                        linearVelocity: linearVelocity,
                        angularVelocity: angularVelocity)
    }

    /// Обновление фильтра новым измерением позы головы за интервал `dt`.
    ///
    /// - Parameters:
    ///   - measurement: поза головы из `HeadPoseSolver`.
    ///   - dt: интервал времени с предыдущего кадра (по PTS экспозиции, 30–120+ Гц).
    ///   - reprojectionRMS: опциональная ошибка репроекции PnP (увеличивает шум измерения при деградации).
    @discardableResult
    public mutating func update(measurement: HeadPose,
                                dt: Seconds,
                                reprojectionRMS: Pixels? = nil) -> HeadPose {
        let measRot = simd_normalize(measurement.rotation)
        let measPos = measurement.translation

        if !isInitialized || dt.value <= 0 || dt.value > config.maxGapSeconds {
            initialize(rotation: measRot, position: measPos)
            return currentPose!
        }

        let d = dt.value

        // 1. Прогноз номинального состояния (constant velocity с мягким демпфированием).
        let damp = exp(-config.velocityDampingPerSecond * d)
        position += linearVelocity * d
        linearVelocity *= damp
        rotation = simd_normalize(SO3.quaternion(fromRotationVector: angularVelocity * d) * rotation)
        angularVelocity *= damp

        // 2. Прогноз ковариаций P ← F P Fᵀ + Q (независимо для трансляции и вращения).
        propagateBlock(&covTranslation, dt: d, damp: damp, accelVariance: config.linearAccelVariance)
        propagateBlock(&covRotation, dt: d, damp: damp, accelVariance: config.angularAccelVariance)

        // 3. Масштабирование шума измерений по качеству репроекции.
        let rmsScale: Double
        if let rms = reprojectionRMS, rms.isFinite, rms.value > 1.5 {
            rmsScale = min(10.0, rms.value / 1.5)
        } else {
            rmsScale = 1.0
        }
        let rmsScaleSq = rmsScale * rmsScale

        let rTrans = SIMD3<Double>(
            config.measurementSigmaXY * config.measurementSigmaXY * rmsScaleSq,
            config.measurementSigmaXY * config.measurementSigmaXY * rmsScaleSq,
            config.measurementSigmaZ * config.measurementSigmaZ * rmsScaleSq
        )
        let rRotScalar = config.measurementSigmaAngleRad * config.measurementSigmaAngleRad * rmsScaleSq
        let rRot = SIMD3<Double>(rRotScalar, rRotScalar, rRotScalar)

        // 4. Инновации.
        let yPos = measPos - position
        let dq = measRot * rotation.inverse
        let yRot = SO3.rotationVector(from: dq)

        // Адаптивное ускорение отклика: при быстром движении головы (высокая NIS)
        // мягко раздуваем ковариацию, чтобы не вносить фазовое запаздывание.
        applyAdaptiveInflation(&covTranslation, innovation: yPos, measVar: rTrans)
        applyAdaptiveInflation(&covRotation, innovation: yRot, measVar: rRot)

        // 5. Калмановское обновление в форме Джозефа (гарантирует SPD).
        let deltaTrans = updateBlock(&covTranslation, innovation: yPos, measVar: rTrans)
        position += deltaTrans.0
        linearVelocity += deltaTrans.1

        let deltaRot = updateBlock(&covRotation, innovation: yRot, measVar: rRot)
        rotation = simd_normalize(SO3.quaternion(fromRotationVector: deltaRot.0) * rotation)
        angularVelocity += deltaRot.1

        return currentPose!
    }

    // MARK: - Внутренняя математика 6×6 блоков ESKF

    private mutating func initialize(rotation r: simd_quatd, position p: SIMD3<Double>) {
        self.rotation = r
        self.position = p
        self.linearVelocity = .zero
        self.angularVelocity = .zero

        var pt = Matrix(rows: 6, columns: 6)
        pt[0, 0] = config.measurementSigmaXY * config.measurementSigmaXY
        pt[1, 1] = config.measurementSigmaXY * config.measurementSigmaXY
        pt[2, 2] = config.measurementSigmaZ * config.measurementSigmaZ
        pt[3, 3] = 400.0; pt[4, 4] = 400.0; pt[5, 5] = 900.0
        self.covTranslation = pt

        var pr = Matrix(rows: 6, columns: 6)
        let sr2 = config.measurementSigmaAngleRad * config.measurementSigmaAngleRad
        pr[0, 0] = sr2; pr[1, 1] = sr2; pr[2, 2] = sr2
        pr[3, 3] = 0.25; pr[4, 4] = 0.25; pr[5, 5] = 0.25
        self.covRotation = pr
        self.isInitialized = true
    }

    private func propagateBlock(_ P: inout Matrix, dt: Double, damp: Double, accelVariance q: Double) {
        var F = Matrix.identity(6)
        for i in 0..<3 {
            F[i, i + 3] = dt
            F[i + 3, i + 3] = damp
        }
        var next = F * P * F.transposed
        let dt2 = dt * dt
        let dt3 = dt2 * dt
        let qpp = (dt3 / 3.0) * q
        let qpv = (dt2 / 2.0) * q
        let qvv = dt * q
        for i in 0..<3 {
            next[i, i] += qpp
            next[i, i + 3] += qpv
            next[i + 3, i] += qpv
            next[i + 3, i + 3] += qvv
        }
        P = next
    }

    private func applyAdaptiveInflation(_ P: inout Matrix,
                                        innovation y: SIMD3<Double>,
                                        measVar r: SIMD3<Double>) {
        // Приближённая NIS по диагонали инновационной ковариации S = P_00 + R.
        let s0 = max(1e-12, P[0, 0] + r.x)
        let s1 = max(1e-12, P[1, 1] + r.y)
        let s2 = max(1e-12, P[2, 2] + r.z)
        let nis = (y.x * y.x) / s0 + (y.y * y.y) / s1 + (y.z * y.z) / s2
        if nis > config.adaptiveInnovationThreshold {
            let factor = min(16.0, nis / config.adaptiveInnovationThreshold)
            for i in 0..<6 {
                for j in 0..<6 {
                    P[i, j] *= factor
                }
            }
        }
    }

    private func updateBlock(_ P: inout Matrix,
                             innovation y: SIMD3<Double>,
                             measVar r: SIMD3<Double>) -> (SIMD3<Double>, SIMD3<Double>) {
        // H = [I_3, 0_3], поэтому S = P[0..<3, 0..<3] + diag(r), P Hᵀ = P[:, 0..<3].
        var S = Matrix(rows: 3, columns: 3)
        for i in 0..<3 {
            for j in 0..<3 {
                S[i, j] = P[i, j]
            }
        }
        S[0, 0] += r.x
        S[1, 1] += r.y
        S[2, 2] += r.z

        // Находим K = (P Hᵀ) S⁻¹ через Холецкого (решаем S · Kᵀ = H P).
        var K = Matrix(rows: 6, columns: 3)
        for row in 0..<6 {
            let rhs = [P[row, 0], P[row, 1], P[row, 2]]
            guard let kRow = Cholesky.solve(S, rhs) else {
                return (.zero, .zero)
            }
            K[row, 0] = kRow[0]
            K[row, 1] = kRow[1]
            K[row, 2] = kRow[2]
        }

        let yArr = [y.x, y.y, y.z]
        let dx = K * yArr

        // Обновление ковариации по Джозефу: P ← (I - KH) P (I - KH)ᵀ + K R Kᵀ.
        var ikh = Matrix.identity(6)
        for i in 0..<6 {
            for j in 0..<3 {
                ikh[i, j] -= K[i, j]
            }
        }
        var next = ikh * P * ikh.transposed
        let rArr = [r.x, r.y, r.z]
        for i in 0..<6 {
            for j in 0..<6 {
                var krk = 0.0
                for m in 0..<3 { krk += K[i, m] * rArr[m] * K[j, m] }
                next[i, j] += krk
            }
        }
        // Принудительная симметризация против накопления ошибок округления.
        for i in 0..<6 {
            for j in (i + 1)..<6 {
                let avg = 0.5 * (next[i, j] + next[j, i])
                next[i, j] = avg
                next[j, i] = avg
            }
        }
        P = next

        return (SIMD3(dx[0], dx[1], dx[2]), SIMD3(dx[3], dx[4], dx[5]))
    }
}
