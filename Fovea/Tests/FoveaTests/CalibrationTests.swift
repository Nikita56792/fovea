import Testing
import Foundation
import simd
import FoveaCore
import FoveaGeometry
@testable import FoveaCalibration

/// Синтетическая сцена: камера с точно известными параметрами и плоская мишень
/// в известных позах.
///
/// Смысл в том, чтобы отделить ошибки **алгоритма** от ошибок **детектора**. Если
/// калибровка не восстанавливает заложенные параметры на идеальных данных, никакие
/// улучшения детектора углов не помогут. Реальные съёмки проверяют уже второе.
enum SyntheticScene {

    /// Правдоподобная камера: близко к встроенной MacBook Pro в рабочем формате,
    /// с умеренной бочкообразной дисторсией.
    static func groundTruthCamera() -> CameraIntrinsics {
        var k = CameraIntrinsics(fx: 1180, fy: 1176, cx: 872, cy: 670,
                                 imageWidth: 1760, imageHeight: 1328,
                                 provenance: .calibrated)
        k.distortion = SIMD5(-0.085, 0.021, 0.0006, -0.0004, -0.004)
        return k
    }

    /// Сетка точек мишени: 9×7 узлов с шагом 25 мм, начало в центре.
    static func targetPoints(columns: Int = 9, rows: Int = 7, spacing: Double = 25) -> [SIMD2<Double>] {
        var points: [SIMD2<Double>] = []
        let offsetX = Double(columns - 1) * spacing / 2
        let offsetY = Double(rows - 1) * spacing / 2
        for row in 0..<rows {
            for column in 0..<columns {
                points.append(SIMD2(Double(column) * spacing - offsetX,
                                    Double(row) * spacing - offsetY))
            }
        }
        return points
    }

    /// Набор ракурсов, покрывающих диапазон наклонов. Без разнообразия наклонов
    /// задача Чжана вырождается: из фронтальных ракурсов фокусное расстояние
    /// не отделяется от дистанции.
    static func poses() -> [TargetPose] {
        var result: [TargetPose] = []
        let tilts: [(Double, Double, Double)] = [
            (0.00, 0.00, 0.00), (0.35, 0.05, 0.02), (-0.32, 0.08, -0.05),
            (0.06, 0.34, 0.03), (0.04, -0.36, -0.02), (0.28, 0.26, 0.10),
            (-0.25, 0.29, -0.12), (0.30, -0.24, 0.08), (-0.27, -0.28, -0.09),
            (0.15, 0.12, 0.30), (-0.18, 0.10, -0.28), (0.10, -0.15, 0.22),
        ]
        let depths: [Double] = [430, 470, 505, 545, 585, 620, 465, 520, 575, 495, 540, 600]
        let shifts: [(Double, Double)] = [
            (0, 0), (-35, 20), (40, -25), (25, 35), (-30, -30), (50, 10),
            (-45, -15), (15, -40), (-20, 45), (35, 25), (-40, 30), (20, -35),
        ]

        for i in 0..<tilts.count {
            let (rx, ry, rz) = tilts[i]
            result.append(TargetPose(rotationVector: SIMD3(rx, ry, rz),
                                     translation: SIMD3(shifts[i].0, shifts[i].1, depths[i])))
        }
        return result
    }

    /// Детерминированный генератор шума: тесты обязаны быть воспроизводимыми,
    /// иначе «иногда падающий» тест никто не чинит.
    struct Noise {
        private var state: UInt64
        init(seed: UInt64) { state = seed &* 6364136223846793005 &+ 1442695040888963407 }

        mutating func next() -> Double {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return Double(state >> 11) / Double(1 << 53)
        }

        /// Нормальное распределение через преобразование Бокса–Мюллера.
        mutating func gaussian(sigma: Double) -> Double {
            let u1 = max(next(), 1e-12), u2 = next()
            return sigma * (-2 * log(u1)).squareRoot() * cos(2 * .pi * u2)
        }
    }

    /// Строит ракурсы, отбрасывая точки, вышедшие за границы кадра, — как это
    /// происходит с реальным детектором.
    static func views(camera: CameraIntrinsics,
                      poses: [TargetPose],
                      pixelNoise: Double = 0,
                      seed: UInt64 = 12345) -> [CalibrationView] {
        var noise = Noise(seed: seed)
        let points = targetPoints()
        var result: [CalibrationView] = []

        for pose in poses {
            let r = pose.rotationMatrix
            var correspondences: [PlanarCorrespondence] = []
            for point in points {
                let inCamera = r * SIMD3(point.x, point.y, 0) + pose.translation
                guard let pixel = camera.project(inCamera) else { continue }
                guard pixel.x >= 0, pixel.y >= 0,
                      pixel.x <= Double(camera.imageWidth), pixel.y <= Double(camera.imageHeight)
                else { continue }
                let observed = pixelNoise > 0
                    ? pixel + SIMD2(noise.gaussian(sigma: pixelNoise), noise.gaussian(sigma: pixelNoise))
                    : pixel
                correspondences.append(PlanarCorrespondence(target: point, image: observed))
            }
            result.append(CalibrationView(correspondences: correspondences))
        }
        return result
    }
}

@Suite("Линейная алгебра")
struct LinearAlgebraTests {

    @Test("Якоби восстанавливает известные собственные значения")
    func jacobiEigenvalues() {
        // Матрица с заранее известным спектром: A = QΛQᵀ.
        let angle = 0.7
        let q = Matrix(rows: 3, columns: 3, elements: [
            cos(angle), -sin(angle), 0,
            sin(angle), cos(angle), 0,
            0, 0, 1,
        ])
        let lambda = Matrix(rows: 3, columns: 3, elements: [2, 0, 0, 0, 5, 0, 0, 0, 11])
        let a = q * lambda * q.transposed

        let result = SymmetricEigen.decompose(a)
        near(result.values[0], 2, 1e-10)
        near(result.values[1], 5, 1e-10)
        near(result.values[2], 11, 1e-10)
    }

    @Test("Собственные векторы ортонормированы")
    func eigenvectorsOrthonormal() {
        var a = Matrix(rows: 4, columns: 4)
        var value = 1.0
        for i in 0..<4 {
            for j in i..<4 {
                a[i, j] = value; a[j, i] = value
                value = value * 1.7 - 0.3
            }
        }
        let result = SymmetricEigen.decompose(a)
        for i in 0..<4 {
            for j in 0..<4 {
                let dot = zip(result.vectors[i], result.vectors[j]).map(*).reduce(0, +)
                near(dot, i == j ? 1 : 0, 1e-10, "векторы \(i) и \(j)")
            }
        }
    }

    @Test("Нуль-пространство находит точное решение однородной системы")
    func nullSpace() {
        // Система с известным одномерным ядром: строки ортогональны вектору (1, 2, -1).
        let a = Matrix(rows: 3, columns: 3, elements: [
            2, 1, 4,
            1, 1, 3,
            3, 0, 3,
        ])
        let v = SymmetricEigen.nullSpaceVector(of: a)
        let residual = a * v
        near(residual.map { $0 * $0 }.reduce(0, +).squareRoot(), 0, 1e-9)
        near(v.map { $0 * $0 }.reduce(0, +), 1, 1e-12, "вектор единичный")
    }

    @Test("Холецкий решает систему")
    func choleskySolve() throws {
        let a = Matrix(rows: 3, columns: 3, elements: [
            4, 1, 1,
            1, 3, 0,
            1, 0, 2,
        ])
        let expected = [1.5, -2.0, 3.25]
        let b = a * expected
        let x = try #require(Cholesky.solve(a, b))
        for i in 0..<3 { near(x[i], expected[i], 1e-10) }
    }

    @Test("Холецкий отказывается от неположительно определённой матрицы")
    func choleskyRejectsIndefinite() {
        let a = Matrix(rows: 2, columns: 2, elements: [1, 2, 2, 1])
        #expect(Cholesky.solve(a, [1, 1]) == nil)
    }
}

@Suite("Левенберг–Марквардт")
struct LevenbergMarquardtTests {

    @Test("Подбор параметров экспоненты")
    func exponentialFit() {
        // y = a·exp(b·x), истинные a = 2.5, b = -0.7
        let xs = stride(from: 0.0, through: 3.0, by: 0.1).map { $0 }
        let ys = xs.map { 2.5 * exp(-0.7 * $0) }

        let report = LevenbergMarquardt().minimize(
            initial: [1.0, -0.1],
            residualCount: xs.count,
            residuals: { p in zip(xs, ys).map { p[0] * exp(p[1] * $0) - $1 } })

        #expect(report.converged)
        near(report.parameters[0], 2.5, 1e-6)
        near(report.parameters[1], -0.7, 1e-6)
    }

    /// Хьюбер обязан выдержать грубый выброс, квадратичная потеря — нет.
    /// Это и есть причина, по которой робастная потеря стоит в калибровке по умолчанию.
    @Test("Робастная потеря выдерживает выброс")
    func robustLossHandlesOutlier() {
        let xs = stride(from: 0.0, through: 5.0, by: 0.25).map { $0 }
        var ys = xs.map { 3.0 * $0 + 1.0 }
        ys[7] += 60   // выброс

        func fit(loss: RobustLoss) -> [Double] {
            var options = LevenbergMarquardt.Options()
            options.loss = loss
            return LevenbergMarquardt(options: options).minimize(
                initial: [0, 0],
                residualCount: xs.count,
                residuals: { p in zip(xs, ys).map { p[0] * $0 + p[1] - $1 } }).parameters
        }

        let squared = fit(loss: .squared)
        let huber = fit(loss: .huber(delta: 1.0))

        let squaredError = abs(squared[0] - 3)
        let huberError = abs(huber[0] - 3)
        #expect(huberError < squaredError / 3,
                "Хьюбер \(huberError) должен быть заметно точнее квадратичной \(squaredError)")
        near(huber[0], 3, 0.15, "наклон восстановлен несмотря на выброс")
    }
}

@Suite("Гомография")
struct HomographyTests {

    @Test("Восстанавливается точно на идеальных данных")
    func exactRecovery() throws {
        let camera = SyntheticScene.groundTruthCamera()
        var pinhole = camera
        pinhole.distortion = .zero
        let pose = TargetPose(rotationVector: SIMD3(0.3, -0.2, 0.1), translation: SIMD3(20, -15, 520))
        let r = pose.rotationMatrix

        var correspondences: [PlanarCorrespondence] = []
        for point in SyntheticScene.targetPoints() {
            let inCamera = r * SIMD3(point.x, point.y, 0) + pose.translation
            let pixel = try #require(pinhole.project(inCamera))
            correspondences.append(PlanarCorrespondence(target: point, image: pixel))
        }

        let h = try #require(Homography.estimate(from: correspondences))
        near(h.reprojectionRMS(correspondences), 0, 1e-8, "идеальные данные — нулевая невязка")
    }

    @Test("Уточнение улучшает результат на зашумлённых данных")
    func refinementImproves() throws {
        let camera = SyntheticScene.groundTruthCamera()
        var pinhole = camera
        pinhole.distortion = .zero
        let pose = TargetPose(rotationVector: SIMD3(0.35, 0.15, -0.1), translation: SIMD3(0, 0, 500))
        let r = pose.rotationMatrix
        var noise = SyntheticScene.Noise(seed: 777)

        var correspondences: [PlanarCorrespondence] = []
        for point in SyntheticScene.targetPoints() {
            let inCamera = r * SIMD3(point.x, point.y, 0) + pose.translation
            let pixel = try #require(pinhole.project(inCamera))
            correspondences.append(PlanarCorrespondence(
                target: point,
                image: pixel + SIMD2(noise.gaussian(sigma: 0.4), noise.gaussian(sigma: 0.4))))
        }

        let raw = try #require(Homography.estimate(from: correspondences, refine: false))
        let refined = try #require(raw.refined(with: correspondences))
        #expect(refined.reprojectionRMS(correspondences) <= raw.reprojectionRMS(correspondences))
        #expect(refined.reprojectionRMS(correspondences) < 0.7)
    }

    @Test("Меньше четырёх точек — решения нет")
    func requiresFourPoints() {
        let three = (0..<3).map {
            PlanarCorrespondence(target: SIMD2(Double($0), 0), image: SIMD2(Double($0), 0))
        }
        #expect(Homography.estimate(from: three) == nil)
    }
}

@Suite("Калибровка интринсик")
struct IntrinsicCalibrationTests {

    /// Главная проверка фазы 2: на идеальных данных алгоритм обязан вернуть ровно те
    /// параметры, которые были заложены. Любое расхождение здесь — ошибка математики,
    /// и её нельзя списать на детектор.
    @Test("Точное восстановление на идеальных данных")
    func exactRecovery() throws {
        let truth = SyntheticScene.groundTruthCamera()
        let views = SyntheticScene.views(camera: truth, poses: SyntheticScene.poses())

        let result = try IntrinsicCalibration.calibrate(views: views,
                                                        imageWidth: truth.imageWidth,
                                                        imageHeight: truth.imageHeight,
                                                        loss: .squared)

        near(result.reprojectionRMS, 0, 1e-3, "RMS репроекции")
        near(result.intrinsics.fx, truth.fx, 0.5, "fx")
        near(result.intrinsics.fy, truth.fy, 0.5, "fy")
        near(result.intrinsics.cx, truth.cx, 0.5, "cx")
        near(result.intrinsics.cy, truth.cy, 0.5, "cy")
        near(result.intrinsics.distortion[0], truth.distortion[0], 0.005, "k1")
        near(result.intrinsics.distortion[1], truth.distortion[1], 0.02, "k2")
        #expect(result.isAcceptable)
    }

    @Test("Устойчивость к шуму детектора 0.2 px")
    func withDetectorNoise() throws {
        let truth = SyntheticScene.groundTruthCamera()
        let views = SyntheticScene.views(camera: truth, poses: SyntheticScene.poses(),
                                         pixelNoise: 0.2, seed: 4242)

        let result = try IntrinsicCalibration.calibrate(views: views,
                                                        imageWidth: truth.imageWidth,
                                                        imageHeight: truth.imageHeight)

        // Шум 0.2 px соответствует хорошему субпиксельному детектору углов.
        // Требование к RMS — из docs/CALIBRATION.md.
        #expect(result.reprojectionRMS < 0.35, "RMS \(result.reprojectionRMS)")
        near(result.intrinsics.fx, truth.fx, 6, "fx")
        near(result.intrinsics.fy, truth.fy, 6, "fy")
        near(result.intrinsics.cx, truth.cx, 12, "cx")
        near(result.intrinsics.cy, truth.cy, 12, "cy")

        // Ошибка фокусного расстояния прямо переносится в ошибку дистанции по радужке,
        // а та — в положение точки взгляда (docs/EVALUATION.md §5).
        let relativeFocalError = abs(result.intrinsics.fx - truth.fx) / truth.fx
        #expect(relativeFocalError < 0.006, "относительная ошибка fx \(relativeFocalError)")
    }

    @Test("Замкнутое решение даёт разумное начальное приближение")
    func closedFormInitialGuess() throws {
        let truth = SyntheticScene.groundTruthCamera()
        var pinhole = truth
        pinhole.distortion = .zero   // замкнутое решение не моделирует дисторсию
        let views = SyntheticScene.views(camera: pinhole, poses: SyntheticScene.poses())

        let homographies = try views.map { view -> Homography in
            try #require(Homography.estimate(from: view.correspondences))
        }
        let k = try IntrinsicCalibration.closedFormIntrinsics(homographies: homographies,
                                                              width: truth.imageWidth,
                                                              height: truth.imageHeight)
        near(k.fx, truth.fx, 1.0, "fx до уточнения")
        near(k.fy, truth.fy, 1.0, "fy до уточнения")
        near(k.cx, truth.cx, 1.0, "cx до уточнения")
        near(k.cy, truth.cy, 1.0, "cy до уточнения")
    }

    @Test("Позы мишени восстанавливаются вместе с интринсиками")
    func posesRecovered() throws {
        let truth = SyntheticScene.groundTruthCamera()
        let truePoses = SyntheticScene.poses()
        let views = SyntheticScene.views(camera: truth, poses: truePoses)

        let result = try IntrinsicCalibration.calibrate(views: views,
                                                        imageWidth: truth.imageWidth,
                                                        imageHeight: truth.imageHeight,
                                                        loss: .squared)

        for (index, expected) in truePoses.enumerated() {
            let actual = result.poses[index]
            near(simd_length(actual.translation - expected.translation), 0, 1.0,
                 "перенос ракурса \(index)")
            let relative = expected.rotationMatrix.transpose * actual.rotationMatrix
            let angle = simd_length(Rodrigues.vector(from: relative))
            near(Radians(angle).degrees.value, 0, 0.1, "поворот ракурса \(index)")
        }
    }

    @Test("Слишком мало ракурсов — понятная ошибка")
    func rejectsTooFewViews() {
        let truth = SyntheticScene.groundTruthCamera()
        let views = SyntheticScene.views(camera: truth, poses: Array(SyntheticScene.poses().prefix(2)))
        #expect(throws: CalibrationError.self) {
            try IntrinsicCalibration.calibrate(views: views,
                                               imageWidth: truth.imageWidth,
                                               imageHeight: truth.imageHeight)
        }
    }
}

@Suite("Вектор Родрига")
struct RodriguesTests {

    @Test("Прямое и обратное преобразование согласованы",
          arguments: [SIMD3(0.0, 0.0, 0.0), SIMD3(0.3, -0.2, 0.1),
                      SIMD3(1.2, 0.4, -0.9), SIMD3(0.0, 2.9, 0.0)])
    func roundTrip(vector: SIMD3<Double>) {
        let matrix = Rodrigues.matrix(from: vector)
        near(Rodrigues.vector(from: matrix), vector, 1e-9)
    }

    @Test("Матрица поворота ортонормирована")
    func orthonormal() {
        let matrix = Rodrigues.matrix(from: SIMD3(0.7, -0.4, 1.1))
        let identity = matrix.transpose * matrix
        for i in 0..<3 {
            for j in 0..<3 {
                near(identity[i][j], i == j ? 1 : 0, 1e-12)
            }
        }
        near(matrix.determinant, 1, 1e-12, "определитель равен единице")
    }
}
