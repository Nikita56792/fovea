import Testing
import Foundation
import simd
import FoveaCore
@testable import FoveaCalibration

@Suite("Код Грея")
struct GrayCodeTests {

    @Test("Прямое и обратное преобразование согласованы")
    func roundTrip() {
        for value in stride(from: UInt32(0), through: 5000, by: 7) {
            #expect(GrayCode.toBinary(GrayCode.fromBinary(value)) == value)
        }
    }

    /// Главное свойство кода Грея и причина, по которой он здесь используется:
    /// соседние кодовые слова различаются ровно одним разрядом, поэтому ошибка
    /// декодирования на границе полосы смещает адрес максимум на одну полосу.
    @Test("Соседние значения различаются одним битом")
    func adjacentDifferByOneBit() {
        for value in UInt32(0)..<1000 {
            let a = GrayCode.fromBinary(value)
            let b = GrayCode.fromBinary(value + 1)
            #expect((a ^ b).nonzeroBitCount == 1, "значения \(value) и \(value + 1)")
        }
    }
}

@Suite("Структурированный свет")
struct StructuredLightTests {

    /// Экран целевой машины в физических пикселях.
    static let screenWidth = 3456
    static let screenHeight = 2234

    static func plan(stripe: Int = 8, phase: Bool = true) -> StructuredLightPlan {
        StructuredLightPlan(screenWidth: screenWidth, screenHeight: screenHeight,
                            grayStripeWidth: stripe, usesPhaseShift: phase)
    }

    /// Синтезирует наблюдения одного пикселя камеры, «смотрящего» в заданную точку экрана.
    ///
    /// `gain` и `offset` моделируют то, чего в реальности избежать нельзя: неравномерность
    /// яркости из-за виньетирования, наклона зеркала и фоновой засветки. Декодер обязан
    /// быть к ним нечувствителен — именно ради этого каждый кадр кода Грея снимается
    /// вместе с инверсным.
    static func samples(plan: StructuredLightPlan,
                        screenX: Double, screenY: Double,
                        gain: Double = 1, offset: Double = 0,
                        noise: Double = 0, seed: UInt64 = 1) -> [Double] {
        var generator = SyntheticScene.Noise(seed: seed)
        let x = Int(screenX.rounded())
        let y = Int(screenY.rounded())
        return plan.patterns.map { pattern in
            var value = pattern.intensity(x: x, y: y, plan: plan) * gain + offset
            if noise > 0 { value += generator.gaussian(sigma: noise) }
            return value
        }
    }

    @Test("Длительность последовательности укладывается в разумное время")
    func sequenceDuration() {
        let plan = Self.plan()
        // 2 опорных + 2·(биты X + биты Y) + 2·4 фазовых.
        #expect(plan.patternCount == 2 + 2 * (plan.horizontalBits + plan.verticalBits) + 8)
        let duration = plan.duration(cameraFrameRate: Hertz(30), framesPerPattern: 3)
        #expect(duration.value < 6, "последовательность \(duration.value) с — слишком долго")
    }

    @Test("Код Грея адресует полосы без пропусков и повторов")
    func grayCodeAddressesStripes() {
        let plan = Self.plan(stripe: 8, phase: false)
        let decoder = StructuredLightDecoder(plan: plan)
        var seen = Set<Int>()

        for stripe in 0..<(Self.screenWidth / plan.grayStripeWidth) {
            let x = Double(stripe * plan.grayStripeWidth + plan.grayStripeWidth / 2)
            guard let decoded = decoder.decode(samples: Self.samples(plan: plan, screenX: x, screenY: 500))
            else { Issue.record("не декодировано для полосы \(stripe)"); continue }
            let recovered = Int(decoded.screenX) / plan.grayStripeWidth
            #expect(recovered == stripe, "полоса \(stripe) декодирована как \(recovered)")
            seen.insert(recovered)
        }
        #expect(seen.count == Self.screenWidth / plan.grayStripeWidth)
    }

    @Test("Фазовое уточнение даёт субпиксельную точность",
          arguments: [100.5, 733.25, 1500.75, 2048.0, 3100.125])
    func phaseRefinement(targetX: Double) {
        let plan = Self.plan(stripe: 8)
        let decoder = StructuredLightDecoder(plan: plan)

        // Синтезируем наблюдения непрерывно, без округления до целого пикселя:
        // так проверяется именно точность фазы, а не квантование экрана.
        let samples = plan.patterns.map { pattern -> Double in
            switch pattern {
            case .uniform(let level): return level
            case .grayCode:
                return pattern.intensity(x: Int(targetX), y: 700, plan: plan)
            case .phaseShift(let axis, let step):
                let coordinate = axis == .horizontal ? targetX : 700.0
                let phase = 2 * Double.pi * coordinate / Double(plan.phasePeriod)
                let shift = 2 * Double.pi * Double(step) / Double(plan.phaseSteps)
                return 0.5 + 0.5 * cos(phase - shift)
            }
        }

        guard let decoded = decoder.decode(samples: samples) else {
            Issue.record("не декодировано"); return
        }
        near(decoded.screenX, targetX, 0.01, "субпиксельная координата X")
    }

    /// Развёртка фазы обязана работать на границах полос — там, где наивная схема
    /// «код Грея + фаза» ошибается на целый период.
    @Test("Развёртка фазы устойчива на границах полос")
    func phaseUnwrappingAtBoundaries() {
        let plan = Self.plan(stripe: 8)
        let decoder = StructuredLightDecoder(plan: plan)

        for stripe in 1..<200 {
            for delta in [-0.4, -0.1, 0.0, 0.1, 0.4] {
                let targetX = Double(stripe * plan.grayStripeWidth) + delta
                let samples = plan.patterns.map { pattern -> Double in
                    switch pattern {
                    case .uniform(let level): return level
                    case .grayCode:
                        return pattern.intensity(x: Int(targetX.rounded()), y: 600, plan: plan)
                    case .phaseShift(let axis, let step):
                        let coordinate = axis == .horizontal ? targetX : 600.0
                        let phase = 2 * Double.pi * coordinate / Double(plan.phasePeriod)
                        let shift = 2 * Double.pi * Double(step) / Double(plan.phaseSteps)
                        return 0.5 + 0.5 * cos(phase - shift)
                    }
                }
                guard let decoded = decoder.decode(samples: samples) else {
                    Issue.record("не декодировано на границе \(targetX)"); continue
                }
                near(decoded.screenX, targetX, 0.02, "граница полосы \(stripe), сдвиг \(delta)")
            }
        }
    }

    @Test("Декодирование не зависит от неравномерности яркости")
    func robustToIllumination() {
        let plan = Self.plan(stripe: 8, phase: false)
        let decoder = StructuredLightDecoder(plan: plan)

        // Тёмный угол кадра: сигнал ослаблен вчетверо и поднят фоновой засветкой.
        let dim = Self.samples(plan: plan, screenX: 1234, screenY: 800, gain: 0.25, offset: 0.15)
        guard let decodedDim = decoder.decode(samples: dim) else {
            Issue.record("тёмная область не декодирована"); return
        }
        let bright = Self.samples(plan: plan, screenX: 1234, screenY: 800)
        guard let decodedBright = decoder.decode(samples: bright) else {
            Issue.record("яркая область не декодирована"); return
        }
        near(decodedDim.screenX, decodedBright.screenX, 1e-9, "адрес не зависит от яркости")
        near(decodedDim.screenY, decodedBright.screenY, 1e-9)
    }

    @Test("Пиксели без модуляции отбрасываются")
    func rejectsUnmodulatedPixels() {
        let plan = Self.plan()
        let decoder = StructuredLightDecoder(plan: plan)
        // Экран в этот пиксель не виден: постоянная яркость, нулевая модуляция.
        let flat = [Double](repeating: 0.4, count: plan.patternCount)
        #expect(decoder.decode(samples: flat) == nil)
    }

    @Test("Умеренный шум не ломает декодирование")
    func toleratesNoise() {
        let plan = Self.plan(stripe: 8, phase: false)
        let decoder = StructuredLightDecoder(plan: plan)
        var failures = 0
        var total = 0

        for i in 0..<300 {
            let x = Double(20 + i * 11)
            guard x < Double(Self.screenWidth) - 20 else { break }
            total += 1
            let samples = Self.samples(plan: plan, screenX: x, screenY: 700,
                                       noise: 0.03, seed: UInt64(i) &+ 99)
            guard let decoded = decoder.decode(samples: samples) else { failures += 1; continue }
            if abs(decoded.screenX - x) > Double(plan.grayStripeWidth) { failures += 1 }
        }
        #expect(failures == 0, "сбоев \(failures) из \(total) при шуме 3%")
    }

    @Test("Ширина полосы 1 адресует пиксель напрямую, без фазы")
    func singlePixelStripes() {
        let plan = Self.plan(stripe: 1, phase: true)
        #expect(!plan.usesPhaseShift, "при ширине полосы 1 фаза не нужна")
        let decoder = StructuredLightDecoder(plan: plan)
        for x in [0.0, 1.0, 777.0, 3455.0] {
            guard let decoded = decoder.decode(samples: Self.samples(plan: plan, screenX: x, screenY: 400))
            else { Issue.record("не декодировано для x = \(x)"); continue }
            near(decoded.screenX, x + 0.5, 1e-9, "центр пикселя \(x)")
        }
    }
}

@Suite("Сборка соответствий")
struct CorrespondenceBuilderTests {

    static let displayScale = DisplayScale(pointsPerMillimeterX: 1728 / 344.24470071231616,
                                           pointsPerMillimeterY: 1117 / 222.52391822665348)

    @Test("Пиксели экрана переводятся в миллиметры мишени")
    func screenToMillimeters() {
        let decoded = [(cameraPixel: SIMD2(100.0, 200.0),
                        point: DecodedScreenPoint(screenX: 3456, screenY: 2234,
                                                  modulation: 0.8, codeConfidence: 0.5))]
        let result = CorrespondenceBuilder.build(decoded: decoded,
                                                 displayScale: Self.displayScale,
                                                 mirrored: false)
        // Правый нижний угол экрана = его физический размер.
        near(result[0].target.x, 344.2447, 0.01)
        near(result[0].target.y, 222.5239, 0.01)
        near(result[0].image, SIMD2(100.0, 200.0), 1e-12)
    }

    /// Отражение меняет ориентацию плоскости; без инверсии одной оси восстановленная
    /// «матрица поворота» имела бы определитель −1 и не была бы поворотом.
    @Test("Зеркальный режим инвертирует ось X мишени")
    func mirroredFlipsAxis() {
        let decoded = [(cameraPixel: SIMD2(0.0, 0.0),
                        point: DecodedScreenPoint(screenX: 1000, screenY: 500,
                                                  modulation: 0.8, codeConfidence: 0.5))]
        let direct = CorrespondenceBuilder.build(decoded: decoded, displayScale: Self.displayScale,
                                                 mirrored: false)
        let mirrored = CorrespondenceBuilder.build(decoded: decoded, displayScale: Self.displayScale,
                                                   mirrored: true)
        near(mirrored[0].target.x, -direct[0].target.x, 1e-12)
        near(mirrored[0].target.y, direct[0].target.y, 1e-12)
    }

    @Test("Прореживание даёт равномерное покрытие кадра")
    func subsamplingIsUniform() {
        // Плотное облако, сильно смещённое к центру кадра.
        var dense: [PlanarCorrespondence] = []
        var noise = SyntheticScene.Noise(seed: 5)
        for _ in 0..<20000 {
            let x = 880 + noise.gaussian(sigma: 250)
            let y = 664 + noise.gaussian(sigma: 200)
            guard x >= 0, y >= 0, x < 1760, y < 1328 else { continue }
            dense.append(PlanarCorrespondence(target: SIMD2(x / 5, y / 5), image: SIMD2(x, y)))
        }

        let sampled = CorrespondenceBuilder.subsample(dense, imageWidth: 1760, imageHeight: 1328,
                                                      gridColumns: 12, gridRows: 9)
        #expect(sampled.count <= 12 * 9)
        #expect(sampled.count > 40, "покрытие \(sampled.count) ячеек — слишком мало")

        // В каждой ячейке не более одной точки: проверяем отсутствие скоплений.
        var cells = Set<Int>()
        for c in sampled {
            let column = Int(c.image.x / (1760.0 / 12))
            let row = Int(c.image.y / (1328.0 / 9))
            #expect(cells.insert(row * 12 + column).inserted, "две точки в одной ячейке")
        }
    }

    /// Сквозная проверка: структурированный свет → соответствия → калибровка.
    /// Восстановленные параметры камеры должны совпасть с заложенными.
    @Test("Соответствия из структурированного света годятся для калибровки")
    func endToEndCalibration() throws {
        let truth = SyntheticScene.groundTruthCamera()
        let plan = StructuredLightPlan(screenWidth: 3456, screenHeight: 2234, grayStripeWidth: 8)
        let decoder = StructuredLightDecoder(plan: plan)
        let poses = SyntheticScene.poses()

        var views: [CalibrationView] = []
        for pose in poses {
            let r = pose.rotationMatrix
            var decoded: [(cameraPixel: SIMD2<Double>, point: DecodedScreenPoint)] = []

            // Идём по точкам экрана, проецируем в кадр и декодируем то, что «увидела»
            // бы камера в этом пикселе.
            for screenY in stride(from: 60.0, through: 2170.0, by: 90) {
                for screenX in stride(from: 60.0, through: 3390.0, by: 90) {
                    let millimetersX = (screenX / 2) / Self.displayScale.pointsPerMillimeterX
                    let millimetersY = (screenY / 2) / Self.displayScale.pointsPerMillimeterY
                    // Мишень центрируем, иначе она вся уходит в сторону от оптической оси.
                    let target = SIMD2(millimetersX - 172, millimetersY - 111)
                    let inCamera = r * SIMD3(target.x, target.y, 0) + pose.translation
                    guard let pixel = truth.project(inCamera),
                          pixel.x >= 0, pixel.y >= 0,
                          pixel.x < Double(truth.imageWidth), pixel.y < Double(truth.imageHeight)
                    else { continue }

                    let samples = StructuredLightTests.samples(plan: plan,
                                                               screenX: screenX, screenY: screenY)
                    guard let point = decoder.decode(samples: samples) else { continue }
                    decoded.append((cameraPixel: pixel, point: point))
                }
            }

            var correspondences = CorrespondenceBuilder.build(decoded: decoded,
                                                              displayScale: Self.displayScale,
                                                              mirrored: false)
            // Компенсируем то же смещение центра, что применялось при синтезе.
            correspondences = correspondences.map {
                PlanarCorrespondence(target: SIMD2($0.target.x - 172, $0.target.y - 111),
                                     image: $0.image)
            }
            correspondences = CorrespondenceBuilder.subsample(correspondences,
                                                              imageWidth: truth.imageWidth,
                                                              imageHeight: truth.imageHeight,
                                                              gridColumns: 16, gridRows: 12)
            views.append(CalibrationView(correspondences: correspondences))
        }

        let result = try IntrinsicCalibration.calibrate(views: views,
                                                        imageWidth: truth.imageWidth,
                                                        imageHeight: truth.imageHeight)
        // Квантование экрана (0.0996 мм на пиксель) — единственный источник ошибки здесь.
        #expect(result.reprojectionRMS < 0.35, "RMS \(result.reprojectionRMS)")
        near(result.intrinsics.fx, truth.fx, 8, "fx")
        near(result.intrinsics.fy, truth.fy, 8, "fy")
        near(result.intrinsics.cx, truth.cx, 15, "cx")
        near(result.intrinsics.cy, truth.cy, 15, "cy")
    }
}
