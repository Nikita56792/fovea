import Foundation
import simd
import FoveaCore

/// Потоковый декодер структурированного света.
///
/// Хранить всю последовательность нельзя: 58 паттернов × 1760×1328 × 4 байта — это
/// 545 МБ на одну позу зеркала. Поэтому наблюдения потребляются по одному, а в памяти
/// живут только аккумуляторы: опорные кадры, накопленный код Грея, минимальный контраст
/// разряда и суммы для фазы. Итого ~94 МБ независимо от длины последовательности.
public final class StructuredLightAccumulator {

    public let plan: StructuredLightPlan
    public let width: Int
    public let height: Int

    private var white: [Float]
    private var black: [Float]
    private var grayHorizontal: [UInt32]
    private var grayVertical: [UInt32]
    private var confidence: [Float]
    /// Прямой кадр разряда, ожидающий свой инверсный.
    private var pendingDirect: [Float]
    private var hasPendingDirect = false
    /// Суммы для восстановления фазы: [ось][sin|cos].
    private var phaseSine: [[Float]]
    private var phaseCosine: [[Float]]

    private var observed: Set<Int> = []

    public init(plan: StructuredLightPlan, width: Int, height: Int) {
        self.plan = plan
        self.width = width
        self.height = height
        let count = width * height
        white = [Float](repeating: 0, count: count)
        black = [Float](repeating: 0, count: count)
        grayHorizontal = [UInt32](repeating: 0, count: count)
        grayVertical = [UInt32](repeating: 0, count: count)
        confidence = [Float](repeating: .infinity, count: count)
        pendingDirect = [Float](repeating: 0, count: count)
        phaseSine = Array(repeating: [Float](repeating: 0, count: count), count: 2)
        phaseCosine = Array(repeating: [Float](repeating: 0, count: count), count: 2)
    }

    public enum AccumulationError: Error, CustomStringConvertible {
        case geometryMismatch(expected: String, got: String)
        case patternOutOfOrder(expected: Int, got: Int)

        public var description: String {
            switch self {
            case .geometryMismatch(let expected, let got):
                return "Размер кадра \(got) не совпадает с ожидаемым \(expected)"
            case .patternOutOfOrder(let expected, let got):
                return "Паттерн №\(got) пришёл вне порядка, ожидался №\(expected)"
            }
        }
    }

    public var nextPatternIndex: Int { observed.count }
    public var isComplete: Bool { observed.count == plan.patternCount }

    /// Принимает усреднённый кадр для очередного паттерна.
    ///
    /// Порядок строгий: аккумулятор кода Грея опирается на то, что прямой кадр разряда
    /// приходит непосредственно перед инверсным, а разряды идут от старшего к младшему.
    public func observe(patternIndex: Int, image: LuminanceImage) throws {
        guard image.width == width, image.height == height else {
            throw AccumulationError.geometryMismatch(expected: "\(width)×\(height)",
                                                     got: "\(image.width)×\(image.height)")
        }
        guard patternIndex == nextPatternIndex else {
            throw AccumulationError.patternOutOfOrder(expected: nextPatternIndex, got: patternIndex)
        }

        let pattern = plan.patterns[patternIndex]
        switch pattern {
        case .uniform(let level):
            if level > 0.5 { white = image.pixels } else { black = image.pixels }

        case .grayCode(let axis, _, let inverted):
            if !inverted {
                pendingDirect = image.pixels
                hasPendingDirect = true
            } else {
                precondition(hasPendingDirect, "инверсный кадр без предшествующего прямого")
                accumulateGrayBit(axis: axis, inverse: image.pixels)
                hasPendingDirect = false
            }

        case .phaseShift(let axis, let step):
            accumulatePhase(axis: axis, step: step, image: image.pixels)
        }

        observed.insert(patternIndex)
    }

    private func accumulateGrayBit(axis: ScreenAxis, inverse: [Float]) {
        let count = width * height
        pendingDirect.withUnsafeBufferPointer { direct in
            inverse.withUnsafeBufferPointer { inv in
                confidence.withUnsafeMutableBufferPointer { conf in
                    func apply(_ code: inout UnsafeMutableBufferPointer<UInt32>) {
                        for i in 0..<count {
                            let d = direct[i], v = inv[i]
                            // Порог — попиксельное сравнение прямого и инверсного кадра.
                            code[i] = (code[i] << 1) | (d > v ? 1 : 0)
                            // Контраст разряда: чем ближе прямой и инверсный кадры,
                            // тем менее надёжен разряд. Минимум по разрядам идёт
                            // в уверенность точки.
                            let contrast = abs(d - v)
                            if contrast < conf[i] { conf[i] = contrast }
                        }
                    }
                    if axis == .horizontal {
                        grayHorizontal.withUnsafeMutableBufferPointer { apply(&$0) }
                    } else {
                        grayVertical.withUnsafeMutableBufferPointer { apply(&$0) }
                    }
                }
            }
        }
    }

    private func accumulatePhase(axis: ScreenAxis, step: Int, image: [Float]) {
        let shift = 2 * Double.pi * Double(step) / Double(plan.phaseSteps)
        let s = Float(sin(shift)), c = Float(cos(shift))
        let index = axis.rawValue
        let count = width * height
        image.withUnsafeBufferPointer { source in
            phaseSine[index].withUnsafeMutableBufferPointer { sine in
                phaseCosine[index].withUnsafeMutableBufferPointer { cosine in
                    for i in 0..<count {
                        sine[i] += source[i] * s
                        cosine[i] += source[i] * c
                    }
                }
            }
        }
    }

    /// Декодированное поле: для каждого пикселя камеры — координата на экране.
    public struct DecodedField: Sendable {
        public let width: Int
        public let height: Int
        /// Координаты экрана; `nil` там, где декодирование не прошло.
        public let points: [DecodedScreenPoint?]
        /// Доля пикселей, где экран виден и декодирован.
        public let validFraction: Double

        public subscript(x: Int, y: Int) -> DecodedScreenPoint? { points[y * width + x] }
    }

    /// Завершает накопление и декодирует поле.
    public func finish(minimumModulation: Double = 0.08,
                       minimumCodeConfidence: Double = 0.12) -> DecodedField {
        let count = width * height
        var points = [DecodedScreenPoint?](repeating: nil, count: count)
        var valid = 0

        let period = Double(plan.phasePeriod)
        let stripeWidth = Double(plan.grayStripeWidth)

        for i in 0..<count {
            let modulation = Double(white[i] - black[i])
            guard modulation >= minimumModulation else { continue }
            let relativeConfidence = Double(confidence[i]) / modulation
            guard relativeConfidence >= minimumCodeConfidence else { continue }

            let stripeX = Int(GrayCode.toBinary(grayHorizontal[i]))
            let stripeY = Int(GrayCode.toBinary(grayVertical[i]))

            var x: Double
            var y: Double
            if plan.usesPhaseShift {
                x = unwrap(stripe: stripeX, axis: .horizontal, index: i, period: period)
                y = unwrap(stripe: stripeY, axis: .vertical, index: i, period: period)
            } else {
                x = (Double(stripeX) + 0.5) * stripeWidth
                y = (Double(stripeY) + 0.5) * stripeWidth
            }

            // Точки, ушедшие за пределы экрана, — результат сбоя декодирования,
            // а не реального наблюдения: полос с такими адресами не существует.
            guard x >= 0, y >= 0, x < Double(plan.screenWidth), y < Double(plan.screenHeight) else { continue }

            points[i] = DecodedScreenPoint(screenX: x, screenY: y,
                                           modulation: modulation,
                                           codeConfidence: relativeConfidence)
            valid += 1
        }

        return DecodedField(width: width, height: height, points: points,
                            validFraction: Double(valid) / Double(count))
    }

    private func unwrap(stripe: Int, axis: ScreenAxis, index: Int, period: Double) -> Double {
        let a = axis.rawValue
        var phase = atan2(Double(phaseSine[a][index]), Double(phaseCosine[a][index]))
        if phase < 0 { phase += 2 * Double.pi }
        let fraction = phase / (2 * Double.pi)

        // Та же схема согласования кода и фазы, что и в поточечном декодере:
        // код Грея адресует полупериоды, поэтому противоречие между половиной
        // и измеренной фазой однозначно указывает направление правки.
        var periodIndex = stripe / 2
        let isSecondHalf = stripe % 2 == 1
        if !isSecondHalf && fraction > 0.75 {
            periodIndex -= 1
        } else if isSecondHalf && fraction < 0.25 {
            periodIndex += 1
        }
        return period * (Double(periodIndex) + fraction)
    }
}

extension StructuredLightAccumulator.DecodedField {

    /// Переводит поле в соответствия для калибровки.
    ///
    /// Обход идёт по сетке ячеек кадра, а не по всем пикселям: калибровке нужны
    /// равномерно распределённые точки, а не десятки тысяч подряд. В каждой ячейке
    /// берётся **медиана** декодированных координат по всем валидным пикселям —
    /// это гасит одиночные сбои декодирования и даёт дополнительное усреднение шума.
    public func correspondences(displayScale: DisplayScale,
                                mirrored: Bool,
                                backingScaleFactor: Double = 2,
                                gridColumns: Int = 24,
                                gridRows: Int = 18,
                                minimumSamplesPerCell: Int = 8) -> [PlanarCorrespondence] {
        var result: [PlanarCorrespondence] = []
        let cellWidth = Double(width) / Double(gridColumns)
        let cellHeight = Double(height) / Double(gridRows)

        for row in 0..<gridRows {
            for column in 0..<gridColumns {
                let x0 = Int(Double(column) * cellWidth)
                let x1 = min(width, Int(Double(column + 1) * cellWidth))
                let y0 = Int(Double(row) * cellHeight)
                let y1 = min(height, Int(Double(row + 1) * cellHeight))

                var screenX: [Double] = []
                var screenY: [Double] = []
                var pixelX: [Double] = []
                var pixelY: [Double] = []

                for y in y0..<y1 {
                    for x in x0..<x1 {
                        guard let point = self[x, y] else { continue }
                        screenX.append(point.screenX)
                        screenY.append(point.screenY)
                        pixelX.append(Double(x))
                        pixelY.append(Double(y))
                    }
                }
                guard screenX.count >= minimumSamplesPerCell else { continue }

                // Медиана координат экрана и центроид пикселей ячейки. Совмещать
                // их корректно потому, что внутри ячейки отображение практически
                // линейно: ячейка мала по сравнению с масштабом дисторсии.
                let sx = median(screenX), sy = median(screenY)
                let px = pixelX.reduce(0, +) / Double(pixelX.count)
                let py = pixelY.reduce(0, +) / Double(pixelY.count)

                var targetX = (sx / backingScaleFactor) / displayScale.pointsPerMillimeterX
                let targetY = (sy / backingScaleFactor) / displayScale.pointsPerMillimeterY
                if mirrored { targetX = -targetX }

                result.append(PlanarCorrespondence(target: SIMD2(targetX, targetY),
                                                   image: SIMD2(px, py)))
            }
        }
        return result
    }

    private func median(_ values: [Double]) -> Double {
        let sorted = values.sorted()
        let middle = sorted.count / 2
        return sorted.count % 2 == 0 ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle]
    }
}
