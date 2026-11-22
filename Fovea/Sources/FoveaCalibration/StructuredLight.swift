import Foundation
import simd
import FoveaCore

/// Ось кодирования: экран адресуется независимо по горизонтали и вертикали.
public enum ScreenAxis: Int, Sendable, CaseIterable {
    case horizontal = 0
    case vertical = 1
}

/// Один кадр последовательности структурированного света.
public enum LightPattern: Sendable, Equatable {
    /// Равномерная заливка. Белая и чёрная нужны как опорные: по ним считается
    /// амплитуда модуляции каждого пикселя камеры и отбраковываются области,
    /// куда экран не виден вовсе.
    case uniform(level: Double)
    /// Полоса кода Грея: `bit` — номер разряда, `inverted` — дополнительный кадр.
    case grayCode(axis: ScreenAxis, bit: Int, inverted: Bool)
    /// Синусоида со сдвигом фазы: `step` из `phaseSteps`.
    case phaseShift(axis: ScreenAxis, step: Int)

    /// Яркость паттерна в точке экрана, в диапазоне [0, 1].
    public func intensity(x: Int, y: Int, plan: StructuredLightPlan) -> Double {
        switch self {
        case .uniform(let level):
            return level

        case .grayCode(let axis, let bit, let inverted):
            let coordinate = axis == .horizontal ? x : y
            let stripe = coordinate / plan.grayStripeWidth
            let gray = GrayCode.fromBinary(UInt32(stripe))
            let value = (gray >> UInt32(bit)) & 1
            let on = value == 1
            return (on != inverted) ? 1 : 0

        case .phaseShift(let axis, let step):
            let coordinate = Double(axis == .horizontal ? x : y)
            let phase = 2 * Double.pi * coordinate / Double(plan.phasePeriod)
            let shift = 2 * Double.pi * Double(step) / Double(plan.phaseSteps)
            return 0.5 + 0.5 * cos(phase - shift)
        }
    }
}

/// План последовательности: какие кадры показывать и в каком порядке.
///
/// Кодирование двухступенчатое:
/// 1. **Код Грея** даёт грубый, но однозначный адрес полосы. Грея, а не двоичный, потому
///    что у соседних кодовых слов различается ровно один разряд: ошибка декодирования на
///    границе полосы смещает адрес максимум на одну полосу, а не на половину экрана.
/// 2. **Сдвиг фазы** уточняет положение внутри полосы субпиксельно.
///
/// Каждый кадр кода Грея показывается вместе с инверсным: порог берётся попиксельно как
/// сравнение прямого и инверсного кадра. Глобальный порог здесь не работает — яркость
/// сильно неравномерна из-за виньетирования, наклона зеркала и локальных бликов.
public struct StructuredLightPlan: Sendable {
    public let screenWidth: Int
    public let screenHeight: Int
    /// Ширина самой узкой полосы кода Грея, пиксели экрана.
    public let grayStripeWidth: Int
    /// Период синусоиды — **вдвое** шире полосы кода Грея.
    ///
    /// Это не произвольный выбор, а условие корректности развёртки фазы. Код Грея
    /// адресует полупериоды, поэтому декодер знает не только номер периода, но и в
    /// какой его половине находится точка. Сопоставление этой половины с измеренной
    /// фазой позволяет обнаружить и исправить сбой кода Грея на границе полосы —
    /// иначе результат уезжает на целый период.
    public var phasePeriod: Int { grayStripeWidth * 2 }
    public let phaseSteps: Int
    /// Включать ли фазовое уточнение.
    public let usesPhaseShift: Bool

    public let horizontalBits: Int
    public let verticalBits: Int
    public private(set) var patterns: [LightPattern] = []

    /// - Parameters:
    ///   - grayStripeWidth: ширина полосы. При 1 код Грея адресует пиксель напрямую и
    ///     фазовое уточнение не нужно; при большем значении кадров меньше, но требуется фаза.
    public init(screenWidth: Int, screenHeight: Int,
                grayStripeWidth: Int = 8,
                phaseSteps: Int = 4,
                usesPhaseShift: Bool = true) {
        precondition(screenWidth > 0 && screenHeight > 0)
        precondition(grayStripeWidth >= 1)
        precondition(phaseSteps >= 3, "для восстановления фазы нужно минимум три сдвига")

        self.screenWidth = screenWidth
        self.screenHeight = screenHeight
        self.grayStripeWidth = grayStripeWidth
        self.phaseSteps = phaseSteps
        self.usesPhaseShift = usesPhaseShift && grayStripeWidth > 1

        func bits(for size: Int) -> Int {
            let stripes = (size + grayStripeWidth - 1) / grayStripeWidth
            return max(1, Int(ceil(log2(Double(max(stripes, 2))))))
        }
        horizontalBits = bits(for: screenWidth)
        verticalBits = bits(for: screenHeight)

        var list: [LightPattern] = [.uniform(level: 1), .uniform(level: 0)]
        for axis in ScreenAxis.allCases {
            let count = axis == .horizontal ? horizontalBits : verticalBits
            for bit in stride(from: count - 1, through: 0, by: -1) {
                list.append(.grayCode(axis: axis, bit: bit, inverted: false))
                list.append(.grayCode(axis: axis, bit: bit, inverted: true))
            }
        }
        if self.usesPhaseShift {
            for axis in ScreenAxis.allCases {
                for step in 0..<phaseSteps {
                    list.append(.phaseShift(axis: axis, step: step))
                }
            }
        }
        patterns = list
    }

    public var patternCount: Int { patterns.count }

    /// Сколько времени займёт показ при заданной частоте камеры и числе кадров
    /// на паттерн (первые кадры после смены картинки отбрасываются: нужен запас
    /// на отклик матрицы экрана и на автоэкспозицию камеры).
    public func duration(cameraFrameRate: Hertz, framesPerPattern: Int = 3) -> Seconds {
        Seconds(Double(patternCount * framesPerPattern) / cameraFrameRate.value)
    }

    /// Индексы паттернов по назначению — декодер обращается к наблюдениям по ним.
    public var whiteIndex: Int { 0 }
    public var blackIndex: Int { 1 }

    func grayIndices(axis: ScreenAxis) -> Range<Int> {
        let start = 2 + (axis == .vertical ? horizontalBits * 2 : 0)
        let count = (axis == .horizontal ? horizontalBits : verticalBits) * 2
        return start..<(start + count)
    }

    func phaseIndices(axis: ScreenAxis) -> Range<Int> {
        let base = 2 + (horizontalBits + verticalBits) * 2
        let start = base + (axis == .vertical ? phaseSteps : 0)
        return start..<(start + phaseSteps)
    }
}

/// Код Грея.
public enum GrayCode {
    public static func fromBinary(_ value: UInt32) -> UInt32 { value ^ (value >> 1) }

    public static func toBinary(_ gray: UInt32) -> UInt32 {
        var value = gray
        var shift = UInt32(1)
        while shift < 32 {
            value ^= value >> shift
            shift <<= 1
        }
        return value
    }
}

/// Результат декодирования для одного пикселя камеры.
public struct DecodedScreenPoint: Sendable, Equatable {
    /// Координата на экране в пикселях, субпиксельная при включённой фазе.
    public var screenX: Double
    public var screenY: Double
    /// Амплитуда модуляции (белый минус чёрный). Низкая означает, что экран в этом
    /// пикселе не виден: фон, тень, засветка.
    public var modulation: Double
    /// Уверенность декодирования кода Грея: минимальный по разрядам контраст между
    /// прямым и инверсным кадром, нормированный на модуляцию.
    public var codeConfidence: Double
}

/// Декодер последовательности.
public struct StructuredLightDecoder: Sendable {
    public let plan: StructuredLightPlan
    /// Минимальная амплитуда модуляции, ниже которой пиксель отбрасывается.
    public var minimumModulation: Double
    /// Минимальный относительный контраст разряда кода Грея.
    public var minimumCodeConfidence: Double

    public init(plan: StructuredLightPlan,
                minimumModulation: Double = 0.08,
                minimumCodeConfidence: Double = 0.12) {
        self.plan = plan
        self.minimumModulation = minimumModulation
        self.minimumCodeConfidence = minimumCodeConfidence
    }

    /// Декодирует наблюдения одного пикселя камеры.
    /// `samples` — яркости в порядке `plan.patterns`.
    public func decode(samples: [Double]) -> DecodedScreenPoint? {
        guard samples.count == plan.patternCount else { return nil }

        let white = samples[plan.whiteIndex]
        let black = samples[plan.blackIndex]
        let modulation = white - black
        guard modulation >= minimumModulation else { return nil }

        var confidence = Double.infinity
        var coarse = SIMD2<Double>.zero
        var stripeIndex = SIMD2<Int>.zero

        for axis in ScreenAxis.allCases {
            let range = plan.grayIndices(axis: axis)
            var gray = UInt32(0)
            var index = range.lowerBound
            let bitCount = (axis == .horizontal ? plan.horizontalBits : plan.verticalBits)

            for _ in 0..<bitCount {
                let direct = samples[index]
                let inverse = samples[index + 1]
                index += 2
                // Порог — попиксельное сравнение прямого и инверсного кадра.
                // Это делает декодирование нечувствительным к неравномерности яркости.
                gray = (gray << 1) | (direct > inverse ? 1 : 0)
                confidence = min(confidence, abs(direct - inverse) / modulation)
            }

            guard confidence >= minimumCodeConfidence else { return nil }

            let stripe = Int(GrayCode.toBinary(gray))
            // Центр полосы: код Грея сам по себе даёт положение с точностью до полосы.
            let position = (Double(stripe) + 0.5) * Double(plan.grayStripeWidth)
            if axis == .horizontal {
                coarse.x = position
                stripeIndex.x = stripe
            } else {
                coarse.y = position
                stripeIndex.y = stripe
            }
        }

        guard plan.usesPhaseShift else {
            return DecodedScreenPoint(screenX: coarse.x, screenY: coarse.y,
                                      modulation: modulation, codeConfidence: confidence)
        }

        var refined = coarse
        for axis in ScreenAxis.allCases {
            let range = plan.phaseIndices(axis: axis)
            var sine = 0.0, cosine = 0.0
            for (offset, index) in range.enumerated() {
                let shift = 2 * Double.pi * Double(offset) / Double(plan.phaseSteps)
                sine += samples[index] * sin(shift)
                cosine += samples[index] * cos(shift)
            }
            // Фаза N-шагового сдвига: φ = atan2(Σ I·sin, Σ I·cos).
            var phase = atan2(sine, cosine)
            if phase < 0 { phase += 2 * Double.pi }

            // Доля периода, измеренная по фазе.
            let fraction = phase / (2 * Double.pi)

            // Код Грея адресует полупериоды, поэтому из него известны и номер периода,
            // и половина, в которой лежит точка.
            let halfStripe = axis == .horizontal ? stripeIndex.x : stripeIndex.y
            var periodIndex = halfStripe / 2
            let isSecondHalf = halfStripe % 2 == 1

            // Согласование кода и фазы. Сбой кода Грея на границе полосы смещает
            // номер полупериода на единицу; фаза при этом остаётся верной, и
            // противоречие между ними однозначно указывает направление правки.
            if !isSecondHalf && fraction > 0.75 {
                // Код говорит «начало периода», фаза — «конец»: код завышен.
                periodIndex -= 1
            } else if isSecondHalf && fraction < 0.25 {
                // Код говорит «конец периода», фаза — «начало»: код занижен.
                periodIndex += 1
            }

            let value = Double(plan.phasePeriod) * (Double(periodIndex) + fraction)
            if axis == .horizontal { refined.x = value } else { refined.y = value }
        }

        return DecodedScreenPoint(screenX: refined.x, screenY: refined.y,
                                  modulation: modulation, codeConfidence: confidence)
    }
}

/// Сборка соответствий для калибровки из декодированных точек.
public enum CorrespondenceBuilder {

    /// Переводит декодированные точки в соответствия «мишень (мм) ↔ кадр (px)».
    ///
    /// Мишенью служит сам экран: его метрическая геометрия известна точно
    /// (docs/HARDWARE_FINDINGS.md §7), поэтому печатать ничего не нужно.
    ///
    /// - Parameter mirrored: экран наблюдается через зеркало. Отражение меняет
    ///   ориентацию плоскости на противоположную, и восстановленная поза получила бы
    ///   определитель −1, что не является поворотом. Инверсия одной оси мишени
    ///   возвращает задачу в класс обычных поворотов; на интринсики это не влияет.
    public static func build(decoded: [(cameraPixel: SIMD2<Double>, point: DecodedScreenPoint)],
                            displayScale: DisplayScale,
                            mirrored: Bool,
                            backingScaleFactor: Double = 2) -> [PlanarCorrespondence] {
        decoded.map { entry in
            // Паттерны рисуются в физических пикселях экрана, а масштаб pt/mm задан
            // в точках, поэтому делим на backing scale.
            let xPoints = entry.point.screenX / backingScaleFactor
            let yPoints = entry.point.screenY / backingScaleFactor
            var x = xPoints / displayScale.pointsPerMillimeterX
            let y = yPoints / displayScale.pointsPerMillimeterY
            if mirrored { x = -x }
            return PlanarCorrespondence(target: SIMD2(x, y), image: entry.cameraPixel)
        }
    }

    /// Прореживание до равномерной сетки.
    ///
    /// Плотное декодирование даёт десятки тысяч точек; в оптимизацию их гнать не нужно.
    /// Равномерная выборка по кадру важнее количества: калибровка чувствительна к
    /// покрытию, а не к числу точек, и скопление в центре занижает оценку дисторсии.
    public static func subsample(_ correspondences: [PlanarCorrespondence],
                                 imageWidth: Int, imageHeight: Int,
                                 gridColumns: Int = 24, gridRows: Int = 18) -> [PlanarCorrespondence] {
        guard !correspondences.isEmpty else { return [] }
        var buckets: [Int: PlanarCorrespondence] = [:]
        let cellWidth = Double(imageWidth) / Double(gridColumns)
        let cellHeight = Double(imageHeight) / Double(gridRows)

        for c in correspondences {
            let column = min(gridColumns - 1, max(0, Int(c.image.x / cellWidth)))
            let row = min(gridRows - 1, max(0, Int(c.image.y / cellHeight)))
            let key = row * gridColumns + column
            // В ячейке оставляем точку, ближайшую к её центру: так выборка получается
            // геометрически равномерной, а не смещённой к краям ячеек.
            let centerX = (Double(column) + 0.5) * cellWidth
            let centerY = (Double(row) + 0.5) * cellHeight
            let center = SIMD2(centerX, centerY)
            if let existing = buckets[key] {
                if simd_length(c.image - center) < simd_length(existing.image - center) {
                    buckets[key] = c
                }
            } else {
                buckets[key] = c
            }
        }
        return buckets.values.sorted { ($0.image.y, $0.image.x) < ($1.image.y, $1.image.x) }
    }
}
