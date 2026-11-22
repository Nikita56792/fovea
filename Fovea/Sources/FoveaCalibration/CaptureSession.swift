import Foundation
import FoveaCore

/// Сессия захвата одной последовательности структурированного света.
public final class StructuredLightCaptureSession {

    public struct Configuration: Sendable {
        /// Сколько кадров усреднять на паттерн.
        public var framesPerPattern: Int = 3
        /// Задержка появления картинки на экране после отправки в оконный сервер:
        /// ожидание vsync плюс время отклика матрицы.
        ///
        /// Это **не** пауза, а поправка к порогу отбора кадров. Отбор идёт по времени
        /// экспозиции, но команда отрисовки и физическое появление пикселей — разные
        /// моменты. Без поправки первый принятый кадр может быть экспонирован уже
        /// после команды, но ещё до того, как экран реально переключился, — и тогда
        /// в разряд кода Грея попадёт предыдущий паттерн.
        public var displayLatency: Seconds = Seconds(0.06)
        /// Короткая прокачка цикла событий после отправки картинки.
        public var settleDuration: Seconds = Seconds(0.04)
        /// Предел ожидания кадров для одного паттерна.
        public var patternTimeout: Seconds = Seconds(3)

        public init() {}

        /// Оценка длительности одной серии при заданной частоте камеры.
        public func duration(patternCount: Int, cameraFrameRate: Hertz) -> Seconds {
            let perPattern = settleDuration.value + displayLatency.value
                           + Double(framesPerPattern) / cameraFrameRate.value
            return Seconds(Double(patternCount) * perPattern)
        }
    }

    public enum SessionError: Error, CustomStringConvertible {
        case timedOut(patternIndex: Int)
        case cancelled

        public var description: String {
            switch self {
            case .timedOut(let index): return "Не дождались кадров для паттерна №\(index)"
            case .cancelled: return "Захват прерван"
            }
        }
    }

    public let plan: StructuredLightPlan
    public var configuration: Configuration

    public init(plan: StructuredLightPlan, configuration: Configuration = Configuration()) {
        self.plan = plan
        self.configuration = configuration
    }

    /// Прогоняет всю последовательность.
    ///
    /// - Parameters:
    ///   - present: показывает паттерн и возвращает время, **после** которого кадры
    ///     уже содержат новую картинку.
    ///   - source: источник усреднённых кадров.
    ///   - progress: вызывается после каждого паттерна.
    public func capture(width: Int, height: Int,
                        present: (Int, LightPattern) throws -> Seconds,
                        source: LuminanceFrameSource,
                        progress: ((Int, Int) -> Void)? = nil,
                        isCancelled: () -> Bool = { false }) throws
    -> StructuredLightAccumulator.DecodedField {

        let accumulator = StructuredLightAccumulator(plan: plan, width: width, height: height)

        for (index, pattern) in plan.patterns.enumerated() {
            if isCancelled() { throw SessionError.cancelled }
            let shownAt = try present(index, pattern)
            // Порог сдвигается на задержку экрана: кадр, экспонированный сразу после
            // команды отрисовки, ещё содержит предыдущий паттерн.
            let validFrom = Seconds(shownAt.value + configuration.displayLatency.value)
            let image = try source.averagedFrame(count: configuration.framesPerPattern,
                                                 after: validFrom,
                                                 timeout: configuration.patternTimeout)
            try accumulator.observe(patternIndex: index, image: image)
            progress?(index + 1, plan.patternCount)
        }

        return accumulator.finish()
    }
}

/// Накопитель ракурсов калибровки с контролем покрытия.
///
/// Калибровка чувствительна не к числу ракурсов, а к их **разнообразию**: из набора
/// похожих наклонов фокусное расстояние не отделяется от дистанции, и решение
/// вырождается. Поэтому ракурс принимается, только если он существенно отличается
/// от уже собранных.
public struct CalibrationCoverage: Sendable {

    public struct Sample: Sendable {
        public let view: CalibrationView
        /// Наклон плоскости мишени относительно фронтального, градусы.
        public let tiltDegrees: Double
        /// Направление наклона, градусы (по кругу).
        public let tiltDirectionDegrees: Double
        /// Доля кадра, покрытая мишенью.
        public let coverageFraction: Double
    }

    public private(set) var samples: [Sample] = []
    /// Минимальная разница наклонов, чтобы считать ракурс новым.
    public var minimumTiltSeparation: Double = 8
    /// Целевое число ракурсов.
    public var targetCount: Int = IntrinsicCalibration.recommendedViews

    public init() {}

    public enum Rejection: Sendable, CustomStringConvertible {
        case tooFewPoints(Int)
        case tooSimilar(toIndex: Int)
        case tooLittleCoverage(Double)

        public var description: String {
            switch self {
            case .tooFewPoints(let count):
                return "Слишком мало точек: \(count)"
            case .tooSimilar(let index):
                return "Ракурс почти совпадает с уже собранным №\(index + 1) — измените наклон зеркала"
            case .tooLittleCoverage(let fraction):
                return String(format: "Мишень занимает лишь %.0f%% кадра — поднесите зеркало ближе",
                              fraction * 100)
            }
        }
    }

    /// Пытается добавить ракурс.
    public mutating func add(view: CalibrationView,
                             imageWidth: Int, imageHeight: Int,
                             minimumPoints: Int = 24,
                             minimumCoverage: Double = 0.10) -> Rejection? {
        guard view.correspondences.count >= minimumPoints else {
            return .tooFewPoints(view.correspondences.count)
        }

        let coverage = coverageFraction(view: view, imageWidth: imageWidth, imageHeight: imageHeight)
        guard coverage >= minimumCoverage else { return .tooLittleCoverage(coverage) }

        guard let homography = Homography.estimate(from: view.correspondences) else {
            return .tooFewPoints(view.correspondences.count)
        }
        let (tilt, direction) = Self.tilt(of: homography)

        for (index, existing) in samples.enumerated() {
            let separation = Self.angularSeparation(tilt, direction,
                                                    existing.tiltDegrees, existing.tiltDirectionDegrees)
            if separation < minimumTiltSeparation { return .tooSimilar(toIndex: index) }
        }

        samples.append(Sample(view: view, tiltDegrees: tilt,
                              tiltDirectionDegrees: direction, coverageFraction: coverage))
        return nil
    }

    public var isSufficient: Bool { samples.count >= IntrinsicCalibration.minimumViews }
    public var isComplete: Bool { samples.count >= targetCount }
    public var views: [CalibrationView] { samples.map(\.view) }

    /// Насколько разнообразны наклоны: минимальный охват по кругу направлений.
    /// Низкое значение означает, что все ракурсы наклонены в одну сторону.
    public var tiltDiversity: Double {
        guard samples.count >= 2 else { return 0 }
        let directions = samples.map(\.tiltDirectionDegrees).sorted()
        var largestGap = 360 - (directions.last! - directions.first!)
        for i in 1..<directions.count {
            largestGap = max(largestGap, directions[i] - directions[i - 1])
        }
        return 1 - largestGap / 360
    }

    private func coverageFraction(view: CalibrationView, imageWidth: Int, imageHeight: Int) -> Double {
        guard !view.correspondences.isEmpty else { return 0 }
        let xs = view.correspondences.map(\.image.x)
        let ys = view.correspondences.map(\.image.y)
        let width = (xs.max()! - xs.min()!) / Double(imageWidth)
        let height = (ys.max()! - ys.min()!) / Double(imageHeight)
        return max(0, width) * max(0, height)
    }

    /// Наклон плоскости, оценённый по гомографии.
    ///
    /// Для фронтальной мишени первые два столбца гомографии имеют равные нормы и
    /// ортогональны; наклон проявляется как их расхождение. Точная поза здесь не нужна —
    /// достаточно меры «насколько этот ракурс не похож на предыдущие».
    static func tilt(of homography: Homography) -> (degrees: Double, direction: Double) {
        let h = homography.matrix
        let h1 = h[0], h2 = h[1]
        let n1 = (h1.x * h1.x + h1.y * h1.y).squareRoot()
        let n2 = (h2.x * h2.x + h2.y * h2.y).squareRoot()
        guard n1 > 1e-12, n2 > 1e-12 else { return (0, 0) }

        // Перспективные компоненты третьей строки прямо пропорциональны наклону.
        let px = h[2].x / max(n1, 1e-12)
        let py = h[2].y / max(n2, 1e-12)
        let magnitude = (px * px + py * py).squareRoot()
        let degrees = Radians(atan(magnitude * 1000)).degrees.value
        var direction = Radians(atan2(py, px)).degrees.value
        if direction < 0 { direction += 360 }
        return (degrees, direction)
    }

    static func angularSeparation(_ tiltA: Double, _ directionA: Double,
                                  _ tiltB: Double, _ directionB: Double) -> Double {
        // Наклоны рассматриваются как точки на плоскости в полярных координатах:
        // близкими считаются ракурсы и с похожим углом, и с похожим направлением.
        let ax = tiltA * cos(directionA * .pi / 180), ay = tiltA * sin(directionA * .pi / 180)
        let bx = tiltB * cos(directionB * .pi / 180), by = tiltB * sin(directionB * .pi / 180)
        return ((ax - bx) * (ax - bx) + (ay - by) * (ay - by)).squareRoot()
    }
}
