import Foundation

/// Типобезопасные физические величины.
///
/// Мотивация — не академическая. В этом проекте одновременно живут миллиметры (геометрия),
/// точки AppKit (UI), пиксели кадра (зрение) и градусы/радианы (углы). Смешение единиц —
/// наиболее вероятный класс багов, и он **не проявляется как краш**: система просто начинает
/// врать на постоянный множитель. Поэтому единицы кодируются в типах и ловятся компилятором.
public protocol UnitScalar: Comparable, Hashable, Codable, Sendable,
                            ExpressibleByFloatLiteral, ExpressibleByIntegerLiteral,
                            CustomStringConvertible, AdditiveArithmetic {
    var value: Double { get }
    init(_ value: Double)
    static var unitSuffix: String { get }
}

extension UnitScalar {
    public init(floatLiteral v: Double) { self.init(v) }
    public init(integerLiteral v: Int) { self.init(Double(v)) }
    public var description: String { String(format: "%.4g", value) + Self.unitSuffix }

    public static var zero: Self { Self(0) }
    public static func + (a: Self, b: Self) -> Self { Self(a.value + b.value) }
    public static func - (a: Self, b: Self) -> Self { Self(a.value - b.value) }
    public static prefix func - (a: Self) -> Self { Self(-a.value) }
    public static func < (a: Self, b: Self) -> Bool { a.value < b.value }

    /// Умножение на безразмерный скаляр. Умножение двух величин с единицами намеренно
    /// не определено: `мм * мм` — это мм², и молчаливо возвращать `мм` было бы ложью.
    public static func * (a: Self, k: Double) -> Self { Self(a.value * k) }
    public static func * (k: Double, a: Self) -> Self { Self(a.value * k) }
    public static func / (a: Self, k: Double) -> Self { Self(a.value / k) }
    /// Отношение двух величин одной размерности — безразмерное число.
    public static func / (a: Self, b: Self) -> Double { a.value / b.value }

    public var isFinite: Bool { value.isFinite }
    public func clamped(to r: ClosedRange<Self>) -> Self { Swift.min(Swift.max(self, r.lowerBound), r.upperBound) }
}

// MARK: - Длины

/// Миллиметры — базовая единица длины во всей внутренней геометрии.
public struct Millimeters: UnitScalar {
    public var value: Double
    public init(_ value: Double) { self.value = value }
    public static let unitSuffix = " mm"
    public var centimeters: Double { value / 10 }
    public var meters: Double { value / 1000 }
    public static func centimeters(_ cm: Double) -> Millimeters { Millimeters(cm * 10) }
}

/// Точки AppKit (логические пиксели интерфейса).
public struct Points: UnitScalar {
    public var value: Double
    public init(_ value: Double) { self.value = value }
    public static let unitSuffix = " pt"
}

/// Пиксели кадра камеры. Не то же самое, что точки экрана.
public struct Pixels: UnitScalar {
    public var value: Double
    public init(_ value: Double) { self.value = value }
    public static let unitSuffix = " px"
}

// MARK: - Углы

public struct Radians: UnitScalar {
    public var value: Double
    public init(_ value: Double) { self.value = value }
    public static let unitSuffix = " rad"
    public var degrees: Degrees { Degrees(value * 180 / .pi) }
}

public struct Degrees: UnitScalar {
    public var value: Double
    public init(_ value: Double) { self.value = value }
    public static let unitSuffix = "°"
    public var radians: Radians { Radians(value * .pi / 180) }
}

// MARK: - Время

public struct Seconds: UnitScalar {
    public var value: Double
    public init(_ value: Double) { self.value = value }
    public static let unitSuffix = " s"
    public var milliseconds: Double { value * 1000 }
    public static func milliseconds(_ ms: Double) -> Seconds { Seconds(ms / 1000) }
}

public struct Hertz: UnitScalar {
    public var value: Double
    public init(_ value: Double) { self.value = value }
    public static let unitSuffix = " Hz"
    public var period: Seconds { Seconds(1 / value) }
}

// MARK: - Переходы между мм и точками

/// Масштаб конкретного дисплея: сколько точек AppKit приходится на миллиметр.
///
/// Для встроенного дисплея MacBook Pro 16" (Mac16,5) замерено 5.0197 pt/mm
/// (1728 pt / 344.245 mm) — см. docs/HARDWARE_FINDINGS.md §7.
public struct DisplayScale: Sendable, Hashable, Codable {
    public let pointsPerMillimeterX: Double
    public let pointsPerMillimeterY: Double

    public init(pointsPerMillimeterX x: Double, pointsPerMillimeterY y: Double) {
        self.pointsPerMillimeterX = x
        self.pointsPerMillimeterY = y
    }

    public func points(x mm: Millimeters) -> Points { Points(mm.value * pointsPerMillimeterX) }
    public func points(y mm: Millimeters) -> Points { Points(mm.value * pointsPerMillimeterY) }
    public func millimeters(x pt: Points) -> Millimeters { Millimeters(pt.value / pointsPerMillimeterX) }
    public func millimeters(y pt: Points) -> Millimeters { Millimeters(pt.value / pointsPerMillimeterY) }

    /// Насколько неквадратны пиксели. Существенное отклонение от 1.0 — сигнал, что
    /// физический размер из EDID враньё (частая беда внешних мониторов).
    public var aspectConsistency: Double { pointsPerMillimeterX / pointsPerMillimeterY }
}

// MARK: - Угловая ↔ линейная ошибка

/// Линейный размер, соответствующий углу на заданной дистанции.
/// Это перевод «градусы ↔ миллиметры на экране», на котором держатся все метрики точности.
public func linearExtent(of angle: Degrees, atDistance d: Millimeters) -> Millimeters {
    Millimeters(d.value * tan(angle.radians.value))
}

/// Обратный перевод: какой угол стягивает линейный отрезок с заданной дистанции.
public func angularExtent(of size: Millimeters, atDistance d: Millimeters) -> Degrees {
    Radians(atan2(size.value, d.value)).degrees
}
