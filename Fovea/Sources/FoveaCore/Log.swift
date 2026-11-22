import Foundation
import os

/// Единая точка логирования. Категории соответствуют модулям, чтобы фильтровать в Console.app
/// и в `log stream --predicate 'subsystem == "dev.fovea"'`.
public enum Log {
    public static let subsystem = "dev.fovea"

    public static let capture = Logger(subsystem: subsystem, category: "capture")
    public static let vision = Logger(subsystem: subsystem, category: "vision")
    public static let geometry = Logger(subsystem: subsystem, category: "geometry")
    public static let calibration = Logger(subsystem: subsystem, category: "calibration")
    public static let filter = Logger(subsystem: subsystem, category: "filter")
    public static let control = Logger(subsystem: subsystem, category: "control")
    public static let ipc = Logger(subsystem: subsystem, category: "ipc")
    public static let app = Logger(subsystem: subsystem, category: "app")

    /// Сигпосты для профилирования стадий пайплайна в Instruments.
    public static let signposts = OSSignposter(subsystem: subsystem, category: "pipeline")
}

/// Замер длительности стадии. Используется в бенчмарках и в диагностическом окне.
public struct StageTimer: Sendable {
    private let start: DispatchTime
    public init() { start = .now() }
    public var elapsed: Seconds { Seconds(Double(DispatchTime.now().uptimeNanoseconds &- start.uptimeNanoseconds) / 1e9) }
}

/// Скользящая статистика для метрик реального времени (FPS, времена стадий).
/// Держит окно фиксированного размера — без аллокаций на горячем пути.
public struct RollingStats: Sendable {
    private var buffer: [Double]
    private var index = 0
    private var filled = 0

    public init(window: Int = 120) {
        precondition(window > 0)
        buffer = [Double](repeating: 0, count: window)
    }

    public mutating func add(_ x: Double) {
        buffer[index] = x
        index = (index + 1) % buffer.count
        filled = Swift.min(filled + 1, buffer.count)
    }

    public var count: Int { filled }
    public var isEmpty: Bool { filled == 0 }

    public var mean: Double {
        guard filled > 0 else { return .nan }
        return buffer.prefix(filled).reduce(0, +) / Double(filled)
    }

    public var standardDeviation: Double {
        guard filled > 1 else { return .nan }
        let m = mean
        let ss = buffer.prefix(filled).reduce(0.0) { $0 + ($1 - m) * ($1 - m) }
        return (ss / Double(filled - 1)).squareRoot()
    }

    /// Персентиль по линейной интерполяции. `p` в [0, 1].
    public func percentile(_ p: Double) -> Double {
        guard filled > 0 else { return .nan }
        let sorted = buffer.prefix(filled).sorted()
        if sorted.count == 1 { return sorted[0] }
        let pos = p.clamped(to: 0...1) * Double(sorted.count - 1)
        let lo = Int(pos.rounded(.down)), hi = Swift.min(lo + 1, sorted.count - 1)
        let frac = pos - Double(lo)
        return sorted[lo] * (1 - frac) + sorted[hi] * frac
    }

    public var median: Double { percentile(0.5) }
    public var min: Double { filled > 0 ? buffer.prefix(filled).min()! : .nan }
    public var max: Double { filled > 0 ? buffer.prefix(filled).max()! : .nan }
}

extension Double {
    func clamped(to r: ClosedRange<Double>) -> Double { Swift.min(Swift.max(self, r.lowerBound), r.upperBound) }
}
