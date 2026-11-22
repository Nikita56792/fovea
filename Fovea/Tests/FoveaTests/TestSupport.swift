import Testing
import Foundation
import simd

/// Сравнение с допуском.
///
/// Почти все проверки в этом проекте численные, и сообщение об ошибке обязано показывать
/// фактическое расхождение: без него отладка геометрии превращается в гадание.
func near(_ actual: Double,
          _ expected: Double,
          _ tolerance: Double,
          _ note: @autoclosure () -> String = "",
          sourceLocation: SourceLocation = #_sourceLocation) {
    let delta = abs(actual - expected)
    guard !(delta <= tolerance) else { return }
    let text = note()
    let suffix = text.isEmpty ? "" : "  [\(text)]"
    Issue.record(
        Comment(rawValue: String(format: "ожидалось %.12g, получено %.12g (расхождение %.3g > %.3g)%@",
                                 expected, actual, delta, tolerance, suffix)),
        sourceLocation: sourceLocation)
}

/// Совпадение векторов покомпонентно.
///
/// Используется вместо сравнения угла между ними: `acos` вблизи нуля теряет половину
/// значащих разрядов (`acos(1−ε) ≈ √(2ε)`), и тест мерил бы точность `acos`, а не кода.
func near(_ actual: SIMD3<Double>,
          _ expected: SIMD3<Double>,
          _ tolerance: Double,
          _ note: @autoclosure () -> String = "",
          sourceLocation: SourceLocation = #_sourceLocation) {
    near(simd_length(actual - expected), 0, tolerance, note(), sourceLocation: sourceLocation)
}

func near(_ actual: SIMD2<Double>,
          _ expected: SIMD2<Double>,
          _ tolerance: Double,
          _ note: @autoclosure () -> String = "",
          sourceLocation: SourceLocation = #_sourceLocation) {
    near(simd_length(actual - expected), 0, tolerance, note(), sourceLocation: sourceLocation)
}
