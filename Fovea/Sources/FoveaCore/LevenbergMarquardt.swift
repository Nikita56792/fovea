import Foundation

/// Робастная функция потерь.
///
/// В калибровке и в персональной подгонке выбросы неизбежны: ложно найденный угол доски,
/// моргание на калибровочной точке, отвлечение взгляда. Квадратичная потеря даёт им
/// вес, пропорциональный квадрату ошибки, и один выброс уводит всё решение. Хьюбер
/// переводит хвост в линейный режим и делает оценку устойчивой.
public enum RobustLoss: Sendable {
    case squared
    /// Порог в единицах невязки, за которым потеря становится линейной.
    case huber(delta: Double)

    /// Вес невязки для IRLS: `w` такой, что минимизация `Σ w·r²` эквивалентна
    /// минимизации выбранной потери.
    func weight(forResidual r: Double) -> Double {
        switch self {
        case .squared: return 1
        case .huber(let delta):
            let a = abs(r)
            return a <= delta ? 1 : delta / a
        }
    }
}

/// Оптимизатор Левенберга–Марквардта для нелинейного метода наименьших квадратов.
///
/// Используется всюду, где есть переопределённая нелинейная система: уточнение
/// гомографии, калибровка интринсик (Zhang), экстринсики камера↔экран, совместная
/// оценка каппы, масштаба и формы лица в персональной калибровке.
public struct LevenbergMarquardt: Sendable {

    public struct Options: Sendable {
        public var maxIterations: Int = 100
        public var initialDamping: Double = 1e-3
        public var dampingIncrease: Double = 10
        public var dampingDecrease: Double = 10
        /// Останов по относительному уменьшению суммы квадратов.
        public var functionTolerance: Double = 1e-12
        /// Останов по относительному изменению параметров.
        public var parameterTolerance: Double = 1e-12
        /// Останов по норме градиента.
        public var gradientTolerance: Double = 1e-14
        /// Шаг численного дифференцирования (относительный).
        public var differenceStep: Double = 1e-7
        public var loss: RobustLoss = .squared

        public init() {}
    }

    public struct Report: Sendable {
        public let parameters: [Double]
        public let iterations: Int
        public let initialCost: Double
        public let finalCost: Double
        public let converged: Bool
        public let residualCount: Int

        /// RMS невязки — то, что показывается пользователю как качество калибровки.
        public var rootMeanSquare: Double {
            residualCount > 0 ? (2 * finalCost / Double(residualCount)).squareRoot() : .nan
        }
    }

    public var options: Options

    public init(options: Options = Options()) {
        self.options = options
    }

    /// `residuals` заполняет вектор невязок по текущим параметрам.
    /// `jacobian` — опциональный аналитический якобиан (строк — невязок, столбцов — параметров).
    /// Без него используется центральная разность: медленнее, но не даёт ошибиться
    /// в производных, что на этапе разработки важнее скорости.
    public func minimize(initial: [Double],
                         residualCount: Int,
                         residuals: ([Double]) -> [Double],
                         jacobian: (([Double]) -> Matrix)? = nil) -> Report {

        var parameters = initial
        let parameterCount = parameters.count
        var damping = options.initialDamping

        func cost(_ r: [Double]) -> Double {
            var sum = 0.0
            for value in r { sum += weightedSquare(value) }
            return 0.5 * sum
        }

        var currentResiduals = residuals(parameters)
        precondition(currentResiduals.count == residualCount)
        let initialCost = cost(currentResiduals)
        var currentCost = initialCost
        var iteration = 0
        var converged = false

        while iteration < options.maxIterations {
            iteration += 1

            let J = jacobian?(parameters) ?? numericJacobian(parameters, residualCount, residuals)

            // Веса робастной потери (IRLS): пересчитываются на каждой итерации.
            var weights = [Double](repeating: 1, count: residualCount)
            for i in 0..<residualCount { weights[i] = options.loss.weight(forResidual: currentResiduals[i]) }

            // Нормальные уравнения: (JᵀWJ + λ·diag(JᵀWJ)) δ = −JᵀWr
            var normal = Matrix(rows: parameterCount, columns: parameterCount)
            var gradient = [Double](repeating: 0, count: parameterCount)
            for i in 0..<parameterCount {
                for j in i..<parameterCount {
                    var sum = 0.0
                    for k in 0..<residualCount { sum += weights[k] * J[k, i] * J[k, j] }
                    normal[i, j] = sum
                    normal[j, i] = sum
                }
                var g = 0.0
                for k in 0..<residualCount { g += weights[k] * J[k, i] * currentResiduals[k] }
                gradient[i] = g
            }

            if gradient.map(abs).max() ?? 0 < options.gradientTolerance {
                converged = true
                break
            }

            var accepted = false
            for _ in 0..<20 {
                // Демпфирование по Марквардту — масштабируется диагональю, поэтому
                // не зависит от единиц измерения параметров. Для нас это существенно:
                // в одном векторе живут пиксели, миллиметры и радианы.
                var damped = normal
                for i in 0..<parameterCount {
                    damped[i, i] = normal[i, i] * (1 + damping) + 1e-12
                }
                guard let step = Cholesky.solve(damped, gradient.map { -$0 }) else {
                    damping *= options.dampingIncrease
                    continue
                }

                let candidate = zip(parameters, step).map(+)
                let candidateResiduals = residuals(candidate)
                let candidateCost = cost(candidateResiduals)

                if candidateCost < currentCost {
                    let costChange = currentCost - candidateCost
                    let stepNorm = step.map { $0 * $0 }.reduce(0, +).squareRoot()
                    let parameterNorm = parameters.map { $0 * $0 }.reduce(0, +).squareRoot()

                    parameters = candidate
                    currentResiduals = candidateResiduals
                    currentCost = candidateCost
                    damping = max(damping / options.dampingDecrease, 1e-12)
                    accepted = true

                    if costChange < options.functionTolerance * max(currentCost, 1e-30)
                        || stepNorm < options.parameterTolerance * max(parameterNorm, 1e-30) {
                        converged = true
                    }
                    break
                }
                damping *= options.dampingIncrease
                if damping > 1e12 { break }
            }

            if !accepted || converged { converged = converged || !accepted; break }
        }

        return Report(parameters: parameters,
                      iterations: iteration,
                      initialCost: initialCost,
                      finalCost: currentCost,
                      converged: converged,
                      residualCount: residualCount)
    }

    private func weightedSquare(_ r: Double) -> Double {
        switch options.loss {
        case .squared:
            return r * r
        case .huber(let delta):
            let a = abs(r)
            return a <= delta ? r * r : delta * (2 * a - delta)
        }
    }

    private func numericJacobian(_ parameters: [Double],
                                 _ residualCount: Int,
                                 _ residuals: ([Double]) -> [Double]) -> Matrix {
        var J = Matrix(rows: residualCount, columns: parameters.count)
        var perturbed = parameters
        for j in 0..<parameters.count {
            // Шаг масштабируется величиной параметра: иначе для fx ≈ 1200 и для k1 ≈ 0.1
            // один и тот же абсолютный шаг даёт совершенно разную обусловленность.
            let step = options.differenceStep * max(abs(parameters[j]), 1)
            perturbed[j] = parameters[j] + step
            let plus = residuals(perturbed)
            perturbed[j] = parameters[j] - step
            let minus = residuals(perturbed)
            perturbed[j] = parameters[j]
            for i in 0..<residualCount {
                J[i, j] = (plus[i] - minus[i]) / (2 * step)
            }
        }
        return J
    }
}
