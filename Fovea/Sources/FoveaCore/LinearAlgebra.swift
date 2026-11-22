import Foundation

/// Плотная матрица двойной точности, хранение по строкам.
///
/// Своя реализация вместо LAPACK намеренно: все матрицы в этом проекте маленькие
/// (нормальные уравнения калибровки — самое большое, ~90×90), а LAPACK-обёртки в
/// Accelerate меняют сигнатуры между версиями SDK и тянут за собой возню с
/// `__LAPACK_int`. Собственный код на 200 строк здесь надёжнее и полностью
/// покрывается тестами.
public struct Matrix: Sendable, Equatable {
    public private(set) var rows: Int
    public private(set) var columns: Int
    public private(set) var elements: [Double]

    public init(rows: Int, columns: Int, repeating value: Double = 0) {
        precondition(rows > 0 && columns > 0)
        self.rows = rows
        self.columns = columns
        self.elements = [Double](repeating: value, count: rows * columns)
    }

    public init(rows: Int, columns: Int, elements: [Double]) {
        precondition(elements.count == rows * columns)
        self.rows = rows
        self.columns = columns
        self.elements = elements
    }

    public static func identity(_ n: Int) -> Matrix {
        var m = Matrix(rows: n, columns: n)
        for i in 0..<n { m[i, i] = 1 }
        return m
    }

    public subscript(row: Int, column: Int) -> Double {
        get { elements[row * columns + column] }
        set { elements[row * columns + column] = newValue }
    }

    public var transposed: Matrix {
        var out = Matrix(rows: columns, columns: rows)
        for i in 0..<rows {
            for j in 0..<columns { out[j, i] = self[i, j] }
        }
        return out
    }

    public static func * (a: Matrix, b: Matrix) -> Matrix {
        precondition(a.columns == b.rows)
        var out = Matrix(rows: a.rows, columns: b.columns)
        for i in 0..<a.rows {
            for k in 0..<a.columns {
                let aik = a[i, k]
                guard aik != 0 else { continue }
                for j in 0..<b.columns { out[i, j] += aik * b[k, j] }
            }
        }
        return out
    }

    public static func * (a: Matrix, v: [Double]) -> [Double] {
        precondition(a.columns == v.count)
        var out = [Double](repeating: 0, count: a.rows)
        for i in 0..<a.rows {
            var sum = 0.0
            for j in 0..<a.columns { sum += a[i, j] * v[j] }
            out[i] = sum
        }
        return out
    }

    /// `AᵀA` — нормальная матрица. Считается напрямую, без промежуточного транспонирования.
    public var gramian: Matrix {
        var out = Matrix(rows: columns, columns: columns)
        for i in 0..<columns {
            for j in i..<columns {
                var sum = 0.0
                for k in 0..<rows { sum += self[k, i] * self[k, j] }
                out[i, j] = sum
                out[j, i] = sum
            }
        }
        return out
    }

    public var isSquare: Bool { rows == columns }
}

// MARK: - Симметричная задача на собственные значения (метод Якоби)

public enum SymmetricEigen {

    public struct Result: Sendable {
        /// Собственные значения по возрастанию.
        public let values: [Double]
        /// Собственные векторы: `vectors[i]` соответствует `values[i]`.
        public let vectors: [[Double]]
    }

    /// Циклический метод Якоби для симметричных матриц.
    ///
    /// Сходится всегда и даёт полную ортогональность собственных векторов, что важно
    /// для устойчивости DLT: там берётся вектор, отвечающий наименьшему собственному
    /// значению `AᵀA`, и его точность прямо определяет качество гомографии.
    public static func decompose(_ input: Matrix, iterations: Int = 100, tolerance: Double = 1e-16) -> Result {
        precondition(input.isSquare)
        let n = input.rows
        var a = input
        var v = Matrix.identity(n)

        for _ in 0..<iterations {
            // Сумма квадратов внедиагональных элементов — мера «недодиагонализованности».
            var offDiagonal = 0.0
            for i in 0..<n {
                for j in (i + 1)..<n { offDiagonal += a[i, j] * a[i, j] }
            }
            if offDiagonal < tolerance { break }

            for p in 0..<(n - 1) {
                for q in (p + 1)..<n {
                    let apq = a[p, q]
                    guard abs(apq) > 1e-300 else { continue }
                    let theta = (a[q, q] - a[p, p]) / (2 * apq)
                    let t = (theta >= 0 ? 1.0 : -1.0) / (abs(theta) + (theta * theta + 1).squareRoot())
                    let c = 1 / (t * t + 1).squareRoot()
                    let s = t * c

                    for k in 0..<n {
                        let akp = a[k, p], akq = a[k, q]
                        a[k, p] = c * akp - s * akq
                        a[k, q] = s * akp + c * akq
                    }
                    for k in 0..<n {
                        let apk = a[p, k], aqk = a[q, k]
                        a[p, k] = c * apk - s * aqk
                        a[q, k] = s * apk + c * aqk
                    }
                    for k in 0..<n {
                        let vkp = v[k, p], vkq = v[k, q]
                        v[k, p] = c * vkp - s * vkq
                        v[k, q] = s * vkp + c * vkq
                    }
                }
            }
        }

        let pairs = (0..<n).map { i in
            (value: a[i, i], vector: (0..<n).map { v[$0, i] })
        }.sorted { $0.value < $1.value }

        return Result(values: pairs.map(\.value), vectors: pairs.map(\.vector))
    }

    /// Собственный вектор наименьшего собственного значения `AᵀA` — решение
    /// однородной системы `Ax = 0` в смысле наименьших квадратов при `‖x‖ = 1`.
    public static func nullSpaceVector(of a: Matrix) -> [Double] {
        decompose(a.gramian).vectors[0]
    }
}

// MARK: - Разложение Холецкого

public enum Cholesky {

    /// Решает `Ax = b` для симметричной положительно определённой `A`.
    /// Возвращает `nil`, если матрица не положительно определена — для LM это сигнал
    /// увеличить демпфирование, а не ошибка.
    public static func solve(_ a: Matrix, _ b: [Double]) -> [Double]? {
        precondition(a.isSquare && a.rows == b.count)
        let n = a.rows
        var l = Matrix(rows: n, columns: n)

        for i in 0..<n {
            for j in 0...i {
                var sum = a[i, j]
                for k in 0..<j { sum -= l[i, k] * l[j, k] }
                if i == j {
                    guard sum > 0 else { return nil }
                    l[i, j] = sum.squareRoot()
                } else {
                    l[i, j] = sum / l[j, j]
                }
            }
        }

        // Прямой ход: Ly = b
        var y = [Double](repeating: 0, count: n)
        for i in 0..<n {
            var sum = b[i]
            for k in 0..<i { sum -= l[i, k] * y[k] }
            y[i] = sum / l[i, i]
        }
        // Обратный ход: Lᵀx = y
        var x = [Double](repeating: 0, count: n)
        for i in stride(from: n - 1, through: 0, by: -1) {
            var sum = y[i]
            for k in (i + 1)..<n { sum -= l[k, i] * x[k] }
            x[i] = sum / l[i, i]
        }
        return x
    }
}
