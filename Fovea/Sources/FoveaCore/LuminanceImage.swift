import Foundation

/// Одноканальное изображение яркости в диапазоне [0, 1].
///
/// Отдельный тип, а не `[Float]`, чтобы размеры всегда путешествовали вместе с данными:
/// несовпадение ширины и высоты между кадрами последовательности — тихая ошибка,
/// которая проявляется как «калибровка сошлась, но неверно».
public struct LuminanceImage: Sendable {
    public let width: Int
    public let height: Int
    public var pixels: [Float]

    public init(width: Int, height: Int, pixels: [Float]) {
        precondition(pixels.count == width * height, "размер буфера не соответствует \(width)×\(height)")
        self.width = width
        self.height = height
        self.pixels = pixels
    }

    public init(width: Int, height: Int, repeating value: Float = 0) {
        self.width = width
        self.height = height
        self.pixels = [Float](repeating: value, count: width * height)
    }

    public var count: Int { width * height }

    public subscript(x: Int, y: Int) -> Float {
        get { pixels[y * width + x] }
        set { pixels[y * width + x] = newValue }
    }

    public func hasSameGeometry(as other: LuminanceImage) -> Bool {
        width == other.width && height == other.height
    }

    /// Средняя яркость — грубый индикатор экспозиции.
    public var mean: Double {
        guard !pixels.isEmpty else { return 0 }
        var sum = 0.0
        for value in pixels { sum += Double(value) }
        return sum / Double(pixels.count)
    }

    /// Оценка резкости через сумму квадратов лапласиана.
    ///
    /// Нужна для отбраковки смазанных кадров: смаз в структурированном свете
    /// размывает границы полос и портит декодирование ровно там, где оно и так
    /// наименее надёжно.
    public func sharpness() -> Double {
        guard width > 2, height > 2 else { return 0 }
        var sum = 0.0
        pixels.withUnsafeBufferPointer { p in
            for y in 1..<(height - 1) {
                let row = y * width
                for x in 1..<(width - 1) {
                    let i = row + x
                    // Выражение намеренно разбито: тайп-чекер Swift 6.2 не справляется
                    // с длинной цепочкой смешанных Float/Double операций в одной строке.
                    let center: Float = 4 * p[i]
                    let horizontal: Float = p[i - 1] + p[i + 1]
                    let vertical: Float = p[i - width] + p[i + width]
                    let laplacian = Double(center - horizontal - vertical)
                    sum += laplacian * laplacian
                }
            }
        }
        return sum / Double((width - 2) * (height - 2))
    }
}

/// Источник усреднённых кадров яркости.
///
/// Протокол живёт в ядре, а не рядом с калибровкой, чтобы модуль захвата мог его
/// реализовать, не завися от калибровки, а калибровка — использовать, не завися
/// от AVFoundation. Тесты подставляют синтетический источник.
public protocol LuminanceFrameSource: AnyObject {
    /// Собирает и усредняет `count` кадров, у которых **время экспозиции** позже `after`.
    ///
    /// Ключевое требование — именно время экспозиции, а не время прихода кадра:
    /// между показом паттерна и его появлением в кадре стоит конвейер камеры
    /// (замерено ~67 мс, docs/HARDWARE_FINDINGS.md §8.1). Кадр, экспонированный до
    /// смены картинки, содержит предыдущий паттерн — принять его значит получить
    /// правдоподобный, но неверный код.
    func averagedFrame(count: Int, after: Seconds, timeout: Seconds) throws -> LuminanceImage
}
