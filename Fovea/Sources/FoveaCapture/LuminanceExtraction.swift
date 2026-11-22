import Foundation
import CoreVideo
import Accelerate
import FoveaCore

extension LuminanceImage {

    /// Извлекает яркость из кадра камеры.
    ///
    /// Поддерживаются BGRA (наш рабочий формат вывода) и планарные YUV-форматы,
    /// у которых Y-плоскость **уже является** яркостью — для них копирование
    /// плоскости оказывается и точнее, и на порядок быстрее пересчёта из RGB.
    public init?(pixelBuffer: CVPixelBuffer, downsample: Int = 1) {
        precondition(downsample >= 1)
        let format = CVPixelBufferGetPixelFormatType(pixelBuffer)

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        switch format {
        case kCVPixelFormatType_32BGRA:
            guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
            let sourceWidth = CVPixelBufferGetWidth(pixelBuffer)
            let sourceHeight = CVPixelBufferGetHeight(pixelBuffer)
            let stride = CVPixelBufferGetBytesPerRow(pixelBuffer)
            self.init(bgra: base.assumingMemoryBound(to: UInt8.self),
                      width: sourceWidth, height: sourceHeight,
                      bytesPerRow: stride, downsample: downsample)

        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
             kCVPixelFormatType_420YpCbCr8BiPlanarFullRange:
            guard let base = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0) else { return nil }
            let sourceWidth = CVPixelBufferGetWidthOfPlane(pixelBuffer, 0)
            let sourceHeight = CVPixelBufferGetHeightOfPlane(pixelBuffer, 0)
            let stride = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0)
            // Video range кодирует яркость в 16…235; растягиваем до полного диапазона,
            // иначе амплитуда модуляции занижается почти на 14% и пороги декодера
            // приходится подкручивать вслепую.
            let isVideoRange = format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            self.init(luma: base.assumingMemoryBound(to: UInt8.self),
                      width: sourceWidth, height: sourceHeight,
                      bytesPerRow: stride, downsample: downsample,
                      videoRange: isVideoRange)

        default:
            return nil
        }
    }

    private init(bgra base: UnsafePointer<UInt8>, width sourceWidth: Int, height sourceHeight: Int,
                 bytesPerRow: Int, downsample: Int) {
        let outputWidth = sourceWidth / downsample
        let outputHeight = sourceHeight / downsample
        var output = [Float](repeating: 0, count: outputWidth * outputHeight)

        // Коэффициенты Rec. 709. Точная колориметрия здесь не критична (экран
        // ахроматичен), но постоянство важно: смена формулы между кадрами
        // последовательности изменила бы пороги декодирования.
        let kR: Float = 0.2126 / 255, kG: Float = 0.7152 / 255, kB: Float = 0.0722 / 255

        output.withUnsafeMutableBufferPointer { destination in
            for y in 0..<outputHeight {
                let row = base + (y * downsample) * bytesPerRow
                let outputRow = y * outputWidth
                for x in 0..<outputWidth {
                    let i = (x * downsample) * 4
                    let b = Float(row[i]), g = Float(row[i + 1]), r = Float(row[i + 2])
                    destination[outputRow + x] = r * kR + g * kG + b * kB
                }
            }
        }
        self.init(width: outputWidth, height: outputHeight, pixels: output)
    }

    private init(luma base: UnsafePointer<UInt8>, width sourceWidth: Int, height sourceHeight: Int,
                 bytesPerRow: Int, downsample: Int, videoRange: Bool) {
        let outputWidth = sourceWidth / downsample
        let outputHeight = sourceHeight / downsample
        var output = [Float](repeating: 0, count: outputWidth * outputHeight)

        let scale: Float = videoRange ? 1 / 219 : 1 / 255
        let bias: Float = videoRange ? -16 : 0

        output.withUnsafeMutableBufferPointer { destination in
            for y in 0..<outputHeight {
                let row = base + (y * downsample) * bytesPerRow
                let outputRow = y * outputWidth
                for x in 0..<outputWidth {
                    let value = (Float(row[x * downsample]) + bias) * scale
                    destination[outputRow + x] = min(max(value, 0), 1)
                }
            }
        }
        self.init(width: outputWidth, height: outputHeight, pixels: output)
    }

    /// Накапливает среднее по нескольким кадрам.
    ///
    /// Усреднение обязательно: единичный кадр несёт шум сенсора, а при
    /// неуправляемой экспозиции ([HARDWARE_FINDINGS.md §4](../../docs/HARDWARE_FINDINGS.md))
    /// ещё и остаточные колебания яркости. Три-четыре кадра снижают шум вдвое
    /// практически бесплатно — они всё равно ждутся, пока устаканится экран.
    public mutating func accumulate(_ other: LuminanceImage, weight: Float) {
        precondition(hasSameGeometry(as: other))
        other.pixels.withUnsafeBufferPointer { source in
            pixels.withUnsafeMutableBufferPointer { destination in
                for i in 0..<destination.count { destination[i] += source[i] * weight }
            }
        }
    }
}
