import Foundation
import FoveaCore

/// Собирает кадры камеры и отдаёт усреднённые изображения яркости.
///
/// Живёт между очередью захвата (куда приходят кадры) и потоком, который ведёт
/// последовательность паттернов. Отбор идёт по **времени экспозиции**: кадр,
/// экспонированный до смены картинки на экране, содержит предыдущий паттерн.
public final class FrameCollector: LuminanceFrameSource, @unchecked Sendable {

    private let lock = NSCondition()
    private var frames: [(timestamp: Seconds, image: LuminanceImage)] = []
    private var isStopped = false
    /// Сколько кадров держать в буфере. Больше не нужно: потребитель забирает
    /// их сразу, а старые кадры бесполезны по определению.
    private let capacity: Int
    public let downsample: Int

    public private(set) var acceptedCount = 0
    public private(set) var conversionFailureCount = 0

    public init(capacity: Int = 12, downsample: Int = 1) {
        self.capacity = capacity
        self.downsample = downsample
    }

    /// Подключается как обработчик кадров `CaptureController`.
    public func ingest(_ frame: CapturedFrame) {
        guard let image = LuminanceImage(pixelBuffer: frame.pixelBuffer, downsample: downsample) else {
            lock.lock(); conversionFailureCount += 1; lock.unlock()
            return
        }
        lock.lock()
        frames.append((frame.presentationTime, image))
        if frames.count > capacity { frames.removeFirst(frames.count - capacity) }
        acceptedCount += 1
        lock.signal()
        lock.unlock()
    }

    public func stop() {
        lock.lock()
        isStopped = true
        lock.broadcast()
        lock.unlock()
    }

    public enum CollectorError: Error, CustomStringConvertible {
        case timedOut(collected: Int, needed: Int)
        case stopped

        public var description: String {
            switch self {
            case .timedOut(let collected, let needed):
                return "Не дождались кадров: собрано \(collected) из \(needed)"
            case .stopped:
                return "Сбор кадров остановлен"
            }
        }
    }

    public func averagedFrame(count: Int, after: Seconds, timeout: Seconds) throws -> LuminanceImage {
        precondition(count > 0)
        let deadline = Date().addingTimeInterval(timeout.value)
        var collected: [LuminanceImage] = []

        lock.lock()
        defer { lock.unlock() }

        while collected.count < count {
            if isStopped { throw CollectorError.stopped }

            // Забираем только кадры, экспонированные строго после показа паттерна,
            // и сразу удаляем их: повторное использование кадра исказило бы усреднение.
            var remaining: [(timestamp: Seconds, image: LuminanceImage)] = []
            for entry in frames {
                if entry.timestamp.value > after.value, collected.count < count {
                    collected.append(entry.image)
                } else if entry.timestamp.value > after.value {
                    remaining.append(entry)
                }
            }
            frames = remaining

            if collected.count >= count { break }
            if !lock.wait(until: deadline) {
                throw CollectorError.timedOut(collected: collected.count, needed: count)
            }
        }

        var result = LuminanceImage(width: collected[0].width, height: collected[0].height)
        let weight = Float(1) / Float(collected.count)
        for image in collected { result.accumulate(image, weight: weight) }
        return result
    }
}
