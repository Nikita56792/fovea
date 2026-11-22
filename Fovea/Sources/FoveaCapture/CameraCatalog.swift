import Foundation
import AVFoundation
import CoreMedia
import FoveaCore

/// Описание формата камеры в виде значения (без ссылки на `AVCaptureDevice.Format`),
/// чтобы его можно было передавать между потоками, логировать и сохранять в сессию.
public struct CameraFormatInfo: Sendable, Hashable, Codable {
    public let width: Int
    public let height: Int
    public let minFrameRate: Double
    public let maxFrameRate: Double
    /// FourCC пиксельного формата, например `420v`.
    public let pixelFormat: String
    public let supportsCenterStage: Bool

    public init(width: Int, height: Int, minFrameRate: Double, maxFrameRate: Double,
                pixelFormat: String, supportsCenterStage: Bool) {
        self.width = width
        self.height = height
        self.minFrameRate = minFrameRate
        self.maxFrameRate = maxFrameRate
        self.pixelFormat = pixelFormat
        self.supportsCenterStage = supportsCenterStage
    }

    public var pixelCount: Int { width * height }
    public var aspectRatio: Double { Double(width) / Double(height) }
    public var isLandscape: Bool { width >= height }

    public var summary: String {
        "\(width)×\(height) @ \(Int(minFrameRate))–\(Int(maxFrameRate)) fps [\(pixelFormat)]"
    }
}

/// Описание устройства захвата.
public struct CameraDeviceInfo: Sendable, Hashable, Codable {
    public let uniqueID: String
    public let localizedName: String
    public let deviceType: String
    public let isBuiltIn: Bool
    public let isDeskView: Bool
    public let formats: [CameraFormatInfo]
    public let supportsExposureLock: Bool
    public let supportsFocusLock: Bool
    public let supportsWhiteBalanceLock: Bool
}

/// Перечисление камер и приведение их к значимым типам.
public enum CameraCatalog {
    public static func enumerate() -> [CameraDeviceInfo] {
        let types: [AVCaptureDevice.DeviceType] = [
            .builtInWideAngleCamera, .external, .continuityCamera, .deskViewCamera,
        ]
        let session = AVCaptureDevice.DiscoverySession(deviceTypes: types,
                                                       mediaType: .video,
                                                       position: .unspecified)
        return session.devices.map(info(for:))
    }

    public static func info(for device: AVCaptureDevice) -> CameraDeviceInfo {
        var formats: [CameraFormatInfo] = []
        var seen = Set<CameraFormatInfo>()
        for format in device.formats {
            let dims = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            let subtype = CMFormatDescriptionGetMediaSubType(format.formatDescription)
            let ranges = format.videoSupportedFrameRateRanges
            let info = CameraFormatInfo(
                width: Int(dims.width),
                height: Int(dims.height),
                minFrameRate: ranges.map(\.minFrameRate).min() ?? 0,
                maxFrameRate: ranges.map(\.maxFrameRate).max() ?? 0,
                pixelFormat: fourCharCode(subtype),
                supportsCenterStage: format.isCenterStageSupported)
            if seen.insert(info).inserted { formats.append(info) }
        }
        return CameraDeviceInfo(
            uniqueID: device.uniqueID,
            localizedName: device.localizedName,
            deviceType: device.deviceType.rawValue,
            isBuiltIn: device.deviceType == .builtInWideAngleCamera,
            isDeskView: device.deviceType == .deskViewCamera,
            formats: formats,
            supportsExposureLock: device.isExposureModeSupported(.locked),
            supportsFocusLock: device.isFocusModeSupported(.locked),
            supportsWhiteBalanceLock: device.isWhiteBalanceModeSupported(.locked))
    }

    /// Устройство по умолчанию: встроенная камера, Desk View исключается —
    /// он смотрит на стол, а не на лицо.
    public static func defaultDevice() -> AVCaptureDevice? {
        let types: [AVCaptureDevice.DeviceType] = [.builtInWideAngleCamera, .continuityCamera, .external]
        let session = AVCaptureDevice.DiscoverySession(deviceTypes: types,
                                                       mediaType: .video,
                                                       position: .unspecified)
        return session.devices.first { $0.deviceType == .builtInWideAngleCamera }
            ?? session.devices.first { $0.deviceType != .deskViewCamera }
    }

    static func fourCharCode(_ code: FourCharCode) -> String {
        let bytes = [UInt8((code >> 24) & 0xFF), UInt8((code >> 16) & 0xFF),
                     UInt8((code >> 8) & 0xFF), UInt8(code & 0xFF)]
        return String(bytes: bytes, encoding: .ascii) ?? "????"
    }
}

/// Выбор рабочего формата.
///
/// Критерий — не «максимальное разрешение». Нам нужны пиксели **на глазу** и достаточное
/// поле зрения, чтобы голова не выходила из кадра при естественных перемещениях.
/// Поэтому формат 16:9 проигрывает 4:3 при сравнимом числе пикселей: он получен кропом
/// сенсора по вертикали и теряет запас по вертикальному полю зрения, а квадратный —
/// по горизонтальному (см. docs/HARDWARE_FINDINGS.md §2, ADR-004).
public struct FormatSelector: Sendable {
    /// Минимально допустимая частота кадров.
    public var minimumFrameRate: Double
    /// Идеальное соотношение сторон — нативное для сенсора.
    public var preferredAspectRatio: Double
    /// Насколько терпимо отклонение от идеального соотношения (в логарифмических единицах).
    public var aspectTolerance: Double
    /// Верхняя граница разрешения: сверх неё растёт только цена препроцессинга.
    public var maximumPixelCount: Int
    /// Предпочитать форматы с высокой частотой кадров (60–120 Гц), если камера их поддерживает
    /// (Continuity Camera iPhone, внешние UVC-вебкамеры).
    public var preferHighFrameRate: Bool
    /// Целевая частота кадров, начиная с которой формат получает максимальный бонус.
    public var preferredFrameRate: Double

    public init(minimumFrameRate: Double = 30,
                preferredAspectRatio: Double = 4.0 / 3.0,
                aspectTolerance: Double = 0.25,
                maximumPixelCount: Int = 4_000_000,
                preferHighFrameRate: Bool = true,
                preferredFrameRate: Double = 60) {
        self.minimumFrameRate = minimumFrameRate
        self.preferredAspectRatio = preferredAspectRatio
        self.aspectTolerance = aspectTolerance
        self.maximumPixelCount = maximumPixelCount
        self.preferHighFrameRate = preferHighFrameRate
        self.preferredFrameRate = preferredFrameRate
    }

    public func score(_ format: CameraFormatInfo) -> Double {
        guard format.isLandscape, format.maxFrameRate >= minimumFrameRate else { return -1 }
        guard format.pixelCount <= maximumPixelCount else { return -1 }
        let logDeviation = log(format.aspectRatio / preferredAspectRatio)
        let aspectWeight = exp(-(logDeviation * logDeviation) / (2 * aspectTolerance * aspectTolerance))

        let fpsWeight: Double
        if preferHighFrameRate {
            // При 30 Гц (встроенная камера MacBook) множитель равен 1.0 для всех форматов,
            // поэтому 1760×1328 @ 30 Гц сохраняет прежнее преимущество над 16:9 и квадратом.
            // При 60–120 Гц (Continuity Camera, внешние камеры) высокая частота кадров
            // существенно снижает латентность и смаз радужки: 1080p@60 и 720p@60 обходят 30 Гц,
            // но слишком низкое разрешение (640×480@60) не перебивает 1760×1328@30.
            let upperCap = max(preferredFrameRate * 2.0, 120.0)
            let fpsBoost = min(format.maxFrameRate, upperCap) / 30.0
            let targetBonus = format.maxFrameRate >= preferredFrameRate ? 1.5 : 1.0
            fpsWeight = fpsBoost * fpsBoost * targetBonus
        } else {
            fpsWeight = 1.0
        }

        return Double(format.pixelCount) * aspectWeight * fpsWeight
    }

    public func best(from formats: [CameraFormatInfo]) -> CameraFormatInfo? {
        formats.filter { score($0) > 0 }.max { score($0) < score($1) }
    }

    /// Ранжированный список — для диагностики: видно не только победителя, но и почему.
    public func ranked(_ formats: [CameraFormatInfo]) -> [(format: CameraFormatInfo, score: Double)] {
        formats.map { ($0, score($0)) }.sorted { $0.score > $1.score }
    }
}
