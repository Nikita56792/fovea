import Foundation
import FoveaCore
import FoveaGeometry

/// Сохранённая калибровка оптики для конкретной камеры.
public struct OpticsProfile: Codable, Sendable {
    public static let currentSchemaVersion = 1

    public var schemaVersion: Int
    public var cameraUniqueID: String
    public var cameraName: String
    /// Формат, в котором велась калибровка. Интринсики привязаны к разрешению:
    /// при смене формата их обязательно пересчитывать (`CameraIntrinsics.scaled`),
    /// а при смене кропа сенсора — калибровать заново.
    public var calibratedWidth: Int
    public var calibratedHeight: Int
    public var intrinsics: CameraIntrinsics
    public var reprojectionRMS: Double
    public var maximumError: Double
    public var viewCount: Int
    public var createdAt: Date
    public var appVersion: String

    public init(schemaVersion: Int = OpticsProfile.currentSchemaVersion,
                cameraUniqueID: String, cameraName: String,
                calibratedWidth: Int, calibratedHeight: Int,
                intrinsics: CameraIntrinsics,
                reprojectionRMS: Double, maximumError: Double,
                viewCount: Int, createdAt: Date = Date(), appVersion: String) {
        self.schemaVersion = schemaVersion
        self.cameraUniqueID = cameraUniqueID
        self.cameraName = cameraName
        self.calibratedWidth = calibratedWidth
        self.calibratedHeight = calibratedHeight
        self.intrinsics = intrinsics
        self.reprojectionRMS = reprojectionRMS
        self.maximumError = maximumError
        self.viewCount = viewCount
        self.createdAt = createdAt
        self.appVersion = appVersion
    }

    /// Пригодны ли параметры для заданного формата захвата.
    public func matches(width: Int, height: Int) -> Bool {
        // Совпадение соотношения сторон означает, что кроп сенсора тот же и
        // интринсики можно просто отмасштабировать.
        let calibratedAspect = Double(calibratedWidth) / Double(calibratedHeight)
        let requestedAspect = Double(width) / Double(height)
        return abs(calibratedAspect - requestedAspect) < 0.01
    }

    /// Интринсики, пересчитанные под запрошенный формат.
    public func intrinsics(forWidth width: Int, height: Int) -> CameraIntrinsics? {
        guard matches(width: width, height: height) else { return nil }
        if width == calibratedWidth && height == calibratedHeight { return intrinsics }
        return intrinsics.scaled(toWidth: width, height: height)
    }
}

/// Сохранённая геометрия «камера ↔ дисплей».
public struct ScreenGeometryProfile: Codable, Sendable {
    public static let currentSchemaVersion = 1

    public var schemaVersion: Int
    public var cameraUniqueID: String
    /// Стабильный идентификатор дисплея. `CGDirectDisplayID` меняется между
    /// перезагрузками, поэтому в файл он не годится; используем связку
    /// «имя + физический размер».
    public var displayKey: String
    public var extrinsics: ScreenExtrinsics
    public var physicalWidthMillimeters: Double
    public var physicalHeightMillimeters: Double
    public var createdAt: Date

    public init(schemaVersion: Int = ScreenGeometryProfile.currentSchemaVersion,
                cameraUniqueID: String, displayKey: String,
                extrinsics: ScreenExtrinsics,
                physicalWidthMillimeters: Double, physicalHeightMillimeters: Double,
                createdAt: Date = Date()) {
        self.schemaVersion = schemaVersion
        self.cameraUniqueID = cameraUniqueID
        self.displayKey = displayKey
        self.extrinsics = extrinsics
        self.physicalWidthMillimeters = physicalWidthMillimeters
        self.physicalHeightMillimeters = physicalHeightMillimeters
        self.createdAt = createdAt
    }
}

/// Хранилище калибровок оптики.
public struct OpticsStore: Sendable {

    public let rootDirectory: URL

    /// Каталог по умолчанию: `~/Library/Application Support/Fovea/optics`.
    public static func defaultDirectory() -> URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Fovea", isDirectory: true)
            .appendingPathComponent("optics", isDirectory: true)
    }

    public init(rootDirectory: URL = OpticsStore.defaultDirectory()) {
        self.rootDirectory = rootDirectory
    }

    public enum StoreError: Error, CustomStringConvertible {
        case unsupportedSchema(found: Int, supported: Int)

        public var description: String {
            switch self {
            case .unsupportedSchema(let found, let supported):
                return "Файл калибровки версии \(found), поддерживается до \(supported). "
                     + "Требуется повторная калибровка."
            }
        }
    }

    // MARK: - Интринсики

    public func opticsURL(cameraUniqueID: String) -> URL {
        rootDirectory.appendingPathComponent("\(sanitize(cameraUniqueID)).json")
    }

    public func save(_ profile: OpticsProfile) throws {
        try FileManager.default.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        let data = try encoder.encode(profile)
        // Атомарная запись: прерывание на середине не должно оставлять
        // повреждённый файл, из-за которого система молча уйдёт на априор.
        try data.write(to: opticsURL(cameraUniqueID: profile.cameraUniqueID), options: .atomic)
    }

    public func loadOptics(cameraUniqueID: String) throws -> OpticsProfile? {
        let url = opticsURL(cameraUniqueID: cameraUniqueID)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let profile = try decoder.decode(OpticsProfile.self, from: Data(contentsOf: url))
        guard profile.schemaVersion <= OpticsProfile.currentSchemaVersion else {
            throw StoreError.unsupportedSchema(found: profile.schemaVersion,
                                               supported: OpticsProfile.currentSchemaVersion)
        }
        return profile
    }

    // MARK: - Геометрия экрана

    public func screenURL(cameraUniqueID: String, displayKey: String) -> URL {
        rootDirectory.appendingPathComponent("\(sanitize(cameraUniqueID))+\(sanitize(displayKey)).json")
    }

    public func save(_ profile: ScreenGeometryProfile) throws {
        try FileManager.default.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        let data = try encoder.encode(profile)
        try data.write(to: screenURL(cameraUniqueID: profile.cameraUniqueID,
                                     displayKey: profile.displayKey), options: .atomic)
    }

    public func loadScreenGeometry(cameraUniqueID: String, displayKey: String) throws -> ScreenGeometryProfile? {
        let url = screenURL(cameraUniqueID: cameraUniqueID, displayKey: displayKey)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let profile = try decoder.decode(ScreenGeometryProfile.self, from: Data(contentsOf: url))
        guard profile.schemaVersion <= ScreenGeometryProfile.currentSchemaVersion else {
            throw StoreError.unsupportedSchema(found: profile.schemaVersion,
                                               supported: ScreenGeometryProfile.currentSchemaVersion)
        }
        return profile
    }

    /// Стабильный ключ дисплея: `CGDirectDisplayID` не переживает перезагрузку,
    /// поэтому в имени файла используются имя и физический размер.
    public static func displayKey(name: String, widthMillimeters: Double, heightMillimeters: Double) -> String {
        String(format: "%@_%.0fx%.0f", name, widthMillimeters, heightMillimeters)
    }

    private func sanitize(_ value: String) -> String {
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-_."))
        return String(value.unicodeScalars.map { allowed.contains($0) ? Character($0) : "_" })
    }
}
