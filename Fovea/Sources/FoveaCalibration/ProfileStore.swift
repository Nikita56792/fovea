import Foundation
import FoveaCore

/// Атомарное хранилище персональных профилей калибровки.
///
/// Структура каталога (по умолчанию `~/Library/Application Support/Fovea/profiles/`):
/// ```
/// profiles/
///   active.json
///   <uuid>/
///     profile.json
///     samples.json
/// ```
/// Сырые сэмплы сохраняются рядом с профилем, чтобы при обновлении алгоритмов
/// пересчитывать модель без повторной калибровки пользователем (docs/CALIBRATION.md).
public struct ProfileStore: Sendable {

    public let rootDirectory: URL

    public static func defaultDirectory() -> URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Fovea", isDirectory: true)
            .appendingPathComponent("profiles", isDirectory: true)
    }

    public init(rootDirectory: URL = ProfileStore.defaultDirectory()) {
        self.rootDirectory = rootDirectory
    }

    public enum StoreError: Error, CustomStringConvertible {
        case unsupportedSchema(found: Int, supported: Int)
        case profileNotFound(UUID)

        public var description: String {
            switch self {
            case .unsupportedSchema(let found, let supported):
                return "Персональный профиль версии \(found), поддерживается до \(supported)."
            case .profileNotFound(let id):
                return "Персональный профиль \(id.uuidString) не найден."
            }
        }
    }

    private struct ActivePointer: Codable {
        var activeProfileID: UUID
        var updatedAt: Date
    }

    // MARK: - Пути

    public func profileDirectory(id: UUID) -> URL {
        rootDirectory.appendingPathComponent(id.uuidString, isDirectory: true)
    }

    public func profileURL(id: UUID) -> URL {
        profileDirectory(id: id).appendingPathComponent("profile.json")
    }

    public func samplesURL(id: UUID) -> URL {
        profileDirectory(id: id).appendingPathComponent("samples.json")
    }

    public var activePointerURL: URL {
        rootDirectory.appendingPathComponent("active.json")
    }

    // MARK: - Запись и чтение

    /// Атомарно сохраняет профиль и (опционально) его сырые сэмплы.
    public func save(_ profile: PersonalProfile,
                     samples: [PersonalCalibrationSample]? = nil,
                     setActive: Bool = false) throws {
        let dir = profileDirectory(id: profile.id)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let encoder = Self.makeEncoder(pretty: true)
        let profileData = try encoder.encode(profile)
        try profileData.write(to: profileURL(id: profile.id), options: .atomic)

        if let samples {
            let compactEncoder = Self.makeEncoder(pretty: false)
            let sampleData = try compactEncoder.encode(samples)
            try sampleData.write(to: samplesURL(id: profile.id), options: .atomic)
        }

        if setActive {
            try setActiveProfile(id: profile.id)
        }
    }

    public func loadProfile(id: UUID) throws -> PersonalProfile? {
        let url = profileURL(id: id)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let data = try Data(contentsOf: url)
        let profile = try Self.makeDecoder().decode(PersonalProfile.self, from: data)
        guard profile.schemaVersion >= PersonalProfile.minimumSupportedSchemaVersion else {
            // Устаревший профиль с несовместимой геометрией (например, v1) безопасно игнорируем.
            return nil
        }
        guard profile.schemaVersion <= PersonalProfile.currentSchemaVersion else {
            throw StoreError.unsupportedSchema(
                found: profile.schemaVersion,
                supported: PersonalProfile.currentSchemaVersion)
        }
        return profile
    }

    public func loadSamples(id: UUID) throws -> [PersonalCalibrationSample] {
        let url = samplesURL(id: id)
        guard FileManager.default.fileExists(atPath: url.path) else { return [] }
        let data = try Data(contentsOf: url)
        return try Self.makeDecoder().decode([PersonalCalibrationSample].self, from: data)
    }

    /// Возвращает все сохранённые профили, отсортированные по дате обновления (новые первыми).
    public func listProfiles() throws -> [PersonalProfile] {
        guard FileManager.default.fileExists(atPath: rootDirectory.path) else { return [] }
        let contents = try FileManager.default.contentsOfDirectory(
            at: rootDirectory,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles])

        var profiles: [PersonalProfile] = []
        for entry in contents {
            guard let id = UUID(uuidString: entry.lastPathComponent) else { continue }
            if let profile = try? loadProfile(id: id) {
                profiles.append(profile)
            }
        }
        return profiles.sorted { $0.updatedAt > $1.updatedAt }
    }

    /// Удаляет профиль и его сэмплы. Если он был активным — сбрасывает указатель активного профиля.
    public func deleteProfile(id: UUID) throws {
        let dir = profileDirectory(id: id)
        if FileManager.default.fileExists(atPath: dir.path) {
            try FileManager.default.removeItem(at: dir)
        }
        if let activeID = try activeProfileID(), activeID == id {
            try setActiveProfile(id: nil)
        }
    }

    // MARK: - Активный профиль

    public func setActiveProfile(id: UUID?) throws {
        try FileManager.default.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
        guard let id else {
            if FileManager.default.fileExists(atPath: activePointerURL.path) {
                try FileManager.default.removeItem(at: activePointerURL)
            }
            return
        }
        guard FileManager.default.fileExists(atPath: profileURL(id: id).path) else {
            throw StoreError.profileNotFound(id)
        }
        let pointer = ActivePointer(activeProfileID: id, updatedAt: Date())
        let data = try Self.makeEncoder(pretty: true).encode(pointer)
        try data.write(to: activePointerURL, options: .atomic)
    }

    public func activeProfileID() throws -> UUID? {
        guard FileManager.default.fileExists(atPath: activePointerURL.path) else { return nil }
        let data = try Data(contentsOf: activePointerURL)
        return try Self.makeDecoder().decode(ActivePointer.self, from: data).activeProfileID
    }

    public func loadActiveProfile() throws -> PersonalProfile? {
        guard let id = try activeProfileID() else { return nil }
        return try loadProfile(id: id)
    }

    // MARK: - Кодировщики

    private static func makeEncoder(pretty: Bool) -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = pretty ? [.prettyPrinted, .sortedKeys] : [.sortedKeys]
        return encoder
    }

    private static func makeDecoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return decoder
    }
}
