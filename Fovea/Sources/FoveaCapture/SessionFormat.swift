import Foundation
import simd
import FoveaCore
import FoveaGeometry

/// Заголовок сессии `.fvs` (Fovea Session).
///
/// Формат `.fvs` — версионированный JSON-lines: первая строка содержит `SessionHeader`,
/// каждая последующая строка — один `SessionRecord`. Такой формат потоково записывается
/// без буферизации в памяти, переживает аварийное завершение процесса без потери уже
/// записанных кадров и тривиально воспроизводится в офлайн-оценке.
public struct SessionHeader: Codable, Sendable, Equatable {
    public static let currentSchemaVersion = 1

    public var schemaVersion: Int
    public var sessionID: UUID
    public var createdAt: Date
    /// Название протокола или режима записи (например, `"live"`, `"eval-static-9pt"`, `"calibration-standard"`).
    public var protocolName: String
    public var camera: CameraDeviceInfo?
    public var format: CameraFormatInfo?
    public var displayID: UInt32?
    public var displayName: String?
    public var displayWidthMillimeters: Double?
    public var displayHeightMillimeters: Double?
    public var displayWidthPoints: Double?
    public var displayHeightPoints: Double?
    public var extrinsics: ScreenExtrinsics?
    public var notes: String?
    public var metadata: [String: String]

    public init(schemaVersion: Int = SessionHeader.currentSchemaVersion,
                sessionID: UUID = UUID(),
                createdAt: Date = Date(),
                protocolName: String = "live",
                camera: CameraDeviceInfo? = nil,
                format: CameraFormatInfo? = nil,
                displayID: UInt32? = nil,
                displayName: String? = nil,
                displayWidthMillimeters: Double? = nil,
                displayHeightMillimeters: Double? = nil,
                displayWidthPoints: Double? = nil,
                displayHeightPoints: Double? = nil,
                extrinsics: ScreenExtrinsics? = nil,
                notes: String? = nil,
                metadata: [String: String] = [:]) {
        self.schemaVersion = schemaVersion
        self.sessionID = sessionID
        self.createdAt = createdAt
        self.protocolName = protocolName
        self.camera = camera
        self.format = format
        self.displayID = displayID
        self.displayName = displayName
        self.displayWidthMillimeters = displayWidthMillimeters
        self.displayHeightMillimeters = displayHeightMillimeters
        self.displayWidthPoints = displayWidthPoints
        self.displayHeightPoints = displayHeightPoints
        self.extrinsics = extrinsics
        self.notes = notes
        self.metadata = metadata
    }

    /// Удобный конструктор из `DisplayGeometry`.
    public static func make(protocolName: String,
                            camera: CameraDeviceInfo? = nil,
                            format: CameraFormatInfo? = nil,
                            display: DisplayGeometry? = nil,
                            extrinsics: ScreenExtrinsics? = nil,
                            notes: String? = nil,
                            metadata: [String: String] = [:]) -> SessionHeader {
        SessionHeader(
            protocolName: protocolName,
            camera: camera,
            format: format,
            displayID: display?.displayID,
            displayName: display?.name,
            displayWidthMillimeters: display?.physicalWidth.value,
            displayHeightMillimeters: display?.physicalHeight.value,
            displayWidthPoints: display.map { Double($0.frameInPoints.width) },
            displayHeightPoints: display.map { Double($0.frameInPoints.height) },
            extrinsics: extrinsics,
            notes: notes,
            metadata: metadata)
    }
}

/// Целевая точка на экране во время калибровки или протокола оценки.
public struct SessionTarget: Codable, Sendable, Equatable {
    public var displayID: UInt32
    /// Координаты цели в мм от левого верхнего угла активной области (SCS).
    public var millimeters: SIMD2<Double>
    /// Координаты цели в глобальных точках AppKit (если известны).
    public var points: SIMD2<Double>?
    /// Идентификатор группы цели (для групповой кросс-валидации без утечки между кадрами).
    public var groupID: Int?
    public var label: String?

    public init(displayID: UInt32,
                millimeters: SIMD2<Double>,
                points: SIMD2<Double>? = nil,
                groupID: Int? = nil,
                label: String? = nil) {
        self.displayID = displayID
        self.millimeters = millimeters
        self.points = points
        self.groupID = groupID
        self.label = label
    }
}

/// Одна покадровая запись в файле `.fvs`.
public struct SessionRecord: Codable, Sendable {
    public var timestamp: Seconds
    public var sequence: UInt64
    public var sample: GazeSample
    public var target: SessionTarget?
    /// Опциональные сырые 2D-лендмарки (в пикселях кадра) для повторного прогона пайплайна.
    public var landmarks2D: [SIMD2<Double>]?
    /// Опциональные коэффициенты мимики (ARKit/MediaPipe blendshapes).
    public var blendshapes: [String: Double]?
    public var normalizedPitch: Double?
    public var normalizedYaw: Double?

    public init(timestamp: Seconds,
                sequence: UInt64,
                sample: GazeSample,
                target: SessionTarget? = nil,
                landmarks2D: [SIMD2<Double>]? = nil,
                blendshapes: [String: Double]? = nil,
                normalizedPitch: Double? = nil,
                normalizedYaw: Double? = nil) {
        self.timestamp = timestamp
        self.sequence = sequence
        self.sample = sample
        self.target = target
        self.landmarks2D = landmarks2D
        self.blendshapes = blendshapes
        self.normalizedPitch = normalizedPitch
        self.normalizedYaw = normalizedYaw
    }
}

/// Ошибки чтения и записи `.fvs`.
public enum SessionFormatError: Error, CustomStringConvertible {
    case fileNotFound(URL)
    case emptyFile
    case invalidHeader(String)
    case unsupportedSchema(found: Int, supported: Int)
    case corruptedRecord(line: Int, reason: String)
    case recorderClosed

    public var description: String {
        switch self {
        case .fileNotFound(let url):
            return "Файл сессии не найден: \(url.path)"
        case .emptyFile:
            return "Файл сессии пуст"
        case .invalidHeader(let reason):
            return "Повреждённый заголовок сессии: \(reason)"
        case .unsupportedSchema(let found, let supported):
            return "Сессия версии \(found), поддерживается до \(supported)"
        case .corruptedRecord(let line, let reason):
            return "Повреждённая запись в строке \(line): \(reason)"
        case .recorderClosed:
            return "Запись в уже закрытый SessionRecorder"
        }
    }
}

/// Потоковый рекордер сессий `.fvs`. Потокобезопасен.
public final class SessionRecorder: @unchecked Sendable {

    public let url: URL
    public let header: SessionHeader

    private let lock = NSLock()
    private var handle: FileHandle?
    private var _recordCount = 0
    private let encoder: JSONEncoder

    public var recordCount: Int {
        lock.withLock { _recordCount }
    }

    public init(url: URL, header: SessionHeader) throws {
        self.url = url
        self.header = header

        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.sortedKeys]
        self.encoder = encoder

        let parent = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)

        var headerLine = try encoder.encode(header)
        headerLine.append(0x0A) // '\n'
        try headerLine.write(to: url, options: .atomic)

        let fileHandle = try FileHandle(forWritingTo: url)
        try fileHandle.seekToEnd()
        self.handle = fileHandle
    }

    deinit {
        try? close()
    }

    /// Дописывает одну запись в конец `.fvs`.
    public func append(_ record: SessionRecord) throws {
        var line = try encoder.encode(record)
        line.append(0x0A)

        try lock.withLock {
            guard let handle else { throw SessionFormatError.recorderClosed }
            try handle.write(contentsOf: line)
            _recordCount += 1
        }
    }

    /// Сбрасывает буферы ОС на диск.
    public func flush() throws {
        try lock.withLock {
            guard let handle else { throw SessionFormatError.recorderClosed }
            try handle.synchronize()
        }
    }

    /// Закрывает файл сессии. Повторный вызов безопасен.
    public func close() throws {
        try lock.withLock {
            guard let existing = handle else { return }
            handle = nil
            try existing.synchronize()
            try existing.close()
        }
    }
}

/// Детерминированный читатель сессий `.fvs` для офлайн-воспроизведения и оценки.
public struct SessionReader: Sendable {

    public let url: URL
    public let header: SessionHeader

    public init(url: URL) throws {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw SessionFormatError.fileNotFound(url)
        }
        self.url = url

        let data = try Data(contentsOf: url)
        guard !data.isEmpty else { throw SessionFormatError.emptyFile }

        let newlineIndex = data.firstIndex(of: 0x0A) ?? data.endIndex
        let headerData = data[data.startIndex..<newlineIndex]
        guard !headerData.isEmpty else { throw SessionFormatError.emptyFile }

        let decoder = Self.makeDecoder()
        let decodedHeader: SessionHeader
        do {
            decodedHeader = try decoder.decode(SessionHeader.self, from: headerData)
        } catch {
            throw SessionFormatError.invalidHeader(error.localizedDescription)
        }
        guard decodedHeader.schemaVersion <= SessionHeader.currentSchemaVersion else {
            throw SessionFormatError.unsupportedSchema(
                found: decodedHeader.schemaVersion,
                supported: SessionHeader.currentSchemaVersion)
        }
        self.header = decodedHeader
    }

    /// Читает все записи сессии в память в исходном порядке.
    public func readAllRecords(skipCorrupted: Bool = false) throws -> [SessionRecord] {
        var records: [SessionRecord] = []
        try forEachRecord(skipCorrupted: skipCorrupted) { record in
            records.append(record)
        }
        return records
    }

    /// Построчно читает записи сессии без полной десериализации в один массив.
    public func forEachRecord(skipCorrupted: Bool = false,
                              _ body: (SessionRecord) throws -> Void) throws {
        let data = try Data(contentsOf: url)
        guard let firstNewline = data.firstIndex(of: 0x0A) else { return }

        let decoder = Self.makeDecoder()
        var cursor = data.index(after: firstNewline)
        var lineNumber = 2

        while cursor < data.endIndex {
            let lineEnd = data[cursor...].firstIndex(of: 0x0A) ?? data.endIndex
            let slice = data[cursor..<lineEnd]
            cursor = lineEnd < data.endIndex ? data.index(after: lineEnd) : data.endIndex

            if slice.isEmpty {
                lineNumber += 1
                continue
            }

            do {
                let record = try decoder.decode(SessionRecord.self, from: slice)
                try body(record)
            } catch {
                if !skipCorrupted {
                    throw SessionFormatError.corruptedRecord(line: lineNumber,
                                                             reason: error.localizedDescription)
                }
                Log.capture.warning("Пропущена повреждённая строка \(lineNumber) в \(url.lastPathComponent, privacy: .public)")
            }
            lineNumber += 1
        }
    }

    private static func makeDecoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return decoder
    }
}
