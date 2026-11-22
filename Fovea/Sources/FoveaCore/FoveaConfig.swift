import Foundation

/// Режим управления курсором.
public enum CursorControlMode: String, Codable, Sendable, CaseIterable {
    /// Только трекинг и оверлей, курсор не двигается (по умолчанию при старте).
    case off
    /// MAGIC pointing: курсор телепортируется к точке взгляда при начале движения мыши/трекпада.
    case magic
    /// Абсолютное следование за взглядом со snapping к AX-элементам.
    case absolute
    /// MAGIC + временный переход в absolute по модификатору.
    case hybrid
}

/// Режим работы движка жестов.
public enum GestureOperatingMode: String, Codable, Sendable, CaseIterable {
    /// Жесты полностью выключены (нулевой риск ложных срабатываний).
    case off
    /// Стандартный режим: осознанные клики веками, зум, переключение в музыкальный режим.
    case standard
    /// Специальный музыкальный режим: пауза/плей, следующий/предыдущий трек, громкость.
    case music
    /// Полный accessibility-режим без рук: клики, dwell, зум, скролл, музыка.
    case accessibility
}

/// Строгость защиты от ложных срабатываний жестов.
public enum GestureStrictness: String, Codable, Sendable, CaseIterable {
    /// Сбалансированный отклик.
    case balanced
    /// Строгий режим по умолчанию: физиологические моргания, разговор, улыбка и прищур подавляются.
    case strict
    /// Максимальная защита: жесты срабатывают только внутри окна взведения (поднятие бровей / хоткей).
    case armedOnly
}

/// Предпочитаемый бэкенд оценки взгляда.
public enum GazeBackendPreference: String, Codable, Sendable, CaseIterable {
    /// Автовыбор: UniGaze-B16 + геометрическое слияние радужки, fallback на MobileOne-S0 / радужку.
    case auto
    /// SOTA кросс-доменный ViT-B/16 (высочайшая точность, ~60–150 fps на M4 Max ANE).
    case uniGazeB16
    /// Сверхбыстрый MIT-бэкенд MobileOne-S0 (200+ fps на ANE + оценка неопределённости σ).
    case mobileOneS0
    /// Чистая 3D-геометрия радужки/глазного яблока (максимальная скорость >300 fps без GazeNet).
    case geometricIris
}

/// Единая конфигурация Fovea, сохраняемая в `~/Library/Application Support/Fovea/config.json`.
public struct FoveaConfiguration: Codable, Sendable, Equatable {
    public static let currentSchemaVersion = 1

    public var schemaVersion: Int = FoveaConfiguration.currentSchemaVersion

    // MARK: - Захват и частота
    /// Предпочитать форматы 60–120 fps, если подключена камера с их поддержкой (Continuity / UVC).
    public var preferHighFrameRateCamera: Bool = true
    /// Целевая частота выдачи кинематического предиктора и оверлея (60 или 120 Гц ProMotion).
    public var outputRefreshRateHz: Double = 60.0
    /// Уникальный ID выбранной камеры (`nil` — автовыбор встроенной/высокочастотной).
    public var preferredCameraUniqueID: String? = nil

    // MARK: - Модели и точность
    public var gazeBackend: GazeBackendPreference = .auto
    /// Смешивать нейросетевой взгляд с 3D-геометрическим сигналом радужки для устойчивости.
    public var enableGeometricIrisFusion: Bool = true
    /// Тихая онлайн-подстройка смещения по осознанным кликам мыши во время фиксаций.
    public var enableImplicitClickCalibration: Bool = true
    /// Использовать живой аппаратный датчик угла крышки MacBook (IOKit HID `las`).
    public var enableLiveLidAngleSensor: Bool = true

    // MARK: - Оверлей
    public var showGazeOverlay: Bool = true
    public var showGazeTrail: Bool = true
    public var showUncertaintyHalo: Bool = true
    public var overlayOpacity: Double = 0.85

    // MARK: - Курсор и безопасность
    /// Безопасность: при старте управление курсором всегда выключено, пока пользователь не включит его.
    public var cursorMode: CursorControlMode = .off
    public var enableDwellClick: Bool = false
    public var dwellDurationSeconds: Double = 0.75
    public var magicTeleportThresholdPoints: Double = 115.0
    public var mouseTakeoverCooldownSeconds: Double = 2.0

    // MARK: - Жесты и музыка
    public var gestureMode: GestureOperatingMode = .off
    public var gestureStrictness: GestureStrictness = .strict
    public var showGestureHUD: Bool = true

    // MARK: - IPC
    public var enableLocalWebSocket: Bool = true
    public var webSocketPort: UInt16 = 8420

    public init() {}

    public static func defaultURL() -> URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Fovea", isDirectory: true)
            .appendingPathComponent("config.json")
    }

    public static func load(from url: URL = defaultURL()) -> FoveaConfiguration {
        guard let data = try? Data(contentsOf: url) else { return FoveaConfiguration() }
        let decoder = JSONDecoder()
        return (try? decoder.decode(FoveaConfiguration.self, from: data)) ?? FoveaConfiguration()
    }

    public func save(to url: URL = defaultURL()) throws {
        let dir = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(self)
        try data.write(to: url, options: .atomic)
    }
}
