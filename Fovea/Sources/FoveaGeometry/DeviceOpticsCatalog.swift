import Foundation
import simd
import AppKit
import FoveaCore

/// Форм-фактор дисплея и размещения встроенной камеры Apple.
public enum DeviceDisplayFormFactor: String, Codable, Sendable, Equatable {
    /// MacBook с вырезом («чёлкой»): камера расположена внутри выреза, ниже верхней кромки `NSScreen.frame`.
    case macBookNotched
    /// Классический MacBook без выреза: камера в верхней рамке над экраном.
    case macBookClassic
    /// Моноблок iMac: камера в верхней рамке над экраном.
    case iMac
    /// Apple Studio Display / внешний монитор Apple с камерой в верхней рамке.
    case studioDisplay
    /// Произвольный внешний дисплей (эвристический фоллбэк).
    case genericExternal
}

/// Априорные оптические и геометрические параметры камеры и дисплея конкретной модели Mac.
public struct DeviceOpticsProfile: Codable, Sendable, Equatable {
    public let modelIdentifier: String
    public let marketingName: String
    public let formFactor: DeviceDisplayFormFactor
    /// Горизонтальное поле зрения встроенной камеры в рабочем нативном формате.
    public let cameraHorizontalFOV: Degrees
    public let nativeCameraWidth: Int
    public let nativeCameraHeight: Int
    /// Типичный слабый априор дисторсии (k1, k2, p1, p2, k3) для данного класса оптики.
    public let distortionPrior: SIMD5<Double>
    /// Есть ли вырез (notch) в верхней части встроенного дисплея.
    public let hasNotch: Bool
    /// Координата Y верхней кромки активной области (`NSScreen.frame`) в CCS (мм, +Y вниз).
    /// Для MacBook с вырезом — отрицательная (верх экрана выше камеры, ≈ −3.2 мм).
    /// Для дисплеев с камерой в рамке — положительная (верх экрана ниже камеры, ≈ +7…+12 мм).
    public let screenTopOffsetFromCameraY: Millimeters
    /// Есть ли аппаратный датчик угла крышки (IOKit HID `0x05AC:0x8104`).
    public let hasLidAngleSensor: Bool

    public init(modelIdentifier: String,
                marketingName: String,
                formFactor: DeviceDisplayFormFactor,
                cameraHorizontalFOV: Degrees,
                nativeCameraWidth: Int,
                nativeCameraHeight: Int,
                distortionPrior: SIMD5<Double>,
                hasNotch: Bool,
                screenTopOffsetFromCameraY: Millimeters,
                hasLidAngleSensor: Bool) {
        self.modelIdentifier = modelIdentifier
        self.marketingName = marketingName
        self.formFactor = formFactor
        self.cameraHorizontalFOV = cameraHorizontalFOV
        self.nativeCameraWidth = nativeCameraWidth
        self.nativeCameraHeight = nativeCameraHeight
        self.distortionPrior = distortionPrior
        self.hasNotch = hasNotch
        self.screenTopOffsetFromCameraY = screenTopOffsetFromCameraY
        self.hasLidAngleSensor = hasLidAngleSensor
    }

    /// Строит априорные `CameraIntrinsics` для произвольного разрешения кадра.
    ///
    /// Сохраняет квадратные пиксели (`fx == fy`) и горизонтальное поле зрения камеры:
    /// на MacBook Pro M4 формат 1920×1080 является вертикальным кропом 4:3-сенсора 1760×1328,
    /// поэтому пересчёт через горизонтальный FOV даёт согласованное фокусное расстояние
    /// как для 1760×1328, так и для 1920×1080 и 1280×720.
    public func cameraIntrinsics(width: Int,
                                 height: Int,
                                 includeDistortionPrior: Bool = true) -> CameraIntrinsics {
        var intrinsics = CameraIntrinsics.prior(horizontalFieldOfView: cameraHorizontalFOV,
                                                width: width,
                                                height: height)
        if includeDistortionPrior {
            intrinsics.distortion = distortionPrior
        }
        return intrinsics
    }
}

/// Каталог аппаратных априоров камер и встроенных дисплеев Apple Mac.
///
/// Определяет текущую модель через `sysctlbyname("hw.model")`, выдаёт заводской априор
/// `CameraIntrinsics` (например, для 12 Мп Center Stage-камеры `Mac16,5` в формате 1760×1328
/// с `FOV_h ≈ 74°`) и физически корректные `ScreenExtrinsics` для встроенного дисплея с
/// автоматическим учётом выреза (`safeAreaInsets.top`) или классической рамки.
public enum DeviceOpticsCatalog {

    /// Слабая бочкообразная дисторсия широкоугольной 12 Мп Center Stage-камеры (M4 / Studio Display).
    public static let centerStageDistortionPrior = SIMD5<Double>(-0.04, 0.01, 0.0, 0.0, 0.0)
    /// Слабая дисторсия 1080p FaceTime HD-камеры (M1/M2/M3).
    public static let faceTimeHDDistortionPrior = SIMD5<Double>(-0.02, 0.005, 0.0, 0.0, 0.0)

    /// Типичное смещение верхней кромки `NSScreen.frame` относительно камеры внутри выреза:
    /// на `Mac16,5` высота выреза 32 pt / 5.0197 pt/mm = 6.375 мм → камера по центру выреза
    /// (+3.19 мм от верха экрана), значит верх экрана лежит на `t_y ≈ −3.19 мм` в CCS.
    public static let notchedCameraTopOffsetY = Millimeters(-3.19)
    public static let classicMacBookBezelOffsetY = Millimeters(7.0)
    public static let iMacBezelOffsetY = Millimeters(11.5)
    public static let studioDisplayBezelOffsetY = Millimeters(12.0)

    // MARK: - Определение модели железа

    /// Идентификатор модели текущего Mac (например, `"Mac16,5"`), полученный через `sysctlbyname("hw.model")`.
    public static func currentHardwareModel() -> String? {
        var size: Int = 0
        guard sysctlbyname("hw.model", nil, &size, nil, 0) == 0, size > 1 else {
            return nil
        }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname("hw.model", &buffer, &size, nil, 0) == 0 else {
            return nil
        }
        let bytes = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
        return String(decoding: bytes, as: UTF8.self)
    }

    // MARK: - Профили устройств

    /// Профиль для Apple Studio Display (внешний 27" дисплей с 12 Мп Ultra Wide-камерой).
    public static let studioDisplayProfile = DeviceOpticsProfile(
        modelIdentifier: "StudioDisplay",
        marketingName: "Apple Studio Display",
        formFactor: .studioDisplay,
        cameraHorizontalFOV: Degrees(78.0),
        nativeCameraWidth: 1760,
        nativeCameraHeight: 1328,
        distortionPrior: centerStageDistortionPrior,
        hasNotch: false,
        screenTopOffsetFromCameraY: studioDisplayBezelOffsetY,
        hasLidAngleSensor: false
    )

    /// Поиск профиля по точному идентификатору модели (`hw.model`) с фоллбэком на семейство
    /// (`Mac16,*`, `Mac15,*`, `Mac14,*`, `MacBookPro18,*`, `iMac*`).
    public static func profile(forModelIdentifier model: String) -> DeviceOpticsProfile? {
        if let exact = exactProfiles()[model] {
            return exact
        }
        return familyFallbackProfile(forModelIdentifier: model)
    }

    /// Профиль для текущего Mac.
    public static func currentProfile() -> DeviceOpticsProfile? {
        guard let model = currentHardwareModel() else { return nil }
        return profile(forModelIdentifier: model)
    }

    /// Априорные интринсики камеры для указанной (или текущей) модели и разрешения кадра.
    ///
    /// Если модель неизвестна, выбирает разумный фоллбэк по соотношению сторон кадра:
    /// 4:3 (например 1760×1328 — нативный Center Stage) → `FOV_h = 74°`,
    /// 16:9 (1920×1080 / 1280×720 — стандартная веб-камера / FaceTime HD) → `FOV_h = 69°`.
    public static func cameraIntrinsicsPrior(forModelIdentifier model: String? = currentHardwareModel(),
                                             width: Int,
                                             height: Int,
                                             includeDistortionPrior: Bool = true) -> CameraIntrinsics {
        if let model, let prof = profile(forModelIdentifier: model) {
            return prof.cameraIntrinsics(width: width,
                                         height: height,
                                         includeDistortionPrior: includeDistortionPrior)
        }
        // Умный фоллбэк по соотношению сторон кадра.
        let aspect = Double(max(width, height)) / Double(max(1, min(width, height)))
        let isFourByThree = abs(aspect - (4.0 / 3.0)) < 0.08
        let fov = isFourByThree ? Degrees(74.0) : Degrees(69.0)
        var intrinsics = CameraIntrinsics.prior(horizontalFieldOfView: fov, width: width, height: height)
        if includeDistortionPrior {
            intrinsics.distortion = isFourByThree ? centerStageDistortionPrior : faceTimeHDDistortionPrior
        }
        return intrinsics
    }

    /// Точные априорные экстринсики встроенного дисплея.
    ///
    /// Приоритет определения вертикального смещения камеры относительно верхней кромки экрана:
    /// 1. Если передан `safeAreaInsetsTopPoints > 0` — вычисляет физическую высоту выреза напрямую
    ///    из `display.scale` и ставит камеру в середину выреза (`t_y = −notchHeight / 2`).
    /// 2. Если `safeAreaInsetsTopPoints == 0` — дисплей без выреза; берёт отступ верхней рамки
    ///    из каталога (или эвристики по размеру экрана: 7 мм для ноутбука, 12 мм для десктопа).
    /// 3. Если `safeAreaInsetsTopPoints == nil` — проверяет имя дисплея (`Studio Display`),
    ///    затем каталог по `modelIdentifier`, и наконец эвристику по соотношению сторон
    ///    (у MacBook с вырезом отношение `height / width ≈ 0.646…0.653`, у классических 16:10 — `0.625`).
    public static func builtInScreenExtrinsics(for display: DisplayGeometry,
                                               modelIdentifier: String? = currentHardwareModel(),
                                               safeAreaInsetsTopPoints: Double? = nil,
                                               horizontalOffsetX: Millimeters = Millimeters(0),
                                               depthOffsetZ: Millimeters = Millimeters(0),
                                               factoryTiltPitch: Degrees = Degrees(0),
                                               factoryTiltYaw: Degrees = Degrees(0),
                                               factoryTiltRoll: Degrees = Degrees(0)) -> ScreenExtrinsics {
        if let safeTop = safeAreaInsetsTopPoints {
            if safeTop > 0 {
                return ScreenExtrinsics.builtInDisplay(
                    display: display,
                    safeAreaInsetsTopPoints: safeTop,
                    horizontalOffsetX: horizontalOffsetX,
                    depthOffsetZ: depthOffsetZ,
                    factoryTiltPitch: factoryTiltPitch,
                    factoryTiltYaw: factoryTiltYaw,
                    factoryTiltRoll: factoryTiltRoll
                )
            } else {
                let bezel = nonNotchedBezelOffset(for: display, modelIdentifier: modelIdentifier)
                return ScreenExtrinsics.builtInDisplay(
                    screenWidth: display.physicalWidth,
                    topEdgeOffsetY: bezel,
                    horizontalOffsetX: horizontalOffsetX,
                    depthOffsetZ: depthOffsetZ,
                    factoryTiltPitch: factoryTiltPitch,
                    factoryTiltYaw: factoryTiltYaw,
                    factoryTiltRoll: factoryTiltRoll
                )
            }
        }

        // Явный случай Apple Studio Display (даже когда подключён к MacBook или Mac Studio).
        if display.name.localizedCaseInsensitiveContains("Studio Display") {
            return ScreenExtrinsics.builtInDisplay(
                screenWidth: display.physicalWidth,
                topEdgeOffsetY: studioDisplayBezelOffsetY,
                horizontalOffsetX: horizontalOffsetX,
                depthOffsetZ: depthOffsetZ,
                factoryTiltPitch: factoryTiltPitch,
                factoryTiltYaw: factoryTiltYaw,
                factoryTiltRoll: factoryTiltRoll
            )
        }

        // Проверяем каталог моделей (при условии, что физическая ширина соответствует встроенному экрану).
        if let modelIdentifier, let prof = profile(forModelIdentifier: modelIdentifier) {
            let matchesBuiltInWidth = (prof.formFactor == .macBookNotched || prof.formFactor == .macBookClassic)
                ? display.physicalWidth.value < 420.0
                : true
            if matchesBuiltInWidth {
                return ScreenExtrinsics.builtInDisplay(
                    screenWidth: display.physicalWidth,
                    topEdgeOffsetY: prof.screenTopOffsetFromCameraY,
                    horizontalOffsetX: horizontalOffsetX,
                    depthOffsetZ: depthOffsetZ,
                    factoryTiltPitch: factoryTiltPitch,
                    factoryTiltYaw: factoryTiltYaw,
                    factoryTiltRoll: factoryTiltRoll
                )
            }
        }

        // Умный фоллбэк по соотношению сторон и физическому размеру дисплея.
        let topOffset = fallbackTopOffsetY(for: display)
        return ScreenExtrinsics.builtInDisplay(
            screenWidth: display.physicalWidth,
            topEdgeOffsetY: topOffset,
            horizontalOffsetX: horizontalOffsetX,
            depthOffsetZ: depthOffsetZ,
            factoryTiltPitch: factoryTiltPitch,
            factoryTiltYaw: factoryTiltYaw,
            factoryTiltRoll: factoryTiltRoll
        )
    }

    /// Читает реальные `NSScreen.safeAreaInsets.top` и строит экстринсики для указанного `NSScreen`.
    @MainActor
    public static func builtInScreenExtrinsics(for screen: NSScreen,
                                               modelIdentifier: String? = currentHardwareModel(),
                                               factoryTiltPitch: Degrees = Degrees(0),
                                               factoryTiltYaw: Degrees = Degrees(0)) -> ScreenExtrinsics? {
        guard let number = screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber else {
            return nil
        }
        let id = CGDirectDisplayID(number.uint32Value)
        let currentDisplays = DisplayGeometry.current()
        guard let display = currentDisplays.first(where: { $0.displayID == id }) else {
            return nil
        }
        return builtInScreenExtrinsics(for: display,
                                       modelIdentifier: modelIdentifier,
                                       safeAreaInsetsTopPoints: Double(screen.safeAreaInsets.top),
                                       factoryTiltPitch: factoryTiltPitch,
                                       factoryTiltYaw: factoryTiltYaw)
    }

    // MARK: - База моделей (разбита на компактные функции для быстрого тайпчека Swift 6)

    private static func exactProfiles() -> [String: DeviceOpticsProfile] {
        var map: [String: DeviceOpticsProfile] = [:]
        for p in m4Profiles() { map[p.modelIdentifier] = p }
        for p in m3Profiles() { map[p.modelIdentifier] = p }
        for p in m2AndM1Profiles() { map[p.modelIdentifier] = p }
        return map
    }

    private static func m4Profiles() -> [DeviceOpticsProfile] {
        [
            // M4 MacBook Pro (12 Мп Center Stage wide camera, 1760×1328 ≈ 74° HFOV, вырез ~6.38 мм)
            makeNotchedCenterStage("Mac16,1", "MacBook Pro 14-inch (M4)"),
            makeNotchedCenterStage("Mac16,5", "MacBook Pro 16-inch (M4 Max)"),
            makeNotchedCenterStage("Mac16,6", "MacBook Pro 14-inch (M4 Max)"),
            makeNotchedCenterStage("Mac16,7", "MacBook Pro 16-inch (M4 Pro)"),
            makeNotchedCenterStage("Mac16,8", "MacBook Pro 14-inch (M4 Pro)"),
            // M4 MacBook Air (12 Мп Center Stage wide camera, вырез)
            makeNotchedCenterStage("Mac16,12", "MacBook Air 13-inch (M4)"),
            makeNotchedCenterStage("Mac16,13", "MacBook Air 15-inch (M4)"),
            // M4 iMac 24" (12 Мп Center Stage в верхней рамке)
            makeIMacCenterStage("Mac16,2", "iMac 24-inch (M4, 2 ports)"),
            makeIMacCenterStage("Mac16,3", "iMac 24-inch (M4, 4 ports)"),
        ]
    }

    private static func m3Profiles() -> [DeviceOpticsProfile] {
        [
            makeNotchedFaceTimeHD("Mac15,3", "MacBook Pro 14-inch (M3)"),
            makeNotchedFaceTimeHD("Mac15,6", "MacBook Pro 14-inch (M3 Pro)"),
            makeNotchedFaceTimeHD("Mac15,7", "MacBook Pro 16-inch (M3 Pro)"),
            makeNotchedFaceTimeHD("Mac15,8", "MacBook Pro 14-inch (M3 Max)"),
            makeNotchedFaceTimeHD("Mac15,9", "MacBook Pro 16-inch (M3 Max)"),
            makeNotchedFaceTimeHD("Mac15,10", "MacBook Pro 14-inch (M3 Pro/Max)"),
            makeNotchedFaceTimeHD("Mac15,11", "MacBook Pro 16-inch (M3 Pro/Max)"),
            makeNotchedFaceTimeHD("Mac15,12", "MacBook Air 13-inch (M3)"),
            makeNotchedFaceTimeHD("Mac15,13", "MacBook Air 15-inch (M3)"),
            makeIMacFaceTimeHD("Mac15,4", "iMac 24-inch (M3, 2 ports)"),
            makeIMacFaceTimeHD("Mac15,5", "iMac 24-inch (M3, 4 ports)"),
        ]
    }

    private static func m2AndM1Profiles() -> [DeviceOpticsProfile] {
        [
            // M2 MacBook Air & Pro
            makeNotchedFaceTimeHD("Mac14,2", "MacBook Air 13-inch (M2)"),
            makeNotchedFaceTimeHD("Mac14,15", "MacBook Air 15-inch (M2)"),
            makeNotchedFaceTimeHD("Mac14,5", "MacBook Pro 14-inch (M2 Max)"),
            makeNotchedFaceTimeHD("Mac14,6", "MacBook Pro 16-inch (M2 Max)"),
            makeNotchedFaceTimeHD("Mac14,9", "MacBook Pro 14-inch (M2 Pro)"),
            makeNotchedFaceTimeHD("Mac14,10", "MacBook Pro 16-inch (M2 Pro)"),
            makeClassicMacBook("Mac14,7", "MacBook Pro 13-inch (M2)"),
            // M1 Pro / Max MacBook Pro (первое поколение с вырезом)
            makeNotchedFaceTimeHD("MacBookPro18,1", "MacBook Pro 16-inch (M1 Pro)"),
            makeNotchedFaceTimeHD("MacBookPro18,2", "MacBook Pro 16-inch (M1 Max)"),
            makeNotchedFaceTimeHD("MacBookPro18,3", "MacBook Pro 14-inch (M1 Pro)"),
            makeNotchedFaceTimeHD("MacBookPro18,4", "MacBook Pro 14-inch (M1 Max)"),
            // M1 классические (без выреза)
            makeClassicMacBook("MacBookPro17,1", "MacBook Pro 13-inch (M1)"),
            makeClassicMacBook("MacBookAir10,1", "MacBook Air 13-inch (M1)"),
            // M1 iMac 24"
            makeIMacFaceTimeHD("iMac21,1", "iMac 24-inch (M1, 4 ports)"),
            makeIMacFaceTimeHD("iMac21,2", "iMac 24-inch (M1, 2 ports)"),
        ]
    }

    private static func familyFallbackProfile(forModelIdentifier model: String) -> DeviceOpticsProfile? {
        if model.hasPrefix("Mac16,") {
            return makeNotchedCenterStage(model, "Mac16 family (notched Center Stage prior)")
        }
        if model.hasPrefix("Mac15,") {
            return makeNotchedFaceTimeHD(model, "Mac15 family (notched FaceTime HD prior)")
        }
        if model.hasPrefix("Mac14,") {
            return makeNotchedFaceTimeHD(model, "Mac14 family (notched FaceTime HD prior)")
        }
        if model.hasPrefix("MacBookPro18,") {
            return makeNotchedFaceTimeHD(model, "MacBookPro18 family (notched FaceTime HD prior)")
        }
        if model.hasPrefix("MacBookPro") || model.hasPrefix("MacBookAir") || model.hasPrefix("MacBook") {
            return makeClassicMacBook(model, "MacBook family (classic bezel prior)")
        }
        if model.hasPrefix("iMac") {
            return makeIMacFaceTimeHD(model, "iMac family (FaceTime HD prior)")
        }
        if model.localizedCaseInsensitiveContains("StudioDisplay") {
            return studioDisplayProfile
        }
        return nil
    }

    private static func nonNotchedBezelOffset(for display: DisplayGeometry,
                                              modelIdentifier: String?) -> Millimeters {
        if display.name.localizedCaseInsensitiveContains("Studio Display") {
            return studioDisplayBezelOffsetY
        }
        if let modelIdentifier, let prof = profile(forModelIdentifier: modelIdentifier), !prof.hasNotch {
            return prof.screenTopOffsetFromCameraY
        }
        // Крупные экраны (> 420 мм шириной, ~19"+) — моноблоки/мониторы; меньше — ноутбуки.
        return display.physicalWidth.value >= 420.0 ? studioDisplayBezelOffsetY : classicMacBookBezelOffsetY
    }

    private static func fallbackTopOffsetY(for display: DisplayGeometry) -> Millimeters {
        // У всех MacBook с вырезом (14"/16" MBP, 13"/15" MBA) физическая ширина < 420 мм,
        // а соотношение height/width включает полосу выреза (~0.644…0.656 вместо 0.625 у 16:10).
        let aspectHOverW = display.frameInPoints.height / max(1.0, display.frameInPoints.width)
        if display.physicalWidth.value < 420.0 && aspectHOverW > 0.638 && aspectHOverW < 0.67 {
            return notchedCameraTopOffsetY
        }
        return display.physicalWidth.value >= 420.0 ? studioDisplayBezelOffsetY : classicMacBookBezelOffsetY
    }

    // MARK: - Фабрики типовых профилей

    private static func makeNotchedCenterStage(_ id: String, _ name: String) -> DeviceOpticsProfile {
        DeviceOpticsProfile(
            modelIdentifier: id,
            marketingName: name,
            formFactor: .macBookNotched,
            cameraHorizontalFOV: Degrees(74.0),
            nativeCameraWidth: 1760,
            nativeCameraHeight: 1328,
            distortionPrior: centerStageDistortionPrior,
            hasNotch: true,
            screenTopOffsetFromCameraY: notchedCameraTopOffsetY,
            hasLidAngleSensor: true
        )
    }

    private static func makeNotchedFaceTimeHD(_ id: String, _ name: String) -> DeviceOpticsProfile {
        DeviceOpticsProfile(
            modelIdentifier: id,
            marketingName: name,
            formFactor: .macBookNotched,
            cameraHorizontalFOV: Degrees(69.0),
            nativeCameraWidth: 1920,
            nativeCameraHeight: 1080,
            distortionPrior: faceTimeHDDistortionPrior,
            hasNotch: true,
            screenTopOffsetFromCameraY: notchedCameraTopOffsetY,
            hasLidAngleSensor: true
        )
    }

    private static func makeClassicMacBook(_ id: String, _ name: String) -> DeviceOpticsProfile {
        DeviceOpticsProfile(
            modelIdentifier: id,
            marketingName: name,
            formFactor: .macBookClassic,
            cameraHorizontalFOV: Degrees(69.0),
            nativeCameraWidth: 1280,
            nativeCameraHeight: 720,
            distortionPrior: faceTimeHDDistortionPrior,
            hasNotch: false,
            screenTopOffsetFromCameraY: classicMacBookBezelOffsetY,
            hasLidAngleSensor: true
        )
    }

    private static func makeIMacCenterStage(_ id: String, _ name: String) -> DeviceOpticsProfile {
        DeviceOpticsProfile(
            modelIdentifier: id,
            marketingName: name,
            formFactor: .iMac,
            cameraHorizontalFOV: Degrees(74.0),
            nativeCameraWidth: 1760,
            nativeCameraHeight: 1328,
            distortionPrior: centerStageDistortionPrior,
            hasNotch: false,
            screenTopOffsetFromCameraY: iMacBezelOffsetY,
            hasLidAngleSensor: false
        )
    }

    private static func makeIMacFaceTimeHD(_ id: String, _ name: String) -> DeviceOpticsProfile {
        DeviceOpticsProfile(
            modelIdentifier: id,
            marketingName: name,
            formFactor: .iMac,
            cameraHorizontalFOV: Degrees(69.0),
            nativeCameraWidth: 1920,
            nativeCameraHeight: 1080,
            distortionPrior: faceTimeHDDistortionPrior,
            hasNotch: false,
            screenTopOffsetFromCameraY: iMacBezelOffsetY,
            hasLidAngleSensor: false
        )
    }
}
