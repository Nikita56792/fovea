import Foundation
import simd
import CoreGraphics
import AppKit
import FoveaCore

/// Плоскость в системе координат камеры.
public struct Plane: Sendable, Equatable {
    /// Точка на плоскости (мм).
    public var origin: SIMD3<Double>
    /// Единичная нормаль.
    public var normal: SIMD3<Double>

    public init(origin: SIMD3<Double>, normal: SIMD3<Double>) {
        self.origin = origin
        self.normal = simd_normalize(normal)
    }

    /// Пересечение луча с плоскостью. Возвращает параметр `t` вдоль луча.
    /// `nil`, если луч параллелен плоскости или пересечение позади начала.
    public func intersection(with ray: GazeRay) -> (point: SIMD3<Double>, distance: Double)? {
        let denominator = simd_dot(ray.direction, normal)
        // Порог по косинусу: при почти скользящем луче решение численно неустойчиво
        // и физически бессмысленно (взгляд вдоль плоскости экрана).
        guard abs(denominator) > 1e-6 else { return nil }
        let t = simd_dot(origin - ray.origin, normal) / denominator
        guard t > 0 else { return nil }
        return (ray.origin + ray.direction * t, t)
    }
}

/// Положение экрана относительно камеры: поворот и сдвиг SCS → CCS.
/// Результат калибровки уровня 2 (docs/CALIBRATION.md).
public struct ScreenExtrinsics: Codable, Sendable, Equatable {
    /// Поворот SCS → CCS.
    public var rotation: simd_double3x3
    /// Положение начала SCS (левый верхний угол активной области) в CCS, мм.
    public var translation: SIMD3<Double>
    public var provenance: Provenance

    public enum Provenance: String, Codable, Sendable {
        /// Априор по модели устройства; угол крышки — предположение.
        case devicePrior
        /// Угол крышки уточнён по данным персональной калибровки.
        case refinedFromCalibration
        /// Полная зеркальная калибровка.
        case mirrorCalibrated
    }

    public init(rotation: simd_double3x3, translation: SIMD3<Double>, provenance: Provenance) {
        self.rotation = rotation
        self.translation = translation
        self.provenance = provenance
    }

    /// Априор для встроенной камеры ноутбука: камера в верхней кромке по центру,
    /// на `verticalOffset` выше активной области, крышка отклонена на `lidAngle`
    /// от вертикали. Угол крышки неизвестен системе и уточняется калибровкой —
    /// это главный источник вертикальной ошибки (docs/CALIBRATION.md §Уровень 2).
    public static func laptopPrior(screenWidth: Millimeters,
                                   verticalOffset: Millimeters = Millimeters(8),
                                   lidAngle: Degrees = Degrees(10)) -> ScreenExtrinsics {
        // Камера смотрит на пользователя (+Z от камеры вперёд). Экран наклонён назад
        // на угол крышки, поэтому плоскость экрана повёрнута вокруг оси X.
        let a = lidAngle.radians.value
        let c = cos(a), s = sin(a)
        let r = simd_double3x3(SIMD3(1, 0, 0),
                               SIMD3(0, c, s),
                               SIMD3(0, -s, c))
        // Начало SCS — левый верхний угол: левее камеры на полширины, ниже на отступ.
        let t = SIMD3(-screenWidth.value / 2, verticalOffset.value, 0)
        return ScreenExtrinsics(rotation: r, translation: t, provenance: .devicePrior)
    }

    /// Физически точный априор для встроенного дисплея, жёстко скреплённого с камерой
    /// (MacBook с вырезом или рамкой, iMac, Studio Display).
    ///
    /// В отличие от устаревшего `laptopPrior`, учитывает, что на MacBook камера встроена
    /// непосредственно в крышку в одной плоскости со стеклом дисплея: наклон крышки вращает
    /// камеру и экран вместе как единое твёрдое тело, поэтому угол между оптической осью
    /// камеры и нормалью экрана близок к 0° (лишь малый заводской допуск `factoryTiltPitch/Yaw`
    /// порядка ±1°), а не `lidAngle`.
    ///
    /// - Parameters:
    ///   - screenWidth: физическая ширина активной области дисплея, мм.
    ///   - topEdgeOffsetY: координата Y верхней кромки `NSScreen.frame` в CCS (мм, +Y вниз).
    ///     Для MacBook с «чёлкой» (`safeAreaInsets.top > 0`) камера сидит *внутри* выреза,
    ///     поэтому верхняя кромка экрана выше камеры и значение **отрицательно** (≈ −3.2 мм).
    ///     Для дисплеев с камерой в верхней рамке значение положительно (≈ +7…+12 мм).
    ///   - horizontalOffsetX: смещение центра экрана относительно камеры по X (мм), обычно 0.
    ///   - depthOffsetZ: смещение плоскости стекла относительно оптического центра по Z (мм).
    ///   - factoryTiltPitch: малый заводской наклон экрана относительно камеры вокруг X.
    ///   - factoryTiltYaw: малый заводской поворот вокруг Y.
    ///   - factoryTiltRoll: малый заводской крен вокруг Z.
    ///   - provenance: происхождение параметров.
    public static func builtInDisplay(screenWidth: Millimeters,
                                      topEdgeOffsetY: Millimeters,
                                      horizontalOffsetX: Millimeters = Millimeters(0),
                                      depthOffsetZ: Millimeters = Millimeters(0),
                                      factoryTiltPitch: Degrees = Degrees(0),
                                      factoryTiltYaw: Degrees = Degrees(0),
                                      factoryTiltRoll: Degrees = Degrees(0),
                                      provenance: Provenance = .devicePrior) -> ScreenExtrinsics {
        let p = factoryTiltPitch.radians.value
        let y = factoryTiltYaw.radians.value
        let r = factoryTiltRoll.radians.value

        let rx = simd_double3x3(SIMD3(1, 0, 0),
                                SIMD3(0, cos(p), sin(p)),
                                SIMD3(0, -sin(p), cos(p)))
        let ry = simd_double3x3(SIMD3(cos(y), 0, -sin(y)),
                                SIMD3(0, 1, 0),
                                SIMD3(sin(y), 0, cos(y)))
        let rz = simd_double3x3(SIMD3(cos(r), sin(r), 0),
                                SIMD3(-sin(r), cos(r), 0),
                                SIMD3(0, 0, 1))
        // Правый ортонормальный базис экрана относительно OpenCV CCS:
        // В CCS ось +Z направлена от камеры к пользователю, +Y — вниз, а +X (вправо в
        // незеркалённом кадре камеры) соответствует левому краю экрана со стороны пользователя
        // (x_screen = 0 мм). В SCS ось +X идёт слева направо по экрану (→ −X_ccs), +Y — сверху
        // вниз (→ +Y_ccs), а +Z — внутрь экрана (→ −Z_ccs). Это собственный поворот на 180°
        // вокруг Y (`det(baseR) = +1`, строго SO(3)):
        //   P_ccs = R_cs · (x_s, y_s, 0)ᵀ + t_cs
        //   x_ccs = +screenWidth/2 + horizontalOffsetX − x_s   (при нулевом factoryTilt)
        //   y_ccs = topEdgeOffsetY + y_s
        let baseR = simd_double3x3(diagonal: SIMD3(-1.0, 1.0, -1.0))
        let rotation = ry * rx * rz * baseR
        let translation = SIMD3(screenWidth.value / 2.0 + horizontalOffsetX.value,
                                topEdgeOffsetY.value,
                                depthOffsetZ.value)
        return ScreenExtrinsics(rotation: rotation, translation: translation, provenance: provenance)
    }

    /// Удобный конструктор для встроенного дисплея с автоопределением выреза по `safeAreaInsetsTopPoints`.
    ///
    /// Если `safeAreaInsetsTopPoints > 0` (MacBook с вырезом, например 32 pt = 6.375 мм на Mac16,5),
    /// камера считается расположенной по вертикальному центру выреза, т.е. `t_y = −notchHeight / 2`.
    /// Если `safeAreaInsetsTopPoints <= 0`, используется `bezelCameraOffset` (камера в верхней рамке).
    public static func builtInDisplay(display: DisplayGeometry,
                                      safeAreaInsetsTopPoints: Double = 0,
                                      bezelCameraOffset: Millimeters = Millimeters(7.0),
                                      horizontalOffsetX: Millimeters = Millimeters(0),
                                      depthOffsetZ: Millimeters = Millimeters(0),
                                      factoryTiltPitch: Degrees = Degrees(0),
                                      factoryTiltYaw: Degrees = Degrees(0),
                                      factoryTiltRoll: Degrees = Degrees(0),
                                      provenance: Provenance = .devicePrior) -> ScreenExtrinsics {
        let topOffsetY: Millimeters
        if safeAreaInsetsTopPoints > 0 {
            let notchHeight = display.scale.millimeters(y: Points(safeAreaInsetsTopPoints))
            topOffsetY = Millimeters(-notchHeight.value / 2.0)
        } else {
            topOffsetY = bezelCameraOffset
        }
        return builtInDisplay(screenWidth: display.physicalWidth,
                              topEdgeOffsetY: topOffsetY,
                              horizontalOffsetX: horizontalOffsetX,
                              depthOffsetZ: depthOffsetZ,
                              factoryTiltPitch: factoryTiltPitch,
                              factoryTiltYaw: factoryTiltYaw,
                              factoryTiltRoll: factoryTiltRoll,
                              provenance: provenance)
    }

    /// Плоскость экрана в координатах камеры.
    public var plane: Plane {
        // Нормаль экрана в SCS — (0,0,1) (наружу, к пользователю).
        Plane(origin: translation, normal: rotation * SIMD3(0, 0, 1))
    }

    /// Точка CCS → координаты на плоскости экрана (мм от левого верхнего угла).
    public func screenCoordinates(of pointInCamera: SIMD3<Double>) -> SIMD2<Double> {
        let local = rotation.transpose * (pointInCamera - translation)
        return SIMD2(local.x, local.y)
    }

    private enum CodingKeys: String, CodingKey { case rotation, translation, provenance }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let cols = try c.decode([SIMD3<Double>].self, forKey: .rotation)
        rotation = simd_double3x3(cols[0], cols[1], cols[2])
        translation = try c.decode(SIMD3<Double>.self, forKey: .translation)
        provenance = try c.decode(Provenance.self, forKey: .provenance)
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode([rotation.columns.0, rotation.columns.1, rotation.columns.2], forKey: .rotation)
        try c.encode(translation, forKey: .translation)
        try c.encode(provenance, forKey: .provenance)
    }
}

/// Физическая и логическая геометрия одного дисплея.
public struct DisplayGeometry: Sendable, Equatable {
    public let displayID: CGDirectDisplayID
    public let name: String
    /// Кадр в глобальной системе координат AppKit (начало — левый нижний угол главного).
    public let frameInPoints: CGRect
    /// Физический размер активной области.
    public let physicalWidth: Millimeters
    public let physicalHeight: Millimeters
    public let backingScaleFactor: Double
    public let isMain: Bool
    /// Достоверен ли физический размер. Для внешних мониторов EDID часто врёт или пуст —
    /// тогда метрика экрана требует ручного подтверждения от пользователя.
    public let physicalSizeIsTrustworthy: Bool

    public init(displayID: CGDirectDisplayID, name: String, frameInPoints: CGRect,
                physicalWidth: Millimeters, physicalHeight: Millimeters,
                backingScaleFactor: Double, isMain: Bool, physicalSizeIsTrustworthy: Bool) {
        self.displayID = displayID
        self.name = name
        self.frameInPoints = frameInPoints
        self.physicalWidth = physicalWidth
        self.physicalHeight = physicalHeight
        self.backingScaleFactor = backingScaleFactor
        self.isMain = isMain
        self.physicalSizeIsTrustworthy = physicalSizeIsTrustworthy
    }

    public var scale: DisplayScale {
        DisplayScale(pointsPerMillimeterX: frameInPoints.width / physicalWidth.value,
                     pointsPerMillimeterY: frameInPoints.height / physicalHeight.value)
    }

    /// Точка в миллиметрах от левого **верхнего** угла (SCS) → глобальные точки AppKit.
    /// Переворот оси Y здесь — единственное место, где он должен происходить.
    public func globalPoint(fromScreenMillimeters mm: SIMD2<Double>) -> CGPoint {
        let s = scale
        let xPt = mm.x * s.pointsPerMillimeterX
        let yPtFromTop = mm.y * s.pointsPerMillimeterY
        return CGPoint(x: frameInPoints.minX + xPt,
                       y: frameInPoints.maxY - yPtFromTop)
    }

    /// Лежит ли точка (в мм от левого верхнего угла) внутри дисплея.
    /// `tolerance` позволяет засчитывать попадания у самой кромки, где ошибка трекера
    /// сравнима с размером рамки.
    public func contains(screenMillimeters mm: SIMD2<Double>, tolerance: Millimeters = Millimeters(0)) -> Bool {
        let t = tolerance.value
        return mm.x >= -t && mm.y >= -t
            && mm.x <= physicalWidth.value + t
            && mm.y <= physicalHeight.value + t
    }

    /// Перечисление подключённых дисплеев с их физической геометрией.
    ///
    /// Должно вызываться с главного потока (использует NSScreen).
    @MainActor
    public static func current() -> [DisplayGeometry] {
        NSScreen.screens.compactMap { screen in
            guard let number = screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber
            else { return nil }
            let id = CGDirectDisplayID(number.uint32Value)
            let size = CGDisplayScreenSize(id)
            // Нулевой или абсурдный размер = EDID не дал данных. Подставляем оценку
            // из типичной плотности, но помечаем как недостоверную, чтобы UI попросил
            // подтвердить диагональ.
            let trustworthy = size.width > 10 && size.height > 10
            let width = trustworthy ? size.width : screen.frame.width / 5.0
            let height = trustworthy ? size.height : screen.frame.height / 5.0
            return DisplayGeometry(
                displayID: id,
                name: screen.localizedName,
                frameInPoints: screen.frame,
                physicalWidth: Millimeters(width),
                physicalHeight: Millimeters(height),
                backingScaleFactor: Double(screen.backingScaleFactor),
                isMain: screen == NSScreen.main,
                physicalSizeIsTrustworthy: trustworthy)
        }
    }
}

/// Разрешение точки взгляда: пересечение луча с плоскостями всех дисплеев и выбор
/// того, куда пользователь смотрит на самом деле.
public struct ScreenResolver: Sendable {
    public struct Target: Sendable {
        public let display: DisplayGeometry
        public let extrinsics: ScreenExtrinsics
        public init(display: DisplayGeometry, extrinsics: ScreenExtrinsics) {
            self.display = display
            self.extrinsics = extrinsics
        }
    }

    public let targets: [Target]
    /// Допуск на выход за кромку экрана.
    public let edgeTolerance: Millimeters

    public init(targets: [Target], edgeTolerance: Millimeters = Millimeters(15)) {
        self.targets = targets
        self.edgeTolerance = edgeTolerance
    }

    public struct Resolution: Sendable {
        public let display: DisplayGeometry
        public let millimeters: SIMD2<Double>
        public let globalPoint: CGPoint
        /// Расстояние от глаза до точки на экране — множитель угловой ошибки.
        public let rayDistance: Millimeters
        public let isInsideBounds: Bool
    }

    /// Ближайший дисплей, который луч действительно пробивает внутри границ.
    /// Если ни один — возвращается ближайшее пересечение вне границ (состояние `offScreen`).
    public func resolve(_ ray: GazeRay) -> Resolution? {
        var best: Resolution?
        var bestOutside: Resolution?

        for target in targets {
            guard let hit = target.extrinsics.plane.intersection(with: ray) else { continue }
            let mm = target.extrinsics.screenCoordinates(of: hit.point)
            let inside = target.display.contains(screenMillimeters: mm, tolerance: edgeTolerance)
            let resolution = Resolution(
                display: target.display,
                millimeters: mm,
                globalPoint: target.display.globalPoint(fromScreenMillimeters: mm),
                rayDistance: Millimeters(hit.distance),
                isInsideBounds: inside)

            if inside {
                if best == nil || hit.distance < best!.rayDistance.value { best = resolution }
            } else {
                if bestOutside == nil || hit.distance < bestOutside!.rayDistance.value { bestOutside = resolution }
            }
        }
        return best ?? bestOutside
    }
}
