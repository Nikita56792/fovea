import Foundation
import IOKit.hid
import simd
import FoveaCore

/// Показание аппаратного датчика угла раскрытия крышки MacBook.
///
/// Угол раскрытия `angle` отсчитывается от плоскости клавиатуры:
/// - `0°` — крышка закрыта;
/// - `90°` — дисплей строго вертикален (перпендикулярен столу);
/// - `130°` — типичное положение, крышка откинута назад на `40°` от вертикали.
///
/// Примечание по физике: на MacBook камера встроена в саму крышку, поэтому `angle`
/// **не** задаёт наклон экрана относительно камеры (они вращаются вместе), а задаёт
/// ориентацию связки «камера + дисплей» относительно гравитации (и внешнего монитора).
public struct LidAngleReading: Codable, Sendable, Equatable {
    /// Угол раскрытия крышки относительно основания ноутбука, градусы.
    public let angle: Degrees
    /// Отклонение крышки от вертикали (`angle - 90°`). Положительное значение —
    /// крышка откинута назад, оптическая ось камеры смотрит слегка вверх.
    public let tiltFromVertical: Degrees
    /// Единичный вектор гравитации (вниз к Земле) в системе координат камеры (CCS),
    /// в предположении горизонтального основания ноутбука.
    ///
    /// В CCS: `+X` вправо, `+Y` вниз вдоль стекла дисплея, `+Z` наружу из экрана к пользователю.
    /// При `angle = 90°` (`tilt = 0°`): `(0, 1, 0)`.
    /// При `angle = 130°` (`tilt = +40°`): `(0, cos 40°, −sin 40°)`.
    /// При `angle = 180°` (экран плашмя вверх): `(0, 0, −1)`.
    public let gravityInCamera: SIMD3<Double>

    public init(angle: Degrees) {
        self.angle = angle
        let tilt = Degrees(angle.value - 90.0)
        self.tiltFromVertical = tilt
        let rad = tilt.radians.value
        self.gravityInCamera = simd_normalize(SIMD3<Double>(0.0, cos(rad), -sin(rad)))
    }
}

/// Потокобезопасный читатель аппаратного HID-датчика угла крышки Apple MacBook.
///
/// Проверено на `Mac16,5` (MacBook Pro 16" M4 Max):
/// - `VendorID = 0x05AC`, `ProductID = 0x8104`
/// - `UsagePage = 0x0020` (Sensors), `Usage = 0x008A` (Orientation / Lid Angle)
/// - `IOHIDDeviceGetReport(dev, kIOHIDReportTypeFeature, 1, &buf, &len)` без root-прав,
///   угол в градусах: `UInt16(buf[2]) << 8 | UInt16(buf[1])`.
///
/// На настольных Mac (iMac, Mac Studio, Mac mini, Mac Pro) и моделях без датчика
/// корректно возвращает `nil`.
public final class LidAngleSensor: @unchecked Sendable {
    public static let appleVendorID: Int = 0x05AC
    public static let lidSensorProductID: Int = 0x8104
    public static let sensorUsagePage: Int = 0x0020
    public static let lidAngleUsage: Int = 0x008A
    public static let featureReportID: CFIndex = 1

    private let lock = NSLock()
    private var manager: IOHIDManager?
    private var device: IOHIDDevice?
    private var isDeviceOpen = false

    public init() {
        lock.lock()
        defer { lock.unlock() }
        openLocked()
    }

    deinit {
        lock.lock()
        closeLocked()
        lock.unlock()
    }

    /// Доступен ли датчик угла крышки на текущем устройстве.
    public var isAvailable: Bool {
        lock.lock()
        defer { lock.unlock() }
        if device == nil { openLocked() }
        return device != nil && isDeviceOpen
    }

    /// Текущий угол раскрытия крышки в градусах, либо `nil`, если датчик недоступен.
    public func readAngle() -> Degrees? {
        lock.lock()
        defer { lock.unlock() }

        if let angle = readAngleLocked() {
            return angle
        }
        // После сна или переконфигурации HID-дескриптор мог устареть — пробуем переоткрыть один раз.
        closeLocked()
        openLocked()
        return readAngleLocked()
    }

    /// Полное показание датчика (угол, отклонение от вертикали, вектор гравитации в CCS).
    public func read() -> LidAngleReading? {
        readAngle().map(LidAngleReading.init(angle:))
    }

    /// Разовое чтение текущего угла крышки без удержания открытого дескриптора.
    /// Потокобезопасно; возвращает `nil` на настольных Mac или при отсутствии датчика.
    public static func readCurrentAngle() -> Degrees? {
        let mgr = IOHIDManagerCreate(kCFAllocatorDefault, IOOptionBits(kIOHIDOptionsTypeNone))
        let matching = matchingDictionary()
        IOHIDManagerSetDeviceMatching(mgr, matching as CFDictionary)
        guard IOHIDManagerOpen(mgr, IOOptionBits(kIOHIDOptionsTypeNone)) == kIOReturnSuccess else {
            return nil
        }
        defer { IOHIDManagerClose(mgr, IOOptionBits(kIOHIDOptionsTypeNone)) }

        guard let candidate = findMatchingDevice(in: mgr) else { return nil }
        guard IOHIDDeviceOpen(candidate, IOOptionBits(kIOHIDOptionsTypeNone)) == kIOReturnSuccess else {
            return nil
        }
        defer { IOHIDDeviceClose(candidate, IOOptionBits(kIOHIDOptionsTypeNone)) }

        return readReport(from: candidate)
    }

    /// Разовое чтение полного показания датчика.
    public static func readCurrent() -> LidAngleReading? {
        readCurrentAngle().map(LidAngleReading.init(angle:))
    }

    // MARK: - Внутренняя работа с IOKit HID

    private static func matchingDictionary() -> [String: Any] {
        [
            kIOHIDVendorIDKey as String: appleVendorID,
            kIOHIDProductIDKey as String: lidSensorProductID,
            kIOHIDDeviceUsagePageKey as String: sensorUsagePage,
            kIOHIDDeviceUsageKey as String: lidAngleUsage,
        ]
    }

    private static func findMatchingDevice(in manager: IOHIDManager) -> IOHIDDevice? {
        guard let cfSet = IOHIDManagerCopyDevices(manager) else { return nil }
        let devices = cfSet as NSSet
        for case let dev as IOHIDDevice in devices {
            if matchesLidAngleUsage(dev) {
                return dev
            }
        }
        // Запасной проход: если словарь совпадения уже отфильтровал по DeviceUsagePage/Usage,
        // а PrimaryUsagePage не выставлен драйвером, берём первое устройство из набора.
        for case let dev as IOHIDDevice in devices {
            return dev
        }
        return nil
    }

    private static func matchesLidAngleUsage(_ dev: IOHIDDevice) -> Bool {
        let primaryPage = (IOHIDDeviceGetProperty(dev, kIOHIDPrimaryUsagePageKey as CFString) as? NSNumber)?.intValue
        let primaryUsage = (IOHIDDeviceGetProperty(dev, kIOHIDPrimaryUsageKey as CFString) as? NSNumber)?.intValue
        if primaryPage == sensorUsagePage && primaryUsage == lidAngleUsage {
            return true
        }
        return IOHIDDeviceConformsTo(dev, UInt32(sensorUsagePage), UInt32(lidAngleUsage))
    }

    private static func readReport(from dev: IOHIDDevice) -> Degrees? {
        var buffer = [UInt8](repeating: 0, count: 8)
        var length: CFIndex = buffer.count
        let status = buffer.withUnsafeMutableBufferPointer { ptr -> IOReturn in
            guard let base = ptr.baseAddress else { return kIOReturnBadArgument }
            return IOHIDDeviceGetReport(dev,
                                        kIOHIDReportTypeFeature,
                                        featureReportID,
                                        base,
                                        &length)
        }
        guard status == kIOReturnSuccess, length >= 3 else { return nil }
        let raw = (UInt16(buffer[2]) << 8) | UInt16(buffer[1])
        let angle = Double(raw)
        guard angle.isFinite, angle >= 0.0, angle <= 360.0 else { return nil }
        return Degrees(angle)
    }

    private func openLocked() {
        let mgr = IOHIDManagerCreate(kCFAllocatorDefault, IOOptionBits(kIOHIDOptionsTypeNone))
        IOHIDManagerSetDeviceMatching(mgr, Self.matchingDictionary() as CFDictionary)
        guard IOHIDManagerOpen(mgr, IOOptionBits(kIOHIDOptionsTypeNone)) == kIOReturnSuccess else {
            return
        }
        guard let dev = Self.findMatchingDevice(in: mgr),
              IOHIDDeviceOpen(dev, IOOptionBits(kIOHIDOptionsTypeNone)) == kIOReturnSuccess else {
            IOHIDManagerClose(mgr, IOOptionBits(kIOHIDOptionsTypeNone))
            return
        }
        self.manager = mgr
        self.device = dev
        self.isDeviceOpen = true
    }

    private func closeLocked() {
        if let dev = device, isDeviceOpen {
            IOHIDDeviceClose(dev, IOOptionBits(kIOHIDOptionsTypeNone))
        }
        if let mgr = manager {
            IOHIDManagerClose(mgr, IOOptionBits(kIOHIDOptionsTypeNone))
        }
        device = nil
        manager = nil
        isDeviceOpen = false
    }

    private func readAngleLocked() -> Degrees? {
        guard let dev = device, isDeviceOpen else { return nil }
        return Self.readReport(from: dev)
    }
}
