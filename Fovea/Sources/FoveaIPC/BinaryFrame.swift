import Foundation
import simd
import FoveaCore

/// Ошибки декодирования бинарного кадра `FVG1`.
public enum BinaryFrameError: Error, CustomStringConvertible, Equatable {
    case invalidSize(expected: Int, actual: Int)
    case invalidMagic(UInt32)
    case unsupportedVersion(UInt16)

    public var description: String {
        switch self {
        case .invalidSize(let expected, let actual):
            return "Неверный размер бинарного кадра: ожидалось \(expected) Б, получено \(actual) Б"
        case .invalidMagic(let magic):
            return String(format: "Неверная сигнатура кадра: 0x%08X (ожидалось FVG1 / 0x31475646)", magic)
        case .unsupportedVersion(let version):
            return "Неподдерживаемая версия бинарного кадра: \(version)"
        }
    }
}

/// Компактный бинарный кадр `FVG1` фиксированной длины 128 байт (little-endian).
///
/// Точно соответствует спецификации `docs/PROTOCOL.md §3`:
/// ```
/// offset size  field
/// 0      4     magic 'FVG1' (0x31475646 little-endian)
/// 4      2     version (1)
/// 6      2     flags (bits 0..3: TrackingState, bits 4..15: valid/quality bits)
/// 8      8     t (float64, monotonic sec)
/// 16     4     seq (uint32)
/// 20     4     displayID (uint32)
/// 24     8     por x_pt, y_pt (float32 ×2)
/// 32     4     sigma_pt (float32)
/// 36     12    gaze origin (float32 ×3)
/// 48     12    gaze dir (float32 ×3)
/// 60     4     sigma_deg (float32)
/// 64     16    head quaternion (w, x, y, z; float32 ×4)
/// 80     12    head translation (x, y, z; float32 ×3)
/// 92     4     confidence (float32)
/// 96     4     event packed: bits 28..31 = EyeMovementType, bits 0..27 = event id
/// 100    28    reserved (zero)
/// ```
public struct BinaryFrame: Sendable, Equatable {
    public static let byteSize = 128
    /// `'F','V','G','1'` в little-endian: `[0x46, 0x56, 0x47, 0x31]` == `0x31475646`.
    public static let magic: UInt32 = 0x31475646
    public static let currentVersion: UInt16 = 1

    public struct Flags: OptionSet, Sendable, Equatable {
        public let rawValue: UInt16
        public init(rawValue: UInt16) { self.rawValue = rawValue }

        public static let stateMask       = Flags(rawValue: 0x000F)
        public static let hasPointOfRegard = Flags(rawValue: 0x0010)
        public static let hasGazeRay      = Flags(rawValue: 0x0020)
        public static let hasHeadPose     = Flags(rawValue: 0x0040)
        public static let hasEvent        = Flags(rawValue: 0x0080)
        public static let isCalibrated    = Flags(rawValue: 0x0100)
        public static let poseInRange     = Flags(rawValue: 0x0200)
    }

    public var version: UInt16
    public var state: TrackingState
    public var flags: Flags
    public var timestamp: Double
    public var sequence: UInt32
    public var displayID: UInt32
    public var porXPt: Float
    public var porYPt: Float
    public var sigmaPt: Float
    public var gazeOrigin: SIMD3<Float>
    public var gazeDirection: SIMD3<Float>
    public var sigmaDeg: Float
    /// Кватернион головы `(w, x, y, z)` (HCS → CCS), в соответствии с `PROTOCOL.md §1`.
    public var headQuaternionWXYZ: SIMD4<Float>
    public var headTranslation: SIMD3<Float>
    public var confidence: Float
    public var eventType: EyeMovementType
    public var eventID: UInt32

    public init(version: UInt16 = BinaryFrame.currentVersion,
                state: TrackingState,
                flags: Flags,
                timestamp: Double,
                sequence: UInt32,
                displayID: UInt32 = 0,
                porXPt: Float = 0,
                porYPt: Float = 0,
                sigmaPt: Float = 0,
                gazeOrigin: SIMD3<Float> = .zero,
                gazeDirection: SIMD3<Float> = .zero,
                sigmaDeg: Float = 0,
                headQuaternionWXYZ: SIMD4<Float> = SIMD4(1, 0, 0, 0),
                headTranslation: SIMD3<Float> = .zero,
                confidence: Float = 0,
                eventType: EyeMovementType = .unknown,
                eventID: UInt32 = 0) {
        self.version = version
        self.state = state
        self.flags = flags
        self.timestamp = timestamp
        self.sequence = sequence
        self.displayID = displayID
        self.porXPt = porXPt
        self.porYPt = porYPt
        self.sigmaPt = sigmaPt
        self.gazeOrigin = gazeOrigin
        self.gazeDirection = gazeDirection
        self.sigmaDeg = sigmaDeg
        self.headQuaternionWXYZ = headQuaternionWXYZ
        self.headTranslation = headTranslation
        self.confidence = confidence
        self.eventType = eventType
        self.eventID = eventID & 0x0FFF_FFFF
    }

    public init(sample: GazeSample) {
        var flags: Flags = []
        if sample.pointOfRegard != nil { flags.insert(.hasPointOfRegard) }
        if sample.gaze != nil { flags.insert(.hasGazeRay) }
        if sample.head != nil { flags.insert(.hasHeadPose) }
        if sample.event != nil { flags.insert(.hasEvent) }
        if sample.quality.isCalibrated { flags.insert(.isCalibrated) }
        if sample.quality.poseInRange { flags.insert(.poseInRange) }

        self.version = Self.currentVersion
        self.state = sample.state
        self.flags = flags
        self.timestamp = sample.timestamp.value
        self.sequence = UInt32(truncatingIfNeeded: sample.sequence)
        self.displayID = sample.pointOfRegard?.displayID ?? 0
        self.porXPt = Float(sample.pointOfRegard?.pointsX.value ?? 0)
        self.porYPt = Float(sample.pointOfRegard?.pointsY.value ?? 0)
        self.sigmaPt = Float(sample.pointOfRegard?.sigma.value ?? 0)
        if let g = sample.gaze {
            self.gazeOrigin = SIMD3(Float(g.origin.x), Float(g.origin.y), Float(g.origin.z))
            self.gazeDirection = SIMD3(Float(g.direction.x), Float(g.direction.y), Float(g.direction.z))
            self.sigmaDeg = Float(g.sigma.value)
        } else {
            self.gazeOrigin = .zero
            self.gazeDirection = .zero
            self.sigmaDeg = 0
        }
        if let h = sample.head {
            self.headQuaternionWXYZ = SIMD4(Float(h.rotation.real),
                                            Float(h.rotation.imag.x),
                                            Float(h.rotation.imag.y),
                                            Float(h.rotation.imag.z))
            self.headTranslation = SIMD3(Float(h.translation.x),
                                         Float(h.translation.y),
                                         Float(h.translation.z))
        } else {
            self.headQuaternionWXYZ = SIMD4(1, 0, 0, 0)
            self.headTranslation = .zero
        }
        self.confidence = Float(sample.confidence)
        if let e = sample.event {
            self.eventType = e.type
            self.eventID = UInt32(e.id & 0x0FFF_FFFF)
        } else {
            self.eventType = .unknown
            self.eventID = 0
        }
    }

    // MARK: - Кодирование и декодирование (строго 128 байт little-endian)

    public static func encode(_ sample: GazeSample) -> Data {
        BinaryFrame(sample: sample).encode()
    }

    public func encode() -> Data {
        var bytes = [UInt8](repeating: 0, count: Self.byteSize)

        let rawFlags = (flags.rawValue & ~Flags.stateMask.rawValue) | Self.encodeState(state)
        let packedEvent = (UInt32(Self.encodeEventType(eventType)) << 28) | (eventID & 0x0FFF_FFFF)

        Self.writeUInt32(Self.magic, into: &bytes, at: 0)
        Self.writeUInt16(version, into: &bytes, at: 4)
        Self.writeUInt16(rawFlags, into: &bytes, at: 6)
        Self.writeFloat64(timestamp, into: &bytes, at: 8)
        Self.writeUInt32(sequence, into: &bytes, at: 16)
        Self.writeUInt32(displayID, into: &bytes, at: 20)
        Self.writeFloat32(porXPt, into: &bytes, at: 24)
        Self.writeFloat32(porYPt, into: &bytes, at: 28)
        Self.writeFloat32(sigmaPt, into: &bytes, at: 32)
        Self.writeFloat32(gazeOrigin.x, into: &bytes, at: 36)
        Self.writeFloat32(gazeOrigin.y, into: &bytes, at: 40)
        Self.writeFloat32(gazeOrigin.z, into: &bytes, at: 44)
        Self.writeFloat32(gazeDirection.x, into: &bytes, at: 48)
        Self.writeFloat32(gazeDirection.y, into: &bytes, at: 52)
        Self.writeFloat32(gazeDirection.z, into: &bytes, at: 56)
        Self.writeFloat32(sigmaDeg, into: &bytes, at: 60)
        Self.writeFloat32(headQuaternionWXYZ.x, into: &bytes, at: 64) // w
        Self.writeFloat32(headQuaternionWXYZ.y, into: &bytes, at: 68) // x
        Self.writeFloat32(headQuaternionWXYZ.z, into: &bytes, at: 72) // y
        Self.writeFloat32(headQuaternionWXYZ.w, into: &bytes, at: 76) // z
        Self.writeFloat32(headTranslation.x, into: &bytes, at: 80)
        Self.writeFloat32(headTranslation.y, into: &bytes, at: 84)
        Self.writeFloat32(headTranslation.z, into: &bytes, at: 88)
        Self.writeFloat32(confidence, into: &bytes, at: 92)
        Self.writeUInt32(packedEvent, into: &bytes, at: 96)
        // Байт 100..127 (28 байт) — reserved, уже нули.

        return Data(bytes)
    }

    public static func decode(_ data: Data) throws -> BinaryFrame {
        guard data.count == Self.byteSize else {
            throw BinaryFrameError.invalidSize(expected: Self.byteSize, actual: data.count)
        }
        let bytes = [UInt8](data)

        let magic = readUInt32(from: bytes, at: 0)
        guard magic == Self.magic else {
            throw BinaryFrameError.invalidMagic(magic)
        }
        let version = readUInt16(from: bytes, at: 4)
        guard version == Self.currentVersion else {
            throw BinaryFrameError.unsupportedVersion(version)
        }

        let rawFlags = readUInt16(from: bytes, at: 6)
        let state = decodeState(rawFlags & Flags.stateMask.rawValue)
        let flags = Flags(rawValue: rawFlags & ~Flags.stateMask.rawValue)

        let timestamp = readFloat64(from: bytes, at: 8)
        let sequence = readUInt32(from: bytes, at: 16)
        let displayID = readUInt32(from: bytes, at: 20)
        let porX = readFloat32(from: bytes, at: 24)
        let porY = readFloat32(from: bytes, at: 28)
        let sigmaPt = readFloat32(from: bytes, at: 32)
        let origin = SIMD3(readFloat32(from: bytes, at: 36),
                           readFloat32(from: bytes, at: 40),
                           readFloat32(from: bytes, at: 44))
        let dir = SIMD3(readFloat32(from: bytes, at: 48),
                        readFloat32(from: bytes, at: 52),
                        readFloat32(from: bytes, at: 56))
        let sigmaDeg = readFloat32(from: bytes, at: 60)
        let headQuat = SIMD4(readFloat32(from: bytes, at: 64),
                             readFloat32(from: bytes, at: 68),
                             readFloat32(from: bytes, at: 72),
                             readFloat32(from: bytes, at: 76))
        let headTrans = SIMD3(readFloat32(from: bytes, at: 80),
                              readFloat32(from: bytes, at: 84),
                              readFloat32(from: bytes, at: 88))
        let confidence = readFloat32(from: bytes, at: 92)
        let packedEvent = readUInt32(from: bytes, at: 96)
        let eventType = decodeEventType(UInt8((packedEvent >> 28) & 0x0F))
        let eventID = packedEvent & 0x0FFF_FFFF

        return BinaryFrame(
            version: version,
            state: state,
            flags: flags,
            timestamp: timestamp,
            sequence: sequence,
            displayID: displayID,
            porXPt: porX,
            porYPt: porY,
            sigmaPt: sigmaPt,
            gazeOrigin: origin,
            gazeDirection: dir,
            sigmaDeg: sigmaDeg,
            headQuaternionWXYZ: headQuat,
            headTranslation: headTrans,
            confidence: confidence,
            eventType: eventType,
            eventID: eventID)
    }

    /// Восстанавливает `GazeSample` из бинарного кадра (с точностью Float32).
    public func toGazeSample() -> GazeSample {
        let por: PointOfRegard? = flags.contains(.hasPointOfRegard)
            ? PointOfRegard(displayID: displayID,
                            pointsX: Points(Double(porXPt)),
                            pointsY: Points(Double(porYPt)),
                            millimetersX: Millimeters(0),
                            millimetersY: Millimeters(0),
                            sigma: Points(Double(sigmaPt)))
            : nil

        let gaze: GazeRay? = flags.contains(.hasGazeRay)
            ? GazeRay(origin: SIMD3(Double(gazeOrigin.x), Double(gazeOrigin.y), Double(gazeOrigin.z)),
                      direction: SIMD3(Double(gazeDirection.x), Double(gazeDirection.y), Double(gazeDirection.z)),
                      sigma: Degrees(Double(sigmaDeg)))
            : nil

        let head: HeadPose? = flags.contains(.hasHeadPose)
            ? HeadPose(rotation: simd_quatd(ix: Double(headQuaternionWXYZ.y),
                                            iy: Double(headQuaternionWXYZ.z),
                                            iz: Double(headQuaternionWXYZ.w),
                                            r: Double(headQuaternionWXYZ.x)),
                       translation: SIMD3(Double(headTranslation.x),
                                          Double(headTranslation.y),
                                          Double(headTranslation.z)))
            : nil

        let event: EyeMovementEvent? = flags.contains(.hasEvent)
            ? EyeMovementEvent(type: eventType, id: UInt64(eventID), duration: Seconds(0))
            : nil

        let quality = FrameQuality(
            poseInRange: flags.contains(.poseInRange),
            isCalibrated: flags.contains(.isCalibrated))

        return GazeSample(
            timestamp: Seconds(timestamp),
            sequence: UInt64(sequence),
            state: state,
            pointOfRegard: por,
            gaze: gaze,
            head: head,
            event: event,
            confidence: Double(confidence),
            quality: quality)
    }

    // MARK: - Маппинг перечислений

    private static func encodeState(_ state: TrackingState) -> UInt16 {
        switch state {
        case .warming: return 0
        case .tracking: return 1
        case .noFace: return 2
        case .blink: return 3
        case .lowConfidence: return 4
        case .offScreen: return 5
        case .paused: return 6
        }
    }

    private static func decodeState(_ raw: UInt16) -> TrackingState {
        switch raw {
        case 0: return .warming
        case 1: return .tracking
        case 2: return .noFace
        case 3: return .blink
        case 4: return .lowConfidence
        case 5: return .offScreen
        case 6: return .paused
        default: return .lowConfidence
        }
    }

    private static func encodeEventType(_ type: EyeMovementType) -> UInt8 {
        switch type {
        case .unknown: return 0
        case .fixation: return 1
        case .saccade: return 2
        case .pursuit: return 3
        case .blink: return 4
        }
    }

    private static func decodeEventType(_ raw: UInt8) -> EyeMovementType {
        switch raw {
        case 1: return .fixation
        case 2: return .saccade
        case 3: return .pursuit
        case 4: return .blink
        default: return .unknown
        }
    }

    // MARK: - Безопасная little-endian сериализация (без невыровненных указателей)

    private static func writeUInt16(_ value: UInt16, into bytes: inout [UInt8], at offset: Int) {
        let le = value.littleEndian
        bytes[offset] = UInt8(le & 0xFF)
        bytes[offset + 1] = UInt8((le >> 8) & 0xFF)
    }

    private static func writeUInt32(_ value: UInt32, into bytes: inout [UInt8], at offset: Int) {
        let le = value.littleEndian
        bytes[offset] = UInt8(le & 0xFF)
        bytes[offset + 1] = UInt8((le >> 8) & 0xFF)
        bytes[offset + 2] = UInt8((le >> 16) & 0xFF)
        bytes[offset + 3] = UInt8((le >> 24) & 0xFF)
    }

    private static func writeUInt64(_ value: UInt64, into bytes: inout [UInt8], at offset: Int) {
        let le = value.littleEndian
        for i in 0..<8 {
            bytes[offset + i] = UInt8((le >> (i * 8)) & 0xFF)
        }
    }

    private static func writeFloat32(_ value: Float, into bytes: inout [UInt8], at offset: Int) {
        writeUInt32(value.bitPattern, into: &bytes, at: offset)
    }

    private static func writeFloat64(_ value: Double, into bytes: inout [UInt8], at offset: Int) {
        writeUInt64(value.bitPattern, into: &bytes, at: offset)
    }

    private static func readUInt16(from bytes: [UInt8], at offset: Int) -> UInt16 {
        UInt16(bytes[offset]) | (UInt16(bytes[offset + 1]) << 8)
    }

    private static func readUInt32(from bytes: [UInt8], at offset: Int) -> UInt32 {
        UInt32(bytes[offset])
            | (UInt32(bytes[offset + 1]) << 8)
            | (UInt32(bytes[offset + 2]) << 16)
            | (UInt32(bytes[offset + 3]) << 24)
    }

    private static func readUInt64(from bytes: [UInt8], at offset: Int) -> UInt64 {
        var result: UInt64 = 0
        for i in 0..<8 {
            result |= UInt64(bytes[offset + i]) << (i * 8)
        }
        return result
    }

    private static func readFloat32(from bytes: [UInt8], at offset: Int) -> Float {
        Float(bitPattern: readUInt32(from: bytes, at: offset))
    }

    private static func readFloat64(from bytes: [UInt8], at offset: Int) -> Double {
        Double(bitPattern: readUInt64(from: bytes, at: offset))
    }
}
