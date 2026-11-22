import Foundation
import simd
import FoveaCore
import FoveaGeometry

// MARK: - Версия, права и темы подписок

public enum IPCProtocolVersion {
    public static let current = "1.0.0"
}

/// Уровень доступа клиента (docs/PROTOCOL.md §6).
/// Управляющие команды (движение курсора, смена профиля, запуск калибровки) требуют `.control`.
public enum IPCAuthScope: String, Codable, Sendable, Equatable {
    case read
    case control
}

public enum IPCStreamTopic: String, Codable, Sendable, CaseIterable, Hashable {
    case gaze
    case events
    case gestures
    case diagnostics
    case calibration
}

public enum IPCStreamFormat: String, Codable, Sendable, Equatable {
    case json
    case binary
}

/// Проверка Bearer-токенов и разделение прав `read` vs `control`.
public struct IPCTokenValidator: Sendable, Equatable {
    public var readTokens: Set<String>
    public var controlTokens: Set<String>
    /// Разрешать локальным (127.0.0.1) клиентам подписку на чтение без токена.
    public var allowUnauthenticatedLoopbackRead: Bool
    /// Разрешать локальным клиентам управление без токена (по умолчанию `false` для безопасности).
    public var allowUnauthenticatedLoopbackControl: Bool

    public init(readTokens: Set<String> = [],
                controlTokens: Set<String> = [],
                allowUnauthenticatedLoopbackRead: Bool = true,
                allowUnauthenticatedLoopbackControl: Bool = false) {
        self.readTokens = readTokens
        self.controlTokens = controlTokens
        self.allowUnauthenticatedLoopbackRead = allowUnauthenticatedLoopbackRead
        self.allowUnauthenticatedLoopbackControl = allowUnauthenticatedLoopbackControl
    }

    public func scope(forToken token: String?, isLoopback: Bool) -> IPCAuthScope? {
        if let token, !token.isEmpty {
            if Self.containsConstantTime(controlTokens, candidate: token) {
                return .control
            }
            if Self.containsConstantTime(readTokens, candidate: token) {
                return .read
            }
            // Явно передан неверный токен — отказываем.
            return nil
        }
        guard isLoopback else { return nil }
        if allowUnauthenticatedLoopbackControl { return .control }
        if allowUnauthenticatedLoopbackRead { return .read }
        return nil
    }

    public static func extractBearerToken(fromAuthorizationHeader value: String) -> String? {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count > 7,
              trimmed.prefix(7).lowercased() == "bearer " else {
            return nil
        }
        let token = trimmed.dropFirst(7).trimmingCharacters(in: .whitespacesAndNewlines)
        return token.isEmpty ? nil : token
    }

    private static func containsConstantTime(_ validTokens: Set<String>, candidate: String) -> Bool {
        let candidateBytes = Array(candidate.utf8)
        var matched = false
        for expected in validTokens {
            let expectedBytes = Array(expected.utf8)
            guard expectedBytes.count == candidateBytes.count else { continue }
            var diff: UInt8 = 0
            for i in 0..<expectedBytes.count {
                diff |= expectedBytes[i] ^ candidateBytes[i]
            }
            if diff == 0 { matched = true }
        }
        return matched
    }
}

// MARK: - Сводка сессии и приветствие

public struct IPCDisplaySummary: Codable, Sendable, Equatable {
    public var displayID: UInt32
    public var name: String
    public var widthPt: Double
    public var heightPt: Double
    public var widthMM: Double
    public var heightMM: Double
    public var isMain: Bool

    public init(displayID: UInt32, name: String, widthPt: Double, heightPt: Double,
                widthMM: Double, heightMM: Double, isMain: Bool) {
        self.displayID = displayID
        self.name = name
        self.widthPt = widthPt
        self.heightPt = heightPt
        self.widthMM = widthMM
        self.heightMM = heightMM
        self.isMain = isMain
    }

    public init(from geometry: DisplayGeometry) {
        self.displayID = geometry.displayID
        self.name = geometry.name
        self.widthPt = Double(geometry.frameInPoints.width)
        self.heightPt = Double(geometry.frameInPoints.height)
        self.widthMM = geometry.physicalWidth.value
        self.heightMM = geometry.physicalHeight.value
        self.isMain = geometry.isMain
    }
}

public struct IPCSessionInfo: Codable, Sendable, Equatable {
    public var serverName: String
    public var activeProfileID: String?
    public var activeProfileName: String?
    public var nominalFrameRate: Double
    public var displays: [IPCDisplaySummary]

    public init(serverName: String = "Fovea",
                activeProfileID: String? = nil,
                activeProfileName: String? = nil,
                nominalFrameRate: Double = 30,
                displays: [IPCDisplaySummary] = []) {
        self.serverName = serverName
        self.activeProfileID = activeProfileID
        self.activeProfileName = activeProfileName
        self.nominalFrameRate = nominalFrameRate
        self.displays = displays
    }

    public static let `default` = IPCSessionInfo()
}

/// Приветственное сообщение сервера сразу после подключения (`{"op":"hello",...}`).
public struct HelloMessage: Codable, Sendable, Equatable {
    public var op: String
    public var version: String
    public var scope: IPCAuthScope
    public var session: IPCSessionInfo

    public init(version: String = IPCProtocolVersion.current,
                scope: IPCAuthScope = .read,
                session: IPCSessionInfo = .default) {
        self.op = "hello"
        self.version = version
        self.scope = scope
        self.session = session
    }
}

// MARK: - Подписка клиента

/// Запрос подписки: `{"op":"subscribe","streams":["gaze","events","gestures"],"rate":60,"format":"binary"}`.
public struct SubscribeRequest: Codable, Sendable, Equatable {
    public var op: String
    public var streams: [IPCStreamTopic]
    /// Целевая частота потока (downsampling), Гц. `nil` — максимальная частота сервера.
    public var rate: Double?
    public var format: IPCStreamFormat?
    /// Опциональный Bearer-токен для повышения прав или авторизации в теле сообщения.
    public var token: String?

    public init(streams: [IPCStreamTopic] = [.gaze],
                rate: Double? = nil,
                format: IPCStreamFormat? = .json,
                token: String? = nil) {
        self.op = "subscribe"
        self.streams = streams
        self.rate = rate
        self.format = format
        self.token = token
    }
}

// MARK: - Управляющие команды (docs/PROTOCOL.md §6)

public enum ControlCommand: Sendable, Equatable {
    case calibrate(mode: String)
    case setCursorMode(mode: String)
    case setProfile(id: String)
    case pause
    case resume
    case getDiagnostics

    /// Требует ли команда повышенных прав `.control`.
    public var requiresControlScope: Bool {
        switch self {
        case .getDiagnostics:
            return false
        case .calibrate, .setCursorMode, .setProfile, .pause, .resume:
            return true
        }
    }

    public var opName: String {
        switch self {
        case .calibrate: return "calibrate"
        case .setCursorMode: return "setCursorMode"
        case .setProfile: return "setProfile"
        case .pause: return "pause"
        case .resume: return "resume"
        case .getDiagnostics: return "getDiagnostics"
        }
    }
}

extension ControlCommand: Codable {
    private enum CodingKeys: String, CodingKey {
        case op, mode, id
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let op = try c.decode(String.self, forKey: .op)
        switch op {
        case "calibrate":
            let mode = try c.decode(String.self, forKey: .mode)
            self = .calibrate(mode: mode)
        case "setCursorMode":
            let mode = try c.decode(String.self, forKey: .mode)
            self = .setCursorMode(mode: mode)
        case "setProfile":
            let id = try c.decode(String.self, forKey: .id)
            self = .setProfile(id: id)
        case "pause":
            self = .pause
        case "resume":
            self = .resume
        case "getDiagnostics":
            self = .getDiagnostics
        default:
            throw DecodingError.dataCorruptedError(
                forKey: .op,
                in: c,
                debugDescription: "Неизвестная команда управления: \(op)")
        }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .calibrate(let mode):
            try c.encode("calibrate", forKey: .op)
            try c.encode(mode, forKey: .mode)
        case .setCursorMode(let mode):
            try c.encode("setCursorMode", forKey: .op)
            try c.encode(mode, forKey: .mode)
        case .setProfile(let id):
            try c.encode("setProfile", forKey: .op)
            try c.encode(id, forKey: .id)
        case .pause:
            try c.encode("pause", forKey: .op)
        case .resume:
            try c.encode("resume", forKey: .op)
        case .getDiagnostics:
            try c.encode("getDiagnostics", forKey: .op)
        }
    }
}

// MARK: - Сообщения потока (gaze, gestures, diagnostics, ack/error)

/// Сериализованный `GazeSample` в точном JSON-формате `docs/PROTOCOL.md §1`.
public struct WireGazeSample: Codable, Sendable, Equatable {
    public struct WirePOR: Codable, Sendable, Equatable {
        public var displayID: UInt32
        public var x_pt: Double
        public var y_pt: Double
        public var x_mm: Double
        public var y_mm: Double
        public var sigma_pt: Double
    }

    public struct WireGaze: Codable, Sendable, Equatable {
        public var origin: [Double]
        public var dir: [Double]
        public var sigma_deg: Double
    }

    public struct WireEye: Codable, Sendable, Equatable {
        public var origin: [Double]
        public var dir: [Double]
        public var openness: Double
        public var pupil_mm: Double?
        public var valid: Bool
    }

    public struct WireEyes: Codable, Sendable, Equatable {
        public var left: WireEye?
        public var right: WireEye?
    }

    public struct WireHead: Codable, Sendable, Equatable {
        /// Кватернион `[w, x, y, z]` (HCS → CCS).
        public var rotation: [Double]
        public var translation: [Double]
        public var velocity: [Double]
        public var angularVelocity: [Double]
        public var distance_mm: Double
    }

    public struct WireEvent: Codable, Sendable, Equatable {
        public var type: EyeMovementType
        public var id: UInt64
        public var duration_ms: Double
        public var centroid_pt: [Double]?
    }

    public struct WireQuality: Codable, Sendable, Equatable {
        public var landmarkScore: Double
        public var sharpness: Double
        public var brightness: Double
        public var poseInRange: Bool
        public var calibrated: Bool
        public var binocularDisparity_deg: Double?
    }

    public var t: Double
    public var seq: UInt64
    public var state: TrackingState
    public var por: WirePOR?
    public var gaze: WireGaze?
    public var eyes: WireEyes?
    public var head: WireHead?
    public var event: WireEvent?
    public var confidence: Double
    public var quality: WireQuality

    public init(from sample: GazeSample) {
        self.t = sample.timestamp.value
        self.seq = sample.sequence
        self.state = sample.state
        self.por = sample.pointOfRegard.map {
            WirePOR(displayID: $0.displayID,
                    x_pt: $0.pointsX.value,
                    y_pt: $0.pointsY.value,
                    x_mm: $0.millimetersX.value,
                    y_mm: $0.millimetersY.value,
                    sigma_pt: $0.sigma.value)
        }
        self.gaze = sample.gaze.map {
            WireGaze(origin: [$0.origin.x, $0.origin.y, $0.origin.z],
                     dir: [$0.direction.x, $0.direction.y, $0.direction.z],
                     sigma_deg: $0.sigma.value)
        }
        if sample.leftEye != nil || sample.rightEye != nil {
            self.eyes = WireEyes(
                left: sample.leftEye.map {
                    WireEye(origin: [$0.ray.origin.x, $0.ray.origin.y, $0.ray.origin.z],
                            dir: [$0.ray.direction.x, $0.ray.direction.y, $0.ray.direction.z],
                            openness: $0.openness,
                            pupil_mm: $0.pupilDiameter?.value,
                            valid: $0.isValid)
                },
                right: sample.rightEye.map {
                    WireEye(origin: [$0.ray.origin.x, $0.ray.origin.y, $0.ray.origin.z],
                            dir: [$0.ray.direction.x, $0.ray.direction.y, $0.ray.direction.z],
                            openness: $0.openness,
                            pupil_mm: $0.pupilDiameter?.value,
                            valid: $0.isValid)
                })
        }
        self.head = sample.head.map {
            WireHead(rotation: [$0.rotation.real, $0.rotation.imag.x, $0.rotation.imag.y, $0.rotation.imag.z],
                     translation: [$0.translation.x, $0.translation.y, $0.translation.z],
                     velocity: [$0.linearVelocity.x, $0.linearVelocity.y, $0.linearVelocity.z],
                     angularVelocity: [$0.angularVelocity.x, $0.angularVelocity.y, $0.angularVelocity.z],
                     distance_mm: $0.distance.value)
        }
        self.event = sample.event.map {
            let centroid: [Double]? = if let cx = $0.centroidX, let cy = $0.centroidY {
                [cx.value, cy.value]
            } else {
                nil
            }
            return WireEvent(type: $0.type,
                             id: $0.id,
                             duration_ms: $0.duration.milliseconds,
                             centroid_pt: centroid)
        }
        self.confidence = sample.confidence
        self.quality = WireQuality(
            landmarkScore: sample.quality.landmarkScore,
            sharpness: sample.quality.sharpness,
            brightness: sample.quality.brightness,
            poseInRange: sample.quality.poseInRange,
            calibrated: sample.quality.isCalibrated,
            binocularDisparity_deg: sample.quality.binocularDisparity?.value)
    }

    public func toGazeSample() -> GazeSample {
        let pointOfRegard = por.map {
            PointOfRegard(displayID: $0.displayID,
                          pointsX: Points($0.x_pt),
                          pointsY: Points($0.y_pt),
                          millimetersX: Millimeters($0.x_mm),
                          millimetersY: Millimeters($0.y_mm),
                          sigma: Points($0.sigma_pt))
        }
        let gazeRay: GazeRay? = gaze.flatMap { g in
            guard g.origin.count == 3, g.dir.count == 3 else { return nil }
            return GazeRay(origin: SIMD3(g.origin[0], g.origin[1], g.origin[2]),
                           direction: SIMD3(g.dir[0], g.dir[1], g.dir[2]),
                           sigma: Degrees(g.sigma_deg))
        }
        let leftEye: EyeObservation? = eyes?.left.flatMap { e in
            guard e.origin.count == 3, e.dir.count == 3 else { return nil }
            return EyeObservation(
                ray: GazeRay(origin: SIMD3(e.origin[0], e.origin[1], e.origin[2]),
                             direction: SIMD3(e.dir[0], e.dir[1], e.dir[2])),
                openness: e.openness,
                pupilDiameter: e.pupil_mm.map(Millimeters.init),
                isValid: e.valid)
        }
        let rightEye: EyeObservation? = eyes?.right.flatMap { e in
            guard e.origin.count == 3, e.dir.count == 3 else { return nil }
            return EyeObservation(
                ray: GazeRay(origin: SIMD3(e.origin[0], e.origin[1], e.origin[2]),
                             direction: SIMD3(e.dir[0], e.dir[1], e.dir[2])),
                openness: e.openness,
                pupilDiameter: e.pupil_mm.map(Millimeters.init),
                isValid: e.valid)
        }
        let headPose: HeadPose? = head.flatMap { h in
            guard h.rotation.count == 4, h.translation.count == 3 else { return nil }
            let lv = h.velocity.count == 3 ? SIMD3(h.velocity[0], h.velocity[1], h.velocity[2]) : .zero
            let av = h.angularVelocity.count == 3 ? SIMD3(h.angularVelocity[0], h.angularVelocity[1], h.angularVelocity[2]) : .zero
            return HeadPose(
                rotation: simd_quatd(ix: h.rotation[1], iy: h.rotation[2], iz: h.rotation[3], r: h.rotation[0]),
                translation: SIMD3(h.translation[0], h.translation[1], h.translation[2]),
                linearVelocity: lv,
                angularVelocity: av)
        }
        let eyeEvent: EyeMovementEvent? = event.map { e in
            let cx = e.centroid_pt.flatMap { $0.count == 2 ? Points($0[0]) : nil }
            let cy = e.centroid_pt.flatMap { $0.count == 2 ? Points($0[1]) : nil }
            return EyeMovementEvent(type: e.type,
                                    id: e.id,
                                    duration: Seconds.milliseconds(e.duration_ms),
                                    centroidX: cx,
                                    centroidY: cy)
        }
        let frameQuality = FrameQuality(
            landmarkScore: quality.landmarkScore,
            sharpness: quality.sharpness,
            brightness: quality.brightness,
            poseInRange: quality.poseInRange,
            isCalibrated: quality.calibrated,
            binocularDisparity: quality.binocularDisparity_deg.map(Degrees.init))

        return GazeSample(
            timestamp: Seconds(t),
            sequence: seq,
            state: state,
            pointOfRegard: pointOfRegard,
            gaze: gazeRay,
            leftEye: leftEye,
            rightEye: rightEye,
            head: headPose,
            event: eyeEvent,
            confidence: confidence,
            quality: frameQuality)
    }
}

/// Потоковое сообщение сэмплов взгляда (`{"op":"gaze","d":{...}}`).
public struct GazeStreamMessage: Codable, Sendable, Equatable {
    public var op: String
    public var d: WireGazeSample

    public init(sample: GazeSample) {
        self.op = "gaze"
        self.d = WireGazeSample(from: sample)
    }
}

/// Сообщение о распознанном жесте (подмигивание, dwell-клик, прокрутка взглядом).
public struct GestureEventMessage: Codable, Sendable, Equatable {
    public var op: String
    public var timestamp: Double
    public var type: String
    public var confidence: Double
    public var displayID: UInt32?
    public var xPt: Double?
    public var yPt: Double?
    public var metadata: [String: String]?

    public init(timestamp: Double,
                type: String,
                confidence: Double = 1.0,
                displayID: UInt32? = nil,
                xPt: Double? = nil,
                yPt: Double? = nil,
                metadata: [String: String]? = nil) {
        self.op = "gesture"
        self.timestamp = timestamp
        self.type = type
        self.confidence = confidence
        self.displayID = displayID
        self.xPt = xPt
        self.yPt = yPt
        self.metadata = metadata
    }
}

/// Диагностический снимок производительности и состояния пайплайна.
public struct DiagnosticsMessage: Codable, Sendable, Equatable {
    public var op: String
    public var timestamp: Double
    public var fps: Double
    public var droppedFrames: UInt64
    public var pipelineLatencyMs: Double
    public var stageLatenciesMs: [String: Double]
    public var trackingState: TrackingState
    public var connectedClients: Int
    public var thermalState: String

    public init(timestamp: Double,
                fps: Double,
                droppedFrames: UInt64,
                pipelineLatencyMs: Double,
                stageLatenciesMs: [String: Double] = [:],
                trackingState: TrackingState,
                connectedClients: Int,
                thermalState: String = "nominal") {
        self.op = "diagnostics"
        self.timestamp = timestamp
        self.fps = fps
        self.droppedFrames = droppedFrames
        self.pipelineLatencyMs = pipelineLatencyMs
        self.stageLatenciesMs = stageLatenciesMs
        self.trackingState = trackingState
        self.connectedClients = connectedClients
        self.thermalState = thermalState
    }
}

/// Ответ сервера на подписку или управляющую команду.
public struct AckMessage: Codable, Sendable, Equatable {
    public var op: String
    public var forOp: String
    public var ok: Bool
    public var detail: String?

    public init(forOp: String, ok: Bool = true, detail: String? = nil) {
        self.op = "ack"
        self.forOp = forOp
        self.ok = ok
        self.detail = detail
    }
}

public struct ErrorMessage: Codable, Sendable, Equatable {
    public var op: String
    public var code: String
    public var message: String

    public init(code: String, message: String) {
        self.op = "error"
        self.code = code
        self.message = message
    }
}
