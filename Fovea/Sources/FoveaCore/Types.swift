import Foundation
import simd

/// Состояние трекинга. Намеренно отделено от `confidence`: «моргание» и «низкая
/// уверенность» требуют разной реакции клиента (см. docs/PROTOCOL.md).
public enum TrackingState: String, Codable, Sendable, CaseIterable {
    /// Камера прогревается (сходимость автоэкспозиции). Данные наружу не отдаются.
    case warming
    /// Всё в порядке, точка валидна.
    case tracking
    /// Лицо не найдено.
    case noFace
    /// Идёт моргание; точка экстраполируется или отсутствует.
    case blink
    /// Оценка есть, но её неопределённость выше порога годности.
    case lowConfidence
    /// Луч взгляда не пересекает ни один дисплей.
    case offScreen
    /// Трекинг приостановлен пользователем.
    case paused

    /// Можно ли использовать точку для управления курсором.
    public var isActionable: Bool { self == .tracking }
}

/// Точка взгляда на экране.
public struct PointOfRegard: Codable, Sendable, Equatable {
    /// Идентификатор дисплея, на котором лежит точка.
    public let displayID: UInt32
    /// Позиция в глобальной системе координат AppKit.
    public let pointsX: Points
    public let pointsY: Points
    /// Позиция в миллиметрах от левого верхнего угла активной области дисплея.
    public let millimetersX: Millimeters
    public let millimetersY: Millimeters
    /// Радиус неопределённости 1σ.
    public let sigma: Points

    public init(displayID: UInt32, pointsX: Points, pointsY: Points,
                millimetersX: Millimeters, millimetersY: Millimeters, sigma: Points) {
        self.displayID = displayID
        self.pointsX = pointsX
        self.pointsY = pointsY
        self.millimetersX = millimetersX
        self.millimetersY = millimetersY
        self.sigma = sigma
    }
}

/// Луч взгляда в системе координат камеры (CCS). Начало — в миллиметрах,
/// направление — единичный вектор.
public struct GazeRay: Codable, Sendable, Equatable {
    public var origin: SIMD3<Double>
    public var direction: SIMD3<Double>
    /// Угловая неопределённость направления, 1σ.
    public var sigma: Degrees

    public init(origin: SIMD3<Double>, direction: SIMD3<Double>, sigma: Degrees = Degrees(0)) {
        self.origin = origin
        self.direction = simd_normalize(direction)
        self.sigma = sigma
    }

    public func point(at distance: Double) -> SIMD3<Double> { origin + direction * distance }

    /// Угол между двумя направлениями — основная метрика точности во всём проекте.
    public func angle(to other: GazeRay) -> Degrees {
        let d = simd_clamp(simd_dot(direction, other.direction), -1, 1)
        return Radians(acos(d)).degrees
    }
}

/// Поза головы: поворот HCS → CCS и положение начала HCS в CCS (мм).
public struct HeadPose: Codable, Sendable, Equatable {
    public var rotation: simd_quatd
    public var translation: SIMD3<Double>
    public var linearVelocity: SIMD3<Double>
    public var angularVelocity: SIMD3<Double>

    public init(rotation: simd_quatd, translation: SIMD3<Double>,
                linearVelocity: SIMD3<Double> = .zero, angularVelocity: SIMD3<Double> = .zero) {
        self.rotation = rotation
        self.translation = translation
        self.linearVelocity = linearVelocity
        self.angularVelocity = angularVelocity
    }

    /// Дистанция от камеры до начала координат головы.
    public var distance: Millimeters { Millimeters(simd_length(translation)) }

    /// Углы Эйлера в конвенции `R = Ry(yaw) · Rx(pitch) · Rz(roll)`:
    /// yaw — поворот головы влево/вправо (вокруг вертикали), pitch — кивок,
    /// roll — наклон к плечу.
    ///
    /// Используются для диагностики, карты покрытия калибровки и как признаки слоя B
    /// персональной модели. Конвенция зафиксирована здесь и проверяется тестами на
    /// чистых поворотах: ошибка знака в этом месте проявляется как «модель обучилась
    /// на зеркальной зависимости от позы» и ловится крайне тяжело.
    ///
    /// Внимание: `simd` хранит матрицу по столбцам, поэтому `m[c][r]` — это элемент
    /// матрицы `R[r][c]`.
    public var eulerAngles: (yaw: Degrees, pitch: Degrees, roll: Degrees) {
        let m = simd_matrix3x3(rotation)
        let sinPitch = -m[2][1]                      // = −R[1][2]
        let pitch = asin(max(-1, min(1, sinPitch)))
        let cosPitch = cos(pitch)

        // Гимбал-лок при |pitch| → 90°. В рабочей зоне (±20°) недостижим,
        // но обрабатывается, чтобы не выдавать NaN на выбросах трекинга.
        guard abs(cosPitch) > 1e-9 else {
            return (Radians(atan2(-m[0][2], m[0][0])).degrees,
                    Radians(pitch).degrees,
                    Degrees(0))
        }
        return (Radians(atan2(m[2][0], m[2][2])).degrees,   // R[0][2], R[2][2]
                Radians(pitch).degrees,
                Radians(atan2(m[0][1], m[1][1])).degrees)   // R[1][0], R[1][1]
    }

    // simd_quatd не Codable — кодируем как четыре числа.
    private enum CodingKeys: String, CodingKey { case rotation, translation, linearVelocity, angularVelocity }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let q = try c.decode(SIMD4<Double>.self, forKey: .rotation)
        rotation = simd_quatd(ix: q.x, iy: q.y, iz: q.z, r: q.w)
        translation = try c.decode(SIMD3<Double>.self, forKey: .translation)
        linearVelocity = try c.decode(SIMD3<Double>.self, forKey: .linearVelocity)
        angularVelocity = try c.decode(SIMD3<Double>.self, forKey: .angularVelocity)
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(SIMD4(rotation.imag.x, rotation.imag.y, rotation.imag.z, rotation.real), forKey: .rotation)
        try c.encode(translation, forKey: .translation)
        try c.encode(linearVelocity, forKey: .linearVelocity)
        try c.encode(angularVelocity, forKey: .angularVelocity)
    }
}

/// Наблюдение одного глаза.
public struct EyeObservation: Codable, Sendable, Equatable {
    public var ray: GazeRay
    /// 0 — закрыт, 1 — полностью открыт.
    public var openness: Double
    /// Диаметр зрачка, мм (полезен как индикатор нагрузки/освещённости).
    public var pupilDiameter: Millimeters?
    /// Диаметр радужки в пикселях кадра — источник метрического масштаба.
    public var irisDiameterPixels: Pixels?
    public var isValid: Bool

    public init(ray: GazeRay, openness: Double, pupilDiameter: Millimeters? = nil,
                irisDiameterPixels: Pixels? = nil, isValid: Bool) {
        self.ray = ray
        self.openness = openness
        self.pupilDiameter = pupilDiameter
        self.irisDiameterPixels = irisDiameterPixels
        self.isValid = isValid
    }
}

/// Тип движения глаз (классификация в FoveaFilter).
public enum EyeMovementType: String, Codable, Sendable {
    case fixation, saccade, pursuit, blink, unknown
}

public struct EyeMovementEvent: Codable, Sendable, Equatable {
    public var type: EyeMovementType
    /// Идентификатор текущего события; меняется при смене фиксации.
    public var id: UInt64
    public var duration: Seconds
    /// Центроид фиксации (для саккад — nil).
    public var centroidX: Points?
    public var centroidY: Points?

    public init(type: EyeMovementType, id: UInt64, duration: Seconds,
                centroidX: Points? = nil, centroidY: Points? = nil) {
        self.type = type
        self.id = id
        self.duration = duration
        self.centroidX = centroidX
        self.centroidY = centroidY
    }
}

/// Диагностика качества кадра и оценки. Уходит клиентам: по ней и пользователь,
/// и поддержка понимают, *почему* точность просела, вместо гадания.
public struct FrameQuality: Codable, Sendable, Equatable {
    public var landmarkScore: Double
    public var sharpness: Double
    public var brightness: Double
    public var poseInRange: Bool
    public var isCalibrated: Bool
    /// Расхождение между лучами левого и правого глаза.
    public var binocularDisparity: Degrees?

    public init(landmarkScore: Double = 0, sharpness: Double = 0, brightness: Double = 0,
                poseInRange: Bool = false, isCalibrated: Bool = false,
                binocularDisparity: Degrees? = nil) {
        self.landmarkScore = landmarkScore
        self.sharpness = sharpness
        self.brightness = brightness
        self.poseInRange = poseInRange
        self.isCalibrated = isCalibrated
        self.binocularDisparity = binocularDisparity
    }
}

/// Основная единица выдачи пайплайна.
public struct GazeSample: Codable, Sendable {
    /// Момент **экспозиции** кадра (не отправки), монотонные секунды.
    public var timestamp: Seconds
    public var sequence: UInt64
    public var state: TrackingState
    public var pointOfRegard: PointOfRegard?
    public var gaze: GazeRay?
    public var leftEye: EyeObservation?
    public var rightEye: EyeObservation?
    public var head: HeadPose?
    public var event: EyeMovementEvent?
    public var confidence: Double
    public var quality: FrameQuality

    public init(timestamp: Seconds, sequence: UInt64, state: TrackingState,
                pointOfRegard: PointOfRegard? = nil, gaze: GazeRay? = nil,
                leftEye: EyeObservation? = nil, rightEye: EyeObservation? = nil,
                head: HeadPose? = nil, event: EyeMovementEvent? = nil,
                confidence: Double = 0, quality: FrameQuality = FrameQuality()) {
        self.timestamp = timestamp
        self.sequence = sequence
        self.state = state
        self.pointOfRegard = pointOfRegard
        self.gaze = gaze
        self.leftEye = leftEye
        self.rightEye = rightEye
        self.head = head
        self.event = event
        self.confidence = confidence
        self.quality = quality
    }

    /// Пустой сэмпл с заданным состоянием — для кадров, где оценки нет.
    public static func empty(timestamp: Seconds, sequence: UInt64, state: TrackingState) -> GazeSample {
        GazeSample(timestamp: timestamp, sequence: sequence, state: state)
    }
}
