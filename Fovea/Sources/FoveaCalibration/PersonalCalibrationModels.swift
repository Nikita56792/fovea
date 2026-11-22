import Foundation
import simd
import FoveaCore
import FoveaGeometry

// MARK: - Фазы и сэмплы персональной калибровки

/// Фаза процедуры персональной калибровки (docs/CALIBRATION.md §Уровень 3).
public enum CalibrationPhase: String, Codable, Sendable, CaseIterable {
    /// Статические опорные точки (сетка 5 или 9 точек): первичная оценка каппы и угла крышки.
    case anchor
    /// Плавное слежение по траектории Лиссажу: плотное покрытие экрана для слоя B.
    case smoothPursuit
    /// Повороты и наклоны головы при фиксации точки: ядро инвариантности к позе.
    case headPose
    /// Приближение и отдаление головы: разделяет масштаб лица `s` и каппу `κ`.
    case distance
}

/// Один сэмпл персональной калибровки, собранный при фиксации или слежении за известной целью.
public struct PersonalCalibrationSample: Codable, Sendable, Equatable {
    public var timestamp: Seconds
    public var targetDisplayID: UInt32
    /// Целевая позиция на экране в миллиметрах от левого верхнего угла активной области (SCS).
    public var targetMillimeters: SIMD2<Double>
    /// Идентификатор целевой группы для честной leave-one-target-out кросс-валидации
    /// (соседние кадры одной точки всегда лежат в одной группе и никогда не утекают между фолдами).
    public var targetGroupID: Int
    public var phase: CalibrationPhase
    public var headPose: HeadPose
    /// Положение центра вращения левого глаза в координатах камеры (CCS), мм.
    public var leftEyeOriginCCS: SIMD3<Double>
    /// Положение центра вращения правого глаза в координатах камеры (CCS), мм.
    public var rightEyeOriginCCS: SIMD3<Double>
    /// Сырое (до слоя A/B) направление взгляда левого глаза в CCS (единичный вектор).
    public var leftRawDirectionCCS: SIMD3<Double>
    /// Сырое (до слоя A/B) направление взгляда правого глаза в CCS (единичный вектор).
    public var rightRawDirectionCCS: SIMD3<Double>
    /// Предсказанный gaze-сетью нормализованный pitch, рад.
    public var normalizedPitch: Double
    /// Предсказанный gaze-сетью нормализованный yaw, рад.
    public var normalizedYaw: Double
    /// Измеренный диаметр радужки в пикселях кадра (для контроля масштаба и качества).
    public var irisDiameterPixels: Double?
    /// Уверенность исходной оценки [0, 1].
    public var confidence: Double

    public init(timestamp: Seconds,
                targetDisplayID: UInt32,
                targetMillimeters: SIMD2<Double>,
                targetGroupID: Int,
                phase: CalibrationPhase,
                headPose: HeadPose,
                leftEyeOriginCCS: SIMD3<Double>,
                rightEyeOriginCCS: SIMD3<Double>,
                leftRawDirectionCCS: SIMD3<Double>,
                rightRawDirectionCCS: SIMD3<Double>,
                normalizedPitch: Double,
                normalizedYaw: Double,
                irisDiameterPixels: Double? = nil,
                confidence: Double = 1.0) {
        self.timestamp = timestamp
        self.targetDisplayID = targetDisplayID
        self.targetMillimeters = targetMillimeters
        self.targetGroupID = targetGroupID
        self.phase = phase
        self.headPose = headPose
        self.leftEyeOriginCCS = leftEyeOriginCCS
        self.rightEyeOriginCCS = rightEyeOriginCCS
        self.leftRawDirectionCCS = simd_normalize(leftRawDirectionCCS)
        self.rightRawDirectionCCS = simd_normalize(rightRawDirectionCCS)
        self.normalizedPitch = normalizedPitch
        self.normalizedYaw = normalizedYaw
        self.irisDiameterPixels = irisDiameterPixels
        self.confidence = confidence
    }
}

// MARK: - Пресеты и план калибровки без реквизита

/// Три пользовательских пресета персональной калибровки (без зеркала, принтера и ручных замеров).
public enum CalibrationPreset: String, Codable, Sendable, CaseIterable {
    /// ~25 с: 5 опорных точек + плавное слежение с паузами 2 с перед фазами.
    case quick
    /// ~62 с: 9 опорных точек + Лиссажу + повороты головы с паузами 1.6–2.2 с на чтение подсказок. Рекомендуется.
    case standard
    /// ~86 с: полная 4-фазная калибровка (+ дистанция) с комфортными паузами. Максимальная точность.
    case precision
}

/// Детерминированный генератор траектории и инструкций для всех фаз персональной калибровки.
public struct CalibrationPlan: Sendable {

    public struct PhaseSpec: Sendable, Equatable {
        public let phase: CalibrationPhase
        public let startSeconds: Double
        public let durationSeconds: Double

        public var endSeconds: Double { startSeconds + durationSeconds }

        public init(phase: CalibrationPhase, startSeconds: Double, durationSeconds: Double) {
            self.phase = phase
            self.startSeconds = startSeconds
            self.durationSeconds = durationSeconds
        }
    }

    public struct TargetState: Sendable, Equatable {
        public let phase: CalibrationPhase
        /// Позиция цели в мм от левого верхнего угла активной области экрана.
        public let positionMM: SIMD2<Double>
        /// Нормализованная позиция в `[0, 1] × [0, 1]`.
        public let normalizedPosition: SIMD2<Double>
        /// Группа цели для LOTO-CV и пространственного hold-out.
        public let targetGroupID: Int
        public let guidanceText: String
        public let desiredHeadYawDegrees: Double?
        public let desiredHeadPitchDegrees: Double?
        public let desiredDistanceMM: Double?
        /// Общий прогресс плана в `[0, 1]`.
        public let progress: Double
        /// Прогресс внутри текущей фазы в `[0, 1]`.
        public let phaseProgress: Double
        /// `true` во время вводной паузы фазы или паузы на чтение/перевод взгляда: сэмплы не собираем.
        public let isSettling: Bool
        /// `true` во время вводного брифинга (2.0–2.2 с) перед началом каждой фазы.
        public let isPhaseBriefing: Bool
        /// Сколько секунд осталось до начала записи сэмплов в текущей паузе (`0`, если запись уже идёт).
        public let pauseRemainingSeconds: Double
        /// Номер текущего шага внутри фазы (0-based).
        public let stepIndex: Int
        /// Общее число шагов внутри фазы.
        public let stepCount: Int

        public init(phase: CalibrationPhase,
                    positionMM: SIMD2<Double>,
                    normalizedPosition: SIMD2<Double>,
                    targetGroupID: Int,
                    guidanceText: String,
                    desiredHeadYawDegrees: Double?,
                    desiredHeadPitchDegrees: Double?,
                    desiredDistanceMM: Double?,
                    progress: Double,
                    phaseProgress: Double,
                    isSettling: Bool,
                    isPhaseBriefing: Bool = false,
                    pauseRemainingSeconds: Double = 0.0,
                    stepIndex: Int = 0,
                    stepCount: Int = 1) {
            self.phase = phase
            self.positionMM = positionMM
            self.normalizedPosition = normalizedPosition
            self.targetGroupID = targetGroupID
            self.guidanceText = guidanceText
            self.desiredHeadYawDegrees = desiredHeadYawDegrees
            self.desiredHeadPitchDegrees = desiredHeadPitchDegrees
            self.desiredDistanceMM = desiredDistanceMM
            self.progress = progress
            self.phaseProgress = phaseProgress
            self.isSettling = isSettling
            self.isPhaseBriefing = isPhaseBriefing
            self.pauseRemainingSeconds = pauseRemainingSeconds
            self.stepIndex = stepIndex
            self.stepCount = stepCount
        }
    }

    public let preset: CalibrationPreset
    public let phases: [PhaseSpec]
    /// Время стабилизации взгляда после скачка статической опорной точки (секунды).
    public let settleDuration: Seconds
    /// Продолжительность вводной паузы-брифинга перед началом каждой фазы (секунды).
    public let phaseBriefingDuration: Seconds
    /// Пауза на чтение подсказки и плавный поворот головы перед каждым шагом `.headPose` (секунды).
    public let headPosePauseDuration: Seconds
    /// Пауза на чтение подсказки и изменение дистанции перед каждым шагом `.distance` (секунды).
    public let distancePauseDuration: Seconds

    public var totalDuration: Seconds {
        Seconds(phases.last?.endSeconds ?? 0)
    }

    public init(preset: CalibrationPreset = .standard,
                settleDuration: Seconds = Seconds(0.70),
                phaseBriefingDuration: Seconds = Seconds(2.2),
                headPosePauseDuration: Seconds = Seconds(1.6),
                distancePauseDuration: Seconds = Seconds(1.8)) {
        self.preset = preset
        self.settleDuration = settleDuration
        self.phaseBriefingDuration = phaseBriefingDuration
        self.headPosePauseDuration = headPosePauseDuration
        self.distancePauseDuration = distancePauseDuration

        let brief = max(0.0, phaseBriefingDuration.value)
        switch preset {
        case .quick:
            // Фаза 1: brief + 5 × 2.4 с; Фаза 2: brief + 0.6 с lock + 8.2 с Лиссажу (~25 с)
            let anchorDur = brief + 12.0
            let pursuitDur = brief + 8.8
            self.phases = [
                PhaseSpec(phase: .anchor, startSeconds: 0, durationSeconds: anchorDur),
                PhaseSpec(phase: .smoothPursuit, startSeconds: anchorDur, durationSeconds: pursuitDur),
            ]
        case .standard:
            // Фаза 1: brief + 9 × 2.1 с; Фаза 2: brief + 13.8 с; Фаза 3: brief + 6 × 3.8 с (~62 с)
            let anchorDur = brief + 18.9
            let pursuitDur = brief + 13.8
            let headDur = brief + 22.8
            self.phases = [
                PhaseSpec(phase: .anchor, startSeconds: 0, durationSeconds: anchorDur),
                PhaseSpec(phase: .smoothPursuit, startSeconds: anchorDur, durationSeconds: pursuitDur),
                PhaseSpec(phase: .headPose, startSeconds: anchorDur + pursuitDur, durationSeconds: headDur),
            ]
        case .precision:
            // Фаза 1: brief + 18.9 с; Фаза 2: brief + 17.8 с; Фаза 3: brief + 22.8 с; Фаза 4: brief + 4 × 4.5 с (~86 с)
            let anchorDur = brief + 18.9
            let pursuitDur = brief + 17.8
            let headDur = brief + 22.8
            let distDur = brief + 18.0
            self.phases = [
                PhaseSpec(phase: .anchor, startSeconds: 0, durationSeconds: anchorDur),
                PhaseSpec(phase: .smoothPursuit, startSeconds: anchorDur, durationSeconds: pursuitDur),
                PhaseSpec(phase: .headPose, startSeconds: anchorDur + pursuitDur, durationSeconds: headDur),
                PhaseSpec(phase: .distance, startSeconds: anchorDur + pursuitDur + headDur, durationSeconds: distDur),
            ]
        }
    }

    /// 5 или 9 нормализованных опорных точек экрана в `[0, 1]²`.
    public var anchorPointsNormalized: [SIMD2<Double>] {
        let m = 0.09
        switch preset {
        case .quick:
            return [
                SIMD2(0.5, 0.5),
                SIMD2(m, m),
                SIMD2(1 - m, m),
                SIMD2(1 - m, 1 - m),
                SIMD2(m, 1 - m),
            ]
        case .standard, .precision:
            return [
                SIMD2(0.5, 0.5),
                SIMD2(m, m),
                SIMD2(0.5, m),
                SIMD2(1 - m, m),
                SIMD2(1 - m, 0.5),
                SIMD2(1 - m, 1 - m),
                SIMD2(0.5, 1 - m),
                SIMD2(m, 1 - m),
                SIMD2(m, 0.5),
            ]
        }
    }

    /// Параметрическая траектория Лиссажу, равномерно покрывающая экран (центр, края, углы).
    public static func lissajousNormalizedPosition(progress s: Double,
                                                   margin: Double = 0.08,
                                                   frequencyX: Double = 2.0,
                                                   frequencyY: Double = 3.0,
                                                   phaseX: Double = .pi / 2.0) -> SIMD2<Double> {
        let clamped = min(max(s, 0.0), 1.0)
        let amp = 0.5 - margin
        let u = 0.5 + amp * sin(2.0 * .pi * frequencyX * clamped + phaseX)
        let v = 0.5 + amp * sin(2.0 * .pi * frequencyY * clamped)
        return SIMD2(u, v)
    }

    /// Вычисляет состояние цели в момент `elapsed` с начала калибровки.
    /// Возвращает `nil`, когда план полностью завершён (`elapsed >= totalDuration`).
    public func targetPosition(at elapsed: Seconds, screenSizeMM: SIMD2<Double>) -> TargetState? {
        let t = elapsed.value
        let total = totalDuration.value
        guard t >= 0, total > 0, t < total else { return nil }
        guard let spec = phases.first(where: { t >= $0.startSeconds && t < $0.endSeconds }) else {
            return nil
        }

        let localT = t - spec.startSeconds
        let phaseProgress = min(max(localT / spec.durationSeconds, 0.0), 1.0)
        let overallProgress = min(max(t / total, 0.0), 1.0)
        let brief = min(max(0.0, phaseBriefingDuration.value), spec.durationSeconds * 0.45)
        let activeDuration = max(0.01, spec.durationSeconds - brief)
        let activeT = max(0.0, localT - brief)
        let inBriefing = localT < brief

        switch spec.phase {
        case .anchor:
            let points = anchorPointsNormalized
            if inBriefing {
                let norm = points[0]
                return TargetState(
                    phase: .anchor,
                    positionMM: norm * screenSizeMM,
                    normalizedPosition: norm,
                    targetGroupID: 0,
                    guidanceText: "Keep head steady and look into the center of each dot",
                    desiredHeadYawDegrees: 0,
                    desiredHeadPitchDegrees: 0,
                    desiredDistanceMM: nil,
                    progress: overallProgress,
                    phaseProgress: phaseProgress,
                    isSettling: true,
                    isPhaseBriefing: true,
                    pauseRemainingSeconds: brief - localT,
                    stepIndex: 0,
                    stepCount: points.count)
            }
            let perPoint = activeDuration / Double(points.count)
            let index = min(points.count - 1, Int(activeT / perPoint))
            let withinPoint = activeT - Double(index) * perPoint
            let norm = points[index]
            let settle = min(settleDuration.value, perPoint * 0.45)
            let isSettling = withinPoint < settle
            return TargetState(
                phase: .anchor,
                positionMM: norm * screenSizeMM,
                normalizedPosition: norm,
                targetGroupID: index,
                guidanceText: "Look naturally at the dot",
                desiredHeadYawDegrees: 0,
                desiredHeadPitchDegrees: 0,
                desiredDistanceMM: nil,
                progress: overallProgress,
                phaseProgress: phaseProgress,
                isSettling: isSettling,
                isPhaseBriefing: false,
                pauseRemainingSeconds: isSettling ? (settle - withinPoint) : 0.0,
                stepIndex: index,
                stepCount: points.count)

        case .smoothPursuit:
            let lockOn = min(0.6, activeDuration * 0.15)
            let moveDur = max(0.01, activeDuration - lockOn)
            let moveProgress = inBriefing ? 0.0 : min(max((activeT - lockOn) / moveDur, 0.0), 1.0)
            let norm = Self.lissajousNormalizedPosition(progress: moveProgress)
            // Группируем сэмплы Лиссажу по пространственной ячейке 5×3, чтобы LOTO-CV и hold-out
            // всегда разделяли пространственные области, а не соседние кадры.
            let col = min(4, max(0, Int(norm.x * 5.0)))
            let row = min(2, max(0, Int(norm.y * 3.0)))
            let groupID = 100 + row * 5 + col
            let isLocking = !inBriefing && activeT < lockOn
            let pauseRem = inBriefing ? (brief - localT) : (isLocking ? (lockOn - activeT) : 0.0)
            return TargetState(
                phase: .smoothPursuit,
                positionMM: norm * screenSizeMM,
                normalizedPosition: norm,
                targetGroupID: groupID,
                guidanceText: "Follow the moving dot smoothly with your eyes",
                desiredHeadYawDegrees: nil,
                desiredHeadPitchDegrees: nil,
                desiredDistanceMM: nil,
                progress: overallProgress,
                phaseProgress: phaseProgress,
                isSettling: inBriefing || isLocking,
                isPhaseBriefing: inBriefing,
                pauseRemainingSeconds: pauseRem,
                stepIndex: 0,
                stepCount: 1)

        case .headPose:
            let steps: [(norm: SIMD2<Double>, yaw: Double, pitch: Double, guide: String)] = [
                (SIMD2(0.5, 0.5), -18, 0, "Keep eyes on the dot and turn head left"),
                (SIMD2(0.5, 0.5), 18, 0, "Keep eyes on the dot and turn head right"),
                (SIMD2(0.5, 0.5), 0, -10, "Keep eyes on the dot and tilt chin slightly up"),
                (SIMD2(0.5, 0.5), 0, 10, "Keep eyes on the dot and tilt chin slightly down"),
                (SIMD2(0.20, 0.24), 14, -6, "Look at top-left dot while turning head slightly right"),
                (SIMD2(0.80, 0.76), -14, 6, "Look at bottom-right dot while turning head slightly left"),
            ]
            if inBriefing {
                let first = steps[0]
                return TargetState(
                    phase: .headPose,
                    positionMM: first.norm * screenSizeMM,
                    normalizedPosition: first.norm,
                    targetGroupID: 200,
                    guidanceText: "Keep eyes locked on the dot while turning your head as shown next to the dot",
                    desiredHeadYawDegrees: first.yaw,
                    desiredHeadPitchDegrees: first.pitch,
                    desiredDistanceMM: nil,
                    progress: overallProgress,
                    phaseProgress: phaseProgress,
                    isSettling: true,
                    isPhaseBriefing: true,
                    pauseRemainingSeconds: brief - localT,
                    stepIndex: 0,
                    stepCount: steps.count)
            }
            let perStep = activeDuration / Double(steps.count)
            let index = min(steps.count - 1, Int(activeT / perStep))
            let withinStep = activeT - Double(index) * perStep
            let step = steps[index]
            let stepPause = min(headPosePauseDuration.value, perStep * 0.50)
            let isSettling = withinStep < stepPause
            return TargetState(
                phase: .headPose,
                positionMM: step.norm * screenSizeMM,
                normalizedPosition: step.norm,
                targetGroupID: 200 + index,
                guidanceText: step.guide,
                desiredHeadYawDegrees: step.yaw,
                desiredHeadPitchDegrees: step.pitch,
                desiredDistanceMM: nil,
                progress: overallProgress,
                phaseProgress: phaseProgress,
                isSettling: isSettling,
                isPhaseBriefing: false,
                pauseRemainingSeconds: isSettling ? (stepPause - withinStep) : 0.0,
                stepIndex: index,
                stepCount: steps.count)

        case .distance:
            let steps: [(norm: SIMD2<Double>, distMM: Double, guide: String)] = [
                (SIMD2(0.5, 0.5), 430, "Lean slightly closer while looking at the dot"),
                (SIMD2(0.25, 0.35), 450, "Stay closer and look at the upper-left dot"),
                (SIMD2(0.5, 0.5), 680, "Lean slightly back while looking at the dot"),
                (SIMD2(0.75, 0.65), 680, "Stay back and look at the lower-right dot"),
            ]
            if inBriefing {
                let first = steps[0]
                return TargetState(
                    phase: .distance,
                    positionMM: first.norm * screenSizeMM,
                    normalizedPosition: first.norm,
                    targetGroupID: 300,
                    guidanceText: "Lean gently closer and farther while keeping eyes on the dot",
                    desiredHeadYawDegrees: 0,
                    desiredHeadPitchDegrees: 0,
                    desiredDistanceMM: first.distMM,
                    progress: overallProgress,
                    phaseProgress: phaseProgress,
                    isSettling: true,
                    isPhaseBriefing: true,
                    pauseRemainingSeconds: brief - localT,
                    stepIndex: 0,
                    stepCount: steps.count)
            }
            let perStep = activeDuration / Double(steps.count)
            let index = min(steps.count - 1, Int(activeT / perStep))
            let withinStep = activeT - Double(index) * perStep
            let step = steps[index]
            let stepPause = min(distancePauseDuration.value, perStep * 0.50)
            let isSettling = withinStep < stepPause
            return TargetState(
                phase: .distance,
                positionMM: step.norm * screenSizeMM,
                normalizedPosition: step.norm,
                targetGroupID: 300 + index,
                guidanceText: step.guide,
                desiredHeadYawDegrees: 0,
                desiredHeadPitchDegrees: 0,
                desiredDistanceMM: step.distMM,
                progress: overallProgress,
                phaseProgress: phaseProgress,
                isSettling: isSettling,
                isPhaseBriefing: false,
                pauseRemainingSeconds: isSettling ? (stepPause - withinStep) : 0.0,
                stepIndex: index,
                stepCount: steps.count)
        }
    }
}

// MARK: - Карта покрытия пространства (экран × поза × дистанция)

/// Отслеживает полноту собранных сэмплов по сетке экрана 5×3, углам головы (yaw/pitch) и дистанции.
public struct CoverageMap: Codable, Sendable, Equatable {
    public static let screenColumns = 5
    public static let screenRows = 3

    /// Счётчики сэмплов по ячейкам экрана (`row * 5 + col`).
    public var screenCellCounts: [Int]
    /// 5 бинов по head yaw: `(−∞, −15°), [−15°, −5°), [−5°, +5°], (+5°, +15°], (+15°, +∞)`.
    public var yawBinCounts: [Int]
    /// 3 бина по head pitch: `(−∞, −8°), [−8°, +8°], (+8°, +∞)`.
    public var pitchBinCounts: [Int]
    /// 3 бина по дистанции: `< 480 мм`, `480…620 мм`, `> 620 мм`.
    public var distanceBinCounts: [Int]
    public var totalSamples: Int
    /// Порог сэмплов на ячейку, чтобы считать её заполненной.
    public var minSamplesPerCell: Int

    public init(minSamplesPerCell: Int = 3) {
        self.screenCellCounts = [Int](repeating: 0, count: Self.screenColumns * Self.screenRows)
        self.yawBinCounts = [Int](repeating: 0, count: 5)
        self.pitchBinCounts = [Int](repeating: 0, count: 3)
        self.distanceBinCounts = [Int](repeating: 0, count: 3)
        self.totalSamples = 0
        self.minSamplesPerCell = max(1, minSamplesPerCell)
    }

    public mutating func record(_ sample: PersonalCalibrationSample, screenSizeMM: SIMD2<Double>) {
        guard screenSizeMM.x > 0, screenSizeMM.y > 0 else { return }
        let u = min(max(sample.targetMillimeters.x / screenSizeMM.x, 0.0), 0.9999)
        let v = min(max(sample.targetMillimeters.y / screenSizeMM.y, 0.0), 0.9999)
        let col = min(Self.screenColumns - 1, max(0, Int(u * Double(Self.screenColumns))))
        let row = min(Self.screenRows - 1, max(0, Int(v * Double(Self.screenRows))))
        screenCellCounts[row * Self.screenColumns + col] += 1

        let euler = sample.headPose.eulerAngles
        yawBinCounts[Self.yawBinIndex(euler.yaw.value)] += 1
        pitchBinCounts[Self.pitchBinIndex(euler.pitch.value)] += 1
        distanceBinCounts[Self.distanceBinIndex(sample.headPose.distance.value)] += 1
        totalSamples += 1
    }

    public func screenCount(column: Int, row: Int) -> Int {
        guard column >= 0, column < Self.screenColumns, row >= 0, row < Self.screenRows else { return 0 }
        return screenCellCounts[row * Self.screenColumns + column]
    }

    public var screenCoverageFraction: Double {
        let filled = screenCellCounts.filter { $0 >= minSamplesPerCell }.count
        return Double(filled) / Double(screenCellCounts.count)
    }

    public var yawCoverageFraction: Double {
        let filled = yawBinCounts.filter { $0 >= minSamplesPerCell }.count
        return Double(filled) / Double(yawBinCounts.count)
    }

    public var pitchCoverageFraction: Double {
        let filled = pitchBinCounts.filter { $0 >= minSamplesPerCell }.count
        return Double(filled) / Double(pitchBinCounts.count)
    }

    public var distanceCoverageFraction: Double {
        let filled = distanceBinCounts.filter { $0 >= minSamplesPerCell }.count
        return Double(filled) / Double(distanceBinCounts.count)
    }

    public var overallCoverage: Double {
        0.45 * screenCoverageFraction
            + 0.25 * yawCoverageFraction
            + 0.15 * pitchCoverageFraction
            + 0.15 * distanceCoverageFraction
    }

    public var missingScreenCells: [(column: Int, row: Int)] {
        var missing: [(Int, Int)] = []
        for row in 0..<Self.screenRows {
            for col in 0..<Self.screenColumns where screenCount(column: col, row: row) < minSamplesPerCell {
                missing.append((col, row))
            }
        }
        return missing
    }

    public static func yawBinIndex(_ yawDegrees: Double) -> Int {
        if yawDegrees < -15 { return 0 }
        if yawDegrees < -5 { return 1 }
        if yawDegrees <= 5 { return 2 }
        if yawDegrees <= 15 { return 3 }
        return 4
    }

    public static func pitchBinIndex(_ pitchDegrees: Double) -> Int {
        if pitchDegrees < -8 { return 0 }
        if pitchDegrees <= 8 { return 1 }
        return 2
    }

    public static func distanceBinIndex(_ distanceMM: Double) -> Int {
        if distanceMM < 480 { return 0 }
        if distanceMM <= 620 { return 1 }
        return 2
    }
}

// MARK: - Слой B (Ridge-регрессия остатков)

/// Полиномиальная Ridge-модель 2-й степени для угловых остатков `(deltaPitch, deltaYaw)` в HCS.
///
/// Вход: 8 стандартизованных признаков `(gaze_pitch_n, gaze_yaw_n, head_yaw, head_pitch,
/// head_roll, eye_x_norm, eye_y_norm, eye_z_norm)`.
/// Полиномиальное расширение степени 2: `1 + 8 + 36 = 45` признаков.
public struct RidgeResidualModel: Codable, Sendable, Equatable {
    public static let rawFeatureCount = 8
    public static let polynomialFeatureCount = 45

    public var featureMeans: [Double]
    public var featureStds: [Double]
    public var pitchWeights: [Double]
    public var yawWeights: [Double]
    public var lambda: Double
    /// Ошибка на leave-one-target-out кросс-валидации, градусы.
    public var crossValidationErrorDegrees: Double
    /// Базовая ошибка одного слоя A на тех же фолдах, градусы.
    public var layerAErrorDegrees: Double
    /// Защитный ограничитель выходной поправки, радианы (предотвращает «разнос» полинома на экстремальных позах).
    public var maxDeltaRadians: Double

    public init(featureMeans: [Double],
                featureStds: [Double],
                pitchWeights: [Double],
                yawWeights: [Double],
                lambda: Double,
                crossValidationErrorDegrees: Double,
                layerAErrorDegrees: Double,
                maxDeltaRadians: Double = Degrees(8).radians.value) {
        self.featureMeans = featureMeans
        self.featureStds = featureStds
        self.pitchWeights = pitchWeights
        self.yawWeights = yawWeights
        self.lambda = lambda
        self.crossValidationErrorDegrees = crossValidationErrorDegrees
        self.layerAErrorDegrees = layerAErrorDegrees
        self.maxDeltaRadians = maxDeltaRadians
    }

    /// Быстрое вычисление поправки `(deltaPitch, deltaYaw)` без аллокаций на горячем пути.
    public func predict(rawFeatures x: SIMD8<Double>) -> (deltaPitch: Radians, deltaYaw: Radians) {
        guard featureMeans.count == Self.rawFeatureCount,
              featureStds.count == Self.rawFeatureCount,
              pitchWeights.count == Self.polynomialFeatureCount,
              yawWeights.count == Self.polynomialFeatureCount else {
            return (Radians(0), Radians(0))
        }

        // Стандартизация с защитным клиппингом `[-5, 5]`, чтобы выход за пределы
        // калиброванных поз не вызывал квадратичного взрыва полинома.
        var z = SIMD8<Double>.zero
        for i in 0..<8 {
            let std = max(featureStds[i], 1e-4)
            let normalized = (x[i] - featureMeans[i]) / std
            z[i] = min(max(normalized, -5.0), 5.0)
        }

        var dp = pitchWeights[0]
        var dy = yawWeights[0]

        for i in 0..<8 {
            let zi = z[i]
            dp += pitchWeights[1 + i] * zi
            dy += yawWeights[1 + i] * zi
        }

        var idx = 9
        for i in 0..<8 {
            let zi = z[i]
            for j in i..<8 {
                let prod = zi * z[j]
                dp += pitchWeights[idx] * prod
                dy += yawWeights[idx] * prod
                idx += 1
            }
        }

        let clampedPitch = min(max(dp, -maxDeltaRadians), maxDeltaRadians)
        let clampedYaw = min(max(dy, -maxDeltaRadians), maxDeltaRadians)
        return (Radians(clampedPitch), Radians(clampedYaw))
    }

    /// Развёрнутый вектор из 45 полиномиальных признаков для обучения.
    public static func expandPolynomial(_ z: [Double]) -> [Double] {
        precondition(z.count == rawFeatureCount)
        var phi = [Double](repeating: 0, count: polynomialFeatureCount)
        phi[0] = 1.0
        for i in 0..<8 { phi[1 + i] = z[i] }
        var idx = 9
        for i in 0..<8 {
            for j in i..<8 {
                phi[idx] = z[i] * z[j]
                idx += 1
            }
        }
        return phi
    }
}

// MARK: - Валидация и диагностика

public enum CalibrationVerdict: String, Codable, Sendable, Equatable {
    case excellent
    case good
    case acceptable
    case needsRecalibration
}

/// Диагностическая подсказка по матрице «симптом → причина» из `docs/CALIBRATION.md`.
public struct CalibrationDiagnosticHint: Codable, Sendable, Equatable {
    public var symptom: String
    public var likelyCause: String
    public var recommendedAction: String

    public init(symptom: String, likelyCause: String, recommendedAction: String) {
        self.symptom = symptom
        self.likelyCause = likelyCause
        self.recommendedAction = recommendedAction
    }
}

public struct RegionError: Codable, Sendable, Equatable {
    public var column: Int
    public var row: Int
    public var sampleCount: Int
    public var medianErrorDegrees: Degrees

    public init(column: Int, row: Int, sampleCount: Int, medianErrorDegrees: Degrees) {
        self.column = column
        self.row = row
        self.sampleCount = sampleCount
        self.medianErrorDegrees = medianErrorDegrees
    }
}

public struct PoseBinError: Codable, Sendable, Equatable {
    public var label: String
    public var sampleCount: Int
    public var medianErrorDegrees: Degrees

    public init(label: String, sampleCount: Int, medianErrorDegrees: Degrees) {
        self.label = label
        self.sampleCount = sampleCount
        self.medianErrorDegrees = medianErrorDegrees
    }
}

/// Честный отчёт о качестве персональной калибровки (по пространственному hold-out 20%).
public struct CalibrationValidationReport: Codable, Sendable, Equatable {
    public var medianErrorDegrees: Degrees
    public var p95ErrorDegrees: Degrees
    public var medianErrorMillimeters: Millimeters
    public var medianErrorPoints: Points
    /// Сдвиг медианной ошибки между крайними и центральным бинами yaw головы.
    public var headPoseBiasShiftDegrees: Degrees
    public var perRegionError: [RegionError]
    public var perYawBinError: [PoseBinError]
    public var perDistanceBinError: [PoseBinError]
    /// Число обусловленности нормальной матрицы слоя A (индикатор идентифицируемости).
    public var identifiabilityConditionNumber: Double
    public var holdoutGroupCount: Int
    public var holdoutSampleCount: Int
    public var totalSampleCount: Int
    public var usedLayerB: Bool
    public var verdict: CalibrationVerdict
    public var diagnosticHints: [CalibrationDiagnosticHint]

    public init(medianErrorDegrees: Degrees,
                p95ErrorDegrees: Degrees,
                medianErrorMillimeters: Millimeters,
                medianErrorPoints: Points,
                headPoseBiasShiftDegrees: Degrees,
                perRegionError: [RegionError] = [],
                perYawBinError: [PoseBinError] = [],
                perDistanceBinError: [PoseBinError] = [],
                identifiabilityConditionNumber: Double = 1.0,
                holdoutGroupCount: Int = 0,
                holdoutSampleCount: Int = 0,
                totalSampleCount: Int = 0,
                usedLayerB: Bool = false,
                verdict: CalibrationVerdict,
                diagnosticHints: [CalibrationDiagnosticHint] = []) {
        self.medianErrorDegrees = medianErrorDegrees
        self.p95ErrorDegrees = p95ErrorDegrees
        self.medianErrorMillimeters = medianErrorMillimeters
        self.medianErrorPoints = medianErrorPoints
        self.headPoseBiasShiftDegrees = headPoseBiasShiftDegrees
        self.perRegionError = perRegionError
        self.perYawBinError = perYawBinError
        self.perDistanceBinError = perDistanceBinError
        self.identifiabilityConditionNumber = identifiabilityConditionNumber
        self.holdoutGroupCount = holdoutGroupCount
        self.holdoutSampleCount = holdoutSampleCount
        self.totalSampleCount = totalSampleCount
        self.usedLayerB = usedLayerB
        self.verdict = verdict
        self.diagnosticHints = diagnosticHints
    }

    public static func classify(median: Degrees, p95: Degrees) -> CalibrationVerdict {
        if median.value < 0.8 && p95.value < 1.8 { return .excellent }
        if median.value < 1.3 && p95.value < 2.8 { return .good }
        if median.value < 2.0 && p95.value < 4.5 { return .acceptable }
        return .needsRecalibration
    }
}

// MARK: - Персональный профиль пользователя

/// Сохранённый персональный профиль калибровки (слой A + слой B + неявное смещение + валидация).
public struct PersonalProfile: Codable, Sendable, Equatable {
    /// Версия 2: физически правый базис `ScreenExtrinsics.builtInDisplay` (`R_cs = diag(-1, 1, -1)`),
    /// робастный слой A с MAD-фильтрацией и анизотропная Ridge-модель слоя B.
    /// Профили версии 1 (снятые при зеркальной оси X) автоматически игнорируются.
    public static let currentSchemaVersion = 2
    public static let minimumSupportedSchemaVersion = 2

    public var schemaVersion: Int
    public var id: UUID
    public var name: String
    public var cameraUniqueID: String
    public var displayKey: String
    public var createdAt: Date
    public var updatedAt: Date

    // MARK: Слой A (физиология в HCS + уточнение экстринсик экрана)
    public var leftKappaYaw: Radians
    public var leftKappaPitch: Radians
    public var rightKappaYaw: Radians
    public var rightKappaPitch: Radians
    public var faceScale: Double
    /// Поправка наклона экрана по pitch (поглощает неточный угол крышки ноутбука или наклон монитора).
    public var screenTiltPitchOffset: Radians
    /// Поправка поворота экрана по yaw (поглощает заводской/монтажный разворот внешней камеры).
    public var screenTiltYawOffset: Radians

    // MARK: Слой B (инвариантная к позе остаточная Ridge-модель)
    public var residualModel: RidgeResidualModel?

    // MARK: Онлайн неявная адаптация смещения (ImplicitBiasAdapter)
    public var implicitBiasYaw: Radians
    public var implicitBiasPitch: Radians
    public var implicitSampleCount: Int

    // MARK: Валидация
    public var validation: CalibrationValidationReport

    public init(schemaVersion: Int = PersonalProfile.currentSchemaVersion,
                id: UUID = UUID(),
                name: String,
                cameraUniqueID: String,
                displayKey: String,
                createdAt: Date = Date(),
                updatedAt: Date = Date(),
                leftKappaYaw: Radians = Radians(0),
                leftKappaPitch: Radians = Radians(0),
                rightKappaYaw: Radians = Radians(0),
                rightKappaPitch: Radians = Radians(0),
                faceScale: Double = 1.0,
                screenTiltPitchOffset: Radians = Radians(0),
                screenTiltYawOffset: Radians = Radians(0),
                residualModel: RidgeResidualModel? = nil,
                implicitBiasYaw: Radians = Radians(0),
                implicitBiasPitch: Radians = Radians(0),
                implicitSampleCount: Int = 0,
                validation: CalibrationValidationReport) {
        self.schemaVersion = schemaVersion
        self.id = id
        self.name = name
        self.cameraUniqueID = cameraUniqueID
        self.displayKey = displayKey
        self.createdAt = createdAt
        self.updatedAt = updatedAt
        self.leftKappaYaw = leftKappaYaw
        self.leftKappaPitch = leftKappaPitch
        self.rightKappaYaw = rightKappaYaw
        self.rightKappaPitch = rightKappaPitch
        self.faceScale = faceScale
        self.screenTiltPitchOffset = screenTiltPitchOffset
        self.screenTiltYawOffset = screenTiltYawOffset
        self.residualModel = residualModel
        self.implicitBiasYaw = implicitBiasYaw
        self.implicitBiasPitch = implicitBiasPitch
        self.implicitSampleCount = implicitSampleCount
        self.validation = validation
    }

    /// Применяет уточнённые поправки наклона экрана к базовым экстринсикам.
    public func refinedExtrinsics(from base: ScreenExtrinsics) -> ScreenExtrinsics {
        let deltaR = PersonalCalibrator.rotationY(screenTiltYawOffset.value)
            * PersonalCalibrator.rotationX(screenTiltPitchOffset.value)
        let hasOffset = abs(screenTiltPitchOffset.value) > 1e-9 || abs(screenTiltYawOffset.value) > 1e-9
        let provenance: ScreenExtrinsics.Provenance = hasOffset && base.provenance == .devicePrior
            ? .refinedFromCalibration
            : base.provenance
        return ScreenExtrinsics(rotation: deltaR * base.rotation,
                                translation: base.translation,
                                provenance: provenance)
    }
}
