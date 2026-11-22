import Foundation
import simd
import FoveaCore
import FoveaControl

/// Симулятор 1 часа (и произвольной длительности) повседневного поведения пользователя
/// перед камерой для стресс-тестирования ложных срабатываний `GestureEngine` и полноты
/// распознавания осознанных жестов клика и управления музыкой.
public struct GestureStressSimulator: Sendable {
    public struct Report: Sendable {
        public let simulatedSeconds: Double
        public let frameCount: Int
        public let naturalBlinkCount: Int
        public let talkingEpisodes: Int
        public let smilingEpisodes: Int
        public let headTurnEpisodes: Int
        public let falsePositiveCount: Int
        public let falsePositivesPerHour: Double
        public let intentionalGesturesInjected: Int
        public let intentionalGesturesDetected: Int
        public let recall: Double
        public let falseEvents: [GestureEvent]
    }

    public init() {}

    /// Прогоняет `durationSeconds` повседневной работы без единого намеренного жеста
    /// (моргания каждые 3–5 с, быстрые пары, смех, разговор, зевота, прищур, повороты головы,
    /// закрытие глаз на отдых > 1.5 с) и считает ложные срабатывания.
    public func runFalsePositiveStressTest(
        durationSeconds: Double = 3600.0,
        fps: Double = 30.0,
        mode: GestureMode = .standard,
        strictness: FalsePositiveStrictness = .strict,
        seed: UInt64 = 0x57E55_01
    ) -> Report {
        var rng = DeterministicRNG(seed: seed)
        var engine = GestureEngine(mode: mode, strictness: strictness)

        let totalFrames = Int(durationSeconds * fps)
        let dt = 1.0 / fps

        var nextBlinkAt = 2.5
        var blinkEndAt = -1.0
        var blinkPeak = 0.85

        var nextTalkAt = 25.0
        var talkEndAt = -1.0

        var nextSmileAt = 42.0
        var smileEndAt = -1.0

        var nextRestAt = 310.0
        var restEndAt = -1.0

        var nextHeadTurnAt = 18.0
        var headTurnEndAt = -1.0
        var headTurnDir = 1.0

        var naturalBlinks = 0
        var talkCount = 0
        var smileCount = 0
        var headTurnCount = 0
        var falseEvents: [GestureEvent] = []

        for frame in 0..<totalFrames {
            let t = Double(frame) * dt

            // Спонтанные физиологические моргания (90–210 мс, каждые 2.5–5.5 с)
            if t >= nextBlinkAt {
                let dur = 0.09 + rng.nextUniform() * 0.12
                blinkEndAt = t + dur
                blinkPeak = 0.72 + rng.nextUniform() * 0.25
                naturalBlinks += 1
                nextBlinkAt = t + 2.5 + rng.nextUniform() * 3.0
            }

            // Разговор / зевота (3–7 с каждые 40–90 с)
            if t >= nextTalkAt {
                talkEndAt = t + 3.0 + rng.nextUniform() * 4.0
                talkCount += 1
                nextTalkAt = t + 45.0 + rng.nextUniform() * 55.0
            }

            // Улыбка / смех (сужает глаза, часто вызывает ложный прищур/подмигивание)
            if t >= nextSmileAt {
                smileEndAt = t + 2.0 + rng.nextUniform() * 3.5
                smileCount += 1
                nextSmileAt = t + 55.0 + rng.nextUniform() * 65.0
            }

            // Отдых глаз (> 1.6 с закрытых глаз — не должно считаться кликом или паузой!)
            if t >= nextRestAt {
                restEndAt = t + 1.6 + rng.nextUniform() * 1.2
                nextRestAt = t + 400.0 + rng.nextUniform() * 200.0
            }

            // Повороты и наклоны головы при чтении / осмотре стола
            if t >= nextHeadTurnAt {
                headTurnEndAt = t + 0.8 + rng.nextUniform() * 1.2
                headTurnDir = rng.nextUniform() > 0.5 ? 1.0 : -1.0
                headTurnCount += 1
                nextHeadTurnAt = t + 20.0 + rng.nextUniform() * 30.0
            }

            // Формируем реалистичные сигналы блендшейпов + шум сенсора
            let noise = { () -> Double in max(0, 0.03 + rng.nextGaussian() * 0.02) }
            var blinkL = noise()
            var blinkR = noise()
            var squintL = noise()
            var squintR = noise()
            var jawOpen = noise()
            var smileL = noise()
            var smileR = noise()
            let browInner = noise()
            var browOuterL = noise()
            var browOuterR = noise()

            if t <= blinkEndAt {
                blinkL = min(1.0, blinkPeak + rng.nextGaussian() * 0.03)
                blinkR = min(1.0, blinkPeak + rng.nextGaussian() * 0.03)
            }
            if t <= restEndAt {
                blinkL = 0.92
                blinkR = 0.91
            }
            if t <= talkEndAt {
                jawOpen = 0.30 + 0.25 * abs(sin(t * 9.0))
                browOuterL += 0.15 * abs(sin(t * 3.0))
                browOuterR += 0.15 * abs(sin(t * 3.0))
            }
            if t <= smileEndAt {
                smileL = 0.50 + 0.20 * abs(sin(t * 4.0))
                smileR = 0.48 + 0.20 * abs(sin(t * 4.0))
                squintL = 0.45
                squintR = 0.42
                blinkL = max(blinkL, 0.30)
                blinkR = max(blinkR, 0.26)
            }

            var rollDeg = 0.0
            var angVel = SIMD3<Double>.zero
            if t <= headTurnEndAt {
                rollDeg = headTurnDir * 10.0 * sin(t * 2.5)
                angVel = SIMD3(0, headTurnDir * 1.4, 0)
            }
            var head = SyntheticFaceRig.headPose(yaw: Degrees(0), pitch: Degrees(0), roll: Degrees(rollDeg))
            head.angularVelocity = angVel

            let input = GestureInput(
                timestamp: Seconds(t),
                leftBlink: blinkL,
                rightBlink: blinkR,
                leftSquint: squintL,
                rightSquint: squintR,
                browInnerUp: browInner,
                browOuterUpLeft: browOuterL,
                browOuterUpRight: browOuterR,
                jawOpen: jawOpen,
                mouthSmileLeft: smileL,
                mouthSmileRight: smileR,
                headPose: head,
                gazeValid: true,
                eyeMovement: (frame % 15 == 0) ? .saccade : .fixation
            )

            let step = engine.step(input)
            if !step.events.isEmpty {
                falseEvents.append(contentsOf: step.events)
            }
        }

        let hours = durationSeconds / 3600.0
        return Report(
            simulatedSeconds: durationSeconds,
            frameCount: totalFrames,
            naturalBlinkCount: naturalBlinks,
            talkingEpisodes: talkCount,
            smilingEpisodes: smileCount,
            headTurnEpisodes: headTurnCount,
            falsePositiveCount: falseEvents.count,
            falsePositivesPerHour: hours > 0 ? Double(falseEvents.count) / hours : 0,
            intentionalGesturesInjected: 0,
            intentionalGesturesDetected: 0,
            recall: 1.0,
            falseEvents: falseEvents
        )
    }

    /// Проверяет полноту срабатывания осознанных жестов в стандартном и музыкальном режимах
    /// (левое подмигивание, правое подмигивание, долгое моргание, тройное моргание -> Music Mode,
    /// пауза/плей и переключение треков).
    public func runIntentionalRecallTest(fps: Double = 60.0) -> (injected: Int, detected: Int, firedActions: [GestureAction]) {
        var engine = GestureEngine(mode: .standard, strictness: .strict)
        let dt = 1.0 / fps
        var t = 0.0
        var fired: [GestureAction] = []

        func stepNeutral(seconds: Double) {
            let n = Int(seconds * fps)
            for _ in 0..<n {
                t += dt
                let res = engine.step(GestureInput(
                    timestamp: Seconds(t),
                    leftBlink: 0.04, rightBlink: 0.04,
                    leftSquint: 0.03, rightSquint: 0.03,
                    browInnerUp: 0.05, browOuterUpLeft: 0.05, browOuterUpRight: 0.05,
                    jawOpen: 0.02, mouthSmileLeft: 0.02, mouthSmileRight: 0.02,
                    headPose: SyntheticFaceRig.headPose(yaw: 0, pitch: 0, roll: 0),
                    gazeValid: true,
                    eyeMovement: .fixation
                ))
                fired.append(contentsOf: res.events.map(\.action))
            }
        }

        func stepClosure(left: Double, right: Double, seconds: Double) {
            let n = Int(seconds * fps)
            for _ in 0..<n {
                t += dt
                let res = engine.step(GestureInput(
                    timestamp: Seconds(t),
                    leftBlink: left, rightBlink: right,
                    leftSquint: 0.15, rightSquint: 0.15,
                    browInnerUp: 0.05, browOuterUpLeft: 0.05, browOuterUpRight: 0.05,
                    jawOpen: 0.02, mouthSmileLeft: 0.02, mouthSmileRight: 0.02,
                    headPose: SyntheticFaceRig.headPose(yaw: 0, pitch: 0, roll: 0),
                    gazeValid: true,
                    eyeMovement: .fixation
                ))
                fired.append(contentsOf: res.events.map(\.action))
            }
        }

        // Baseline warmup
        stepNeutral(seconds: 1.0)

        // 1. Intentional Left Wink -> Left Click
        stepClosure(left: 0.90, right: 0.05, seconds: 0.36)
        stepNeutral(seconds: 1.0)

        // 2. Intentional Right Wink -> Right Click
        stepClosure(left: 0.05, right: 0.90, seconds: 0.36)
        stepNeutral(seconds: 1.0)

        // 3. Deliberate Long Blink -> Left Click
        stepClosure(left: 0.92, right: 0.91, seconds: 0.58)
        stepNeutral(seconds: 1.2)

        // 4. Triple Blink -> Toggle Music Mode ON
        for _ in 0..<3 {
            stepClosure(left: 0.90, right: 0.90, seconds: 0.20)
            stepNeutral(seconds: 0.14)
        }
        stepNeutral(seconds: 1.2)

        // 5. In Music Mode: Deliberate Long Blink -> Play/Pause
        stepClosure(left: 0.92, right: 0.92, seconds: 0.58)
        stepNeutral(seconds: 1.2)

        // 6. In Music Mode: Right Wink -> Next Track
        stepClosure(left: 0.05, right: 0.92, seconds: 0.36)
        stepNeutral(seconds: 1.2)

        // 7. In Music Mode: Left Wink -> Previous Track
        stepClosure(left: 0.92, right: 0.05, seconds: 0.36)
        stepNeutral(seconds: 1.0)

        let expected: [GestureAction] = [
            .leftClick, .rightClick, .leftClick,
            .toggleMusicMode, .mediaPlayPause, .mediaNextTrack, .mediaPreviousTrack
        ]
        var matched = 0
        var searchIdx = 0
        for exp in expected {
            if let idx = fired[searchIdx...].firstIndex(of: exp) {
                matched += 1
                searchIdx = idx + 1
            }
        }
        return (expected.count, matched, fired)
    }
}
