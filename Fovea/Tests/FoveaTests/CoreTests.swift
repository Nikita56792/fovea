import Testing
import Foundation
import simd
@testable import FoveaCore

@Suite("Единицы измерения")
struct UnitsTests {

    @Test("Градусы и радианы конвертируются в обе стороны")
    func angleConversion() {
        near(Degrees(180).radians.value, .pi, 1e-12)
        near(Radians(.pi / 2).degrees.value, 90, 1e-12)
        near(Degrees(37.5).radians.degrees.value, 37.5, 1e-12)
    }

    /// Опорное число всего проекта: на 55 см один градус — это 9.6 мм ≈ 48 pt.
    /// Из него выводятся целевые метрики точности и вся стратегия точного клика.
    @Test("Цена градуса на рабочей дистанции")
    func degreeCost() {
        let mm = linearExtent(of: Degrees(1), atDistance: Millimeters(550))
        near(mm.value, 9.599, 0.01, "1° на 55 см")

        let scale = DisplayScale(pointsPerMillimeterX: 1728 / 344.24470071231616,
                                 pointsPerMillimeterY: 1117 / 222.52391822665348)
        near(scale.points(x: mm).value, 48.2, 0.5, "то же в точках встроенного дисплея")
    }

    @Test("Угловой и линейный размеры взаимно обратны", arguments: [0.25, 1.0, 3.0, 10.0])
    func angularRoundTrip(degrees: Double) {
        let distance = Millimeters(620)
        let size = linearExtent(of: Degrees(degrees), atDistance: distance)
        near(angularExtent(of: size, atDistance: distance).value, degrees, 1e-9)
    }

    @Test("Арифметика сохраняет размерность")
    func arithmetic() {
        let a = Millimeters(10), b = Millimeters(4)
        near((a + b).value, 14, 0)
        near((a - b).value, 6, 0)
        near((a * 2.5).value, 25, 0)
        near(a / b, 2.5, 1e-12, "отношение однородных величин безразмерно")
    }

    @Test("Масштаб дисплея обратим")
    func displayScaleRoundTrip() {
        let scale = DisplayScale(pointsPerMillimeterX: 5.0197, pointsPerMillimeterY: 5.0197)
        let mm = Millimeters(123.456)
        near(scale.millimeters(x: scale.points(x: mm)).value, mm.value, 1e-9)
        near(scale.aspectConsistency, 1, 1e-12)
    }
}

@Suite("Скользящая статистика")
struct RollingStatsTests {

    @Test("Медиана и персентили на известной выборке")
    func percentiles() {
        var stats = RollingStats(window: 100)
        for i in 1...100 { stats.add(Double(i)) }
        near(stats.median, 50.5, 1e-9)
        near(stats.mean, 50.5, 1e-9)
        near(stats.min, 1, 0)
        near(stats.max, 100, 0)
        near(stats.percentile(0), 1, 1e-9)
        near(stats.percentile(1), 100, 1e-9)
    }

    @Test("Окно вытесняет старые значения")
    func windowEviction() {
        var stats = RollingStats(window: 10)
        for i in 1...100 { stats.add(Double(i)) }
        #expect(stats.count == 10)
        near(stats.min, 91, 0)
        near(stats.max, 100, 0)
    }

    @Test("Пустая статистика не падает")
    func empty() {
        let stats = RollingStats(window: 5)
        #expect(stats.isEmpty)
        #expect(stats.median.isNaN)
    }
}

@Suite("Доменные типы")
struct DomainTypeTests {

    static func angles(_ degrees: Double, _ axis: SIMD3<Double>) -> (yaw: Degrees, pitch: Degrees, roll: Degrees) {
        HeadPose(rotation: simd_quatd(angle: Degrees(degrees).radians.value, axis: axis),
                 translation: .zero).eulerAngles
    }

    /// Конвенция углов зафиксирована в `HeadPose.eulerAngles`. Ошибка знака здесь означала бы,
    /// что слой B персональной модели учится на зеркальной зависимости от позы — это ловится
    /// крайне тяжело, поэтому проверяется на чистых поворотах вокруг каждой оси.
    @Test("Чистый yaw разбирается обратно")
    func pureYaw() {
        let e = Self.angles(25, SIMD3(0, 1, 0))
        near(e.yaw.value, 25, 1e-9)
        near(e.pitch.value, 0, 1e-9)
        near(e.roll.value, 0, 1e-9)
    }

    @Test("Чистый pitch разбирается обратно")
    func purePitch() {
        let e = Self.angles(-15, SIMD3(1, 0, 0))
        near(e.pitch.value, -15, 1e-9)
        near(e.yaw.value, 0, 1e-9)
        near(e.roll.value, 0, 1e-9)
    }

    @Test("Чистый roll разбирается обратно")
    func pureRoll() {
        let e = Self.angles(12, SIMD3(0, 0, 1))
        near(e.roll.value, 12, 1e-9)
        near(e.yaw.value, 0, 1e-9)
        near(e.pitch.value, 0, 1e-9)
    }

    @Test("Составной поворот R = Ry·Rx·Rz разбирается обратно")
    func composedRotation() {
        let yaw = simd_quatd(angle: Degrees(20).radians.value, axis: SIMD3(0, 1, 0))
        let pitch = simd_quatd(angle: Degrees(-12).radians.value, axis: SIMD3(1, 0, 0))
        let roll = simd_quatd(angle: Degrees(7).radians.value, axis: SIMD3(0, 0, 1))
        let e = HeadPose(rotation: yaw * pitch * roll, translation: .zero).eulerAngles
        near(e.yaw.value, 20, 1e-9)
        near(e.pitch.value, -12, 1e-9)
        near(e.roll.value, 7, 1e-9)
    }

    @Test("Дистанция головы — длина вектора переноса")
    func headDistance() {
        let pose = HeadPose(rotation: simd_quatd(angle: 0, axis: SIMD3(0, 0, 1)),
                            translation: SIMD3(30, -40, 550))
        near(pose.distance.value, (30 * 30 + 40 * 40 + 550.0 * 550).squareRoot(), 1e-9)
    }

    @Test("Луч взгляда нормализуется и меряет угол")
    func gazeRay() {
        let a = GazeRay(origin: .zero, direction: SIMD3(0, 0, 10))
        near(simd_length(a.direction), 1, 1e-12, "направление единичное")

        let tilt = Degrees(3).radians.value
        let b = GazeRay(origin: .zero, direction: SIMD3(sin(tilt), 0, cos(tilt)))
        near(a.angle(to: b).value, 3, 1e-9, "угол между лучами")
    }

    @Test("Состояния трекинга различают годность для управления")
    func trackingStates() {
        #expect(TrackingState.tracking.isActionable)
        #expect(!TrackingState.blink.isActionable)
        #expect(!TrackingState.lowConfidence.isActionable)
        #expect(!TrackingState.warming.isActionable)
    }

    @Test("GazeSample сериализуется без потерь")
    func sampleCodable() throws {
        let sample = GazeSample(
            timestamp: Seconds(123.456),
            sequence: 42,
            state: .tracking,
            gaze: GazeRay(origin: SIMD3(1, 2, 3), direction: SIMD3(0, 0, -1), sigma: Degrees(0.8)),
            head: HeadPose(rotation: simd_quatd(angle: 0.3, axis: simd_normalize(SIMD3(0.0, 1, 0))),
                           translation: SIMD3(10, 20, 550)),
            confidence: 0.93)

        let data = try JSONEncoder().encode(sample)
        let back = try JSONDecoder().decode(GazeSample.self, from: data)

        near(back.timestamp.value, 123.456, 1e-9)
        #expect(back.sequence == 42)
        #expect(back.state == .tracking)
        near(back.gaze?.sigma.value ?? -1, 0.8, 1e-9)
        near(back.head?.translation.z ?? -1, 550, 1e-9)
        near(back.head?.rotation.angle ?? -1, 0.3, 1e-9, "кватернион пережил кодирование")
    }
}
