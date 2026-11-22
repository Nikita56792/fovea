import Testing
import Foundation
import simd
import CoreGraphics
import FoveaCore
@testable import FoveaGeometry

/// Общие фикстуры, соответствующие реально замеренному железу
/// (docs/HARDWARE_FINDINGS.md).
enum Fixtures {

    /// Интринсики, близкие к встроенной камере MacBook Pro в рабочем формате.
    static func intrinsics() -> CameraIntrinsics {
        CameraIntrinsics.prior(horizontalFieldOfView: Degrees(74), width: 1760, height: 1328)
    }

    /// Встроенный дисплей MacBook Pro 16" — замеренные значения.
    static func builtInDisplay() -> DisplayGeometry {
        DisplayGeometry(displayID: 1,
                        name: "Built-in Retina Display",
                        frameInPoints: CGRect(x: 0, y: 0, width: 1728, height: 1117),
                        physicalWidth: Millimeters(344.24470071231616),
                        physicalHeight: Millimeters(222.52391822665348),
                        backingScaleFactor: 2,
                        isMain: true,
                        physicalSizeIsTrustworthy: true)
    }
}

@Suite("Модель камеры")
struct CameraIntrinsicsTests {

    @Test("Априор по полю зрения возвращает то же поле зрения")
    func priorFieldOfView() {
        let k = Fixtures.intrinsics()
        near(k.horizontalFieldOfView.value, 74, 1e-9)
        near(k.cx, 880, 0)
        near(k.cy, 664, 0)
        #expect(k.provenance == .fieldOfViewPrior)
    }

    @Test("Проекция и обратная проекция согласованы", arguments: [400.0, 550.0, 800.0])
    func projectionRoundTrip(depth: Double) {
        let k = Fixtures.intrinsics()
        for x in stride(from: -150.0, through: 150.0, by: 75) {
            for y in stride(from: -100.0, through: 100.0, by: 50) {
                let point = SIMD3(x, y, depth)
                guard let pixel = k.project(point) else {
                    Issue.record("нет проекции для \(point)"); continue
                }
                near(k.unproject(pixel), simd_normalize(point), 1e-12, "точка \(point)")
            }
        }
    }

    /// Дисторсия обращается методом Ньютона. Простая итерация
    /// `x ← x − (distort(x) − d)` здесь не годится: на краях кадра она не сходится,
    /// а это ровно те области, куда попадает лицо при смещении головы вбок.
    @Test("Дисторсия обратима с субпиксельной точностью")
    func distortionRoundTrip() {
        var k = Fixtures.intrinsics()
        k.distortion = SIMD5(-0.12, 0.03, 0.0004, -0.0002, -0.001)

        for u in stride(from: 20.0, through: 1740.0, by: 172) {
            for v in stride(from: 20.0, through: 1300.0, by: 128) {
                let normalized = SIMD2((u - k.cx) / k.fx, (v - k.cy) / k.fy)
                let back = k.undistort(k.distort(normalized))
                let errorPixels = simd_length((back - normalized) * SIMD2(k.fx, k.fy))
                near(errorPixels, 0, 1e-6, "пиксель (\(Int(u)), \(Int(v)))")
            }
        }
    }

    @Test("Устранение дисторсии пикселя обратно её внесению")
    func undistortPixel() throws {
        var k = Fixtures.intrinsics()
        k.distortion = SIMD5(-0.15, 0.05, 0.0, 0.0, 0.0)
        var pinhole = k
        pinhole.distortion = .zero

        let point = SIMD3(80.0, -40.0, 600.0)
        let distorted = try #require(k.project(point))
        let expected = try #require(pinhole.project(point))
        near(k.undistortPixel(distorted), expected, 1e-6)
    }

    @Test("Пересчёт под другое разрешение сохраняет поле зрения")
    func rescale() {
        let k = Fixtures.intrinsics()
        let scaled = k.scaled(toWidth: 880, height: 664)
        near(scaled.horizontalFieldOfView.value, k.horizontalFieldOfView.value, 1e-9)
        near(scaled.cx, 440, 1e-9)
    }

    /// Метрический масштаб по радужке — способ получить дистанцию без датчика глубины
    /// (docs/GEOMETRY.md §4).
    @Test("Дистанция по известному диаметру радужки")
    func distanceFromIris() throws {
        let k = Fixtures.intrinsics()
        let iris = Millimeters(11.7)
        let trueDistance = Millimeters(550)
        let pixels = Pixels(k.fx * iris.value / trueDistance.value)

        let estimated = try #require(k.distance(knownSize: iris, apparentSize: pixels))
        near(estimated.value, trueDistance.value, 1e-6)

        // Межличностная σ диаметра радужки ≈ 0.5 мм. Ошибка дистанции обязана быть
        // строго пропорциональна — это обосновывает бюджет ошибки в EVALUATION.md §5.
        let biased = try #require(k.distance(knownSize: Millimeters(12.2), apparentSize: pixels))
        near(abs(biased.value - trueDistance.value) / trueDistance.value, 0.5 / 11.7, 1e-6)
    }

    @Test("Точки позади камеры не проецируются")
    func behindCamera() {
        let k = Fixtures.intrinsics()
        #expect(k.project(SIMD3(10, 10, -100)) == nil)
        #expect(k.project(SIMD3(10, 10, 0)) == nil)
    }
}

@Suite("Геометрия экрана")
struct ScreenGeometryTests {

    @Test("Масштаб дисплея соответствует замеру")
    func scale() {
        let scale = Fixtures.builtInDisplay().scale
        near(scale.pointsPerMillimeterX, 5.0197, 1e-3)
        near(scale.aspectConsistency, 1, 0.01)
    }

    @Test("Перпендикулярный луч пересекает плоскость на известной дистанции")
    func perpendicularIntersection() throws {
        let plane = Plane(origin: SIMD3(0, 0, 500), normal: SIMD3(0, 0, -1))
        let hit = try #require(plane.intersection(with: GazeRay(origin: .zero, direction: SIMD3(0, 0, 1))))
        near(hit.distance, 500, 1e-9)
        near(hit.point, SIMD3(0, 0, 500), 1e-9)
    }

    @Test("Параллельный луч не пересекает плоскость")
    func parallelRay() {
        let plane = Plane(origin: SIMD3(0, 0, 500), normal: SIMD3(0, 0, 1))
        #expect(plane.intersection(with: GazeRay(origin: .zero, direction: SIMD3(1, 0, 0))) == nil)
    }

    @Test("Пересечение позади начала луча не засчитывается")
    func behindOrigin() {
        let plane = Plane(origin: SIMD3(0, 0, -500), normal: SIMD3(0, 0, 1))
        #expect(plane.intersection(with: GazeRay(origin: .zero, direction: SIMD3(0, 0, 1))) == nil)
    }

    /// Ключевая связь всего проекта: 1° углового отклонения на 550 мм = 9.6 мм смещения
    /// точки. Из неё следуют все целевые метрики и стратегия взаимодействия.
    @Test("Угловая ошибка переходит в линейную по тангенсу")
    func angularToLinear() throws {
        let plane = Plane(origin: SIMD3(0, 0, 550), normal: SIMD3(0, 0, -1))
        let tilt = Degrees(1).radians.value
        let a = try #require(plane.intersection(with: GazeRay(origin: .zero, direction: SIMD3(0, 0, 1))))
        let b = try #require(plane.intersection(
            with: GazeRay(origin: .zero, direction: SIMD3(sin(tilt), 0, cos(tilt)))))
        near(simd_length(b.point - a.point), 9.599, 0.01)
    }

    @Test("Априор ноутбука ставит экран ниже камеры, поворот ортонормирован")
    func laptopPrior() {
        let display = Fixtures.builtInDisplay()
        let e = ScreenExtrinsics.laptopPrior(screenWidth: display.physicalWidth,
                                             verticalOffset: Millimeters(8),
                                             lidAngle: Degrees(10))
        near(e.translation.x, -display.physicalWidth.value / 2, 1e-9, "левый край экрана")
        #expect(e.translation.y > 0, "экран ниже камеры (в CCS +Y вниз)")

        let identity = e.rotation.transpose * e.rotation
        for i in 0..<3 {
            for j in 0..<3 {
                near(identity[i][j], i == j ? 1 : 0, 1e-12, "ортонормированность [\(i)][\(j)]")
            }
        }
    }

    @Test("Точка экрана переводится в камеру и обратно")
    func screenCoordinateRoundTrip() {
        let display = Fixtures.builtInDisplay()
        let e = ScreenExtrinsics.laptopPrior(screenWidth: display.physicalWidth)
        let inScreen = SIMD3(display.physicalWidth.value / 2, display.physicalHeight.value / 2, 0)
        near(e.screenCoordinates(of: e.rotation * inScreen + e.translation),
             SIMD2(inScreen.x, inScreen.y), 1e-9)
    }

    @Test("Границы дисплея проверяются с допуском")
    func bounds() {
        let display = Fixtures.builtInDisplay()
        #expect(display.contains(screenMillimeters: SIMD2(100, 100)))
        #expect(!display.contains(screenMillimeters: SIMD2(-5, 100)))
        #expect(display.contains(screenMillimeters: SIMD2(-5, 100), tolerance: Millimeters(15)))
        #expect(!display.contains(screenMillimeters: SIMD2(400, 100)))
    }

    @Test("Миллиметры экрана переводятся в точки AppKit с переворотом оси Y")
    func globalPointConversion() {
        let display = Fixtures.builtInDisplay()
        let topLeft = display.globalPoint(fromScreenMillimeters: SIMD2(0, 0))
        near(topLeft.x, 0, 1e-9)
        near(topLeft.y, 1117, 1e-9, "верх экрана — максимум Y в AppKit")

        let bottomRight = display.globalPoint(
            fromScreenMillimeters: SIMD2(display.physicalWidth.value, display.physicalHeight.value))
        near(bottomRight.x, 1728, 1e-6)
        near(bottomRight.y, 0, 1e-6)
    }

    @Test("Резолвер находит дисплей, в который попадает луч")
    func resolverPicksDisplay() throws {
        let display = Fixtures.builtInDisplay()
        let e = ScreenExtrinsics.laptopPrior(screenWidth: display.physicalWidth,
                                             verticalOffset: Millimeters(8),
                                             lidAngle: Degrees(0))
        let resolver = ScreenResolver(targets: [.init(display: display, extrinsics: e)])

        let eye = SIMD3(0.0, -30.0, 550.0)
        let centerInScreen = SIMD3(display.physicalWidth.value / 2, display.physicalHeight.value / 2, 0)
        let centerInCamera = e.rotation * centerInScreen + e.translation

        let r = try #require(resolver.resolve(GazeRay(origin: eye, direction: centerInCamera - eye)))
        #expect(r.isInsideBounds)
        #expect(r.display.displayID == 1)
        near(r.millimeters, SIMD2(centerInScreen.x, centerInScreen.y), 1e-6)
    }

    @Test("Взгляд мимо экрана помечается выходом за границы")
    func offScreen() {
        let display = Fixtures.builtInDisplay()
        let e = ScreenExtrinsics.laptopPrior(screenWidth: display.physicalWidth, lidAngle: Degrees(0))
        let resolver = ScreenResolver(targets: [.init(display: display, extrinsics: e)])
        let r = resolver.resolve(GazeRay(origin: SIMD3(0, -30, 550), direction: SIMD3(1, 0, -0.3)))
        #expect(r?.isInsideBounds != true)
    }

    /// Главное требование проекта в виде теста: при смещении головы по всей рабочей зоне
    /// точка на экране не должна двигаться, если направление на цель пересчитано
    /// геометрически. Проверяется чистая геометрия — без сети и без калибровки.
    @Test("Точка на экране не зависит от положения глаза",
          arguments: [400.0, 500.0, 600.0, 700.0, 800.0])
    func pointIndependentOfEyePosition(depth: Double) throws {
        let display = Fixtures.builtInDisplay()
        let e = ScreenExtrinsics.laptopPrior(screenWidth: display.physicalWidth,
                                             verticalOffset: Millimeters(8),
                                             lidAngle: Degrees(12))
        let resolver = ScreenResolver(targets: [.init(display: display, extrinsics: e)])

        let targetInScreen = SIMD3(120.0, 80.0, 0.0)
        let targetInCamera = e.rotation * targetInScreen + e.translation

        for x in stride(from: -150.0, through: 150.0, by: 50) {
            for y in stride(from: -100.0, through: 60.0, by: 40) {
                let eye = SIMD3(x, y, depth)
                let r = try #require(resolver.resolve(GazeRay(origin: eye, direction: targetInCamera - eye)),
                                     "нет решения для глаза \(eye)")
                near(r.millimeters, SIMD2(targetInScreen.x, targetInScreen.y), 1e-6, "глаз \(eye)")
            }
        }
    }
}
