import Testing
import Foundation
import simd
import FoveaCore
import FoveaGeometry
@testable import FoveaCalibration

@Suite("Потоковый декодер структурированного света")
struct StructuredLightAccumulatorTests {

    static let cameraWidth = 320
    static let cameraHeight = 240

    /// Синтезирует последовательность кадров камеры, наблюдающей плоский экран
    /// через известную гомографию, и прогоняет её через аккумулятор.
    ///
    /// Проверяется весь тракт целиком: порядок паттернов, накопление кода Грея,
    /// суммы фазы, декодирование и сборка соответствий.
    static func run(plan: StructuredLightPlan,
                    mapping: (Int, Int) -> SIMD2<Double>?,
                    gain: Float = 1, offset: Float = 0,
                    noise: Double = 0) throws -> StructuredLightAccumulator.DecodedField {
        let accumulator = StructuredLightAccumulator(plan: plan,
                                                     width: cameraWidth, height: cameraHeight)
        var generator = SyntheticScene.Noise(seed: 31337)

        for (index, pattern) in plan.patterns.enumerated() {
            var image = LuminanceImage(width: cameraWidth, height: cameraHeight)
            for y in 0..<cameraHeight {
                for x in 0..<cameraWidth {
                    guard let screen = mapping(x, y) else {
                        // Экран в этот пиксель не виден: постоянный фон без модуляции.
                        image[x, y] = 0.3
                        continue
                    }
                    var value = Float(pattern.intensity(x: Int(screen.x.rounded()),
                                                        y: Int(screen.y.rounded()),
                                                        plan: plan))
                    value = value * gain + offset
                    if noise > 0 { value += Float(generator.gaussian(sigma: noise)) }
                    image[x, y] = value
                }
            }
            try accumulator.observe(patternIndex: index, image: image)
        }

        #expect(accumulator.isComplete)
        return accumulator.finish()
    }

    /// Простое отображение: центральная область камеры видит экран с линейным масштабом.
    static func linearMapping(x: Int, y: Int) -> SIMD2<Double>? {
        guard x >= 40, x < 280, y >= 30, y < 210 else { return nil }
        let u = Double(x - 40) / 240 * 3400 + 20
        let v = Double(y - 30) / 180 * 2180 + 20
        return SIMD2(u, v)
    }

    @Test("Кадры вне порядка отвергаются")
    func rejectsOutOfOrder() {
        let plan = StructuredLightPlan(screenWidth: 3456, screenHeight: 2234)
        let accumulator = StructuredLightAccumulator(plan: plan, width: 8, height: 8)
        let image = LuminanceImage(width: 8, height: 8)
        #expect(throws: StructuredLightAccumulator.AccumulationError.self) {
            try accumulator.observe(patternIndex: 3, image: image)
        }
    }

    @Test("Несовпадение размера кадра отвергается")
    func rejectsGeometryMismatch() {
        let plan = StructuredLightPlan(screenWidth: 3456, screenHeight: 2234)
        let accumulator = StructuredLightAccumulator(plan: plan, width: 8, height: 8)
        #expect(throws: StructuredLightAccumulator.AccumulationError.self) {
            try accumulator.observe(patternIndex: 0, image: LuminanceImage(width: 9, height: 8))
        }
    }

    @Test("Декодирует поле и отбраковывает область без экрана")
    func decodesFieldAndMasksBackground() throws {
        let plan = StructuredLightPlan(screenWidth: 3456, screenHeight: 2234, grayStripeWidth: 8)
        let field = try Self.run(plan: plan, mapping: Self.linearMapping)

        // Видимая область — 240×180 из 320×240, то есть 56% кадра.
        #expect(field.validFraction > 0.5, "декодировано \(field.validFraction)")
        #expect(field.validFraction < 0.60)

        // Фон обязан быть отброшен: там нет модуляции.
        #expect(field[5, 5] == nil)
        #expect(field[315, 235] == nil)

        // Внутри области координаты должны соответствовать отображению.
        for (x, y) in [(60, 50), (160, 120), (270, 200)] {
            guard let point = field[x, y] else { Issue.record("нет точки в (\(x), \(y))"); continue }
            let expected = Self.linearMapping(x: x, y: y)!
            near(point.screenX, expected.x, 1.0, "координата X в (\(x), \(y))")
            near(point.screenY, expected.y, 1.0, "координата Y в (\(x), \(y))")
        }
    }

    @Test("Устойчив к неравномерной яркости и шуму")
    func robustToIlluminationAndNoise() throws {
        let plan = StructuredLightPlan(screenWidth: 3456, screenHeight: 2234, grayStripeWidth: 8)
        let field = try Self.run(plan: plan, mapping: Self.linearMapping,
                                 gain: 0.35, offset: 0.2, noise: 0.02)
        #expect(field.validFraction > 0.5, "декодировано \(field.validFraction)")

        var maximumError = 0.0
        var checked = 0
        for y in stride(from: 35, to: 205, by: 17) {
            for x in stride(from: 45, to: 275, by: 23) {
                guard let point = field[x, y], let expected = Self.linearMapping(x: x, y: y) else { continue }
                maximumError = max(maximumError, abs(point.screenX - expected.x))
                maximumError = max(maximumError, abs(point.screenY - expected.y))
                checked += 1
            }
        }
        #expect(checked > 50, "проверено точек: \(checked)")
        #expect(maximumError < 2.0, "максимальная ошибка \(maximumError) пикселей экрана")
    }

    @Test("Соответствия собираются по сетке с медианой по ячейке")
    func buildsCorrespondences() throws {
        let plan = StructuredLightPlan(screenWidth: 3456, screenHeight: 2234, grayStripeWidth: 8)
        let field = try Self.run(plan: plan, mapping: Self.linearMapping)
        let scale = DisplayScale(pointsPerMillimeterX: 1728 / 344.24470071231616,
                                 pointsPerMillimeterY: 1117 / 222.52391822665348)

        let correspondences = field.correspondences(displayScale: scale, mirrored: false,
                                                    gridColumns: 12, gridRows: 9)
        // Из 12×9 ячеек заполнены только те, что попали в видимую область.
        #expect(correspondences.count > 40, "получено \(correspondences.count) соответствий")
        #expect(correspondences.count <= 12 * 9)

        // Координаты мишени обязаны лежать в пределах физического размера экрана.
        for c in correspondences {
            #expect(c.target.x >= -1 && c.target.x <= 345, "X = \(c.target.x) мм вне экрана")
            #expect(c.target.y >= -1 && c.target.y <= 223, "Y = \(c.target.y) мм вне экрана")
        }
    }

    @Test("Зеркальный режим инвертирует ось X")
    func mirroredCorrespondences() throws {
        let plan = StructuredLightPlan(screenWidth: 3456, screenHeight: 2234, grayStripeWidth: 8)
        let field = try Self.run(plan: plan, mapping: Self.linearMapping)
        let scale = DisplayScale(pointsPerMillimeterX: 5.0197, pointsPerMillimeterY: 5.0197)

        let direct = field.correspondences(displayScale: scale, mirrored: false, gridColumns: 8, gridRows: 6)
        let mirrored = field.correspondences(displayScale: scale, mirrored: true, gridColumns: 8, gridRows: 6)
        #expect(direct.count == mirrored.count)
        for (a, b) in zip(direct, mirrored) {
            near(b.target.x, -a.target.x, 1e-12)
            near(b.target.y, a.target.y, 1e-12)
        }
    }
}

@Suite("Изображение яркости")
struct LuminanceImageTests {

    @Test("Резкость отличает чёткое изображение от размытого")
    func sharpnessDiscriminates() {
        var sharp = LuminanceImage(width: 64, height: 64)
        for y in 0..<64 {
            for x in 0..<64 { sharp[x, y] = (x / 4) % 2 == 0 ? 1 : 0 }
        }

        // Размытие боксовым фильтром 3×3.
        var blurred = LuminanceImage(width: 64, height: 64)
        for y in 1..<63 {
            for x in 1..<63 {
                var sum: Float = 0
                for dy in -1...1 {
                    for dx in -1...1 { sum += sharp[x + dx, y + dy] }
                }
                blurred[x, y] = sum / 9
            }
        }

        #expect(sharp.sharpness() > blurred.sharpness() * 3,
                "резкое \(sharp.sharpness()) против размытого \(blurred.sharpness())")
    }

    @Test("Средняя яркость считается верно")
    func meanBrightness() {
        var image = LuminanceImage(width: 10, height: 10)
        for i in 0..<50 { image.pixels[i] = 1 }
        near(image.mean, 0.5, 1e-9)
    }
}

@Suite("Хранилище калибровок")
struct OpticsStoreTests {

    static func temporaryStore() -> OpticsStore {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("fovea-tests-\(UUID().uuidString)", isDirectory: true)
        return OpticsStore(rootDirectory: directory)
    }

    static func sampleProfile() -> OpticsProfile {
        var intrinsics = CameraIntrinsics(fx: 1180, fy: 1176, cx: 872, cy: 670,
                                          imageWidth: 1760, imageHeight: 1328,
                                          provenance: .calibrated, reprojectionRMS: 0.21)
        intrinsics.distortion = SIMD5(-0.085, 0.021, 0.0006, -0.0004, -0.004)
        return OpticsProfile(cameraUniqueID: "6C707041-05AC-0010-0005-000000000001",
                             cameraName: "MacBook Pro Camera",
                             calibratedWidth: 1760, calibratedHeight: 1328,
                             intrinsics: intrinsics,
                             reprojectionRMS: 0.21, maximumError: 0.83,
                             viewCount: 12, appVersion: "0.1.0")
    }

    @Test("Профиль оптики переживает запись и чтение")
    func opticsRoundTrip() throws {
        let store = Self.temporaryStore()
        defer { try? FileManager.default.removeItem(at: store.rootDirectory) }

        let profile = Self.sampleProfile()
        try store.save(profile)
        let loaded = try #require(try store.loadOptics(cameraUniqueID: profile.cameraUniqueID))

        near(loaded.intrinsics.fx, profile.intrinsics.fx, 1e-9)
        near(loaded.intrinsics.distortion[0], profile.intrinsics.distortion[0], 1e-12)
        near(loaded.reprojectionRMS, 0.21, 1e-12)
        #expect(loaded.intrinsics.provenance == .calibrated)
        #expect(loaded.viewCount == 12)
    }

    @Test("Отсутствующий профиль возвращает nil, а не ошибку")
    func missingProfile() throws {
        let store = Self.temporaryStore()
        #expect(try store.loadOptics(cameraUniqueID: "нет-такой") == nil)
    }

    /// Интринсики привязаны к разрешению. Смена формата без пересчёта — ошибка,
    /// которая проявляется как систематическое масштабирование всей метрики.
    @Test("Интринсики пересчитываются под другой формат того же кропа")
    func rescalesForFormat() throws {
        let profile = Self.sampleProfile()
        let half = try #require(profile.intrinsics(forWidth: 880, height: 664))
        near(half.fx, profile.intrinsics.fx / 2, 1e-9)
        near(half.cx, profile.intrinsics.cx / 2, 1e-9)

        // Другое соотношение сторон означает другой кроп сенсора — пересчёт запрещён.
        #expect(profile.intrinsics(forWidth: 1920, height: 1080) == nil)
    }

    @Test("Геометрия экрана переживает запись и чтение")
    func screenGeometryRoundTrip() throws {
        let store = Self.temporaryStore()
        defer { try? FileManager.default.removeItem(at: store.rootDirectory) }

        let extrinsics = ScreenExtrinsics.laptopPrior(screenWidth: Millimeters(344.24),
                                                      verticalOffset: Millimeters(8),
                                                      lidAngle: Degrees(11))
        let key = OpticsStore.displayKey(name: "Built-in Retina Display",
                                         widthMillimeters: 344.24, heightMillimeters: 222.52)
        let profile = ScreenGeometryProfile(cameraUniqueID: "cam-1", displayKey: key,
                                            extrinsics: extrinsics,
                                            physicalWidthMillimeters: 344.24,
                                            physicalHeightMillimeters: 222.52)
        try store.save(profile)

        let loaded = try #require(try store.loadScreenGeometry(cameraUniqueID: "cam-1", displayKey: key))
        near(loaded.extrinsics.translation.x, extrinsics.translation.x, 1e-9)
        near(loaded.extrinsics.rotation[1][1], extrinsics.rotation[1][1], 1e-12)
        #expect(loaded.extrinsics.provenance == .devicePrior)
    }

    @Test("Файл будущей версии схемы отвергается с понятной ошибкой")
    func rejectsFutureSchema() throws {
        let store = Self.temporaryStore()
        defer { try? FileManager.default.removeItem(at: store.rootDirectory) }

        var profile = Self.sampleProfile()
        profile.schemaVersion = OpticsProfile.currentSchemaVersion + 1
        try store.save(profile)

        #expect(throws: OpticsStore.StoreError.self) {
            try store.loadOptics(cameraUniqueID: profile.cameraUniqueID)
        }
    }
}
