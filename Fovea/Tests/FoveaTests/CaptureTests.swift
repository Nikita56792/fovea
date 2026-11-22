import Testing
import Foundation
import FoveaCore
@testable import FoveaCapture

@Suite("Выбор формата камеры")
struct FormatSelectionTests {

    /// Форматы встроенной камеры MacBook Pro `Mac16,5`, полученные перечислением
    /// (docs/HARDWARE_FINDINGS.md §2). Фикстура позволяет проверять логику выбора
    /// без камеры и детерминированно.
    static func builtInFormats() -> [CameraFormatInfo] {
        [(640, 480), (1280, 720), (1760, 1328), (1328, 1760),
         (1552, 1552), (1920, 1080), (1080, 1920)].map { (w, h) in
            CameraFormatInfo(width: w, height: h,
                             minFrameRate: 15, maxFrameRate: 30,
                             pixelFormat: "420v", supportsCenterStage: true)
        }
    }

    @Test("На встроенной камере выбирается 1760×1328")
    func picksNativeFormat() throws {
        let best = try #require(FormatSelector().best(from: Self.builtInFormats()))
        #expect(best.width == 1760 && best.height == 1328, "выбрано \(best.summary)")
    }

    @Test("Портретные форматы отвергаются")
    func rejectsPortrait() {
        let selector = FormatSelector()
        for format in Self.builtInFormats() where format.height > format.width {
            #expect(selector.score(format) < 0, "\(format.summary) не должен подходить")
        }
    }

    /// 16:9 получен кропом сенсора по вертикали, квадрат — по горизонтали. Оба теряют
    /// поле зрения, поэтому проигрывают 4:3 несмотря на сопоставимое число пикселей (ADR-004).
    @Test("4:3 выигрывает у 16:9 и у квадрата")
    func prefersNativeAspect() throws {
        let selector = FormatSelector()
        let formats = Self.builtInFormats()
        let native = try #require(formats.first { $0.width == 1760 })
        let wide = try #require(formats.first { $0.width == 1920 })
        let square = try #require(formats.first { $0.width == 1552 })

        #expect(selector.score(native) > selector.score(wide), "1760×1328 должен обходить 1920×1080")
        #expect(selector.score(native) > selector.score(square), "1760×1328 должен обходить 1552×1552")
        #expect(square.pixelCount > native.pixelCount, "и это несмотря на больший счёт пикселей")
    }

    @Test("Формат ниже минимальной частоты отвергается")
    func rejectsSlowFormats() {
        #expect(FormatSelector(minimumFrameRate: 60).best(from: Self.builtInFormats()) == nil)
    }

    @Test("Ранжирование упорядочено по убыванию")
    func rankingOrdered() {
        let ranked = FormatSelector().ranked(Self.builtInFormats())
        for i in 1..<ranked.count {
            #expect(ranked[i - 1].score >= ranked[i].score, "порядок нарушен на позиции \(i)")
        }
    }
}

@Suite("Видеоэффекты")
struct VideoEffectsTests {

    @Test("Чистой считается камера без единого активного эффекта")
    func cleanCamera() {
        let clean = VideoEffectsState(centerStageSupported: true, centerStageEnabled: false,
                                      portraitEffectActive: false, studioLightActive: false,
                                      reactionEffectsEnabled: false,
                                      backgroundReplacementActive: false)
        #expect(clean.isGeometricallyClean)
        #expect(clean.userMustDisable.isEmpty)
        #expect(!clean.needsCenterStageSuppression)
    }

    @Test("Center Stage требует подавления, но не участия пользователя")
    func centerStage() {
        let state = VideoEffectsState(centerStageSupported: true, centerStageEnabled: true,
                                      portraitEffectActive: false, studioLightActive: false,
                                      reactionEffectsEnabled: false,
                                      backgroundReplacementActive: false)
        #expect(!state.isGeometricallyClean)
        #expect(state.needsCenterStageSuppression)
        #expect(state.userMustDisable.isEmpty, "его мы гасим сами")
    }

    @Test("Portrait, Studio Light и Reactions требуют участия пользователя")
    func userControlledEffects() {
        let state = VideoEffectsState(centerStageSupported: true, centerStageEnabled: false,
                                      portraitEffectActive: true, studioLightActive: true,
                                      reactionEffectsEnabled: true,
                                      backgroundReplacementActive: false)
        #expect(!state.isGeometricallyClean)
        #expect(state.userMustDisable.count == 3, "перечислено: \(state.userMustDisable)")
    }
}
