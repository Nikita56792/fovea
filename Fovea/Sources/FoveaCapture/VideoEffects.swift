import Foundation
import AVFoundation
import FoveaCore

/// Состояние системных видеоэффектов macOS.
///
/// Почему это не косметика: все эти эффекты **меняют геометрию кадра или его содержимое**.
/// Center Stage динамически кропает и панорамирует изображение, из-за чего эффективные
/// интринсики и положение оптической оси плывут от кадра к кадру — метрическая геометрия
/// становится неверной. Portrait размывает фон и правит края лица. Studio Light меняет
/// освещение лица нелинейно. Reactions рисуют поверх кадра.
///
/// Ни один из них не совместим с точным трекингом. Часть мы можем выключить сами,
/// часть — только попросить пользователя (docs/HARDWARE_FINDINGS.md §5).
public struct VideoEffectsState: Sendable, Equatable {
    public var centerStageSupported: Bool
    public var centerStageEnabled: Bool
    public var portraitEffectActive: Bool
    public var studioLightActive: Bool
    public var reactionEffectsEnabled: Bool
    public var backgroundReplacementActive: Bool

    public init(centerStageSupported: Bool, centerStageEnabled: Bool,
                portraitEffectActive: Bool, studioLightActive: Bool,
                reactionEffectsEnabled: Bool, backgroundReplacementActive: Bool) {
        self.centerStageSupported = centerStageSupported
        self.centerStageEnabled = centerStageEnabled
        self.portraitEffectActive = portraitEffectActive
        self.studioLightActive = studioLightActive
        self.reactionEffectsEnabled = reactionEffectsEnabled
        self.backgroundReplacementActive = backgroundReplacementActive
    }

    /// Эффекты, которые мы обязаны погасить сами.
    public var needsCenterStageSuppression: Bool { centerStageSupported && centerStageEnabled }

    /// Эффекты, которые может выключить только пользователь через Control Center.
    public var userMustDisable: [String] {
        var list: [String] = []
        if portraitEffectActive { list.append("Portrait") }
        if studioLightActive { list.append("Studio Light") }
        if reactionEffectsEnabled { list.append("Reactions") }
        if backgroundReplacementActive { list.append("Background Replacement") }
        return list
    }

    /// Пригодна ли камера для точного трекинга прямо сейчас.
    public var isGeometricallyClean: Bool {
        !centerStageEnabled && userMustDisable.isEmpty
    }
}

/// Чтение и подавление видеоэффектов.
public enum VideoEffects {
    public static func state(of device: AVCaptureDevice) -> VideoEffectsState {
        var reactions = false
        var backgroundReplacement = false
        if #available(macOS 14.0, *) {
            reactions = AVCaptureDevice.reactionEffectsEnabled
        }
        if #available(macOS 15.0, *) {
            backgroundReplacement = device.isBackgroundReplacementActive
        }
        return VideoEffectsState(
            centerStageSupported: device.activeFormat.isCenterStageSupported,
            centerStageEnabled: AVCaptureDevice.isCenterStageEnabled,
            portraitEffectActive: device.isPortraitEffectActive,
            studioLightActive: device.isStudioLightActive,
            reactionEffectsEnabled: reactions,
            backgroundReplacementActive: backgroundReplacement)
    }

    /// Ошибка подавления Center Stage.
    public enum SuppressionError: Error, CustomStringConvertible {
        /// Пользователь оставил управление за собой; программно менять нельзя —
        /// попытка присвоения бросает исключение Objective-C, которое Swift не ловит.
        case userControlled

        public var description: String {
            switch self {
            case .userControlled:
                return "Center Stage находится под управлением пользователя. "
                     + "Приложение не может выключить его программно — нужно "
                     + "перевести управление в режим приложения или выключить вручную."
            }
        }
    }

    /// Выключает Center Stage, забирая управление приложению.
    ///
    /// В режиме `.user` присвоение `isCenterStageEnabled` бросает `NSException`, которую
    /// Swift не перехватывает, — поэтому сначала переключаем режим управления и только
    /// затем трогаем состояние.
    public static func suppressCenterStage() throws {
        guard AVCaptureDevice.isCenterStageEnabled else { return }
        AVCaptureDevice.centerStageControlMode = .app
        guard AVCaptureDevice.centerStageControlMode == .app else {
            throw SuppressionError.userControlled
        }
        AVCaptureDevice.isCenterStageEnabled = false
    }

    /// Открывает Control Center на разделе видеоэффектов, чтобы пользователь выключил то,
    /// что приложению недоступно.
    @MainActor
    public static func showSystemVideoEffectsUI() {
        AVCaptureDevice.showSystemUserInterface(.videoEffects)
    }
}
