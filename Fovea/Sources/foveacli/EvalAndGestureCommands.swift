import Foundation
import FoveaCore
import FoveaGeometry
import FoveaControl
import FoveaTestKit
import FoveaEngine

// MARK: - Command 4: eval

enum EvalCommand {
    static func run(options: Options) {
        let reportPath = options.string("report") ?? "reports/evaluation_report.html"
        let landmarkNoise = options.double("landmark-noise") ?? 0.55
        let gazeNoise = options.double("gaze-noise") ?? 0.35
        let poseBias = options.double("pose-bias") ?? 1.2

        Report.section("Количественная оценка Fovea 3D (foveacli eval)")
        Report.row("Шум лендмарков", String(format: "%.2f px", landmarkNoise))
        Report.row("Шум GazeNet", String(format: "%.2f°", gazeNoise))
        Report.row("Позозависимый сдвиг модели", String(format: "%.2f°", poseBias))
        Report.row("HTML-отчёт", reportPath)
        print("\n  Выполняются Protocol 3.1 (5×5), Protocol 3.2 (4 оси позы), 2D Baseline и 1-часовой стресс-тест жестов…")

        let timer = StageTimer()
        let summary = EvaluationHarness.runFullSyntheticEvaluation(
            landmarkNoisePx: landmarkNoise,
            gazeNoiseDeg: gazeNoise,
            poseModelBiasDeg: poseBias
        )
        let elapsedSec = timer.elapsed.value

        let t1Pass = summary.gridMedianDeg <= 1.0
        let yawShiftPass = summary.yawBiasShiftDeg <= 0.6
        let zeroCalPass = summary.zeroCalMedianDeg <= 3.0
        let gestureFPPass = summary.gestureFalsePositivesPerHour <= 0.0001
        let gestureRecallPass = summary.gestureRecall >= 0.98
        let allPass = t1Pass && yawShiftPass && zeroCalPass && gestureFPPass && gestureRecallPass

        Report.section("Сводка KPI (Protocol 3.1 + Protocol 3.2 + Жесты)")
        print("  \("Метрика KPI".padded(to: 32)) \("Значение".padded(to: 18)) \("Цель".padded(to: 14)) Статус")
        print("  " + String(repeating: "─", count: 74))

        func kpiRow(_ label: String, value: String, target: String, pass: Bool) {
            print("  \(label.padded(to: 32)) \(value.padded(to: 18)) \(target.padded(to: 14)) \(CLIStats.badge(pass))")
        }

        kpiRow("T1 • 5×5 Grid (медиана)",
               value: String(format: "%.2f° (P95 %.2f°)", summary.gridMedianDeg, summary.gridP95Deg),
               target: "≤ 1.00°",
               pass: t1Pass)
        kpiRow("Yaw Shift (−30°..+30°)",
               value: String(format: "%.2f°", summary.yawBiasShiftDeg),
               target: "≤ 0.60°",
               pass: yawShiftPass)
        kpiRow("Zero-Calibration (авто)",
               value: String(format: "%.2f°", summary.zeroCalMedianDeg),
               target: "≤ 3.00°",
               pass: zeroCalPass)
        kpiRow("Gesture FP (1 ч стресса)",
               value: String(format: "%.2f /hr", summary.gestureFalsePositivesPerHour),
               target: "== 0.00/hr",
               pass: gestureFPPass)
        kpiRow("Gesture Recall (осознанные)",
               value: String(format: "%.1f%%", summary.gestureRecall * 100.0),
               target: "≥ 98.0%",
               pass: gestureRecallPass)

        print("  " + String(repeating: "─", count: 74))
        Report.row("Общий вердикт KPI", CLIStats.badge(allPass, passText: "ALL PASS", failText: "CHECK"),
                   status: allPass ? .ok : .fail)

        Report.section("Детализация протоколов")
        Report.row("Protocol 3.1 (5×5)",
                   String(format: "медиана %.2f° (%.1f mm / %.0f pt), P95 %.2f°, фиксация SD %.2f°",
                          summary.gridMedianDeg, summary.gridMedianMM, summary.gridMedianPt,
                          summary.gridP95Deg, summary.gridPrecisionSDDeg))
        Report.row("Protocol 3.2 (4 оси позы)",
                   String(format: "медиана %.2f°, P95 %.2f°", summary.poseMedianDeg, summary.poseP95Deg))
        Report.row("  Сдвиг по Yaw (−30°..+30°)", String(format: "%.2f°", summary.yawBiasShiftDeg),
                   status: summary.yawBiasShiftDeg <= 0.6 ? .ok : .fail)
        Report.row("  Сдвиг по Pitch (−20°..+20°)", String(format: "%.2f°", summary.pitchBiasShiftDeg),
                   status: summary.pitchBiasShiftDeg <= 0.6 ? .ok : .warn)
        Report.row("  Сдвиг по сдвигу (±15 см)", String(format: "%.2f°", summary.translationBiasShiftDeg),
                   status: summary.translationBiasShiftDeg <= 0.6 ? .ok : .warn)
        Report.row("  Сдвиг по дистанции (40–80см)", String(format: "%.2f°", summary.distanceBiasShiftDeg),
                   status: summary.distanceBiasShiftDeg <= 0.6 ? .ok : .warn)

        let gainFactor = summary.calibratedMedianDeg > 1e-4
            ? summary.baseline2DMedianDeg / summary.calibratedMedianDeg
            : 1.0
        Report.section("Сравнение: Fovea 3D vs Zero-Cal vs 2D WebGazer Baseline")
        print("  \("Метод".padded(to: 34)) \("Медиана (поза)".padded(to: 16)) \("Yaw Shift".padded(to: 14))")
        print("  " + String(repeating: "─", count: 66))
        print("  \("Fovea 3D (Calibrated Layer A+B)".padded(to: 34)) \(String(format: "%.2f°", summary.calibratedMedianDeg).padded(to: 16)) \(String(format: "%.2f°", summary.yawBiasShiftDeg).padded(to: 14))")
        print("  \("Fovea 3D (Zero-Calibration Prior)".padded(to: 34)) \(String(format: "%.2f°", summary.zeroCalMedianDeg).padded(to: 16)) \("—".padded(to: 14))")
        print("  \("2D WebGazer Polynomial Baseline".padded(to: 34)) \(String(format: "%.2f°", summary.baseline2DMedianDeg).padded(to: 16)) \(String(format: "%.2f°", summary.baseline2DYawShiftDeg).padded(to: 14))")
        Report.note(String(format: "Выигрыш Fovea 3D над 2D-бейзлайном при свободных движениях головы: %.1f×", gainFactor))

        // Запись интерактивного HTML/SVG отчёта
        let hwModel = DeviceOpticsCatalog.currentHardwareModel() ?? "unknown"
        let benchMeta = """
        Host: \(ProcessInfo.processInfo.hostName) (\(hwModel))
        macOS: \(ProcessInfo.processInfo.operatingSystemVersionString)
        Noise Config: landmarkNoisePx=\(String(format: "%.2f", landmarkNoise)), gazeNoiseDeg=\(String(format: "%.2f", gazeNoise)), poseModelBiasDeg=\(String(format: "%.2f", poseBias))
        Evaluation Wall Time: \(String(format: "%.2f", elapsedSec)) s
        """
        let html = EvaluationHarness.generateHTMLReport(summary, benchmarkInfo: benchMeta)
        let reportURL = URL(fileURLWithPath: reportPath)
        do {
            let parentDir = reportURL.deletingLastPathComponent()
            try FileManager.default.createDirectory(at: parentDir, withIntermediateDirectories: true)
            try Data(html.utf8).write(to: reportURL, options: .atomic)
            Report.row("HTML/SVG отчёт сохранён", reportURL.path, status: .ok)
        } catch {
            CLIStats.fail("Не удалось сохранить HTML-отчёт в \(reportURL.path): \(error)")
            exit(1)
        }
        Report.row("Время выполнения eval", String(format: "%.2f s", elapsedSec))
        print("")
    }
}

// MARK: - Command 5: gestures-sim

enum GesturesSimCommand {
    static func run(options: Options) {
        let minutes = max(0.1, options.double("minutes") ?? 60.0)
        let fps = max(10.0, options.double("fps") ?? 30.0)
        let mode = parseMode(options.string("mode"))
        let strictness = parseStrictness(options.string("strictness"))

        Report.section("Стресс-симуляция жестов (foveacli gestures-sim)")
        Report.row("Длительность", String(format: "%.1f мин (%.0f с)", minutes, minutes * 60.0))
        Report.row("Частота кадров", String(format: "%.0f FPS", fps))
        Report.row("Режим жестов", mode.rawValue)
        Report.row("Строгость защиты", strictness.rawValue)

        let simulator = GestureStressSimulator()
        let timer = StageTimer()
        let fpReport = simulator.runFalsePositiveStressTest(
            durationSeconds: minutes * 60.0,
            fps: fps,
            mode: mode,
            strictness: strictness
        )
        let recallResult = simulator.runIntentionalRecallTest(fps: 60.0)
        let elapsedSec = timer.elapsed.value

        let recallFraction = recallResult.injected > 0
            ? Double(recallResult.detected) / Double(recallResult.injected)
            : 1.0
        let fpPass = fpReport.falsePositiveCount == 0
        let recallPass = recallFraction >= 0.98

        Report.section("Стресс-тест ложных срабатываний")
        Report.row("Симулировано кадров", "\(fpReport.frameCount)")
        Report.row("Естественных морганий", "\(fpReport.naturalBlinkCount)")
        Report.row("Эпизодов разговора/зевоты", "\(fpReport.talkingEpisodes)")
        Report.row("Эпизодов улыбки/смеха", "\(fpReport.smilingEpisodes)")
        Report.row("Поворотов головы", "\(fpReport.headTurnEpisodes)")
        Report.row("Ложных срабатываний", "\(fpReport.falsePositiveCount)",
                   status: fpPass ? .ok : .fail)
        Report.row("Ложных срабатываний / час",
                   String(format: "%.2f /hr  %@", fpReport.falsePositivesPerHour, CLIStats.badge(fpPass)),
                   status: fpPass ? .ok : .fail)

        if !fpReport.falseEvents.isEmpty {
            Report.note("Обнаруженные ложные события (первые 10):")
            for ev in fpReport.falseEvents.prefix(10) {
                print(String(format: "      t=%.2fs  kind=%@  action=%@",
                             ev.timestamp.value, ev.kind.rawValue, describeAction(ev.action)))
            }
        }

        Report.section("Тест полноты осознанных жестов (Standard + Music Mode)")
        Report.row("Впрыснуто осознанных жестов", "\(recallResult.injected)")
        Report.row("Распознано", "\(recallResult.detected) / \(recallResult.injected)")
        Report.row("Полнота (Recall)",
                   String(format: "%.1f%%  %@", recallFraction * 100.0, CLIStats.badge(recallPass)),
                   status: recallPass ? .ok : .fail)
        let actionsList = recallResult.firedActions.map(describeAction).joined(separator: " → ")
        Report.row("Сработавшие действия", actionsList.isEmpty ? "нет" : actionsList)

        Report.section("Итог")
        let allPass = fpPass && recallPass
        Report.row("Вердикт безопасности жестов",
                   "\(CLIStats.badge(allPass, passText: "PASS", failText: "FAIL"))  (время симуляции \(String(format: "%.2f", elapsedSec)) s)",
                   status: allPass ? .ok : .fail)
        print("")
    }

    private static func parseMode(_ raw: String?) -> GestureMode {
        guard let raw else { return .standard }
        switch raw.lowercased().trimmingCharacters(in: .whitespacesAndNewlines) {
        case "standard": return .standard
        case "music": return .music
        case "accessibility": return .accessibility
        case "off": return .off
        default:
            CLIStats.fail("Неизвестный режим '\(raw)'. Допустимые значения: standard, music, accessibility, off.")
            exit(2)
        }
    }

    private static func parseStrictness(_ raw: String?) -> FalsePositiveStrictness {
        guard let raw else { return .strict }
        switch raw.lowercased().trimmingCharacters(in: .whitespacesAndNewlines) {
        case "strict": return .strict
        case "balanced": return .balanced
        case "armedonly", "armed-only", "armed_only": return .armedOnly
        default:
            CLIStats.fail("Неизвестная строгость '\(raw)'. Допустимые значения: strict, balanced, armedOnly.")
            exit(2)
        }
    }

    private static func describeAction(_ action: GestureAction) -> String {
        switch action {
        case .none: return "none"
        case .leftClick: return "leftClick"
        case .rightClick: return "rightClick"
        case .doubleClick: return "doubleClick"
        case .togglePrecisionZoom: return "togglePrecisionZoom"
        case .mediaPlayPause: return "mediaPlayPause"
        case .mediaNextTrack: return "mediaNextTrack"
        case .mediaPreviousTrack: return "mediaPreviousTrack"
        case .mediaVolumeUp: return "mediaVolumeUp"
        case .mediaVolumeDown: return "mediaVolumeDown"
        case .toggleMusicMode: return "toggleMusicMode"
        case .toggleArmWindow: return "toggleArmWindow"
        case .scrollUp: return "scrollUp"
        case .scrollDown: return "scrollDown"
        case .missionControl: return "missionControl"
        case .escape: return "escape"
        case .customShortcut(let code, _): return "shortcut(\(code))"
        }
    }
}
