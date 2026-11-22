import Foundation
import AppKit
import FoveaCore
import FoveaGeometry
import FoveaCapture
import FoveaCalibration

/// Команда `foveacli calibrate-optics` — калибровка интринсик камеры
/// структурированным светом через зеркало (docs/CALIBRATION.md, ADR-012).
@MainActor
enum CalibrateOptics {

    static func run(options: Options) async {
        let stripeWidth = Int(options.double("stripe") ?? 8)
        let targetViews = Int(options.double("views") ?? Double(IntrinsicCalibration.recommendedViews))
        let framesPerPattern = Int(options.double("frames") ?? 3)
        // 0.04 с — только на то, чтобы оконный сервер забрал кадр. Физическая
        // задержка экрана учитывается отдельно, поправкой к порогу отбора кадров,
        // а не паузой: пауза продлевала бы серию, ничего не улучшая.
        let settle = Seconds(options.double("settle") ?? 0.04)
        let dryRun = options.flag("dry-run")

        guard let screen = NSScreen.main else {
            fail("Не найден основной дисплей"); return
        }
        guard let displayGeometry = DisplayGeometry.current().first(where: { $0.isMain }) else {
            fail("Не удалось получить геометрию дисплея"); return
        }

        let presenter = PatternPresenter(screen: screen)
        let plan = StructuredLightPlan(screenWidth: presenter.pixelWidth,
                                       screenHeight: presenter.pixelHeight,
                                       grayStripeWidth: stripeWidth)

        var sessionConfiguration = StructuredLightCaptureSession.Configuration()
        sessionConfiguration.framesPerPattern = framesPerPattern
        sessionConfiguration.settleDuration = settle
        let seriesDuration = sessionConfiguration.duration(patternCount: plan.patternCount,
                                                           cameraFrameRate: Hertz(30))

        Report.section("Калибровка оптики")
        Report.row("Дисплей", "\(displayGeometry.name) — \(presenter.pixelWidth)×\(presenter.pixelHeight) px")
        Report.row("Ширина полосы", "\(plan.grayStripeWidth) px, период фазы \(plan.phasePeriod) px")
        Report.row("Паттернов", "\(plan.patternCount)")
        Report.row("Одна серия", String(format: "%.1f с", seriesDuration.value))
        Report.row("Ракурсов нужно", "\(targetViews) (минимум \(IntrinsicCalibration.minimumViews))")

        if dryRun {
            Report.note("Пробный прогон: показ паттернов и захват не выполняются.")
            previewPatterns(plan: plan, presenter: presenter)
            return
        }

        printInstructions()

        guard await CaptureController.requestAccess() else {
            fail("Доступ к камере запрещён"); return
        }
        let controller: CaptureController
        do {
            controller = try CaptureController()
        } catch {
            fail("\(error)"); return
        }

        let effects = controller.effects
        if !effects.userMustDisable.isEmpty {
            Report.row("Видеоэффекты", effects.userMustDisable.joined(separator: ", "), status: .fail)
            Report.note("Эти эффекты меняют содержимое кадра, и калибровка на них даст неверный результат.")
            Report.note("Открываю Control Center — выключите их и запустите команду заново.")
            VideoEffects.showSystemVideoEffectsUI()
            return
        }

        let collector = FrameCollector(capacity: 16)
        do {
            try controller.start { frame in
                collector.ingest(frame)
                controller.markProcessingFinished()
            }
        } catch {
            fail("\(error)"); return
        }
        defer { controller.stop(); collector.stop() }

        // Ждём прогрева камеры: первые кадры идут с несошедшейся автоэкспозицией.
        Report.note("Прогрев камеры…")
        pump(seconds: 2.0)

        let width = controller.selectedFormat.width
        let height = controller.selectedFormat.height
        let session = StructuredLightCaptureSession(plan: plan, configuration: sessionConfiguration)

        var coverage = CalibrationCoverage()
        coverage.targetCount = targetViews

        // Окно с паттернами открывается только на время серии: между сериями оно
        // перекрывало бы терминал, и подсказки были бы не видны.
        defer { presenter.close() }

        while !coverage.isComplete {
            let index = coverage.samples.count + 1
            print("\n\u{001B}[1mРакурс \(index) из \(targetViews)\u{001B}[0m")
            print("  Наклоните зеркало в новое положение и держите неподвижно.")
            print("  Enter — начать серию (~\(Int(seriesDuration.value.rounded())) с), q — закончить сбор.")

            guard let line = readLine() else { break }
            if line.lowercased().hasPrefix("q") { break }

            presenter.open()
            // Белый экран перед серией: автоэкспозиция камеры успевает подстроиться
            // под яркость отражения, иначе первые паттерны придут пересветлёнными.
            presenter.show(.uniform(level: 1), plan: plan)
            pump(seconds: 0.8)

            do {
                let field = try session.capture(
                    width: width, height: height,
                    present: { patternIndex, pattern in
                        presenter.show(pattern, plan: plan)
                        let shownAt = Seconds(monotonicSeconds())
                        // Ждём отклик матрицы экрана и конвейер камеры.
                        pump(seconds: settle.value)
                        if patternIndex % 8 == 0 {
                            printProgress(patternIndex + 1, plan.patternCount)
                        }
                        return shownAt
                    },
                    source: collector)

                presenter.close()
                printProgress(plan.patternCount, plan.patternCount)
                print("")

                Report.row("Декодировано", String(format: "%.1f%% кадра", field.validFraction * 100),
                           status: field.validFraction > 0.15 ? .ok : .warn)

                let correspondences = field.correspondences(
                    displayScale: displayGeometry.scale,
                    mirrored: true,
                    backingScaleFactor: displayGeometry.backingScaleFactor,
                    gridColumns: 24, gridRows: 18)

                let view = CalibrationView(correspondences: correspondences)
                if let rejection = coverage.add(view: view, imageWidth: width, imageHeight: height) {
                    Report.row("Ракурс отклонён", "\(rejection)", status: .warn)
                } else {
                    let sample = coverage.samples.last!
                    Report.row("Принят", String(format: "%d точек, наклон %.1f°, покрытие %.0f%%",
                                                correspondences.count, sample.tiltDegrees,
                                                sample.coverageFraction * 100), status: .ok)
                }
            } catch {
                presenter.close()
                print("")
                Report.row("Ошибка серии", "\(error)", status: .fail)
                Report.note("Серия не засчитана. Проверьте, что в зеркале видно отражение экрана.")
            }
        }

        presenter.close()

        guard coverage.isSufficient else {
            fail("Собрано лишь \(coverage.samples.count) ракурсов, нужно минимум \(IntrinsicCalibration.minimumViews)")
            return
        }

        Report.section("Оценка параметров")
        Report.row("Ракурсов", "\(coverage.samples.count)")
        Report.row("Разнообразие наклонов", String(format: "%.0f%%", coverage.tiltDiversity * 100),
                   status: coverage.tiltDiversity > 0.5 ? .ok : .warn)
        if coverage.tiltDiversity <= 0.5 {
            Report.note("Наклоны собраны в одном направлении — оценка будет менее устойчивой.")
        }

        do {
            let result = try IntrinsicCalibration.calibrate(views: coverage.views,
                                                            imageWidth: width, imageHeight: height)
            report(result: result, width: width, height: height)

            let profile = OpticsProfile(cameraUniqueID: controller.deviceInfo.uniqueID,
                                        cameraName: controller.deviceInfo.localizedName,
                                        calibratedWidth: width, calibratedHeight: height,
                                        intrinsics: result.intrinsics,
                                        reprojectionRMS: result.reprojectionRMS,
                                        maximumError: result.maximumError,
                                        viewCount: coverage.samples.count,
                                        appVersion: foveaVersion)
            let store = OpticsStore()
            try store.save(profile)
            Report.row("Сохранено", store.opticsURL(cameraUniqueID: profile.cameraUniqueID).path,
                       status: .ok)
        } catch {
            fail("\(error)")
        }
    }

    // MARK: - Вывод

    private static func report(result: IntrinsicCalibrationResult, width: Int, height: Int) {
        let k = result.intrinsics
        Report.row("RMS репроекции", String(format: "%.3f px", result.reprojectionRMS),
                   status: result.reprojectionRMS < 0.35 ? .ok : .warn)
        Report.row("Максимальная ошибка", String(format: "%.3f px", result.maximumError),
                   status: result.maximumError < 2 ? .ok : .warn)
        Report.row("fx, fy", String(format: "%.2f, %.2f", k.fx, k.fy))
        Report.row("cx, cy", String(format: "%.2f, %.2f", k.cx, k.cy))
        Report.row("Смещение центра", String(format: "%.1f, %.1f px от геометрического",
                                             k.cx - Double(width) / 2, k.cy - Double(height) / 2))
        Report.row("Поле зрения", String(format: "%.1f° × %.1f°",
                                         k.horizontalFieldOfView.value, k.verticalFieldOfView.value))
        Report.row("Дисторсия k1, k2", String(format: "%.5f, %.5f", k.distortion[0], k.distortion[1]))
        Report.row("Дисторсия p1, p2", String(format: "%.6f, %.6f", k.distortion[2], k.distortion[3]))

        let worst = result.perViewRMS.enumerated().max { $0.element < $1.element }
        if let worst, worst.element > result.reprojectionRMS * 2 {
            Report.note(String(format: "Ракурс №%d выбивается (RMS %.3f px) — возможно, дрогнуло зеркало.",
                               worst.offset + 1, worst.element))
        }

        // Цена ошибки фокусного расстояния в терминах задачи: она напрямую
        // переносится в оценку дистанции по радужке, а та — в точку взгляда.
        if let rms = k.reprojectionRMS {
            let relative = rms / k.fx
            Report.note(String(format: "Относительная неопределённость масштаба ≈ %.3f%% — "
                               + "это %.1f мм ошибки дистанции на 550 мм.",
                               relative * 100, relative * 550))
        }

        Report.row("Вердикт", result.isAcceptable ? "калибровка принята" : "требуется пересбор",
                   status: result.isAcceptable ? .ok : .fail)
    }

    private static func printInstructions() {
        print("""

        \u{001B}[1mКак это работает\u{001B}[0m
          Экран показывает последовательность полос, камера снимает их отражение
          в зеркале. Так экран становится калибровочной мишенью с точно известной
          геометрией — печатать ничего не нужно.

        \u{001B}[1mЧто нужно\u{001B}[0m
          • Обычное зеркало (лучше без рамки, размером хотя бы с ладонь)
          • Затемнённая комната: экран как источник света слабый
          • Держать зеркало неподвижно во время каждой серии

        \u{001B}[1mКак держать\u{001B}[0m
          Держите зеркало перед камерой так, чтобы в нём отражался экран,
          и камера видела это отражение. На каждом ракурсе меняйте наклон —
          именно разнообразие наклонов делает оценку устойчивой.

        """)
    }

    private static func previewPatterns(plan: StructuredLightPlan, presenter: PatternPresenter) {
        print("\nПоследовательность паттернов:")
        for (index, pattern) in plan.patterns.enumerated() {
            let description: String
            switch pattern {
            case .uniform(let level): description = "равномерный \(level > 0.5 ? "белый" : "чёрный")"
            case .grayCode(let axis, let bit, let inverted):
                description = "код Грея \(axis == .horizontal ? "X" : "Y") разряд \(bit)"
                            + (inverted ? " (инверсный)" : "")
            case .phaseShift(let axis, let step):
                description = "фаза \(axis == .horizontal ? "X" : "Y") шаг \(step)"
            }
            print(String(format: "  %2d  %@", index, description))
        }
    }

    private static func printProgress(_ current: Int, _ total: Int) {
        let width = 32
        let filled = Int(Double(width) * Double(current) / Double(total))
        let bar = String(repeating: "█", count: filled) + String(repeating: "░", count: width - filled)
        print("\r  \(bar) \(current)/\(total)", terminator: "")
        fflush(stdout)
    }

    private static func fail(_ message: String) {
        FileHandle.standardError.write("\u{001B}[31m\(message)\u{001B}[0m\n".data(using: .utf8)!)
    }

    /// Прокачивает run loop, чтобы окно с паттерном успело отрисоваться.
    ///
    /// CLI без `NSApplication.run()` не обслуживает оконный сервер сам, а нам нужен
    /// императивный поток управления последовательностью — поэтому цикл прокачивается
    /// вручную вместо перехода на событийную модель.
    private static func pump(seconds: Double) {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            RunLoop.current.run(mode: .default, before: deadline)
        }
    }
}

let foveaVersion = "0.1.0"
