import Foundation
import AVFoundation
import AppKit
import ApplicationServices
import FoveaCore
import FoveaGeometry
import FoveaCapture
import FoveaVision
import FoveaCalibration
import FoveaControl
import FoveaTestKit
import FoveaEngine

// Разбор аргументов сделан вручную намеренно: у рантайма нет сторонних зависимостей,
// сборка не требует сети (docs/SETUP.md).

let arguments = Array(CommandLine.arguments.dropFirst())
let command = arguments.first ?? "help"
let options = Options(arguments: Array(arguments.dropFirst()))

switch command {
case "probe":
    runProbe()
case "bench":
    await BenchCommand.run(options: options)
case "video":
    await VideoCommand.run(options: options)
case "eval":
    EvalCommand.run(options: options)
case "gestures-sim":
    GesturesSimCommand.run(options: options)
case "replay":
    ReplayCommand.run(options: options)
case "capture":
    await runCapture(seconds: options.double("seconds") ?? 5)
case "calibrate-optics":
    await CalibrateOptics.run(options: options)
case "help", "--help", "-h":
    printUsage()
default:
    FileHandle.standardError.write("Неизвестная команда: \(command)\n\n".data(using: .utf8)!)
    printUsage()
    exit(2)
}

// MARK: - Справка

func printUsage() {
    print("""
    foveacli — диагностика, бенчмарки и управление трекером Fovea

    КОМАНДЫ
      probe                                Полная диагностика: камера, эффекты, дисплеи,
                                           датчик крышки, автогеометрия, модели Core ML (SHA-256), профили
      bench [--frames N]                   Бенчмарк Core ML + ANE по стадиям и сквозному FPS
            [--model auto|mobileone|unigaze|iris]
            [--image <path>]               Тестовое изображение (по умолчанию portrait_straight.jpg)
      video [--input <path.mp4>]           Полный сквозной прогон FoveaEngine на видеофайле
            [--model auto|mobileone|unigaze|iris]
            [--out <session.fvs>]          Опционально сохранить .fvs сессию
      eval  [--report <path.html>]         Синтетическая оценка Protocol 3.1 + 3.2 + 2D Baseline + Жесты
            [--landmark-noise 0.55]        Шум лендмарков, px (по умолчанию 0.55)
            [--gaze-noise 0.35]            Шум GazeNet, ° (по умолчанию 0.35)
      gestures-sim [--minutes 60]          Стресс-тест ложных срабатываний и полноты жестов
            [--fps 30]
            [--mode standard|music]
            [--strictness strict|balanced|armedOnly]
      replay --session <path.fvs>          Разбор и статистика сохранённой .fvs сессии
      capture [--seconds N]                Замер реального потока кадров камеры (по умолчанию 5 с)
      calibrate-optics                     Калибровка интринсик камеры (экран + зеркало)
            --views N                      Сколько ракурсов собрать (по умолчанию 12)
            --stripe N                     Ширина полосы кода Грея, px (по умолчанию 8)
            --frames N                     Кадров усреднения на паттерн (по умолчанию 3)
            --settle S                     Пауза после смены картинки, с (по умолчанию 0.04)
            --dry-run                      Показать план последовательности без захвата
      help                                 Эта справка

    Документация: docs/README.md
    """)
}

// MARK: - Command 1: probe

private struct RawManifestExtra: Decodable {
    struct Entry: Decodable {
        let slot: String
        let precision: String?
        let sizeBytes: Int?
        let benchMedianMs: Double?
        let benchFps: Double?
    }
    let models: [Entry]
}

@MainActor func runProbe() {
    Report.section("Система")
    Report.row("macOS", ProcessInfo.processInfo.operatingSystemVersionString)
    Report.row("Хост", ProcessInfo.processInfo.hostName)
    let hwModel = DeviceOpticsCatalog.currentHardwareModel()
    let hwProfile = DeviceOpticsCatalog.currentProfile()
    if let hwModel {
        let desc = hwProfile.map { "\(hwModel) — \($0.marketingName)" } ?? hwModel
        Report.row("Модель Mac", desc, status: hwProfile != nil ? .ok : .plain)
    }
    Report.row("Ядра", "\(ProcessInfo.processInfo.processorCount) (активных \(ProcessInfo.processInfo.activeProcessorCount))")
    Report.row("Память", String(format: "%.0f GB", Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824))

    Report.section("Разрешения")
    let auth = AVCaptureDevice.authorizationStatus(for: .video)
    Report.row("Камера", authorizationDescription(auth), status: auth == .authorized ? .ok : .warn)
    let axTrusted = AXIsProcessTrusted()
    Report.row("Accessibility (курсор/AX)", axTrusted ? "разрешено" : "не выдано (требуется для курсора)",
               status: axTrusted ? .ok : .warn)

    Report.section("Камеры")
    let devices = CameraCatalog.enumerate()
    if devices.isEmpty {
        Report.row("Устройства", "не найдены", status: .fail)
    }
    let selector = FormatSelector(preferHighFrameRate: true, preferredFrameRate: 60)
    var bestDefaultFormat: CameraFormatInfo?
    let defaultAVDevice = CameraCatalog.defaultDevice()

    for device in devices {
        print("")
        Report.row("Устройство", device.localizedName + (device.isBuiltIn ? "  (встроенная)" : ""))
        Report.row("  uniqueID", device.uniqueID)
        Report.row("  тип", device.deviceType)
        if device.isDeskView {
            Report.note("Desk View смотрит на стол, а не на лицо — для трекинга не используется.")
            continue
        }
        Report.row("  блокировка экспозиции", device.supportsExposureLock ? "да" : "нет",
                   status: device.supportsExposureLock ? .ok : .warn)
        Report.row("  блокировка фокуса", device.supportsFocusLock ? "да" : "нет",
                   status: device.supportsFocusLock ? .ok : .warn)
        Report.row("  блокировка баланса белого", device.supportsWhiteBalanceLock ? "да" : "нет",
                   status: device.supportsWhiteBalanceLock ? .ok : .warn)
        if !device.supportsExposureLock {
            Report.note("Экспозиция не фиксируется — яркость кропов компенсируется в MetalNormalizer.")
        }

        print("\n  Форматы (ранжирование FormatSelector с приоритетом 60+ fps и 4:3 FOV):")
        let ranked = selector.ranked(device.formats)
        let best = ranked.first(where: { $0.score > 0 })?.format
        if let best, device.uniqueID == defaultAVDevice?.uniqueID {
            bestDefaultFormat = best
        }
        for (format, score) in ranked {
            let mark = format == best ? "▶" : " "
            let hiFPS = format.maxFrameRate >= 60 ? " [60+ fps]" : ""
            let scoreText = score > 0 ? String(format: "%.2f Мп-экв%@", score / 1_000_000, hiFPS) : "не подходит"
            print("   \(mark) \(format.summary.padded(to: 34)) \(scoreText)")
        }
        if let best {
            Report.row("  Выбран", best.summary, status: .ok)
            Report.note("Критерий — пиксели на глазу, запас FOV 4:3 и бонус 60+ fps (ADR-004).")
        }
    }

    Report.section("Видеоэффекты")
    if let device = defaultAVDevice {
        let effects = VideoEffects.state(of: device)
        Report.row("Center Stage", effects.centerStageSupported
                   ? (effects.centerStageEnabled ? "ВКЛЮЧЁН" : "выключен")
                   : "не поддерживается",
                   status: effects.centerStageEnabled ? .fail : .ok)
        Report.row("Portrait", effects.portraitEffectActive ? "АКТИВЕН" : "выключен",
                   status: effects.portraitEffectActive ? .fail : .ok)
        Report.row("Studio Light", effects.studioLightActive ? "АКТИВЕН" : "выключен",
                   status: effects.studioLightActive ? .fail : .ok)
        Report.row("Reactions", effects.reactionEffectsEnabled ? "ВКЛЮЧЕНЫ" : "выключены",
                   status: effects.reactionEffectsEnabled ? .fail : .ok)
        Report.row("Background Replacement", effects.backgroundReplacementActive ? "АКТИВНА" : "выключена",
                   status: effects.backgroundReplacementActive ? .fail : .ok)

        if effects.isGeometricallyClean {
            Report.row("Итог", "камера геометрически чистая", status: .ok)
        } else {
            Report.row("Итог", "эффекты искажают геометрию кадра", status: .fail)
            if effects.needsCenterStageSuppression {
                Report.note("Center Stage будет выключен автоматически при запуске трекинга.")
            }
            if !effects.userMustDisable.isEmpty {
                Report.note("Выключите вручную в Control Center: \(effects.userMustDisable.joined(separator: ", ")).")
            }
        }
    } else {
        Report.row("Камера", "не найдена", status: .fail)
    }

    Report.section("Дисплеи")
    let displays = DisplayGeometry.current()
    for display in displays {
        print("")
        Report.row("Дисплей", display.name + (display.isMain ? "  (главный)" : ""))
        Report.row("  ID", "\(display.displayID)")
        Report.row("  Логический размер", String(format: "%.0f × %.0f pt (backing ×%.0f)",
                                                 display.frameInPoints.width,
                                                 display.frameInPoints.height,
                                                 display.backingScaleFactor))
        Report.row("  Физический размер", String(format: "%.1f × %.1f mm", display.physicalWidth.value, display.physicalHeight.value),
                   status: display.physicalSizeIsTrustworthy ? .ok : .warn)
        let scale = display.scale
        Report.row("  Масштаб", String(format: "%.4f pt/mm  (%.5f mm/pt)",
                                       scale.pointsPerMillimeterX, 1 / scale.pointsPerMillimeterX))
        if !display.physicalSizeIsTrustworthy {
            Report.note("EDID не дал физический размер — потребуется подтвердить диагональ вручную.")
        }
        if abs(scale.aspectConsistency - 1) > 0.02 {
            Report.note(String(format: "Пиксели неквадратные (%.3f) — вероятно, EDID врёт.", scale.aspectConsistency))
        }

        // «Цена градуса» — базовый масштаб всей задачи (docs/EVALUATION.md §5).
        print("\n    Цена угловой ошибки на этом дисплее:")
        for distance in [Millimeters(400), Millimeters(550), Millimeters(700)] {
            let mm = linearExtent(of: Degrees(1), atDistance: distance)
            let pt = scale.points(x: mm)
            print(String(format: "      1° на %.0f см  =  %.1f mm  =  %.0f pt",
                         distance.centimeters, mm.value, pt.value))
        }
    }

    // MARK: Датчики и автогеометрия (живые данные)
    Report.section("Датчики и автогеометрия")
    if let lid = LidAngleSensor.readCurrent() {
        Report.row("Датчик крышки (IOKit HID)",
                   String(format: "angle=%.1f°  tiltFromVertical=%+.1f°",
                          lid.angle.value, lid.tiltFromVertical.value),
                   status: .ok)
        Report.row("  gravityInCamera (CCS)",
                   String(format: "(%.3f, %.3f, %.3f)",
                          lid.gravityInCamera.x, lid.gravityInCamera.y, lid.gravityInCamera.z))
    } else {
        Report.row("Датчик крышки (IOKit HID)", "недоступен (десктоп / без датчика 0x05AC:0x8104)", status: .warn)
    }

    let priorW = bestDefaultFormat?.width ?? hwProfile?.nativeCameraWidth ?? 1760
    let priorH = bestDefaultFormat?.height ?? hwProfile?.nativeCameraHeight ?? 1328
    let priorK = DeviceOpticsCatalog.cameraIntrinsicsPrior(
        forModelIdentifier: hwModel,
        width: priorW,
        height: priorH
    )
    Report.row("DeviceOpticsCatalog",
               hwProfile.map { "\($0.modelIdentifier) — \($0.marketingName) [\($0.formFactor.rawValue)]" }
               ?? "\(hwModel ?? "unknown") (эвристический априор)",
               status: hwProfile != nil ? .ok : .warn)
    Report.row("  Априор интринсик",
               String(format: "%d×%d  fx=%.1f, fy=%.1f  HFOV=%.1f° (VFOV=%.1f°)",
                      priorW, priorH, priorK.fx, priorK.fy,
                      priorK.horizontalFieldOfView.value, priorK.verticalFieldOfView.value),
               status: .ok)
    Report.row("  Дисторсия (априор)",
               String(format: "k1=%.3f, k2=%.3f", priorK.distortion[0], priorK.distortion[1]))

    if let mainDisplay = displays.first(where: \.isMain) ?? displays.first {
        let safeTopPt: Double? = NSScreen.screens.first(where: { screen in
            guard let num = screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber else {
                return false
            }
            return CGDirectDisplayID(num.uint32Value) == mainDisplay.displayID
        }).map { Double($0.safeAreaInsets.top) }

        if let safeTopPt {
            if safeTopPt > 0 {
                let notchMM = mainDisplay.scale.millimeters(y: Points(safeTopPt)).value
                Report.row("Вырез (safeAreaInsets.top)",
                           String(format: "%.1f pt (%.2f mm — камера внутри выреза)", safeTopPt, notchMM),
                           status: .ok)
            } else {
                Report.row("Вырез (safeAreaInsets.top)", "0.0 pt (классическая рамка)", status: .ok)
            }
        } else {
            Report.row("Вырез (safeAreaInsets.top)", "недоступно (используется каталог)", status: .warn)
        }

        let extrinsics = DeviceOpticsCatalog.builtInScreenExtrinsics(
            for: mainDisplay,
            modelIdentifier: hwModel,
            safeAreaInsetsTopPoints: safeTopPt
        )
        let n = extrinsics.plane.normal
        Report.row("ScreenExtrinsics (тв. тело)",
                   String(format: "t=(%.1f, %.2f, %.1f) mm  normal=(%.3f, %.3f, %.3f)  [%@]",
                          extrinsics.translation.x, extrinsics.translation.y, extrinsics.translation.z,
                          n.x, n.y, n.z, extrinsics.provenance.rawValue),
                   status: .ok)
    }

    // MARK: Модели Core ML (живая проверка 5 слотов + SHA-256)
    Report.section("Модели Core ML")
    do {
        let registry = try ModelRegistry(checksumPolicy: .warnOnMismatch)
        Report.row("Каталог моделей", registry.modelsDirectory.path, status: .ok)

        // Дочитываем precision / sizeBytes из models/manifest.json (если файл присутствует)
        var precisionBySlot: [ModelSlot: String] = [:]
        var sizeBytesBySlot: [ModelSlot: Int] = [:]
        let manifestURL = registry.modelsDirectory.appendingPathComponent("manifest.json")
        if let rawData = try? Data(contentsOf: manifestURL),
           let rawManifest = try? JSONDecoder().decode(RawManifestExtra.self, from: rawData) {
            for item in rawManifest.models {
                if let slot = decodeSlotName(item.slot) {
                    if let p = item.precision { precisionBySlot[slot] = p }
                    if let s = item.sizeBytes { sizeBytesBySlot[slot] = s }
                }
            }
        }

        let slotLabels: [(ModelSlot, String)] = [
            (.faceDetector, "FaceDetector"),
            (.faceLandmarker, "FaceLandmarker"),
            (.faceBlendshapes, "FaceBlendshapes"),
            (.gazeMobileOne, "MobileOneGaze"),
            (.gazeUniGaze, "UniGazeB16"),
        ]

        var verifiedCount = 0
        for (slot, displayLabel) in slotLabels {
            let entry = registry.manifest?.entry(for: slot)
            let pkgURL = resolveSlotPackageURL(slot: slot, entry: entry, in: registry.modelsDirectory)
            let license = entry?.license ?? "n/a"
            let precision = precisionBySlot[slot] ?? "n/a"

            guard let pkgURL else {
                Report.row("  \(displayLabel)", "ОТСУТСТВУЕТ на диске  [\(license), \(precision)]", status: .fail)
                continue
            }

            let sizeText: String = {
                if let b = sizeBytesBySlot[slot], b > 0 {
                    return String(format: "%.1f MB", Double(b) / 1_048_576.0)
                }
                return "на диске"
            }()

            let expectedHash = (entry?.sha256 ?? "").lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
            if expectedHash.isEmpty {
                Report.row("  \(displayLabel)",
                           "\(pkgURL.lastPathComponent) (\(sizeText))  [\(license), \(precision)]  SHA-256: нет в manifest",
                           status: .warn)
            } else {
                let matched = verifyModelSHA256(packageURL: pkgURL, expectedHex: expectedHash)
                if matched {
                    verifiedCount += 1
                    let shortHex = String(expectedHash.prefix(12))
                    Report.row("  \(displayLabel)",
                               "\(pkgURL.lastPathComponent) (\(sizeText))  [\(license), \(precision)]  SHA-256: OK (\(shortHex)…)",
                               status: .ok)
                } else {
                    Report.row("  \(displayLabel)",
                               "\(pkgURL.lastPathComponent) (\(sizeText))  [\(license), \(precision)]  SHA-256: MISMATCH!",
                               status: .fail)
                }
            }
        }
        Report.row("Итог моделей", "\(verifiedCount)/\(slotLabels.count) проверено по SHA-256",
                   status: verifiedCount == slotLabels.count ? .ok : (verifiedCount > 0 ? .warn : .fail))
    } catch {
        Report.row("Модели Core ML", "не найдены (\(error.localizedDescription))", status: .fail)
        Report.note("Запустите скрипт экспорта моделей или задайте FOVEA_MODELS_DIR.")
    }

    // MARK: Калибровка и профили (живое состояние OpticsStore & ProfileStore)
    Report.section("Калибровка и профили")
    let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        .appendingPathComponent("Fovea")
    Report.row("Каталог данных", support.path,
               status: FileManager.default.fileExists(atPath: support.path) ? .ok : .warn)

    let opticsStore = OpticsStore()
    let defaultCameraID = defaultAVDevice?.uniqueID
    if let camID = defaultCameraID,
       let savedOptics = (try? opticsStore.loadOptics(cameraUniqueID: camID)) ?? nil {
        Report.row("Интринсики камеры",
                   String(format: "откалиброваны (%d×%d, RMS %.3f px, %d ракурсов, fx=%.1f)",
                          savedOptics.calibratedWidth, savedOptics.calibratedHeight,
                          savedOptics.reprojectionRMS, savedOptics.viewCount, savedOptics.intrinsics.fx),
                   status: .ok)
    } else {
        Report.row("Интринсики камеры",
                   String(format: "DeviceOpticsCatalog авто-априор (HFOV=%.1f°, fx=%.1f)",
                          priorK.horizontalFieldOfView.value, priorK.fx),
                   status: .ok)
    }

    if let camID = defaultCameraID,
       let mainDisplay = displays.first(where: \.isMain) ?? displays.first {
        let dispKey = OpticsStore.displayKey(
            name: mainDisplay.name,
            widthMillimeters: mainDisplay.physicalWidth.value,
            heightMillimeters: mainDisplay.physicalHeight.value
        )
        if let savedScreen = (try? opticsStore.loadScreenGeometry(cameraUniqueID: camID, displayKey: dispKey)) ?? nil {
            Report.row("Экстринсики камера↔экран",
                       String(format: "сохранены (%@, t=(%.1f, %.1f, %.1f) mm)",
                              savedScreen.extrinsics.provenance.rawValue,
                              savedScreen.extrinsics.translation.x,
                              savedScreen.extrinsics.translation.y,
                              savedScreen.extrinsics.translation.z),
                       status: .ok)
        } else {
            Report.row("Экстринсики камера↔экран", "автогеометрия твёрдого тела (вырез/рамка)", status: .ok)
        }
    }

    let profileStore = ProfileStore()
    let allProfiles = (try? profileStore.listProfiles()) ?? []
    if let active = (try? profileStore.loadActiveProfile()) ?? nil {
        let v = active.validation
        Report.row("Персональный профиль",
                   String(format: "%@ — медиана %.2f° (P95 %.2f°, yaw shift %.2f°) [%@]",
                          active.name, v.medianErrorDegrees.value, v.p95ErrorDegrees.value,
                          v.headPoseBiasShiftDegrees.value, v.verdict.rawValue),
                   status: .ok)
        Report.row("  Слой B (Ridge) / Профилей",
                   "\(active.residualModel != nil ? "активен" : "только Слой A")  |  всего сохранено: \(allProfiles.count)")
    } else {
        Report.row("Персональный профиль", "Zero-Calibration автогеометрия (профиль не задан)", status: .warn)
        if !allProfiles.isEmpty {
            Report.note("На диске найдено \(allProfiles.count) сохранённых профилей, но активный не выбран.")
        } else {
            Report.note("Трекер готов к работе сразу (Zero-Cal); персональная калибровка в FoveaApp улучшит точность до < 1.0°.")
        }
    }

    print("")
}

private func decodeSlotName(_ raw: String) -> ModelSlot? {
    if let exact = ModelSlot(rawValue: raw) { return exact }
    let normalized = raw
        .lowercased()
        .replacingOccurrences(of: "_", with: "")
        .replacingOccurrences(of: "-", with: "")
    switch normalized {
    case "facedetector", "blazeface", "blazefaceshortrange": return .faceDetector
    case "facelandmarker", "facelandmarks", "facelandmarksdetector", "facemesh": return .faceLandmarker
    case "faceblendshapes", "blendshapes": return .faceBlendshapes
    case "gazemobileone", "mobileonegaze", "mobileone", "mobileones0", "l2cs", "gazenetfast": return .gazeMobileOne
    case "gazeunigaze", "unigaze", "unigazeb16", "gazenet", "gazenetaccurate": return .gazeUniGaze
    default: return nil
    }
}

private func resolveSlotPackageURL(slot: ModelSlot, entry: ModelEntry?, in directory: URL) -> URL? {
    let fm = FileManager.default
    if let filename = entry?.filename {
        let url = directory.appendingPathComponent(filename)
        if fm.fileExists(atPath: url.path) { return url }
    }
    for candidateName in slot.defaultFilenames {
        let url = directory.appendingPathComponent(candidateName)
        if fm.fileExists(atPath: url.path) { return url }
    }
    return nil
}

private func verifyModelSHA256(packageURL: URL, expectedHex: String) -> Bool {
    if let coreMLHash = try? ModelRegistry.coreMLDataSHA256(at: packageURL), coreMLHash == expectedHex {
        return true
    }
    if let fullHash = try? ModelRegistry.contentSHA256(at: packageURL), fullHash == expectedHex {
        return true
    }
    let weightsURL = packageURL
        .appendingPathComponent("Data", isDirectory: true)
        .appendingPathComponent("com.apple.CoreML", isDirectory: true)
        .appendingPathComponent("weights", isDirectory: true)
        .appendingPathComponent("weight.bin")
    if FileManager.default.fileExists(atPath: weightsURL.path),
       let weightsHash = try? ModelRegistry.contentSHA256(at: weightsURL),
       weightsHash == expectedHex {
        return true
    }
    return false
}

// MARK: - Command 7: capture

@MainActor func runCapture(seconds: Double) async {
    guard await CaptureController.requestAccess() else {
        FileHandle.standardError.write("Доступ к камере запрещён\n".data(using: .utf8)!)
        exit(1)
    }

    let controller: CaptureController
    do {
        controller = try CaptureController()
    } catch {
        FileHandle.standardError.write("\(error)\n".data(using: .utf8)!)
        exit(1)
    }

    Report.section("Захват")
    Report.row("Устройство", controller.deviceInfo.localizedName)
    Report.row("Формат", controller.selectedFormat.summary)
    Report.row("Эффекты", controller.effects.isGeometricallyClean ? "чисто" : "искажают геометрию",
               status: controller.effects.isGeometricallyClean ? .ok : .fail)

    let counter = FrameCounter()
    do {
        try controller.start { frame in
            counter.record(frame)
            // Замер чистого потока камеры; освобождаем слот сразу, иначе сработает drop-late-frames.
            controller.markProcessingFinished()
        }
    } catch {
        FileHandle.standardError.write("\(error)\n".data(using: .utf8)!)
        exit(1)
    }

    print("\nЗапись \(Int(seconds)) с…")
    try? await Task.sleep(for: .seconds(seconds))
    controller.stop()

    let stats = controller.statistics
    Report.section("Результат")
    Report.row("Доставлено камерой", "\(stats.deliveredFrames)")
    Report.row("Отдано потребителю", "\(counter.count)")
    Report.row("Отброшено камерой", "\(stats.droppedByCamera)",
               status: stats.droppedByCamera == 0 ? .ok : .warn)
    Report.row("Отброшено как поздние", "\(stats.droppedLate)")
    Report.row("Отброшено по формату", "\(stats.droppedWrongFormat)",
               status: stats.droppedWrongFormat < 60 ? .ok : .warn)
    Report.row("Частота (по PTS)", String(format: "%.2f Hz", stats.effectiveFrameRate.value), status: .ok)
    Report.row("Медианный интервал", String(format: "%.2f ms", stats.medianInterval.milliseconds))
    Report.row("Максимальный интервал", String(format: "%.2f ms", stats.maximumInterval.milliseconds),
               status: stats.maximumInterval.milliseconds < stats.medianInterval.milliseconds * 2.5 ? .ok : .warn)
    Report.row("Транспортная задержка", String(format: "%.2f ms (медиана)", stats.medianTransportLatency.milliseconds))
    Report.row("Разрешение кадра", "\(counter.width) × \(counter.height)",
               status: counter.width == controller.selectedFormat.width ? .ok : .fail)
    if counter.width != controller.selectedFormat.width {
        Report.note("Разрешение кадра не совпадает с выбранным форматом — пресет сессии перебил activeFormat.")
    }
    print("")
}

// MARK: - Вспомогательное

/// Счётчик кадров, живущий между вызовами обработчика на очереди захвата.
final class FrameCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var _count = 0
    private var _width = 0
    private var _height = 0

    var count: Int { lock.withLock { _count } }
    var width: Int { lock.withLock { _width } }
    var height: Int { lock.withLock { _height } }

    func record(_ frame: CapturedFrame) {
        lock.withLock {
            _count += 1
            _width = frame.width
            _height = frame.height
        }
    }
}

struct Options {
    private var values: [String: String] = [:]
    let positional: [String]

    init(arguments: [String]) {
        var pos: [String] = []
        var index = 0
        while index < arguments.count {
            let argument = arguments[index]
            guard argument.hasPrefix("--") else {
                pos.append(argument)
                index += 1
                continue
            }
            let stripped = String(argument.dropFirst(2))
            if let eqIdx = stripped.firstIndex(of: "=") {
                let key = String(stripped[..<eqIdx])
                let val = String(stripped[stripped.index(after: eqIdx)...])
                values[key] = val
                index += 1
            } else if index + 1 < arguments.count, !arguments[index + 1].hasPrefix("--") {
                values[stripped] = arguments[index + 1]
                index += 2
            } else {
                values[stripped] = "true"
                index += 1
            }
        }
        self.positional = pos
    }

    func string(_ key: String) -> String? { values[key] }
    func double(_ key: String) -> Double? { values[key].flatMap(Double.init) }
    func int(_ key: String) -> Int? { values[key].flatMap(Int.init) }
    func flag(_ key: String) -> Bool { values[key] == "true" }
}

enum Report {
    enum Status { case ok, warn, fail, plain }

    static func section(_ title: String) {
        print("\n\u{001B}[1m\(title)\u{001B}[0m")
        print(String(repeating: "─", count: max(24, title.count + 4)))
    }

    static func row(_ label: String, _ value: String, status: Status = .plain) {
        let marker: String
        switch status {
        case .ok: marker = "\u{001B}[32m✓\u{001B}[0m "
        case .warn: marker = "\u{001B}[33m!\u{001B}[0m "
        case .fail: marker = "\u{001B}[31m✗\u{001B}[0m "
        case .plain: marker = "  "
        }
        print("\(marker)\(label.padded(to: 28)) \(value)")
    }

    static func note(_ text: String) {
        print("    \u{001B}[2m→ \(text)\u{001B}[0m")
    }
}

extension String {
    func padded(to width: Int) -> String {
        count >= width ? self : self + String(repeating: " ", count: width - count)
    }
}

func authorizationDescription(_ status: AVAuthorizationStatus) -> String {
    switch status {
    case .authorized: return "разрешена"
    case .denied: return "ЗАПРЕЩЕНА"
    case .restricted: return "ограничена политикой"
    case .notDetermined: return "не запрашивалась"
    @unknown default: return "неизвестно"
    }
}
