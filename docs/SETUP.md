# Сборка и разработка

## Требования

| | Требование | Проверено (2026-11-21) |
|---|---|---|
| macOS | 14.0+ (Apple Silicon) | **macOS 27.2.1 (26B131)** ✔ |
| Swift | 6.0+ | **Swift 6.4** (полный Xcode) ✔ |
| Xcode | **полный Xcode обязателен** | установлен (`swift-testing` + `coremlcompiler`) ✔ |
| Python | 3.11–3.12 (`tools/`) | `uv` ✔ |

Полный Xcode нужен для `swift-testing` (тесты), `coremlcompiler` и Instruments;
в Command Line Tools их нет — см. [HARDWARE_FINDINGS.md §1](HARDWARE_FINDINGS.md).

## Быстрый старт (`Makefile`)

Из корня репозитория (сам подставляет `DEVELOPER_DIR` и локальный `--scratch-path`):

```bash
make build       # debug-сборка всех модулей и foveacli
make release     # release-сборка
make test        # все тесты (swift-testing)
make probe       # диагностика: камера, эффекты, дисплеи, LidAngleSensor, модели
make capture     # замер реального потока кадров (6 с)
make bench       # release-бенчмарк пайплайна (ANE + Metal GPU)
make toolchain   # проверка активного DEVELOPER_DIR, Swift и coremlcompiler
make clean       # очистка артефактов сборки
```

### ⚠️ Обязательное правило `--scratch-path` (особенность `Kraken Disk`)

Репозиторий расположен на внешнем/виртуальном томе `Kraken Disk`, где атомарные
переименования внутри SwiftPM index-store завершаются ошибкой **`Device not configured`**.
Поэтому `Makefile` и `scripts/build-app.sh` всегда передают:

```bash
--scratch-path "$HOME/Library/Caches/fovea-build"
```

При прямом вызове `swift build`, `swift test` или `swift run` всегда добавляйте этот флаг
(либо просто используйте `make`). По той же причине Python-конвертеры сохраняют `.mlpackage`
через локальный `/tmp` с последующим копированием в `models/`.

### Про тулчейн — важно

Если `xcode-select -p` указывает на Command Line Tools, `Makefile` автоматически подставляет
`DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer`. Чтобы починить и прямые вызовы
`swift`:

```bash
sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
```

Не смешивайте в одном каталоге сборки от разных компиляторов (лечится `make clean`).

### ⚠️ `cd` перехвачен zoxide

В оболочке `cd` может быть обёрткой zoxide, и относительный путь способен увести в другой
каталог по «частоте использования». Правила:
- В скриптах и командах используйте **абсолютные пути** либо `cd -- ./относительный`.
- Для `uv` — флаг `--project <абсолютный путь>` вместо смены каталога.
- Для SwiftPM — `--package-path Fovea --scratch-path ~/Library/Caches/fovea-build` (или `make`).

## Команды `foveacli`

Бинарь лежит в `~/Library/Caches/fovea-build/debug/foveacli` (или `release/foveacli`), а также
внутри бандла `build/Fovea.app/Contents/MacOS/foveacli`:

```bash
# 1. Полная диагностика железа, видеоэффектов, дисплеев (включая вырез), LidAngleSensor и моделей
make probe

# 2. Замер реального потока камеры (частота по PTS, транспортная задержка, пропуски)
make capture

# 3. Постадийный бенчмарк пайплайна (MetalNormalizer GPU + Core ML ANE + геометрия + фильтр)
make bench
# или с параметрами:
swift run --package-path Fovea --scratch-path ~/Library/Caches/fovea-build -c release foveacli bench --frames 200

# 4. Офлайн-оценка точности на записанных сессиях (.fvs) / эталонных данных
swift run --package-path Fovea --scratch-path ~/Library/Caches/fovea-build foveacli eval --session sessions/regression/*.fvs

# 5. Прогон полного пайплайна на видеофайле (например, 60 fps тестовый ролик без живой камеры)
swift run --package-path Fovea --scratch-path ~/Library/Caches/fovea-build foveacli video --input models/test_assets/test_face_60fps.mp4

# 6. 1-часовой детерминированный стресс-тест ложных срабатываний жестов и Music Mode
swift run --package-path Fovea --scratch-path ~/Library/Caches/fovea-build foveacli gestures-sim

# 7. Эталонная калибровка оптики камеры структурированным светом (экран + зеркало, для разработчика)
swift run --package-path Fovea --scratch-path ~/Library/Caches/fovea-build foveacli calibrate-optics --dry-run
swift run --package-path Fovea --scratch-path ~/Library/Caches/fovea-build foveacli calibrate-optics --views 8
```

**Главный приём дев-цикла:** почти вся итерационная разработка и регресс-контроль ведутся
на видеофайлах, синтетических сценах (`SyntheticFaceRig`, `GestureStressSimulator`) и
записанных сессиях `.fvs` без необходимости сидеть перед камерой.

## Сборка самодостаточного `build/Fovea.app`

Скрипт [scripts/build-app.sh](../scripts/build-app.sh)
собирает готовое нативное приложение macOS без `.xcodeproj`:

```bash
./scripts/build-app.sh            # release-сборка → build/Fovea.app
./scripts/build-app.sh debug      # debug-сборка   → build/Fovea.app
FOVEA_SIGN_IDENTITY="Developer ID Application: ..." ./scripts/build-app.sh
```

Что делает скрипт:
1. Собирает `FoveaApp` и `foveacli` с локальным `--scratch-path ~/Library/Caches/fovea-build`.
2. Формирует структуру `build/Fovea.app/Contents/{MacOS,Resources/models}`.
3. Копирует бинари `Fovea` и `foveacli`, а также `models/manifest.json` и все `models/*.mlpackage`.
4. Генерирует `Info.plist` (`dev.fovea.Fovea`, `LSMinimumSystemVersion = 14.0`,
   `NSCameraUsageDescription`, `NSAppleEventsUsageDescription`) и `scripts/Fovea.entitlements`.
5. Подписывает бандл (`codesign --force --deep`) и проверяет подпись (`codesign --verify --deep --strict`).

Sandbox намеренно **выключен** (ADR-006): управление курсором, системные медиа-клавиши и
Accessibility API с ним несовместимы.

## Разрешения (TCC)

| Разрешение | Кому нужно | Как выдаётся |
|---|---|---|
| Camera | всему трекингу | Системный диалог при первом запуске (для CLI атрибутируется Terminal ✔) |
| Accessibility | курсор (`CGEvent`), AX-snapping, медиа-клавиши (`MediaKeySender`) | System Settings → Privacy & Security → Accessibility |
| Input Monitoring | глобальные горячие клавиши (kill-switch `⌃⌥⌘G`) | System Settings → Privacy & Security |
| Screen Recording | screen-content refinement (фаза 15) | System Settings → Privacy & Security |
| **Датчик угла крышки** | `LidAngleSensor` (`AppleSPUHIDDevice "las"`) | **Не требует ни разрешений, ни `sudo`** ✔ |

Accessibility привязывается к подписи бинаря: чтобы разрешение не слетало после пересборки,
передавайте постоянный локальный self-signed сертификат через `FOVEA_SIGN_IDENTITY`.

## Python-инструменты конверсии (`tools/`)

`tools/` не входит в рантайм-поставку и используется только для инспекции, прямой конверсии
моделей и генерации золотых эталонов:

```bash
uv --project "$PWD/tools" sync --extra convert

# Осмотр TFLite-графов MediaPipe
uv --project "$PWD/tools" run python -m fovea_tools.inspect_tflite

# Прямая конверсия MediaPipe TFLite → PyTorch → Core ML (FaceDetector, FaceLandmarker, FaceBlendshapes)
uv --project "$PWD/tools" run python -m fovea_tools.convert_mediapipe

# Конверсия MobileOne-S0 Gaze (MIT) и UniGaze-B16 (research) → Core ML fp16
uv --project "$PWD/tools" run python -m fovea_tools.convert_gaze

# Сборка models/manifest.json, 60fps тестового видео и golden_outputs.json + ANE-бенчмарк
uv --project "$PWD/tools" run python -m fovea_tools.generate_assets_and_manifest
```

## Навигация по коду и правила

См. [ARCHITECTURE.md §10](ARCHITECTURE.md). Рекомендуемый порядок чтения:
`FoveaCore/Types.swift` → `FoveaGeometry/` (`DeviceOpticsCatalog`, `LidAngleSensor`, `GazeNormalizer`, `HeadPoseSolver`) → `FoveaVision/` (`MetalNormalizer`, `ModelRegistry`, `GazeNetRunner`) → `FoveaCalibration/` → `FoveaFilter/` (`HighRatePredictor`) → `FoveaControl/` (`GestureEngine`, `CursorController`).

Правила кодовой базы:
- Swift 6 strict concurrency; `@unchecked Sendable` допускается только для потокобезопасных
  обёрток над C/IOKit/CoreML/Metal API с внутренней синхронизацией.
- Никаких `try!` / force-unwrap в рантайм-путях; все ошибки типизированы.
- Физические величины строго типизированы по единицам измерения (`Millimeters`, `Degrees`,
  `Radians`, `Points`, `Pixels`, `Seconds`, `Hertz`).
- Никаких «магических констант» в коде: все пороги и коэффициенты вынесены в конфиги с
  документированным происхождением.
