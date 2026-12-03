# Fovea

Высокоскоростной нативный eye tracking для macOS: точное определение точки взгляда на экране
по обычной камере — без ИК-подсветки, без реквизита и без привязки головы к одной позе.

Ключевое требование: **точка взгляда не смещается при повороте и перемещении головы**
в пределах рабочей зоны. Это достигается полноценной 3D-геометрией (интринсики → 6DoF поза
головы → метрический масштаб по радужке → перспективная нормализация Zhang 2018 → ANE
нейросеть → денормализация → луч → плоскость экрана), а не регрессией «пиксели → экран».

## Ключевые возможности

- **Работа из коробки (Zero-Calibration):** автоматическое определение модели Mac (`hw.model`),
  высоты выреза (`NSScreen.safeAreaInsets.top`), жёсткой геометрии встроенного дисплея и
  метрического масштаба по радужке (`11.7 мм`) + живое чтение аппаратного датчика угла крышки
  MacBook (`LidAngleSensor`, без `sudo`).
- **Опциональная калибровка без реквизита:** три пресета — **Quick (18 с)**, **Standard (45 с)**
  и **Precision (70 с)** (слой A каппа в HCS + слой B Ridge с LOTO-CV + 20% пространственный
  hold-out), плюс фоновая онлайн-адаптация по кликам мыши (`ImplicitBiasAdapter`).
- **Архитектура 60–120 Гц (ProMotion):** автоматический выбор `60–120 fps` на Continuity Camera
  (iPhone) и внешних UVC-камерах (при сохранении `1760×1328 @ 30 fps` на встроенной камере),
  пайплайн Core ML ANE + Metal GPU (`MetalNormalizer`: **0.23 мс** варп / **0.20 мс** кроп на
  M4 Max) и кинематический предиктор `HighRatePredictor` для плавного `60–120 Гц` вывода.
- **Трёхдвижковая оценка взгляда:** коммерчески безопасная MIT-модель **`MobileOne-S0 Gaze`**
  (90 бинов yaw/pitch с естественной гетероскедастической `σ`), опциональный research-движок
  **`UniGaze-B16`** и геометрический бинокулярный 3D-луч по радужке (`> 300 FPS`).
- **Анти-ложные жесты и режим управления музыкой:** 4-слойная защита от ложных срабатываний
  (фильтр физиологических морганий `60–240 мс`, подавление при разговоре/улыбке/повороте головы,
  sleep-cap `> 1.2 с`, пресеты `.strict` и `.armedOnly`), клики веками, Precision Zoom ×4 и
  выделенный **Music Control Mode** (Play/Pause, Next/Prev, Volume системными медиа-клавишами,
  включается тройным морганием или хоткеем).

## Быстрый старт

Проверено на **macOS 27.2.1 (26B131)**, **Swift 6.4** (полный Xcode), Apple Silicon (`Mac16,5` M4 Max).

Из корня репозитория (`Makefile` автоматически подставляет Xcode `DEVELOPER_DIR` и локальный
`--scratch-path ~/Library/Caches/fovea-build` на APFS SSD):

```bash
make build       # сборка всех модулей и foveacli
make test        # запуск всех тестов (swift-testing)
make probe       # диагностика: камера, эффекты, дисплеи/вырез, LidAngleSensor, модели
make capture     # замер живого потока кадров (PTS, задержка, пропуски)
make bench       # release-бенчмарк стадий пайплайна (ANE + Metal GPU)
```

Сборка самодостаточного нативного приложения **`build/Fovea.app`**:

```bash
./scripts/build-app.sh
```

Основные команды `foveacli` (через `swift run --package-path Fovea --scratch-path ~/Library/Caches/fovea-build ...`):

```bash
foveacli probe                                                # диагностика системы и моделей
foveacli capture --seconds 6                                  # замер потока камеры
foveacli bench                                                # бенчмарк стадий пайплайна
foveacli eval --session sessions/regression/*.fvs             # офлайн-оценка точности
foveacli video --input models/test_assets/test_face_60fps.mp4 # прогон на 60fps видеофайле
foveacli gestures-sim                                         # 1-часовой стресс-тест жестов
foveacli calibrate-optics --dry-run                           # эталонная калибровка оптики (зеркало)
```

## Документация

Вся документация — в [docs/](docs/), входная точка — [docs/README.md](docs/README.md).
Актуальный прогресс по фазам — только в [docs/PLAN.md](docs/PLAN.md), журнал решений — в
[docs/DECISIONS.md](docs/DECISIONS.md).

## Структура репозитория

```
Fovea/              Swift 6 пакет: FoveaCore, FoveaGeometry, FoveaCapture, FoveaVision,
                    FoveaCalibration, FoveaFilter, FoveaControl, FoveaIPC, FoveaApp,
                    FoveaTestKit, foveacli, тесты
models/             Сконвертированные Core ML .mlpackage, manifest.json, тестовые ассеты
scripts/            build-app.sh (сборка и подпись build/Fovea.app)
tools/              Python-инструменты (uv): прямая конверсия TFLite/PyTorch → Core ML
docs/               Спецификации: план, архитектура, геометрия, калибровка, модели, ADR
WebGazer-master/    Легаси-референс и baseline для сравнения точности
```

## Лицензия

Исходный код распространяется под лицензией **GNU General Public License v3.0** (см. [LICENSE](LICENSE)).

Программное обеспечение предоставляется **«КАК ЕСТЬ» (`AS IS`)**, без каких-либо явных или подразумеваемых гарантий; весь риск, связанный с использованием программы, лежит на пользователе (подробнее — разделы 15 и 16 [LICENSE](LICENSE)).
