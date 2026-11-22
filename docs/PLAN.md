# Мастер-план Fovea

**Единственный источник правды о прогрессе.** Обновляется по мере выполнения.
Легенда: `[ ]` не начато · `[~]` в работе · `[x]` готово · `[!]` заблокировано

Последнее обновление: **2026-11-21**

**Где мы сейчас.** Проведён глубокий R&D-аудит и реализован полный стек нативных Swift-модулей
(`FoveaCore`, `FoveaGeometry`, `FoveaCapture`, `FoveaVision`, `FoveaCalibration`, `FoveaFilter`,
`FoveaControl`, `FoveaIPC`, `FoveaApp`, `FoveaTestKit`), прямая конверсия моделей в Core ML
(без `tf2onnx`) и сборка самодостаточного бандла `build/Fovea.app`.

**Главные инженерные прорывы R&D-аудита (ноябрь 2026, `Mac16,5` M4 Max, macOS 27.2.1, Swift 6.4):**
1. **Найден аппаратный датчик угла крышки (ADR-015):** `AppleSPUHIDDevice "las"`
   (`0x05AC:0x8104`, `UsagePage 0x0020`, `Usage 0x008A`) читается вживую (`130.0°`) без `sudo`
   и даёт вектор гравитации в CCS (`LidAngleSensor.swift`).
2. **Исправлена физика встроенного экрана и выреза (ADR-015):** встроенная камера и дисплей
   MacBook образуют жёсткое тело (`R_cs ≈ I`, устранена ~90–100 мм вертикальная ошибка от
   прежнего `lidAngle = 10°`), а камера сидит внутри выреза (`safeAreaInsets.top = 32 pt →
   t_y ≈ −3.19 мм`, автоматизировано в `DeviceOpticsCatalog`). Трекер работает **из коробки
   в режиме Zero-Calibration**.
3. **Архитектура 60–120 Гц и закрытие ADR-007 (ADR-016):** `FormatSelector` автоматически
   подхватывает `60–120 fps` на Continuity Camera / внешних UVC, `MetalNormalizer` работает за
   **0.23 мс** (варп) / **0.20 мс** (кроп), `HighRatePredictor` даёт ProMotion `60–120 Гц` выход,
   а MIT-модель **`MobileOne-S0 Gaze`** (90 бинов с гетероскедастической `σ`) закрыла
   коммерческий блокер ADR-007 (в паре с research `UniGaze-B16` и 3D `GeometricIrisGaze`).
4. **Анти-FP движок жестов и Music Control Mode (ADR-017):** 4-слойный defense-in-depth
   (`GestureEngine`), системные медиа-клавиши (`MediaKeySender`) и 1-часовой стресс-симулятор
   `GestureStressSimulator`.

**Ближайший фокус:** завершение финальных ANE-бенчмарков моделей, интеграция новых команд
`foveacli` (`bench`, `eval`, `video`, `gestures-sim`) и живая валидация на человеке по
протоколам `EVALUATION.md` (T1 ≤ 1.0°, сдвиг по позе ≤ 0.6°).

---

## Сводка по фазам

| Фаза | Название | Статус | Критерий готовности / текущее состояние |
|---|---|---|---|
| 0 | Исследование и фундамент | `[x]` | Документация, R&D-аудит, скелет, `tools/`, `scripts/build-app.sh` |
| 1 | Захват видео | `[x]` | 30 Гц built-in + 60–120 Гц external (`FormatSelector`), KVO эффектов, `FrameSource`, `.fvs` |
| 2 | Калибровка оптики и каталог устройств | `[~]` | Математика, `DeviceOpticsCatalog`, `LidAngleSensor`, `calibrate-optics` готовы; нужен эталонный прогон с зеркалом |
| 3 | Лица и лендмарки | `[~]` | Прямая конверсия 3 моделей MediaPipe, `BlazeFaceRunner`, `FaceLandmarkerRunner`, `IrisScaleEstimator` готовы; ждём финальный ANE-бенч и живой харнесс |
| 4 | 3D-геометрия головы и глаз | `[x]` | 468-вершинный меш из `binarypb`, EPnP+LM+ESKF, исправленный Zhang 2018, `MetalNormalizer` (0.23 мс), `GeometricIrisGaze`, `BinocularFusion`, жёсткий экран + `LidAngleSensor` |
| 5 | Модель взгляда | `[~]` | ADR-007 закрыт (`MobileOne-S0` MIT), `convert_gaze.py`, `ModelRegistry`, `GazeNetRunner` готовы; финализация `UniGazeB16` ANE-бенча и живой замер T3 |
| 6 | Персональная калибровка + экстринсики | `[~]` | `PersonalCalibrator` (пресеты 18/45/70 с, слой A в HCS, слой B Ridge LOTO-CV, 20% hold-out, `ImplicitBiasAdapter`, `ProfileStore`) готов; живая приёмка T1/3.2 |
| 7 | Фильтрация и события | `[x]` | `BlinkDetector`, `EyeEventClassifier` (I-VT/I-DT), `AdaptiveGazeFilter` (Калман + 1€), `HighRatePredictor` (60–120 Гц ProMotion) |
| 8 | Демон, IPC, SDK | `[~]` | `FoveaServer` (WebSocket + Unix socket 128B `FVG1` + auth/downsampling/backpressure) готов; остаются SDK (`fovea-py`, `fovea-js`) и LaunchAgent |
| 9 | UI и оверлей | `[~]` | `GazeOverlayWindow` (click-through 60–120 Гц, dwell, HUD arming ring, лупа ×4, тосты) готов; остаются menu bar, мастер калибровки и настройки в `FoveaApp` |
| 10 | Управление курсором | `[~]` | `CursorController` (`magic`, `absolute` + `AXUIElement`, `hybrid`, dwell, zoom ×4, скролл, kill-switch, watchdog) реализован; живое тестирование |
| 11 | Жесты и управление музыкой | `[~]` | `GestureEngine` (4-слойный defense-in-depth, 10 жестов, `.strict`/`.armedOnly`, Music Control Mode), `MediaKeySender`, `GestureStressSimulator` готовы; живой прогон |
| 12 | Оценка и бенчмарки | `[~]` | Синтетические стенды и `golden_outputs` готовы; автоматизация живых протоколов 3.1–3.5 и сравнение с WebGazer |
| 13 | Производительность и энергия | `[~]` | `MetalNormalizer` 0.23 мс / 0.20 мс, zero-copy `CVMetalTextureCache`; финальные ANE-замеры, `powermetrics` < 3 Вт, 8-ч прогон RSS |
| 14 | Упаковка и релиз | `[~]` | `scripts/build-app.sh` → `build/Fovea.app` и ADR-007 закрыты; остаются Developer ID / нотаризация, DMG, Sparkle, приватность/NOTICE |
| 15 | Продвинутое | `[~]` | `ImplicitBiasAdapter`, multi-display `ScreenResolver`, high-FPS `FormatSelector`, `HighRatePredictor` готовы; остаются ScreenCaptureKit и multi-user |
| 16 | Windows-версия и эмуляция Tobii | отложено | Отдельный проект **после** готовности macOS |

---

## Фаза 0 — Исследование и фундамент `[x]`

### 0.1 Исследование `[x]`
- [x] Обзор SOTA appearance-based gaze (2019–2026), сравнение по бенчмаркам
- [x] Разбор персонализации: FAZE, Google/Nature 2020, Tobii ICCVW 2019
- [x] Разбор нормализации данных (Zhang/Sugano/Bulling ETRA 2018) — исправлена спецификация `S`
- [x] Метрический масштаб без датчика глубины: диаметр радужки 11.7 мм + эллипс лимба
- [x] Разбор WebGazer — почему не масштабируется
- [x] Исследование путей эмуляции Tobii под Windows (HID vs Stream Engine)
- [x] ANE-оптимизация и аудит железа `Mac16,5` на macOS 27.2.1 (включая `LidAngleSensor` и вырез)

### 0.2 Валидация среды `[x]`
- [x] Полный Xcode (Swift 6.4, `swift-testing`, `coremlcompiler`) + `--scratch-path` на локальный APFS SSD
- [x] TCC camera для CLI из Terminal — работает
- [x] Перечисление форматов камеры, замер FPS и джиттера PTS
- [x] Проверка доступности интринсик/FOV/блокировки экспозиции — недоступны (закрыто каталогом и фотометрией)
- [x] Геометрия дисплея (`CGDisplayScreenSize`, `safeAreaInsets.top = 32 pt`, backing scale, 5.0197 pt/mm)
- [x] Проверка аппаратного датчика угла крышки (`AppleSPUHIDDevice "las"`, `0x05AC:0x8104`, `130.0°` без `sudo`)
- [x] Состояние Center Stage / Portrait / Studio Light / Reactions

### 0.3 Документация `[x]`
- [x] Полный комплект из 14 документов в `docs/` + корневой `README.md`
- [x] Актуализация по результатам R&D-аудита ноября 2026 (ADR-015, ADR-016, ADR-017, исправления физики и формул)

### 0.4 Скелет проекта `[x]`
- [x] `Package.swift`, 10 библиотек + `foveacli` + `FoveaApp`, собирается без сторонних Swift-зависимостей
- [x] `FoveaCore`: физические единицы, доменные типы, LM с Хьюбером, линейная алгебра, логирование
- [x] `FoveaTestKit`: `SyntheticFaceRig` (синтетическая 3D-сцена) и `GestureStressSimulator` (1-часовой стресс-тест)
- [x] `scripts/build-app.sh`: сборка и подпись `build/Fovea.app`
- [x] `tools/`: Python-воркспейс (`uv`) с прямой конверсией TFLite/PyTorch → Core ML
- [ ] `scripts/dev-sign.sh` (постоянный dev-сертификат в keychain для сохранения Accessibility)
- [ ] Инициализация git-репозитория (если требуется)

---

## Фаза 1 — Захват видео `[x]`

- [x] Перечисление устройств, выбор камеры, приоритет встроенной, исключение Desk View (`CameraCatalog`)
- [x] Ранжирование форматов (`FormatSelector`): `1760×1328 @ 30 fps` на встроенной камере + автоматический приоритет `60–120 fps` на Continuity Camera и внешних UVC (ADR-016)
- [x] Присвоение `activeFormat` **после** `startRunning()` + проверка фактического размера кадра
- [x] Фиксация **обеих** границ длительности кадра (исключает падение до 16.6 fps)
- [x] Подавление Center Stage + обнаружение Portrait / Studio Light / Reactions / Background Replacement
- [x] KVO-наблюдение видеоэффектов во время работы (`VideoEffectsMonitor`)
- [x] Тайминги по PTS кадра, замер транспортной задержки, состояние `warming`, drop-late-frames
- [x] Фотометрическая нормализация кропов на GPU (`MetalNormalizer` 16×16 Rec.709 gain/bias)
- [x] Оценка качества кадра (резкость/лапласиан кропа `measureCropQuality`)
- [x] Абстракция источника кадров (`FrameSource`: живая камера, видеофайл/реплей, синтетика)
- [x] Формат сессии `.fvs` (`SessionFormat`: запись и чтение кадров, метаданных и таймингов)
- [ ] Обработка горячего переключения камеры и сна/пробуждения на длинной живой сессии

---

## Фаза 2 — Калибровка оптики и каталог устройств `[~]`

### 2.0 Математический фундамент `[x]`
- [x] `Matrix`, симметричная задача на собственные значения (Якоби), Холецкий
- [x] Левенберг–Марквардт с робастной потерей Хьюбера и численным якобианом
- [x] Вектор Родрига ↔ матрица поворота, гомография DLT с нормализацией Хартли

### 2.1 Интринсики и структурированный свет `[~]`
- [x] Замкнутое решение Чжана + совместное уточнение (`K`, дисторсия, позы), undistort лендмарков
- [x] Генерация и потоковое декодирование структурированного света (код Грея + 4-шаговая фаза) — ADR-012
- [x] Полноэкранный вывод паттернов (`PatternPresenter`), контроль покрытия, персистентность `OpticsStore`
- [x] `foveacli calibrate-optics` — рабочая команда (эталон для разработчика и внешних камер)
- [ ] Эталонный прогон на реальном железе с зеркалом (верификация табличного априора `Mac16,5`)
- [ ] Оценка ковариации параметров (`JᵀJ`) и опциональная ChArUco-проверка

### 2.2 Экстринсики встроенного экрана и каталог устройств `[x]`
- [x] `DeviceOpticsCatalog` (`hw.model` для M1–M4 MacBook / iMac / Studio Display + фоллбэки)
- [x] `ScreenExtrinsics.builtInDisplay`: жёсткое тело `R_cs ≈ I` + автовычисление смещения выреза `t_y = −notchHeight/2` по `NSScreen.safeAreaInsets.top` (ADR-015)
- [x] `LidAngleSensor`: живое чтение `AppleSPUHIDDevice "las"` (`0x05AC:0x8104`) + вектор гравитации в CCS
- [ ] Зеркальная оценка полных 6DoF экстринсик для произвольных внешних мониторов

---

## Фаза 3 — Лица и лендмарки `[~]`

- [x] Аудит Apple Vision (76 точек, нет радужки → резервный детектор `AppleVisionFaceDetector`)
- [x] Прямая конверсия без `tf2onnx` (`tflite_parser.py` + `convert_mediapipe.py`):
  - [x] `FaceDetector.mlpackage` (BlazeFace short-range, 128×128, fp16, Apache-2.0)
  - [x] `FaceLandmarker.mlpackage` (FaceMesh v2, 478 точек + 10 радужки, 256×256, fp16, Apache-2.0)
  - [x] `FaceBlendshapes.mlpackage` (52 ARKit-блендшейпа, `1×146×2`, fp32, Apache-2.0)
- [x] Декодирование 896 якорей BlazeFace (`BlazeFaceRunner.swift`)
- [x] Стабилизированный ROI и трекинг лендмарков (`FaceLandmarkerRunner.swift`)
- [x] Извлечение точек радужки/лимба + подгонка эллипса с учётом ракурса и перекрытия верхнего века (`IrisScaleEstimator.swift`)
- [x] Оценка открытости глаза (EAR + blendshape) и детектор моргания (`BlinkDetector.swift`)
- [ ] Финальные ANE-замеры (`[замеряется]`) и проверка 100% размещения слоёв на ANE
- [ ] Харнесс измерения джиттера (статичная мишень + живая фиксация человека)

### 3.1 Уточнение радужки (после базовой сборки)
- [ ] Субпиксельная голова уточнения эллипса лимба на кропе глаза высокого разрешения

---

## Фаза 4 — 3D-геометрия головы и глаз `[x]`

- [x] Точный канонический 3D-меш (468 вершин) + 33 Procrustes-веса из `geometry_pipeline_metadata_landmarks.binarypb` (`CanonicalFaceData.swift`)
- [x] Строго жёсткое 24-точечное подмножество для PnP без губ/бровей/челюсти (`CanonicalFaceMesh.rigidPnPIndices`)
- [x] EPnP + робастный Левенберг–Марквардт на `SO(3)` + ESKF-сглаживание 6DoF позы (`HeadPoseSolver.swift`)
- [x] Метрический масштаб по диаметру радужки (`11.7 мм`) + слияние дистанции PnP ↔ радужка (`IrisScaleEstimator.swift`)
- [x] Центры вращения глазных яблок в HCS → CCS (`+12.5 мм` по `+Z`, `R = 12.0 мм`)
- [x] Нормализация Zhang–Sugano–Bulling (ETRA 2018): `W = K_n · S · R_n · K⁻¹` для варпа, `g_c = R_nᵀ · g_n` без `S` для луча (`GazeNormalizer.swift`)
- [x] Перспективный варп и повёрнутый ROI-кроп на Metal GPU: **0.23 мс / 0.20 мс** на M4 Max (`MetalNormalizer.swift`)
- [x] Геометрический 3D-луч по радужке (`GeometricIrisGaze`) и окклюзионно-осведомлённое бинокулярное слияние (`BinocularFusion`)
- [x] Пересечение луча с плоскостями нескольких дисплеев (`ScreenResolver`) + жёсткое тело и вырез (ADR-015)
- [x] Юнит-тесты round-trip (`< 1e-12` рад), «взгляд в камеру → `(0,0,−1)`» и синтетический стенд `SyntheticFaceRig`

---

## Фаза 5 — Модель взгляда `[~]`

- [x] **Закрыт ADR-007 (ADR-016):** коммерчески безопасная MIT-модель **`MobileOne-S0 Gaze`** (`MobileOneGaze.mlpackage`, 90 бинов с гетероскедастической `σ` из дисперсии softmax)
- [x] Скрипт конверсии `convert_gaze.py` для `MobileOne-S0` (MIT) и `UniGaze-B16` (research, `MG-NC-RAI-2.0`)
- [x] `ModelRegistry.swift`: автопоиск `models/`, валидация SHA-256, компиляция `.mlpackage → .mlmodelc` с кэшем, прогрев `warmUp(iterations: 2)`
- [x] `GazeNetRunner.swift`: `MobileOneGazeRunner`, `UniGazeRunner` и единый `VisionEngine` с поддержкой `hybridFusion` и `geometricIrisOnly`
- [ ] Завершение сборки `UniGazeB16.mlpackage`, `models/manifest.json` и фиксация финальных ANE-бенчмарков (`[замеряется]`)
- [ ] Первое живое сквозное измерение точности в режиме Zero-Calibration (цель T3 ≤ 3°)

---

## Фаза 6 — Персональная калибровка `[~]`

### 6.1 Сбор и план `[x]`
- [x] Три пресета без реквизита (`CalibrationPreset` / `CalibrationPlan`): **Quick (18 с)**, **Standard (45 с)**, **Precision (70 с)**
- [x] Фазы: Якорь (5/9 точек, settling `350 мс`), Плавное слежение Лиссажу (ячейки 5×3), Поза головы (6 шагов), Дистанция (4 шага, 430–680 мм)
- [x] Карта покрытия `CoverageMap` (экран 5×3 × 5 yaw × 3 pitch × 3 дистанции)

### 6.2 Оценка модели и онлайн-адаптация `[x]`
- [x] Слой A: LM с Хьюбером (`δ = 15 мм`), бинокулярная каппа строго в HCS, малые поправки `(Δpitch_scr, Δyaw_scr)`, `faceScale` (при разбросе ≥ 60 мм) и контроль числа обусловленности `JᵀWJ`
- [x] Слой B: полиномиальная Ridge 2-й степени (8 → 45 признаков, защитный клиппинг), подбор `λ` через **LOTO-CV** по `targetGroupID`, активация только при улучшении ≥ 0.02°
- [x] `ImplicitBiasAdapter`: онлайн-самокалибровка по кликам мыши (Huber-EMA в HCS, `±2.0°`, детектор дрейфа `> 1.0°`)
- [x] `ProfileStore`: версионированная JSON-персистентность профилей

### 6.3 Валидация `[~]`
- [x] Честный пространственный hold-out 20% (farthest-point sampling) + `CalibrationValidationReport` + автоподсказки по матрице симптомов
- [ ] Живая приёмка на человеке: **T1 медиана ≤ 1.0°, сдвиг по yaw ±30° ≤ 0.6°** (протокол 3.2)
- [ ] Опционально: слой C (латентная адаптация) и роговичное отражение для внешних мониторов

---

## Фаза 7 — Фильтрация и события `[x]`

- [x] Детектор моргания `BlinkDetector` (EAR + blendshape + gate)
- [x] Классификация событий глаз `EyeEventClassifier` (фиксация / саккада / плавное слежение, I-VT + I-DT)
- [x] Адаптивный фильтр `AdaptiveGazeFilter` (Калман с режимно-зависимым шумом + 1€ косметический слой + робастность к выбросам)
- [x] Высокочастотный предиктор ProMotion `HighRatePredictor` (60–120 Гц: экспоненциальная фиксация, упреждение слежения ≤ 40 мс, критически-демпфированная пружина саккад, stall-guard 120 мс, прямой pass-through для ≥ 55 Гц камер)

---

## Фаза 8 — Демон, IPC, SDK `[~]`

- [x] `FoveaServer` (нативный WebSocket на `Network.framework`, loopback `127.0.0.1:8420` по умолчанию)
- [x] Unix domain socket + 128-байтный бинарный протокол `FVG1` (`BinaryFrame.swift`) до 120 Гц
- [x] `IPCProtocol.swift`: версионированные сообщения, Bearer-разграничение `read` / `control`, downsampling, backpressure (drop-oldest O(1))
- [ ] `fovead` как LaunchAgent + XPC-сервис с авторизацией по code signing
- [ ] Клиентские SDK: Swift `FoveaClient`, Python `fovea-py`, JS/TS `fovea-js`

---

## Фаза 9 — UI и оверлей `[~]`

- [x] Прозрачное click-through окно оверлея `GazeOverlayWindow` (60–120 Гц поверх всех пространств и fullscreen: точка взгляда, хвост, ореол неопределённости, кольцо dwell, HUD-кольцо армирования жеста, лупа Precision Zoom ×4, уголковый бейдж и тосты)
- [ ] Полноценное menu bar приложение в `FoveaApp`: статус, быстрые переключения режимов, индикатор активного управления
- [ ] Интерактивный мастер персональной калибровки (Quick / Standard / Precision) с живой `CoverageMap`
- [ ] Диагностическое окно (видео, лендмарки, кропы, векторы, тайминги) и тренажёр жестов
- [ ] Настройки, полная accessibility-управляемость взглядом, локализация RU/EN

---

## Фаза 10 — Управление курсором `[~]`

- [x] Режимы `off`, `magic` (MAGIC pointing), `absolute` (с `AXUIElement` snapping), `hybrid` (`CursorController.swift`)
- [x] Dwell-клик с привязкой к AX-элементу, кольцом прогресса и refractory
- [x] Precision Zoom ×4, клик с клавишей/веками, скролл (edge scroll + окно под взглядом)
- [x] Безопасность: абсолютный приоритет физической мыши, kill-switch (`⌃⌥⌘G`), watchdog, ограничение скорости, `off` при старте
- [ ] Живые интеграционные испытания на реальных приложениях macOS

---

## Фаза 11 — Жесты и управление музыкой `[~]`

- [x] 4-слойный defense-in-depth движок `GestureEngine` (адаптивный EMA-baseline, фильтр физиологических морганий `60–240 мс`, cross-inhibition по `jawOpen`/`mouthSmile`/скорости головы/трекингу, FSM + sleep-cap `> 1.2 с`) — ADR-017
- [x] 10 жестов (`leftWink`, `rightWink`, `deliberateLongBlink`, `doubleBlink`, `tripleBlink`, `eyebrowRaiseHold`, `headTiltLeft/Right`, `headNod`, `headShake`), уровни `.strict` / `.balanced` / `.armedOnly`
- [x] Выделенный **Music Control Mode** (`.music`, вход тройным морганием или хоткеем) + `SystemMediaKeySender` (`NX_KEYTYPE_*`)
- [x] 1-часовой детерминированный стресс-симулятор `GestureStressSimulator`
- [ ] Живая многочасовая верификация на реальной камере и UI тренажёра жестов

---

## Фаза 12 — Оценка и бенчмарки `[~]`

- [x] Синтетические стенды (`SyntheticFaceRig`, `GestureStressSimulator`) и генератор золотых эталонов (`golden_outputs.json`, `test_face_60fps.mp4`)
- [ ] Команды `foveacli bench`, `eval`, `video`, `gestures-sim` в едином CLI-отчёте
- [ ] Живые протоколы 3.1 (сетка 5×5), **3.2 (инвариантность к позе)**, 3.3 (устойчивость ≥10 человек), 3.4 (физическая задержка 240 fps), 3.5 (часовой дрейф)
- [ ] Честное сравнение с baseline WebGazer и регресс-гейт в CI

---

## Фаза 13 — Производительность и энергия `[~]`

- [x] Zero-copy `CVPixelBuffer` → `CVMetalTextureCache` → `MetalNormalizer` (**0.23 мс** warp, **0.20 мс** ROI crop на M4 Max)
- [ ] Финальные ANE-замеры всех 5 моделей (`[замеряется]`), подтверждение < 12 мс/кадр (цель < 5 мс на MobileOne) и 100% размещения на ANE
- [ ] Профилирование энергии (`powermetrics` < 3 Вт), RSS < 400 МБ на 8-часовой сессии, режимы батареи и теплового троттлинга

---

## Фаза 14 — Упаковка и релиз `[~]`

- [x] `scripts/build-app.sh`: сборка самодостаточного `build/Fovea.app` (Info.plist, entitlements, модели, `codesign --verify`)
- [x] **ADR-007 закрыт:** коммерчески чистый стек Apache-2.0 + MIT (`MobileOne-S0`)
- [ ] Developer ID подпись + нотаризация + stapling + DMG + Sparkle
- [ ] Аудит приватности, пользовательская документация, NOTICE со всеми лицензиями

---

## Фаза 15 — Продвинутое `[~]`

- [x] Неявная онлайн-докалибровка по кликам мыши (`ImplicitBiasAdapter`)
- [x] Multi-display геометрия (`ScreenResolver`) и поддержка `60–120 fps` внешних/Continuity камер (`FormatSelector`)
- [x] Кинематическое упреждение и ProMotion интерполяция (`HighRatePredictor`)
- [ ] Screen-content refinement (ScreenCaptureKit / GazeRefineNet), multi-user автовыбор профиля, UVC XU управление экспозицией, исследовательский экспорт

---

## Фаза 16 — Windows-версия и эмуляция Tobii — **отложено**

Отдельный проект, начинается **только после полной готовности macOS-системы**.
Подробности и условия старта — в [TOBII_EMULATION.md](TOBII_EMULATION.md).

---

## Открытые вопросы

| # | Вопрос | Статус | Где решается |
|---|---|---|---|
| 1 | Лицензия gaze-модели для коммерческой сборки | **Закрыт** (`MobileOne-S0` MIT) | ADR-007, ADR-016 |
| 2 | Юридическая позиция по Stream Engine шиму | Открыт (только фаза 16 / уровень B) | TOBII_EMULATION §3 |
| 3 | Достаточна ли точность радужки MediaPipe или нужна своя голова уточнения | Открыт (решается живым замером) | Фаза 3.1 / 12 |
| 4 | Угол крышки θ: доступность датчика и роль в геометрии | **Закрыт** (`LidAngleSensor` живой; встроенный экран — жёсткое тело) | ADR-015, HARDWARE_FINDINGS §10 |
| 5 | Нужен ли слой C (латентная адаптация) или хватает A+B + `ImplicitBiasAdapter` | Открыт (решается замером T1) | Фаза 6 / 12 |
| 6 | Точность Zero-Calibration и персональной калибровки на реальных пользователях (T1/T3) | В работе (нужны живые сессии 3.1–3.2) | Фаза 6 / 12 |
| 7 | Вклад роговичного отражения для внешних мониторов | Отложен (опция фазы 6/15) | ADR-014 |
