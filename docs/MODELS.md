# Модели: зоопарк, прямая конверсия, лицензии

## 1. Состав пайплайна моделей

| Слот (`ModelSlot`) | Модель (`.mlpackage`) | Вход | Выход | Точность | Лицензия | Бюджет / ANE (M4 Max) |
|---|---|---|---|---|---|---|
| `FaceDetector` | BlazeFace short-range (`FaceDetector.mlpackage`) | `128×128` RGB `[-1, 1]` | `regressors [1,896,16]`, `classificators [1,896,1]` | fp16 | Apache-2.0 | **0.228 мс** (4,382 FPS; раз в ~30 кадров) |
| `FaceLandmarker` | MediaPipe FaceMesh v2 (`FaceLandmarker.mlpackage`) | `256×256` RGB `[0, 1]` | `landmarks [1,1434]` (`478×3`), `face_flag [1,1]` | fp16 | Apache-2.0 | **0.559 мс** (1,790 FPS; паритет 0.031 px) |
| `FaceBlendshapes` | MediaPipe Blendshapes (`FaceBlendshapes.mlpackage`) | `1×146×2` px | `blendshapes [1,52]` (ARKit) | **fp32** | Apache-2.0 | **0.158 мс** (6,320 FPS; паритет 1.6e-6) |
| `GazeNetFast` *(коммерческий)* | **MobileOne-S0 Gaze** (`MobileOneGaze.mlpackage`) | `448×448` RGB (ImageNet) | `yaw_logits [1,90]`, `pitch_logits [1,90]` | fp16 | **MIT** | **0.863 мс** (1,159 FPS; паритет 0.20°) |
| `GazeNetAccurate` *(research)* | **UniGaze-B16** (`UniGazeB16.mlpackage`) | `224×224` RGB (Zhang 2018) | `gaze_pitch_yaw [1,2]` (рад) | fp16 | MG-NC-RAI-2.0 | **4.274 мс** (234 FPS; паритет 0.040°) |
| `GeometricIris` | 3D-луч радужки (`GeometricIrisGaze`) | 478+10 лендмарков | бинокулярные `GazeRay` | fp64 | Apache-2.0 | **> 300 FPS** *(0 весов)* |

Все нейросети запускаются через `Core ML` (`MLProgram`, `computeUnits = .cpuAndNeuralEngine`),
оставляя GPU для `MetalNormalizer` (**0.23 мс** варп + **0.20 мс** ROI-кроп) и 120-Гц оверлея.

## 2. Архитектура моделей и трёхдвижковая стратегия взгляда (ADR-016)

### FaceDetector
- **BlazeFace short-range** (`face_detector.tflite` → `FaceDetector.mlpackage`, 224 КБ, Apache-2.0):
  896 якорей (сетка 16×16×2 + 8×8×6), даёт bbox и 6 ключевых точек (глаза, нос, рот, козелки)
  для стабильного выравнивания ROI по линии глаз. Якоря декодируются нативно в `BlazeFaceRunner.swift`.
- Резервный детектор: `AppleVisionFaceDetector` (`VNDetectFaceRectanglesRequest`, ноль файлов).

### FaceLandmarker + FaceBlendshapes + канонический 3D-меш
- **MediaPipe Face Landmarker v2** (`FaceLandmarker.mlpackage`, Apache-2.0):
  **478 3D-точек** — 468 точек лица плюс **10 точек радужки** (по 5 на глаз: центр `468`/`473`
  и 4 точки лимба). Обеспечивает метрический масштаб по диаметру радужки `11.7 мм` и точный
  эллипс лимба (`IrisScaleEstimator`).
- **MediaPipe Face Blendshapes** (`FaceBlendshapes.mlpackage`, Apache-2.0):
  считается не по изображению, а по 146 отобранным 2D-лендмаркам и выдаёт **52 ARKit-блендшейпа**
  (`eyeBlinkLeft/Right`, `jawOpen`, `mouthSmileLeft/Right`, `browInnerUp/OuterUp*` и др.)
  для `BlinkDetector` и анти-FP движка жестов `GestureEngine`.
- **Канонический 3D-меш:** точные 468 3D-вершин (мм) и 33 Procrustes-веса извлечены напрямую
  из `geometry_pipeline_metadata_landmarks.binarypb` в `CanonicalFaceData.swift`.
- **Дальнейшее развитие (фаза 3.1):** собственная субпиксельная голова уточнения эллипса лимба
  на кропе глаза высокого разрешения.

### GazeNet — два нейросетевых движка + геометрический 3D-луч

`VisionEngine` (`GazeNetRunner.swift`) поддерживает переключение и слияние трёх движков
(`GazeModelKind`: `.mobileOneS0`, `.uniGazeB16`, `.geometricIrisOnly`, `.hybridFusion`):

1. **`MobileOne-S0 Gaze` (`MobileOneGaze.mlpackage`) — коммерчески безопасный движок по умолчанию (MIT):**
   - Источник: `yakhyo/gaze-estimation` на репараметризованной архитектуре **Apple MobileOne-S0**
     (в инференсе свёрнута в единые `Conv2d + ReLU` блоки, идеально ложится на ANE).
   - Выход — **90 бинов классификации** (`4°` шаг, сдвиг `−180°`) для `yaw_logits` и `pitch_logits`.
   - `MobileOneGazeRunner.decodeBinDistribution` вычисляет через численно устойчивый softmax
     сразу три величины:
     - непрерывный ожидаемый угол `μ = Σ p_i · θ_i`,
     - **естественную гетероскедастическую неопределённость** `σ = √(Σ p_i · (θ_i − μ)²)`,
     - нормированную энтропийную уверенность `confidence = faceConf · (1 − H / log 90)`.
   - Спроектирован под ~1 мс на ANE (`> 120 FPS` на всём пайплайне) и **закрывает коммерческий
     блокер ADR-007**.

2. **`UniGaze-B16` (`UniGazeB16.mlpackage`) — SOTA исследовательский / высокоточный движок:**
   - Источник: `UniGaze/UniGaze-models` (`unigaze_b16_joint.safetensors`), ViT-B/16 с MAE-претрейном,
     совместно обученная на ETH-XGaze, MPIIFaceGaze, Gaze360 и GazeCapture.
   - Вход: `224×224` RGB-кроп после перспективной нормализации Zhang 2018 (`f_n = 960, d_n = 600 мм`,
     ImageNet-нормализация вшита внутрь Core ML модели).
   - Выход: `[pitch, yaw]` в радианах в NCS; неопределённость `σ` масштабируется по уверенности
     лица и измеренной лапласианом резкости кропа (`measureCropQuality`).
   - ⚠️ Лицензия **`MG-NC-RAI-2.0`** (только некоммерческое/исследовательское использование).

3. **Геометрический 3D-движок по радужке (`GeometricIrisGaze`, Apache-2.0):**
   - Строит бинокулярные 3D-лучи пересечением обратного луча через центр радужки со сферой
     глазного яблока `R = 12.0 мм` вокруг `c_eye^c` ([GEOMETRY.md §6](GEOMETRY.md)).
   - Работает на скорости **> 300 FPS**, не требует весов GazeNet; используется для
     гибридного слияния (`hybridFusion`, взвешивание по `1/σ²`) и как мгновенный fallback.

## 3. Лицензии (ADR-007 закрыт)

| Актив | Лицензия | Коммерческое использование | Статус в поставке |
|---|---|---|---|
| `FaceDetector` (BlazeFace) | Apache-2.0 | ✅ | В базовой сборке |
| `FaceLandmarker` (FaceMesh v2) | Apache-2.0 | ✅ | В базовой сборке |
| `FaceBlendshapes` (52 ARKit) | Apache-2.0 | ✅ | В базовой сборке |
| `GeometricIrisGaze` (3D-луч) | Apache-2.0 | ✅ | В базовой сборке |
| **`MobileOne-S0 Gaze`** | **MIT** | **✅** | **В базовой коммерческой сборке (закрывает ADR-007)** |
| `UniGaze-B16` (`unigaze_b16_joint`) | `MG-NC-RAI-2.0` | ❌ некоммерческое | Опциональная research-сборка (`commercialUse: false`) |
| ETH-XGaze / MPIIFaceGaze / Gaze360 / GazeCapture | Research-only | ❌ для нового обучения | Только для офлайн-валидации / research |
| WebGazer (легаси-референс) | GPLv3/LGPLv3 | ❌ (не линкуется) | Изолирован в `WebGazer-master/` |

**Итог по ADR-007:** коммерческая сборка Fovea полностью опирается на Apache-2.0 + MIT стек
(`FaceDetector` + `FaceLandmarker` + `FaceBlendshapes` + `MobileOneGaze` + `GeometricIrisGaze`),
что снимает блокер релиза Фазы 14. Протокольный интерфейс `VisionEngine` сохраняет возможность
добавить в будущем собственную модель, обученную на 100% синтетических данных.

## 4. Прямая конверсия в Core ML (без `tf2onnx`)

> **Обновление R&D (2026-11-21):** Ранее планировавшаяся цепочка
> `tflite → tf2onnx → onnx2torch → coremltools` оказалась хрупкой из-за несовместимостей
> `tf2onnx` с TFLite float16/PReLU графами и **полностью заменена прямой конверсией**.

Инструментарий живёт в `tools/fovea_tools/` (управляется через `uv`, не входит в рантайм):

### 4.1 MediaPipe TFLite → PyTorch → Core ML (`tflite_parser.py` + `convert_mediapipe.py`)

Вместо промежуточного ONNX реализован собственный парсер FlatBuffer-схемы TFLite
(`tflite_parser.py`) и прямой транслятор операторов в нативный PyTorch NCHW-модуль
(`TFLiteCNNModule` в `convert_mediapipe.py`), который трассируется в `coremltools` (`MLProgram`):

```
.tflite (FlatBuffer) ──▶ tflite_parser.py ──▶ PyTorch (NCHW) ──▶ coremltools ──▶ .mlpackage (MLProgram)
                                                                                       │
                     ai_edge_litert.Interpreter  ◀──── строгая проверка паритета ──────┘
```

Ключевые инженерные детали, подтверждённые при конверсии:
- **Свёртка `DEQUANTIZE` весов float16** в float32 выполняется при парсинге графа,
  сохраняя точный TFLite `SAME`-паддинг (`_same_padding_2d`).
- **`PRELU×69` в `FaceLandmarker`:** поддерживаются и нативный PReLU, и ANE-дружественная
  декомпозиция через ReLU (`relu_decomp`), с автоматическим выбором наиболее быстрого и
  точного варианта на ANE.
- **`FaceBlendshapes` в `float32`:** преднамеренно собирается в `float32`, а не `fp16` —
  входной слой нормализации возводит в квадрат пиксельные координаты кадра `1760×1328` / 4K,
  что переполняет `fp16` (`max = 65504`); в `fp32` ошибка паритета равна нулю при времени ~0.15 мс.
- **Вшитый препроцессинг:** для `FaceDetector` (`ImageType(scale=1/127.5, bias=[-1,-1,-1])`) и
  `FaceLandmarker` (`ImageType(scale=1/255.0)`) нормализация встроена прямо в входной узел Core ML.
- **Проверка паритета:** каждый `.mlpackage` прогоняется против эталонного
  `ai_edge_litert.Interpreter` на реальных студийных портретах и синтетических входах.

### 4.2 Gaze-модели PyTorch → Core ML (`convert_gaze.py`)

- **`MobileOne-S0 Gaze`:** веса репараметризуются из multi-branch training-блоков в единые
  инференсные `Conv2d + ReLU` (`MobileOneBlockInfer`), внутрь графа вшивается точная
  ImageNet-нормализация (`mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]`), выполняется
  конверсия в `fp16` `.mlpackage` и проверка паритета против PyTorch и официального ONNX.
- **`UniGaze-B16`:** веса `unigaze_b16_joint.safetensors` конвертируются в `fp16` `.mlpackage`
  (включая ANE-friendly 4D-вариант attention) с вшитой ImageNet-нормализацией и строгой проверкой
  углового паритета (`медиана < 0.05°, максимум < 0.3°`).
- **Обход ограничений `Kraken Disk`:** сохранение всех `.mlpackage` выполняется во временный
  локальный каталог `/tmp` с последующим `shutil.copytree` в `models/`.

### 4.3 Генерация манифеста и золотых эталонов (`generate_assets_and_manifest.py`)

Скрипт `tools/fovea_tools/generate_assets_and_manifest.py` прогоняет все 5 `.mlpackage`
сквозным пайплайном на референсных портретах и 60-кадровом видео `test_face_60fps.mp4`,
сохраняет `models/test_assets/golden_outputs.json` для кросс-проверки Swift-рантайма и
формирует `models/manifest.json` с детерминированными SHA-256 хешами и ANE-бенчмарками.

### 4.4 Загрузка и кэш компиляции в рантайме (`ModelRegistry.swift`)

Несмотря на наличие `coremlcompiler` в полном Xcode, рантайм сохраняет компиляцию `.mlpackage`
через `MLModel.compileModel(at:)` с дисковым кэшем в `~/Library/Caches/Fovea/CompiledModels/`
(ключ по содержимому и mtime) и обязательным прогревом (`warmUp(iterations: 2)`), чтобы
первый живой кадр шёл с полной скоростью ANE, а модели можно было обновлять без пересборки.

## 5. Манифест и проверка целостности (`models/manifest.json`)

Модели не коммитятся в git. `ModelRegistry` ищет каталог `models/` по приоритету: явный путь →
`FOVEA_MODELS_DIR` → `Bundle.main.resourceURL/models` → `~/Library/Application Support/Fovea/models`
→ локальный `models/` репозитория. SHA-256 считается детерминированно по отсортированным файлам
внутри `Data/com.apple.CoreML/`:

```json
{
  "schemaVersion": 1,
  "targetPlatform": "macOS 14+ (Apple Silicon, MLProgram, CPU_AND_NE)",
  "models": [
    {
      "slot": "FaceDetector",
      "filename": "FaceDetector.mlpackage",
      "license": "Apache-2.0",
      "commercialUse": true,
      "inputShape": [1, 3, 128, 128],
      "outputNames": ["regressors", "classificators"]
    },
    {
      "slot": "FaceLandmarker",
      "filename": "FaceLandmarker.mlpackage",
      "license": "Apache-2.0",
      "commercialUse": true,
      "inputShape": [1, 3, 256, 256],
      "outputNames": ["landmarks", "face_flag"]
    },
    {
      "slot": "FaceBlendshapes",
      "filename": "FaceBlendshapes.mlpackage",
      "license": "Apache-2.0",
      "commercialUse": true,
      "precision": "float32",
      "inputShape": [1, 146, 2],
      "outputNames": ["blendshapes"]
    },
    {
      "slot": "GazeNetFast",
      "filename": "MobileOneGaze.mlpackage",
      "license": "MIT",
      "commercialUse": true,
      "inputShape": [1, 3, 448, 448],
      "outputNames": ["yaw_logits", "pitch_logits"]
    },
    {
      "slot": "GazeNetAccurate",
      "filename": "UniGazeB16.mlpackage",
      "license": "MG-NC-RAI-2.0",
      "commercialUse": false,
      "inputShape": [1, 3, 224, 224],
      "outputNames": ["gaze_pitch_yaw"]
    }
  ]
}
```

## 6. Конвенции (фиксируются в манифесте, проверяются тестом)

Для каждой gaze-модели в `manifest.json` явно фиксируются:
- порядок выходов (`[pitch, yaw]` или `yaw_logits` / `pitch_logits` + число бинов, шаг, смещение),
- формула 3D-вектора взгляда в NCS: `g_n = (−cos(pitch)·sin(yaw), −sin(pitch), −cos(pitch)·cos(yaw))ᵀ`,
- инвариант взгляда в камеру: `(0, 0) → (0, 0, −1)ᵀ`,
- параметры нормализации Zhang 2018 (`d_n = 600 мм`, `f_n = 960`, `224×224`) и статистики ImageNet.

Юнит-тест round-trip (`normalize → denormalize == identity`) и тест «взгляд в объектив → `(0, 0, −1)`»
обязательны для каждого движка.
