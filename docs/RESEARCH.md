# Обзор современных решений и обоснование выбранного пайплайна

Дата обзора: **2026-08-04**.

## 1. Три класса методов

### 1.1 Модельные с ИК-подсветкой (Pupil–Corneal Reflection, PCCR)
Так работают Tobii, EyeLink, Pupil Labs. ИК-светодиоды дают блики (glints) на роговице;
по геометрии «зрачок ↔ блики» восстанавливается оптическая ось глаза в 3D. Точность 0.3–0.5°,
устойчивость к позе головы отличная.

**Почему не наш путь:** требует ИК-подсветки и ИК-камеры (обычный сенсор с IR-cut фильтром
их не видит). Требование задачи — **без специального оборудования**.

Побочный вывод: PCCR даёт нам *референс* — то, к чему приближаемся, и *объяснение*, почему
у нас будет хуже: у нас нет физического якоря в виде бликов, только внешний вид.

### 1.2 Модельные без ИК (геометрия зрачка/лимба в видимом свете)
Восстановление оптической оси по эллипсу лимба/зрачка + модель глазного яблока.
Работает, но: край радужки в видимом свете размыт, у тёмных радужек контраст зрачок/радужка
близок к нулю, эллипс лимба частично перекрыт веками. Ошибка обычно 2–4°, резко растёт
при больших углах.

**Роль в нашем пайплайне:** не основной оценщик, но **сильный геометрический сигнал**:
диаметр радужки даёт метрический масштаб (см. §4), а положение центра радужки в глазнице —
дешёвый и очень отзывчивый признак, который мы используем как вход персональной модели и
для темпоральной согласованности.

### 1.3 Appearance-based (нейросеть по изображению лица/глаз) — основной путь
Сеть напрямую регрессирует направление взгляда из нормализованного изображения.
Именно здесь сосредоточен весь прогресс 2019–2026.

## 2. Состояние SOTA (angular error, ниже — лучше)

| Метод | Год | MPIIFaceGaze | EYEDIAP | Gaze360 | ETH-XGaze | Заметки |
|---|---|---|---|---|---|---|
| iTracker / GazeCapture | 2016 | — | — | — | — | Прямо в координаты экрана, мобильные |
| FullFace / Spatial weights | 2017 | 4.8° | 6.0° | — | — | Классика |
| Dilated-Net, RT-GENE | 2018 | 4.4° | 6.0° | — | — | |
| ETH-XGaze baseline (ResNet-50) | 2020 | — | — | — | ~4.5° | Ввёл датасет с экстремальными позами |
| FAZE (few-shot) | 2019 | — | — | — | — | 3.18° на GazeCapture с 3 сэмплами |
| GazeTR-Hybrid | 2022 | 4.00° | 5.17° | 10.6° | — | Первый трансформер |
| UniGaze (MAE ViT, large-scale pretrain) | 2025 | — | — | — | — | Прорыв в **кросс-доменной** обобщаемости |
| GazeFormer-MoE / GMGaze (CLIP + MoE) | 2026 | **2.49°** | **3.22°** | **10.16°** | **1.44°** | Текущий SOTA, KBS 2026 |

Важные оговорки к таблице, без которых цифры вводят в заблуждение:

1. **Within-dataset ≠ реальность.** 1.44° на ETH-XGaze — это обучение и тест на одном
   датасете, одной оптике, одном освещении. В кросс-доменном режиме (обучились на X,
   тестируем на Y) те же модели дают 5–8°. Наш реальный сценарий — именно кросс-домен
   (новая камера, новый человек, новый свет).
2. **Angular error ≠ ошибка точки на экране.** Это ошибка *направления*. Точка на экране
   зависит ещё и от точности 3D-позиции глаза и от геометрии «камера↔экран». Ошибка в
   оценке дистанции в 2 см при взгляде под 20° даёт ~7 мм смещения точки — сравнимо с
   вкладом самой сети.
3. **Gaze360 ~10°** — потому что там есть затылки и профили; для нашей задачи (человек
   смотрит в экран) релевантны XGaze/MPII/EYEDIAP.

**Вывод для проекта:** гнаться за within-dataset SOTA бессмысленно. Приоритеты —
(а) кросс-доменная устойчивость базовой модели → **UniGaze-подобный MAE-претрейн ViT**;
(б) **персональная калибровка**, которая сокращает ошибку сильнее любой смены архитектуры.

## 3. Что даёт персонализация (главный рычаг)

- **FAZE** (NVIDIA/ETH, ICCV 2019): disentangling encoder + мета-обучение → адаптация по
  **3 сэмплам**, 3.18° на GazeCapture (−19% к предыдущему SOTA).
- **Google, Nature Communications 2020** («Accelerating eye movement research via accurate
  and affordable smartphone eye tracking»): базовая CNN + **персональная SVR-регрессия по
  предпоследним признакам**; ошибка **0.46 см** на экране телефона на дистанции 25–40 см
  (≈0.6–1.0°), сопоставимо с мобильными трекерами за $10k+. Ключевой урок: **лёгкая
  персональная надстройка над замороженной базовой сетью работает лучше, чем дообучение
  всей сети** — не переобучается на 20 точках.
- **Linden et al. (Tobii), ICCVW 2019** «Learning to Personalize»: персональные эмбеддинги
  пользователя, обучаемые вместе с базовой сетью.

**Вывод:** архитектура калибровки — трёхслойная (физиология → регрессия остатков →
опциональная латентная адаптация), см. [CALIBRATION.md](CALIBRATION.md#уровень-3--персональная-калибровка).

## 4. Метрический масштаб без датчика глубины

Чтобы построить луч взгляда, нужна **3D-позиция глаза в метрах**, а монокулярная камера
без известного размера объекта даёт сцену с точностью до масштаба.

Варианты и выбор:

| Способ | Точность | Проблема |
|---|---|---|
| Канонический 3D-меш лица + PnP | ±5–10% | Лица людей различаются по размеру на ±8% → систематическая ошибка дистанции |
| **Диаметр радужки** (горизонтальный, ~11.7 мм) | **±2–3%** | Межличностная σ всего ≈0.5 мм (0.4%), это самый стабильный антропометрический размер у человека |
| Межзрачковое расстояние (IPD) | ±6% | σ ≈ 3–4 мм, зависит от пола/этничности |
| Стерео / TrueDepth | ±1% | **Нет на MacBook** |
| Оценка масштаба в персональной калибровке | ±1–2% | Требует калибровки, но она у нас и так есть |

**Решение:** гибрид. Стартовый масштаб — по диаметру радужки (работает сразу, без калибровки),
затем во время персональной калибровки масштаб персональной 3D-модели лица **оценивается
совместно** с остальными параметрами (bundle adjustment по точкам калибровки). Дальше
радужка служит для контроля дрейфа и как признак дистанции. Детали — [GEOMETRY.md](GEOMETRY.md#метрический-масштаб).

## 5. Нормализация данных — обязательный слой

Zhang, Sugano, Bulling, «Revisiting Data Normalization for Appearance-Based Gaze Estimation»
(ETRA 2018). Идея: виртуально повернуть и отмасштабировать камеру так, чтобы лицо всегда
оказывалось в каноническом положении на фиксированном расстоянии, с нулевым roll.
Сеть тогда учит только зависимость «внешний вид → взгляд», а не «взгляд + поза + дистанция».
Ревизия 2018 года убрала масштабирующий множитель из матрицы нормализации → выигрыш 9.5–32.7%.

Без нормализации сеть обязана выучить всё многообразие поз — именно это и не вытягивает
WebGazer. С нормализацией инвариантность к позе становится **геометрическим свойством
системы**, а не надеждой на обобщение сети. Это прямой ответ на главное требование задачи.

## 6. Темпоральные и контекстные методы

- **EVE / GazeRefineNet** (Park et al., ECCV 2020): уточнение точки взгляда по
  **содержимому экрана** — без разметки, за счёт корреляции движений глаз с изменениями на
  экране; 2.5° без калибровки. У нас — Phase 16 (продвинутая авто-рекалибровка).
- **Неявная (implicit) калибровка**: клики мышью, smooth pursuit за движущимися объектами,
  чтение текста — источники «бесплатных» меток во время обычной работы. Компенсируют дрейф
  без явных сессий калибровки.
- **CapStARE** (2025) и родственные — рекуррентные/капсульные архитектуры, использующие
  временну́ю согласованность; на 30 Гц выигрыш есть, но он меньше, чем от фильтрации
  событий (фиксация/саккада) на выходе.

## 7. Почему WebGazer не масштабируется

WebGazer (наш легаси-пример) делает так: берёт пиксельные патчи глаз (обычно 6×10 в
градациях серого) → вектор признаков → **ridge-регрессия прямо в координаты экрана (x, y)**,
обучаемая на кликах пользователя.

Фундаментальные ограничения:

1. **Нет 3D вообще.** Ни позы головы, ни дистанции, ни геометрии экрана. Отображение
   «пиксели глаза → пиксели экрана» верно только для той позы головы, в которой калибровались.
   Сдвинулись на 5 см — всё поехало. Это в точности проблема, которую ставит задача.
2. **Линейная модель** на сырых пикселях: нелинейная зависимость «поворот глаза → положение
   зрачка в кадре» аппроксимируется плохо.
3. **Признаки не инвариантны** к освещению, масштабу лица, наклону головы.
4. **Точность** в независимых замерах — порядка 3.5–4.5° при неподвижной голове; заявленные
   «~1°» достигаются только в идеальных условиях сразу после калибровки.
5. Лицензия **GPLv3/LGPLv3** — заражает при линковке, для коммерческого продукта неудобно.

Итог: WebGazer остаётся у нас в репозитории как **baseline для сравнения** в
[EVALUATION.md](EVALUATION.md), но ни строчки его подхода в архитектуру не переносится.

## 8. Эмуляция Tobii под Windows (перспектива)

Два принципиально разных уровня — оба исследованы, план в [TOBII_EMULATION.md](TOBII_EMULATION.md).

1. **USB HID Eye Tracker (стандарт).** Microsoft совместно с Tobii, EyeTech DS и Intel
   стандартизировали HID usage page для eye tracker'ов (Eye and Head Trackers). Устройство,
   реализующее этот дескриптор, Windows подхватывает **штатным драйвером**, и оно сразу
   работает с Windows Eye Control и любым HID-совместимым потребителем. Это чистый,
   легальный и не зависящий от Tobii путь. **Рекомендуемый основной.**
2. **Tobii Stream Engine ABI-шим.** Своя реализация публичного C-API `tobii_stream_engine`
   (перечисление устройств, подписка на `gaze_point`, `gaze_origin`, `head_pose`), которую
   подхватывают игры и приложения через Tobii Game Integration. Покрывает существующую
   экосистему игр. Требует аккуратности с товарным знаком и именами файлов — детали и
   правовые оговорки в отдельном документе.

## Источники

- [UniGaze: Towards Universal Gaze Estimation via Large-scale Pre-Training (arXiv 2502.02307)](https://arxiv.org/abs/2502.02307) · [код](https://github.com/ut-vision/UniGaze)
- [GMGaze: MoE-Based Context-Aware Gaze Estimation with CLIP and Multiscale Transformer (arXiv 2605.00799)](https://arxiv.org/abs/2605.00799)
- [GazeFormer-MoE (arXiv 2601.12316)](https://arxiv.org/html/2601.12316)
- [Few-Shot Adaptive Gaze Estimation, FAZE (arXiv 1905.01941)](https://arxiv.org/abs/1905.01941) · [NVIDIA](https://research.nvidia.com/labs/amri/publication/park2019few/)
- [Revisiting Data Normalization for Appearance-Based Gaze Estimation (MPI-INF)](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/gaze-based-human-computer-interaction/revisiting-data-normalization-for-appearance-based-gaze-estimation)
- [Accelerating eye movement research via accurate and affordable smartphone eye tracking (Nature Communications 11:4553)](https://www.nature.com/articles/s41467-020-18360-5)
- [Learning to Personalize in Appearance-Based Gaze Tracking, Tobii (ICCVW 2019)](https://openaccess.thecvf.com/content_ICCVW_2019/papers/GAZE/Linden_Learning_to_Personalize_in_Appearance-Based_Gaze_Tracking_ICCVW_2019_paper.pdf)
- [Towards End-to-end Video-based Eye-Tracking, EVE/GazeRefineNet (ETH AIT)](https://ait.ethz.ch/eve) · [код](https://github.com/swook/EVE)
- [ETH-XGaze dataset](https://www.researchgate.net/publication/346461386_ETH-XGaze_A_Large_Scale_Dataset_for_Gaze_Estimation_Under_Extreme_Head_Pose_and_Gaze_Variation)
- [CapStARE: Capsule-based Sequential Architecture for Robust and Efficient Gaze Estimation (arXiv 2509.19936)](https://arxiv.org/pdf/2509.19936)
- [1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems](https://www.researchgate.net/publication/254005010_1_Filter_A_Simple_Speed-based_Low-pass_Filter_for_Noisy_Input_in_Interactive_Systems)
- [Improving the Accuracy of Gaze Input, Stanford GUIDe (CSTR 2007-12)](https://hci.stanford.edu/cstr/reports/2007-12.pdf)
- [Optimizing Fixation Filters for Eye-Tracking on Small Screens (Frontiers)](https://www.frontiersin.org/articles/578439)
- [Deploying Transformers on the Apple Neural Engine](https://machinelearning.apple.com/research/neural-engine-transformers) · [Vision Transformers on ANE](https://machinelearning.apple.com/research/vision-transformers)
- [MediaPipe Face Landmarker (478 точек + 52 blendshape)](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
- [EyeTech DS + Microsoft: USB HID standard for eye tracking](https://blog.eyetechds.com/eyetech-ds-microsoft-work-together-to-release-usb-hid-standard-for-eye-tracking)
- [Tobii Stream Engine — Developer Zone](https://developer.tobii.com/product-integration/stream-engine/tutorial_csharp/) · [Tobii Game Integration](https://developer.tobii.com/pc-gaming/develop/tobii-game-integration/)
</content>
</invoke>
