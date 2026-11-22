# Протокол и API

Fovea отдаёт данные наружу тремя способами: XPC (нативные macOS-клиенты), WebSocket
(универсальный), Unix domain socket (низкая задержка, бинарный).

## 1. Модель данных

### `GazeSample` — основная единица

```jsonc
{
  "t":        1754308800.123456,   // время экспозиции кадра, CLOCK_MONOTONIC_RAW, сек
  "seq":      148213,              // монотонный счётчик кадров
  "state":    "tracking",          // tracking | noFace | blink | lowConfidence | offScreen | warming | paused
  "por": {                          // point of regard
    "displayID": 1,
    "x_pt": 812.4, "y_pt": 455.9,  // точки AppKit глобальной системы
    "x_mm": 161.8, "y_mm": 90.8,   // мм от левого верхнего угла активной области
    "sigma_pt": 22.3                // 1σ радиус неопределённости
  },
  "gaze": {                         // 3D, в координатах камеры (CCS), мм и единичные векторы
    "origin":  [12.4, -30.2, 552.1],
    "dir":     [-0.021, 0.114, -0.993],
    "sigma_deg": 0.82
  },
  "eyes": {
    "left":  {"origin": [...], "dir": [...], "openness": 0.94, "pupil_mm": 3.8, "valid": true},
    "right": {"origin": [...], "dir": [...], "openness": 0.92, "pupil_mm": 3.7, "valid": true}
  },
  "head": {
    "rotation": [w, x, y, z],      // кватернион HCS→CCS
    "translation": [x, y, z],      // мм
    "velocity": [...], "angularVelocity": [...],
    "distance_mm": 552.1
  },
  "event": {                        // классификация движения глаз
    "type": "fixation",             // fixation | saccade | pursuit | blink | unknown
    "id": 4471,                     // идентификатор текущей фиксации
    "duration_ms": 342,
    "centroid_pt": [810.2, 456.1]
  },
  "confidence": 0.93,
  "quality": {                      // диагностика, полезна клиенту и поддержке
    "landmarkScore": 0.97, "sharpness": 0.81, "brightness": 0.55,
    "poseInRange": true, "calibrated": true
  }
}
```

**Принципы формата:**
- Точка всегда идёт **с неопределённостью**. Клиент, игнорирующий `sigma`, получит
  дрожащий курсор — и это будет его выбор, а не наша скрытая ошибка.
- Есть и 2D (`por`), и полный 3D (`gaze`) — вторым пользуются те, кто строит свою геометрию.
- `state` отделён от `confidence`: «моргание» и «низкая уверенность» — разные ситуации,
  требующие разной реакции клиента.
- Время — момент **экспозиции**, не момент отправки. Иначе клиент не может корректно
  синхронизировать со своими событиями.

### Прочие сообщения
`SessionInfo` (геометрия экранов, профиль, версии моделей), `CalibrationState`,
`GestureEvent`, `FixationEnd`, `Diagnostics` (FPS, времена стадий, температура/энергия).

## 2. Транспорты

### 2.1 XPC (`dev.fovea.daemon`)
Для macOS-приложений. Типизированный интерфейс через `NSXPCInterface`, доставка
через `Combine`/`AsyncStream`. Минимальная задержка, авторизация через code signing
requirement клиента.

### 2.2 WebSocket (`ws://127.0.0.1:8420`)
Основной универсальный транспорт.

```
→ {"op":"subscribe","streams":["gaze","events","gestures"],"rate":30,"format":"json"}
← {"op":"hello","version":"1.0.0","session":{...}}
← {"op":"gaze","d":{...}}
```

- По умолчанию слушает **только loopback**.
- Внешние подключения — явным включением + токен (`Authorization: Bearer`).
- `format: "binary"` переключает на компактный бинарный кадр (§3) — для высоких частот
  и для клиентов, чувствительных к задержке.
- Поддержка downsampling (`rate`) и режима «только события» — чтобы клиенты вроде
  аналитики не тянули 30 сэмплов/с.

### 2.3 Unix domain socket (`~/Library/Application Support/Fovea/fovead.sock`)
Тот же бинарный протокол, минимальные накладные расходы. Для локальных
высокопроизводительных потребителей.

## 3. Бинарный кадр

Фиксированный layout, little-endian, 128 байт. Без парсинга JSON на горячем пути:

```
offset size  field
0      4     magic 'FVG1'
4      2     version
6      2     flags (state, valid bits)
8      8     t (float64, monotonic sec)
16     4     seq (uint32)
20     4     displayID
24     8     por x_pt, y_pt (float32 ×2)
32     4     sigma_pt
36     12    gaze origin (float32 ×3)
48     12    gaze dir (float32 ×3)
60     4     sigma_deg
64     16    head quaternion
80     12    head translation
92     4     confidence
96     4     event type + id packed
100    28    reserved
```

## 4. Клиентские SDK

| SDK | Статус | Назначение |
|---|---|---|
| Swift (`FoveaClient`) | Phase 8 | Нативные приложения, XPC/WS |
| Python (`fovea-py`) | Phase 8 | Исследования, анализ, интеграция с ML |
| JS/TS (`fovea-js`) | Phase 8 | Веб-приложения через WS |
| C (`libfovea`) | По необходимости | Интеграция из C/C++/Rust-приложений |

## 5. Совместимость и версионирование

- Семантическое версионирование протокола; `hello` содержит версию, клиент может
  отказаться.
- Обратно совместимые добавления — новые поля JSON (клиенты обязаны игнорировать
  незнакомые). Бинарный формат расширяется только в `reserved`.
- Ломающие изменения — новый `magic` / мажорная версия, старая поддерживается ≥ 2 релиза.

## 6. Управляющий API

```
{"op":"calibrate","mode":"full"|"quick"|"validate"}
{"op":"setCursorMode","mode":"off"|"magic"|"absolute"|"hybrid"}
{"op":"setProfile","id":"..."}
{"op":"pause"} / {"op":"resume"}
{"op":"getDiagnostics"}
```

Управляющие операции требуют повышенных прав клиента (для WS — токен с областью
`control`, не только `read`). Причина очевидна: клиент, умеющий двигать курсор, —
это клиент, умеющий управлять машиной.
</content>
</invoke>
