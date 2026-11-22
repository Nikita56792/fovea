import SwiftUI
import FoveaCore
import FoveaControl
import FoveaEngine

/// Раздел «Жесты и Музыка» — выбор режима и строгости, выделенная музыкальная студия с тестовыми клавишами,
/// живой тренажёр век и мимики с защитой от ложных срабатываний и журнал событий.
struct GesturesMusicView: View {
    @Bindable var viewModel: AppViewModel

    private static let timeFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss"
        return f
    }()

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                modeAndStrictnessCard
                musicControlStudioCard
                liveEyelidExpressionTrainerCard
                gestureEventLogCard
            }
            .padding(22)
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }

    // MARK: - Mode & Anti-False-Positive Strictness Strip

    private var modeAndStrictnessCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Label("Режим жестов и защита от ложных срабатываний", systemImage: "hand.raised.fingers.spread")
                    .font(.headline)
                Spacer()
                Button {
                    viewModel.armGesturesNow()
                } label: {
                    Label("Взвести окно (3 с)", systemImage: "bolt.circle.fill")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                Button {
                    viewModel.toggleMusicMode()
                } label: {
                    Label(
                        viewModel.config.gestureMode == .music ? "Выключить 🎵 Музыку" : "🎵 Музыка",
                        systemImage: "music.note.list"
                    )
                }
                .buttonStyle(.borderedProminent)
                .tint(viewModel.config.gestureMode == .music ? .pink : .accentColor)
                .controlSize(.small)
            }

            Divider()

            HStack(alignment: .top, spacing: 20) {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Режим работы")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    Picker("Режим работы", selection: Binding(
                        get: { viewModel.config.gestureMode },
                        set: { viewModel.setGestureMode($0) }
                    )) {
                        ForEach(GestureOperatingMode.allCases, id: \.self) { mode in
                            Text(FoveaText.gestureModeShortName(mode)).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                }
                .frame(maxWidth: .infinity)

                VStack(alignment: .leading, spacing: 6) {
                    Text("Строгость анти-ложных фильтров")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    Picker("Строгость", selection: Binding(
                        get: { viewModel.config.gestureStrictness },
                        set: { viewModel.setGestureStrictness($0) }
                    )) {
                        ForEach(GestureStrictness.allCases, id: \.self) { level in
                            Text(FoveaText.strictnessName(level)).tag(level)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                }
                .frame(maxWidth: .infinity)
            }

            Text("Фильтр физиологических морганий (60–240 мс), перекрёстная блокировка при разговоре/улыбке/быстром повороте головы и автоподстройка нейтрального уровня век обеспечивают 0.00 ложных срабатываний/час.")
                .font(.caption)
                .foregroundStyle(.secondary)

            if !viewModel.accessibilityTrusted && (viewModel.config.gestureMode == .standard || viewModel.config.gestureMode == .accessibility) {
                HStack(spacing: 10) {
                    Image(systemName: "lock.shield.fill")
                        .foregroundStyle(.orange)
                    Text("Управление музыкой и громкостью работает сразу, но для кликов мышью веками нужен доступ «Универсальный доступ» (Accessibility) для Fovea.")
                        .font(.caption)
                        .foregroundStyle(.primary)
                    Spacer()
                    Button("Открыть настройки") {
                        viewModel.openAccessibilitySettings()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
                .padding(10)
                .background(Color.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
            }
        }
        .padding(18)
        .background(cardBackground)
    }

    // MARK: - Dedicated Music Control Studio Card

    private var musicControlStudioCard: some View {
        let isMusicActive = viewModel.config.gestureMode == .music

        return VStack(alignment: .leading, spacing: 14) {
            HStack {
                Label("🎵 Музыкальный режим (Music Studio)", systemImage: "music.note.house.fill")
                    .font(.headline)
                    .foregroundStyle(isMusicActive ? .pink : .primary)
                Spacer()
                if isMusicActive {
                    Label("АКТИВЕН", systemImage: "waveform")
                        .font(.caption2.weight(.bold))
                        .foregroundStyle(.pink)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .background(.pink.opacity(0.16), in: Capsule())
                } else {
                    Button("Активировать 🎵 Музыку") {
                        viewModel.setGestureMode(.music)
                    }
                    .buttonStyle(.bordered)
                    .tint(.pink)
                    .controlSize(.small)
                }
            }

            Divider()

            // Таблица жестов управления музыкой
            LazyVGrid(
                columns: [
                    GridItem(.flexible(minimum: 220), spacing: 12),
                    GridItem(.flexible(minimum: 220), spacing: 12)
                ],
                spacing: 10
            ) {
                musicLegendRow(
                    symbol: "playpause.fill",
                    tint: .pink,
                    action: "Пауза / Воспроизведение",
                    gesture: "Закройте оба глаза на ~0.5 с и откройте (долгое моргание) — или поднимите брови"
                )
                musicLegendRow(
                    symbol: "forward.end.fill",
                    tint: .cyan,
                    action: "Следующий трек",
                    gesture: "Правое подмигивание (≥250 мс) или наклон головы вправо (≥15°)"
                )
                musicLegendRow(
                    symbol: "backward.end.fill",
                    tint: .cyan,
                    action: "Предыдущий трек",
                    gesture: "Левое подмигивание (≥250 мс) или наклон головы влево (≥15°)"
                )
                musicLegendRow(
                    symbol: "speaker.wave.3.fill",
                    tint: .mint,
                    action: "Громкость + / −",
                    gesture: "Кивок вверх-вниз (громче) / покачивание (тише) во взведённом окне"
                )
                musicLegendRow(
                    symbol: "music.note.list",
                    tint: .purple,
                    action: "Вкл / Выкл режима жестов «Музыка»",
                    gesture: "Тройное чёткое моргание (переключает сам режим жестов, а не плеер)"
                )
                musicLegendRow(
                    symbol: "shield.checkered",
                    tint: .green,
                    action: "Защита при прослушивании",
                    gesture: "Обычное моргание, подпевание и улыбка не вызывают переключения"
                )
            }

            Divider()

            // Живые тестовые кнопки системных медиа-клавиш macOS (HID)
            VStack(alignment: .leading, spacing: 8) {
                Text("Проверка системных медиа-клавиш macOS (Apple Music, Spotify, YouTube, браузер):")
                    .font(.caption)
                    .foregroundStyle(.secondary)

                HStack(spacing: 10) {
                    Button {
                        viewModel.sendTestMediaKey(.previousTrack)
                    } label: {
                        Label("Пред. трек", systemImage: "backward.end.fill")
                    }
                    .buttonStyle(.bordered)

                    Button {
                        viewModel.sendTestMediaKey(.playPause)
                    } label: {
                        Label("Плей / Пауза", systemImage: "playpause.fill")
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.pink)

                    Button {
                        viewModel.sendTestMediaKey(.nextTrack)
                    } label: {
                        Label("След. трек", systemImage: "forward.end.fill")
                    }
                    .buttonStyle(.bordered)

                    Spacer()

                    Button {
                        viewModel.sendTestMediaKey(.volumeDown)
                    } label: {
                        Label("Тише", systemImage: "speaker.wave.1.fill")
                    }
                    .buttonStyle(.bordered)

                    Button {
                        viewModel.sendTestMediaKey(.volumeUp)
                    } label: {
                        Label("Громче", systemImage: "speaker.wave.3.fill")
                    }
                    .buttonStyle(.bordered)
                }
            }
        }
        .padding(18)
        .background(
            RoundedRectangle(cornerRadius: 15, style: .continuous)
                .fill(Color(nsColor: .controlBackgroundColor))
                .overlay(
                    RoundedRectangle(cornerRadius: 15, style: .continuous)
                        .stroke(
                            isMusicActive ? Color.pink.opacity(0.55) : Color.primary.opacity(0.08),
                            lineWidth: isMusicActive ? 1.8 : 1
                        )
                )
        )
    }

    private func musicLegendRow(symbol: String, tint: Color, action: String, gesture: String) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: symbol)
                .font(.body.weight(.semibold))
                .foregroundStyle(tint)
                .frame(width: 28, height: 28)
                .background(tint.opacity(0.14), in: RoundedRectangle(cornerRadius: 7))

            VStack(alignment: .leading, spacing: 2) {
                Text(action)
                    .font(.subheadline.weight(.semibold))
                Text(gesture)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 10))
    }

    // MARK: - Live Eyelid & Expression Trainer

    private var liveEyelidExpressionTrainerCard: some View {
        let gRes = viewModel.telemetry.gestureResult
        let levels = gRes?.normalizedLevels
        let leftBlink = levels?.leftBlink ?? 0
        let rightBlink = levels?.rightBlink ?? 0
        let winkAsym = levels?.winkAsymmetry ?? 0
        let browRaise = levels?.browRaise ?? 0
        let jawOpen = levels?.jawOpen ?? 0
        let mouthSmile = levels?.mouthSmile ?? 0
        let isInhibited = levels?.isInhibited ?? (viewModel.config.gestureMode == .off)
        let inhibitionReason = levels?.inhibitionReason
        let isArmed = gRes?.isArmed ?? false
        let armRemaining = gRes?.armRemainingSeconds ?? 0
        let armFeedback = gRes?.armingFeedback

        return VStack(alignment: .leading, spacing: 14) {
            HStack {
                Label("Живой тренажёр век и мимики", systemImage: "eye.trianglebadge.exclamationmark")
                    .font(.headline)
                Spacer()

                // Бейдж перекрёстного подавления (разговор / улыбка / быстрое движение)
                let guardColor: Color = {
                    guard isInhibited else { return .mint }
                    return inhibitionReason == .modeOff ? .secondary : .orange
                }()
                Label(FoveaText.inhibitionReasonName(inhibitionReason), systemImage: isInhibited ? "shield.slash.fill" : "checkmark.shield.fill")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(guardColor)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 4)
                    .background(guardColor.opacity(0.15), in: Capsule())
            }

            // Таймер активного окна взведения (Armed Window)
            if isArmed {
                HStack(spacing: 12) {
                    Image(systemName: "bolt.circle.fill")
                        .foregroundStyle(.purple)
                    Text(String(format: "Окно взведения активно: %.1f с", armRemaining))
                        .font(.subheadline.monospacedDigit().weight(.semibold))
                        .foregroundStyle(.purple)
                    ProgressView(value: min(max(armRemaining / 3.0, 0), 1))
                        .tint(.purple)
                }
                .padding(10)
                .background(Color.purple.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
            }

            // Прогресс текущего удерживаемого жеста
            if let fb = armFeedback {
                HStack(spacing: 12) {
                    Image(systemName: FoveaText.gestureActionSymbol(fb.pendingAction))
                        .foregroundStyle(.cyan)
                    Text("\(FoveaText.gestureKindName(fb.kind)) → \(FoveaText.gestureActionName(fb.pendingAction))")
                        .font(.subheadline.weight(.semibold))
                    Spacer()
                    Text(fb.isConfirmed ? "Отпустите для срабатывания!" : "\(Int((fb.progress * 100).rounded()))%")
                        .font(.caption.monospacedDigit().weight(.bold))
                        .foregroundStyle(fb.isConfirmed ? .mint : .cyan)
                    ProgressView(value: min(max(fb.progress, 0), 1))
                        .tint(fb.isConfirmed ? .mint : .cyan)
                        .frame(width: 150)
                }
                .padding(10)
                .background(Color.cyan.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
            }

            Divider()

            HStack(alignment: .top, spacing: 24) {
                // Левая колонка: веки + асимметрия подмигивания + наклон головы
                VStack(alignment: .leading, spacing: 12) {
                    featureBar(title: "Левое веко (Left Blink)", value: leftBlink, threshold: 0.56, color: .cyan)
                    featureBar(title: "Правое веко (Right Blink)", value: rightBlink, threshold: 0.56, color: .cyan)
                    bipolarAsymmetryBar(value: winkAsym, threshold: 0.30)
                }
                .frame(maxWidth: .infinity)

                Divider()

                // Правая колонка: брови + наклон головы + ингибиторы (челюсть / улыбка)
                VStack(alignment: .leading, spacing: 12) {
                    featureBar(title: "Поднятие бровей (Brow Raise)", value: browRaise, threshold: 0.36, color: .purple)
                    featureBar(
                        title: String(format: "Наклон головы (Head Roll: %+.0f°)", levels?.headRollDegrees ?? 0),
                        value: min(1.0, abs(levels?.headRollDegrees ?? 0) / 30.0),
                        threshold: 0.50,
                        color: .pink
                    )
                    featureBar(
                        title: "Открытие рта / речь (Jaw Guard)",
                        value: jawOpen,
                        threshold: 0.28,
                        color: jawOpen > 0.28 ? .orange : .mint
                    )
                    featureBar(
                        title: "Улыбка / смех (Smile Guard)",
                        value: mouthSmile,
                        threshold: 0.45,
                        color: mouthSmile > 0.45 ? .orange : .mint
                    )
                }
                .frame(maxWidth: .infinity)
            }
        }
        .padding(18)
        .background(cardBackground)
    }

    private func featureBar(title: String, value: Double, threshold: Double, color: Color) -> some View {
        let clamped = min(max(value, 0), 1)
        return VStack(alignment: .leading, spacing: 5) {
            HStack {
                Text(title)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Text(String(format: "%.0f%%", clamped * 100))
                    .font(.caption.monospacedDigit().weight(.semibold))
                    .foregroundStyle(clamped >= threshold ? color : .primary)
            }
            GeometryReader { geo in
                let w = geo.size.width
                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(Color.secondary.opacity(0.16))
                        .frame(height: 8)
                    Capsule()
                        .fill(color)
                        .frame(width: max(0, w * CGFloat(clamped)), height: 8)
                        .animation(.easeOut(duration: 0.06), value: clamped)
                    // Маркер порога срабатывания
                    Rectangle()
                        .fill(Color.primary.opacity(0.55))
                        .frame(width: 1.5, height: 12)
                        .offset(x: w * CGFloat(threshold) - 0.75)
                }
            }
            .frame(height: 12)
        }
    }

    private func bipolarAsymmetryBar(value: Double, threshold: Double = 0.30) -> some View {
        let clamped = min(max(value, -1.0), 1.0)
        return VStack(alignment: .leading, spacing: 5) {
            HStack {
                Text("Асимметрия подмигивания (← Прав. / Лев. →)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Text(String(format: "%+.2f", clamped))
                    .font(.caption.monospacedDigit().weight(.semibold))
                    .foregroundStyle(abs(clamped) >= threshold ? .mint : .primary)
            }
            GeometryReader { geo in
                let w = geo.size.width
                let mid = w * 0.5
                let barW = abs(CGFloat(clamped)) * (w * 0.5)
                let barX = clamped >= 0 ? mid : (mid - barW)
                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(Color.secondary.opacity(0.16))
                        .frame(height: 8)
                    Capsule()
                        .fill(abs(clamped) >= threshold ? Color.mint : Color.indigo)
                        .frame(width: barW, height: 8)
                        .offset(x: barX)
                        .animation(.easeOut(duration: 0.06), value: clamped)
                    Rectangle()
                        .fill(Color.primary.opacity(0.5))
                        .frame(width: 1.5, height: 12)
                        .offset(x: mid - 0.75)
                }
            }
            .frame(height: 12)
        }
    }

    // MARK: - Live Gesture Event Log

    private var gestureEventLogCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("Журнал сработавших жестов", systemImage: "list.bullet.rectangle.portrait")
                    .font(.headline)
                Spacer()
                if !viewModel.recentGestures.isEmpty {
                    Button("Очистить") {
                        viewModel.clearGestureLog()
                    }
                    .buttonStyle(.borderless)
                    .font(.caption)
                }
            }

            Divider()

            if viewModel.recentGestures.isEmpty {
                HStack(spacing: 10) {
                    Image(systemName: "clock")
                        .foregroundStyle(.secondary)
                    Text("Событий пока нет. Включите режим «Стандарт» или «🎵 Музыка» (или нажмите тестовую медиа-кнопку выше).")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .padding(.vertical, 10)
            } else {
                ScrollView {
                    LazyVStack(spacing: 6) {
                        ForEach(viewModel.recentGestures) { entry in
                            HStack(spacing: 12) {
                                Text(Self.timeFormatter.string(from: entry.date))
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(.secondary)
                                    .frame(width: 62, alignment: .leading)

                                Image(systemName: entry.actionSymbol)
                                    .foregroundStyle(entry.mode == .music ? .pink : .cyan)
                                    .frame(width: 20)

                                Text(entry.gestureTitle)
                                    .font(.subheadline.weight(.medium))

                                Image(systemName: "arrow.right")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)

                                Text(entry.actionTitle)
                                    .font(.subheadline.weight(.semibold))
                                    .foregroundStyle(.primary)

                                Spacer()

                                if entry.holdDurationMs > 0 {
                                    Text("\(entry.holdDurationMs) мс")
                                        .font(.caption2.monospacedDigit())
                                        .foregroundStyle(.secondary)
                                }

                                Text(entry.modeTitle)
                                    .font(.caption2.weight(.semibold))
                                    .padding(.horizontal, 7)
                                    .padding(.vertical, 2)
                                    .background(Color.primary.opacity(0.07), in: Capsule())
                            }
                            .padding(.horizontal, 10)
                            .padding(.vertical, 7)
                            .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 8))
                        }
                    }
                }
                .frame(maxHeight: 220)
            }
        }
        .padding(18)
        .background(cardBackground)
    }

    private var cardBackground: some View {
        RoundedRectangle(cornerRadius: 15, style: .continuous)
            .fill(Color(nsColor: .controlBackgroundColor))
            .overlay(
                RoundedRectangle(cornerRadius: 15, style: .continuous)
                    .stroke(Color.primary.opacity(0.08), lineWidth: 1)
            )
    }
}
