import SwiftUI
import FoveaCore
import FoveaEngine

/// Раздел «Настройки» — бэкенд Core ML, частота вывода 60/120 Гц, оверлей, безопасность курсора и приватность.
struct SettingsView: View {
    @Bindable var viewModel: AppViewModel

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                gazeModelAndRateCard
                overlaySettingsCard
                cursorSafetyCard
                privacyGuaranteeCard
            }
            .padding(22)
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }

    // MARK: - 1. Gaze Backend & Output Rate

    private var gazeModelAndRateCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            Label("Модель оценки взгляда и частота", systemImage: "cpu.fill")
                .font(.headline)

            Divider()

            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Бэкенд оценки взгляда")
                        .font(.subheadline.weight(.medium))
                    Text("UniGaze-B16 (SOTA кросс-доменный ViT), MobileOne-S0 (сверхбыстрый MIT) или чистая 3D-радужка.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Picker("", selection: Binding(
                    get: { viewModel.config.gazeBackend },
                    set: { newVal in
                        viewModel.config.gazeBackend = newVal
                        viewModel.saveConfig()
                    }
                )) {
                    ForEach(GazeBackendPreference.allCases, id: \.self) { backend in
                        Text(FoveaText.gazeBackendName(backend)).tag(backend)
                    }
                }
                .labelsHidden()
                .frame(width: 190)
            }

            Toggle(isOn: Binding(
                get: { viewModel.config.enableGeometricIrisFusion },
                set: { newVal in
                    viewModel.config.enableGeometricIrisFusion = newVal
                    viewModel.saveConfig()
                }
            )) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Геометрическое слияние 3D-радужки (Iris Fusion)")
                        .font(.subheadline.weight(.medium))
                    Text("Объединяет нейросетевой луч GazeNet с 3D-вектором центра радужки для стабильности фиксаций.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .toggleStyle(.switch)

            Divider()

            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Частота выдачи и оверлея")
                        .font(.subheadline.weight(.medium))
                    Text("Кинематический предиктор интерполирует 30/60 fps камеры до частоты дисплея ProMotion.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Picker("", selection: Binding(
                    get: { viewModel.config.outputRefreshRateHz >= 90 ? 120.0 : 60.0 },
                    set: { newRate in
                        viewModel.config.outputRefreshRateHz = newRate
                        viewModel.saveConfig()
                    }
                )) {
                    Text("60 Гц").tag(60.0)
                    Text("120 Гц ProMotion").tag(120.0)
                }
                .labelsHidden()
                .pickerStyle(.segmented)
                .frame(width: 230)
            }

            Toggle(isOn: Binding(
                get: { viewModel.config.preferHighFrameRateCamera },
                set: { newVal in
                    viewModel.config.preferHighFrameRateCamera = newVal
                    viewModel.saveConfig()
                }
            )) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Предпочитать камеру 60+ fps")
                        .font(.subheadline.weight(.medium))
                    Text("Автоматически выбирает высокочастотные форматы на Continuity Camera (iPhone) и внешних UVC-камерах.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .toggleStyle(.switch)

            Toggle(isOn: Binding(
                get: { viewModel.config.enableLiveLidAngleSensor },
                set: { newVal in
                    viewModel.config.enableLiveLidAngleSensor = newVal
                    viewModel.saveConfig()
                }
            )) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Живой датчик угла крышки MacBook (IOKit HID)")
                        .font(.subheadline.weight(.medium))
                    Text("Считывает точный угол раскрытия экрана без прав администратора.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .toggleStyle(.switch)
        }
        .padding(18)
        .background(cardBackground)
    }

    // MARK: - 2. Overlay Controls

    private var overlaySettingsCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            Label("Визуальный оверлей взгляда", systemImage: "dot.scope")
                .font(.headline)

            Divider()

            Toggle("Показывать click-through оверлей взгляда поверх всех окон", isOn: Binding(
                get: { viewModel.config.showGazeOverlay },
                set: { newVal in
                    viewModel.config.showGazeOverlay = newVal
                    viewModel.saveConfig()
                }
            ))
            .toggleStyle(.switch)

            Toggle("Хвост траектории взгляда (Trail)", isOn: Binding(
                get: { viewModel.config.showGazeTrail },
                set: { newVal in
                    viewModel.config.showGazeTrail = newVal
                    viewModel.saveConfig()
                }
            ))
            .toggleStyle(.switch)

            Toggle("Ореол неопределённости 1σ (Halo)", isOn: Binding(
                get: { viewModel.config.showUncertaintyHalo },
                set: { newVal in
                    viewModel.config.showUncertaintyHalo = newVal
                    viewModel.saveConfig()
                }
            ))
            .toggleStyle(.switch)

            Toggle("HUD-подсказки жестов и музыкальных команд", isOn: Binding(
                get: { viewModel.config.showGestureHUD },
                set: { newVal in
                    viewModel.config.showGestureHUD = newVal
                    viewModel.saveConfig()
                }
            ))
            .toggleStyle(.switch)

            HStack(spacing: 14) {
                Text("Прозрачность оверлея")
                    .font(.subheadline)
                Slider(
                    value: Binding(
                        get: { viewModel.config.overlayOpacity },
                        set: { newVal in
                            viewModel.config.overlayOpacity = newVal
                            viewModel.saveConfig()
                        }
                    ),
                    in: 0.15...1.0,
                    step: 0.05
                )
                Text("\(Int((viewModel.config.overlayOpacity * 100).rounded()))%")
                    .font(.subheadline.monospacedDigit().weight(.semibold))
                    .frame(width: 46, alignment: .trailing)
            }
        }
        .padding(18)
        .background(cardBackground)
    }

    // MARK: - 3. Cursor & Safety Controls

    private var cursorSafetyCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Label("Управление курсором и безопасность", systemImage: "cursorarrow.motionlines")
                    .font(.headline)
                Spacer()
                Text("При запуске всегда ВЫКЛ")
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 9)
                    .padding(.vertical, 3)
                    .background(Color.primary.opacity(0.06), in: Capsule())
            }

            Divider()

            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Режим курсора")
                        .font(.subheadline.weight(.medium))
                    Text(FoveaText.cursorModeDescription(viewModel.config.cursorMode))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Picker("", selection: Binding(
                    get: { viewModel.config.cursorMode },
                    set: { viewModel.setCursorMode($0) }
                )) {
                    ForEach(CursorControlMode.allCases, id: \.self) { mode in
                        Text(FoveaText.cursorModeName(mode)).tag(mode)
                    }
                }
                .labelsHidden()
                .frame(width: 150)
            }

            HStack(spacing: 14) {
                Text("Порог телепортации MAGIC")
                    .font(.subheadline)
                    .frame(width: 215, alignment: .leading)
                Slider(
                    value: Binding(
                        get: { viewModel.config.magicTeleportThresholdPoints },
                        set: { newVal in
                            viewModel.config.magicTeleportThresholdPoints = newVal
                            viewModel.saveConfig()
                        }
                    ),
                    in: 60...240,
                    step: 5
                )
                Text("\(Int(viewModel.config.magicTeleportThresholdPoints.rounded())) pt")
                    .font(.subheadline.monospacedDigit().weight(.semibold))
                    .frame(width: 56, alignment: .trailing)
            }

            Toggle("Клик удержанием взгляда (Dwell Click)", isOn: Binding(
                get: { viewModel.config.enableDwellClick },
                set: { newVal in
                    viewModel.config.enableDwellClick = newVal
                    viewModel.saveConfig()
                }
            ))
            .toggleStyle(.switch)

            HStack(spacing: 14) {
                Text("Время удержания Dwell")
                    .font(.subheadline)
                    .frame(width: 215, alignment: .leading)
                Slider(
                    value: Binding(
                        get: { viewModel.config.dwellDurationSeconds },
                        set: { newVal in
                            viewModel.config.dwellDurationSeconds = newVal
                            viewModel.saveConfig()
                        }
                    ),
                    in: 0.55...1.00,
                    step: 0.05
                )
                Text(String(format: "%.2f с", viewModel.config.dwellDurationSeconds))
                    .font(.subheadline.monospacedDigit().weight(.semibold))
                    .frame(width: 56, alignment: .trailing)
            }

            HStack(spacing: 14) {
                Text("Пауза при движении мыши")
                    .font(.subheadline)
                    .frame(width: 215, alignment: .leading)
                Slider(
                    value: Binding(
                        get: { viewModel.config.mouseTakeoverCooldownSeconds },
                        set: { newVal in
                            viewModel.config.mouseTakeoverCooldownSeconds = newVal
                            viewModel.saveConfig()
                        }
                    ),
                    in: 0.5...5.0,
                    step: 0.25
                )
                Text(String(format: "%.2f с", viewModel.config.mouseTakeoverCooldownSeconds))
                    .font(.subheadline.monospacedDigit().weight(.semibold))
                    .frame(width: 56, alignment: .trailing)
            }

            Divider()

            // Разрешение Универсального доступа (Accessibility)
            HStack(spacing: 12) {
                Image(systemName: viewModel.accessibilityTrusted ? "checkmark.shield.fill" : "exclamationmark.shield.fill")
                    .font(.title3)
                    .foregroundStyle(viewModel.accessibilityTrusted ? .mint : .orange)

                VStack(alignment: .leading, spacing: 2) {
                    Text(viewModel.accessibilityTrusted
                         ? "Универсальный доступ (Accessibility): Разрешён"
                         : "Универсальный доступ (Accessibility): Требуется разрешение")
                        .font(.subheadline.weight(.semibold))
                    Text("Необходим для управления курсором, кликов и привязки к элементам интерфейса macOS (AXUIElement).")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                Spacer()

                Button("Проверить") {
                    viewModel.refreshAccessibilityTrustStatus()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                Button {
                    viewModel.openAccessibilitySettings()
                } label: {
                    Label("Настройки macOS", systemImage: "gear")
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
            }

            // Глобальный аварийный стоп курсора (⌃⌥⌘G)
            HStack(spacing: 12) {
                Image(systemName: "hand.raised.fill")
                    .font(.title3)
                    .foregroundStyle(.red)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Глобальный аварийный стоп курсора: ⌃⌥⌘G")
                        .font(.subheadline.weight(.semibold))
                    Text("Работает из любого приложения: мгновенно отключает перемещение курсора и отменяет зум.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button(role: .destructive) {
                    viewModel.triggerKillSwitch()
                } label: {
                    Label("Аварийный стоп", systemImage: "hand.raised.fill")
                }
                .buttonStyle(.borderedProminent)
                .tint(.red)
                .controlSize(.small)
            }
            .padding(12)
            .background(Color.red.opacity(0.08), in: RoundedRectangle(cornerRadius: 10))
        }
        .padding(18)
        .background(cardBackground)
    }

    // MARK: - 4. Privacy Guarantee Box

    private var privacyGuaranteeCard: some View {
        HStack(alignment: .top, spacing: 14) {
            Image(systemName: "lock.shield.fill")
                .font(.system(size: 28))
                .foregroundStyle(.mint)

            VStack(alignment: .leading, spacing: 5) {
                Text("Гарантия полной локальной приватности")
                    .font(.headline)
                    .foregroundStyle(.mint)
                Text("• 100% обработка видео выполняется локально на Apple Neural Engine и Metal GPU.\n• Кадры камеры никогда не сохраняются на диск и не покидают ваш Mac (ноль телеметрии и облачных запросов).\n• Локальный WebSocket-сервер слушает исключительно loopback-интерфейс 127.0.0.1.\n• Настройки и калибровочные профили хранятся только в ~/Library/Application Support/Fovea/.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            Spacer()
        }
        .padding(18)
        .background(
            RoundedRectangle(cornerRadius: 15, style: .continuous)
                .fill(Color.mint.opacity(0.08))
                .overlay(
                    RoundedRectangle(cornerRadius: 15, style: .continuous)
                        .stroke(Color.mint.opacity(0.35), lineWidth: 1)
                )
        )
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
