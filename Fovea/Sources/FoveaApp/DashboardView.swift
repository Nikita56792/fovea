import SwiftUI
import FoveaCore
import FoveaCapture
import FoveaEngine

/// Раздел «Обзор» — главный пульт управления, телеметрия скорости, точности, режимов и 3D позы головы.
struct DashboardView: View {
    @Bindable var viewModel: AppViewModel

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                statusBannerCard

                if let err = viewModel.errorMessage {
                    errorBanner(err)
                }

                videoEffectsHealthBanner

                // Три основные карточки метрик: Скорость / Точность / Режимы
                LazyVGrid(
                    columns: [
                        GridItem(.flexible(minimum: 230), spacing: 14),
                        GridItem(.flexible(minimum: 230), spacing: 14),
                        GridItem(.flexible(minimum: 230), spacing: 14)
                    ],
                    spacing: 14
                ) {
                    speedMetricCard
                    accuracyMetricCard
                    modesControlCard
                }

                // Живая 3D поза головы и состояние взгляда
                liveHeadPoseAndGazeCard
            }
            .padding(22)
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }

    // MARK: - Big Status Banner

    private var statusBannerCard: some View {
        HStack(spacing: 18) {
            ZStack {
                Circle()
                    .fill(statusColor.opacity(0.18))
                    .frame(width: 56, height: 56)
                Image(systemName: viewModel.isRunning ? "eye.fill" : "eye.slash")
                    .font(.system(size: 24, weight: .semibold))
                    .foregroundStyle(statusColor)
            }

            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 10) {
                    Text(FoveaText.engineStateLabel(viewModel.telemetry.state))
                        .font(.title2.weight(.bold))

                    if viewModel.isVideoFileMode, let file = viewModel.videoFileName {
                        Label("Видео: \(file)", systemImage: "film")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.purple)
                            .padding(.horizontal, 9)
                            .padding(.vertical, 3)
                            .background(.purple.opacity(0.14), in: Capsule())
                    }

                    if viewModel.config.gestureMode == .music {
                        Label("🎵 Музыка активна", systemImage: "music.note")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.pink)
                            .padding(.horizontal, 9)
                            .padding(.vertical, 3)
                            .background(.pink.opacity(0.15), in: Capsule())
                    }
                }

                HStack(spacing: 12) {
                    Label(viewModel.telemetry.activeCameraName, systemImage: viewModel.isVideoFileMode ? "video" : "camera")
                    Text("•")
                    Text(viewModel.telemetry.activeCameraFormat)
                    Text("•")
                    Label(viewModel.telemetry.activeModelName, systemImage: "cpu")
                }
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(1)
            }

            Spacer()

            HStack(spacing: 10) {
                Button {
                    viewModel.runDemoVideo()
                } label: {
                    Label("Тест на видео", systemImage: "play.rectangle")
                }
                .buttonStyle(.bordered)
                .controlSize(.large)

                if viewModel.isRunning {
                    Button(role: .destructive) {
                        viewModel.stopTracking()
                    } label: {
                        Label("Стоп", systemImage: "stop.fill")
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.red)
                    .controlSize(.large)
                } else {
                    Button {
                        viewModel.startLiveTracking()
                    } label: {
                        Label("Старт трекинга", systemImage: "play.fill")
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.accentColor)
                    .controlSize(.large)
                }
            }
        }
        .padding(18)
        .background(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .fill(Color(nsColor: .controlBackgroundColor))
                .overlay(
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .stroke(statusColor.opacity(0.32), lineWidth: 1.2)
                )
        )
    }

    private func errorBanner(_ message: String) -> some View {
        HStack(spacing: 12) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(.red)
                .font(.title3)
            Text(message)
                .font(.subheadline)
                .foregroundStyle(.primary)
            Spacer()
            Button("Скрыть") {
                viewModel.errorMessage = nil
            }
            .buttonStyle(.borderless)
        }
        .padding(14)
        .background(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .fill(Color.red.opacity(0.10))
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .stroke(Color.red.opacity(0.35), lineWidth: 1)
                )
        )
    }

    // MARK: - Video Effects Health Banner

    @ViewBuilder
    private var videoEffectsHealthBanner: some View {
        if let effects = viewModel.telemetry.videoEffects {
            if !effects.isGeometricallyClean {
                let activeList: [String] = {
                    var items = effects.userMustDisable.map(FoveaText.videoEffectLocalized)
                    if effects.centerStageEnabled {
                        items.insert("Center Stage (В центре внимания)", at: 0)
                    }
                    return items
                }()

                HStack(spacing: 14) {
                    Image(systemName: "video.badge.exclamationmark")
                        .font(.title2)
                        .foregroundStyle(.orange)

                    VStack(alignment: .leading, spacing: 3) {
                        Text("Обнаружены системные видеоэффекты macOS: \(activeList.joined(separator: ", "))")
                            .font(.subheadline.weight(.semibold))
                        Text("Портрет, Реакции, Студийный свет и Center Stage искажают геометрию камеры и снижают точность 3D-взгляда.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }

                    Spacer()

                    Button {
                        viewModel.openSystemVideoEffects()
                    } label: {
                        Label("Открыть Control Center", systemImage: "slider.horizontal.3")
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.orange)
                }
                .padding(14)
                .background(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .fill(Color.orange.opacity(0.11))
                        .overlay(
                            RoundedRectangle(cornerRadius: 14, style: .continuous)
                                .stroke(Color.orange.opacity(0.45), lineWidth: 1)
                        )
                )
            } else if viewModel.isRunning && !viewModel.isVideoFileMode {
                HStack(spacing: 10) {
                    Image(systemName: "checkmark.shield.fill")
                        .foregroundStyle(.green)
                    Text("Оптика камеры чиста: системные видеоэффекты macOS (Center Stage, Portrait, Reactions) не искажают кадр.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 9)
                .background(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .fill(Color.green.opacity(0.08))
                )
            }
        }
    }

    // MARK: - 3 Metric Cards

    private var speedMetricCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("Скорость", systemImage: "bolt.fill")
                    .font(.headline)
                    .foregroundStyle(.cyan)
                Spacer()
                Text(String(format: "%.1f мс", viewModel.telemetry.pipelineLatencyMs))
                    .font(.caption.monospacedDigit().weight(.semibold))
                    .foregroundStyle(.secondary)
            }

            Divider()

            metricRow(
                label: "Камера",
                value: String(format: "%.1f Гц", viewModel.telemetry.cameraFPS),
                accent: .primary
            )
            metricRow(
                label: "Пайплайн ANE",
                value: String(format: "%.1f FPS", viewModel.telemetry.pipelineFPS),
                accent: .cyan
            )
            metricRow(
                label: "Вывод (предиктор)",
                value: String(format: "%.0f Гц", viewModel.telemetry.outputFPS),
                accent: .mint
            )

            Spacer(minLength: 0)

            Text("Цель вывода: \(Int(viewModel.config.outputRefreshRateHz)) Гц • Apple Neural Engine + Metal")
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
        .padding(16)
        .frame(maxWidth: .infinity, minHeight: 192, alignment: .topLeading)
        .background(cardBackground)
    }

    private var accuracyMetricCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("Точность", systemImage: "scope")
                    .font(.headline)
                    .foregroundStyle(.mint)
                Spacer()
                if viewModel.activeProfile != nil {
                    Text("Калиброван")
                        .font(.caption2.weight(.bold))
                        .foregroundStyle(.mint)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 2)
                        .background(.mint.opacity(0.16), in: Capsule())
                } else {
                    Text("Zero-Cal")
                        .font(.caption2.weight(.bold))
                        .foregroundStyle(.orange)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 2)
                        .background(.orange.opacity(0.16), in: Capsule())
                }
            }

            Divider()

            metricRow(
                label: "Персональный профиль",
                value: viewModel.activeCalibrationSummaryText,
                accent: viewModel.activeProfile != nil ? .mint : .orange
            )
            metricRow(
                label: "Устройство",
                value: viewModel.deviceModelIdentifier,
                accent: .primary
            )
            metricRow(
                label: "Живой угол крышки",
                value: viewModel.effectiveLidAngleDegrees.map { String(format: "%.0f°", $0) } ?? "Нет датчика",
                accent: .cyan
            )

            Spacer(minLength: 0)

            Text(viewModel.displayNotchSummary)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .lineLimit(2)
        }
        .padding(16)
        .frame(maxWidth: .infinity, minHeight: 192, alignment: .topLeading)
        .background(cardBackground)
    }

    private var modesControlCard: some View {
        VStack(alignment: .leading, spacing: 11) {
            HStack {
                Label("Режимы", systemImage: "sparkles")
                    .font(.headline)
                    .foregroundStyle(.indigo)
                Spacer()
                if viewModel.config.cursorMode != .off {
                    Button {
                        viewModel.triggerKillSwitch()
                    } label: {
                        Text("Стоп курсора")
                            .font(.caption2.weight(.bold))
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.red)
                    .controlSize(.mini)
                }
            }

            Divider()

            HStack {
                Text("Оверлей взгляда")
                    .font(.subheadline)
                Spacer()
                Toggle("", isOn: Binding(
                    get: { viewModel.config.showGazeOverlay },
                    set: { newVal in
                        viewModel.config.showGazeOverlay = newVal
                        viewModel.saveConfig()
                    }
                ))
                .labelsHidden()
                .toggleStyle(.switch)
                .controlSize(.small)
            }

            HStack {
                Text("Курсор")
                    .font(.subheadline)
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
                .frame(width: 116)
            }

            HStack {
                Text("Жесты")
                    .font(.subheadline)
                Spacer()
                Picker("", selection: Binding(
                    get: { viewModel.config.gestureMode },
                    set: { viewModel.setGestureMode($0) }
                )) {
                    ForEach(GestureOperatingMode.allCases, id: \.self) { mode in
                        Text(FoveaText.gestureModeShortName(mode)).tag(mode)
                    }
                }
                .labelsHidden()
                .frame(width: 116)
            }

            Button {
                viewModel.toggleMusicMode()
            } label: {
                HStack {
                    Image(systemName: "music.note.list")
                    Text(viewModel.config.gestureMode == .music ? "Выключить 🎵 Музыку" : "🎵 Музыкальный режим")
                }
                .frame(maxWidth: .infinity)
            }
            .buttonStyle(.bordered)
            .tint(viewModel.config.gestureMode == .music ? .pink : .accentColor)
            .controlSize(.small)
        }
        .padding(16)
        .frame(maxWidth: .infinity, minHeight: 192, alignment: .topLeading)
        .background(cardBackground)
    }

    // MARK: - Live 3D Head Pose & Gaze Card

    private var liveHeadPoseAndGazeCard: some View {
        let euler = viewModel.telemetry.headEulerDegrees
        let distCM = viewModel.telemetry.headDistanceMM.map { $0 / 10.0 }
        let sample = viewModel.telemetry.gazeSample
        let disparityDeg = sample.quality.binocularDisparity?.value

        return VStack(alignment: .leading, spacing: 14) {
            HStack {
                Label("Живая 3D-поза головы и бинокулярный взгляд", systemImage: "cube.transparent")
                    .font(.headline)
                Spacer()
                Text(FoveaText.trackingStateLabel(sample.state))
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(sample.state == .tracking ? .mint : .secondary)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 3)
                    .background((sample.state == .tracking ? Color.mint : Color.secondary).opacity(0.15), in: Capsule())
            }

            Divider()

            HStack(alignment: .top, spacing: 24) {
                // Левая колонка: Yaw / Pitch / Roll со шкалами
                VStack(alignment: .leading, spacing: 12) {
                    poseAxisBar(title: "Поворот (Yaw)", valueDeg: euler?.yaw, limitDeg: 35)
                    poseAxisBar(title: "Наклон (Pitch)", valueDeg: euler?.pitch, limitDeg: 25)
                    poseAxisBar(title: "Крен (Roll)", valueDeg: euler?.roll, limitDeg: 25)
                }
                .frame(maxWidth: .infinity)

                Divider()

                // Правая колонка: Дистанция, Угол крышки, Бинокулярность, Точка взгляда
                VStack(alignment: .leading, spacing: 10) {
                    metricRow(
                        label: "Дистанция до камеры",
                        value: distCM.map { String(format: "%.1f см", $0) } ?? "—",
                        accent: {
                            guard let d = distCM else { return .secondary }
                            return (42...78).contains(d) ? .mint : .orange
                        }()
                    )
                    metricRow(
                        label: "Угол крышки MacBook",
                        value: viewModel.effectiveLidAngleDegrees.map { String(format: "%.0f°", $0) } ?? "—",
                        accent: .cyan
                    )
                    metricRow(
                        label: "Бинокулярное расхождение",
                        value: disparityDeg.map { String(format: "%.2f°", $0) } ?? "—",
                        accent: (disparityDeg ?? 0) < 2.5 ? .mint : .orange
                    )
                    metricRow(
                        label: "Движение глаз",
                        value: FoveaText.eyeMovementLabel(sample.event?.type),
                        accent: .primary
                    )
                    if let por = sample.pointOfRegard {
                        metricRow(
                            label: "Точка на экране (1σ)",
                            value: String(format: "%.0f, %.0f pt (±%.0f)", por.pointsX.value, por.pointsY.value, por.sigma.value),
                            accent: .secondary
                        )
                    }
                }
                .frame(maxWidth: .infinity)
            }
        }
        .padding(18)
        .background(cardBackground)
    }

    private func poseAxisBar(title: String, valueDeg: Double?, limitDeg: Double) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack {
                Text(title)
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                Spacer()
                Text(valueDeg.map { String(format: "%+.1f°", $0) } ?? "—")
                    .font(.subheadline.monospacedDigit().weight(.semibold))
            }

            GeometryReader { geo in
                let w = geo.size.width
                let v = valueDeg ?? 0
                let clamped = min(max(v / limitDeg, -1.0), 1.0)
                let mid = w * 0.5
                let indicatorX = mid + CGFloat(clamped) * (w * 0.46)
                let inRange = abs(v) <= limitDeg * 0.85

                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(Color.secondary.opacity(0.16))
                        .frame(height: 6)
                    Rectangle()
                        .fill(Color.secondary.opacity(0.45))
                        .frame(width: 1.5, height: 12)
                        .offset(x: mid - 0.75)
                    if valueDeg != nil {
                        Circle()
                            .fill(inRange ? Color.cyan : Color.orange)
                            .frame(width: 11, height: 11)
                            .offset(x: indicatorX - 5.5)
                    }
                }
            }
            .frame(height: 14)
        }
    }

    // MARK: - Helpers

    private func metricRow(label: String, value: String, accent: Color) -> some View {
        HStack {
            Text(label)
                .font(.subheadline)
                .foregroundStyle(.secondary)
            Spacer()
            Text(value)
                .font(.subheadline.monospacedDigit().weight(.semibold))
                .foregroundStyle(accent)
        }
    }

    private var statusColor: Color {
        switch viewModel.telemetry.state {
        case .running: return .mint
        case .calibrating: return .cyan
        case .starting, .warming: return .orange
        case .error: return .red
        case .stopped: return .secondary
        }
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
