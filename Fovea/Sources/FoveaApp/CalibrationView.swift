import SwiftUI
import FoveaCore
import FoveaCalibration
import FoveaEngine

/// Раздел «Калибровка» — автогеометрия Zero-Calibration, 3 пресета без реквизита,
/// неявная автоподстройка по кликам и подробный отчёт валидации.
struct CalibrationView: View {
    @Bindable var viewModel: AppViewModel

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                zeroCalGeometryCard
                calibrationPresetsSection
                implicitCalibrationCard
                validationReportCard
            }
            .padding(22)
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }

    // MARK: - Zero-Calibration Automatic Hardware Geometry Card

    private var zeroCalGeometryCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("Автогеометрия устройства (Zero-Calibration)", systemImage: "laptopcomputer")
                    .font(.headline)
                    .foregroundStyle(.cyan)
                Spacer()
                Text("Без реквизита и ручных замеров")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.mint)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 4)
                    .background(.mint.opacity(0.14), in: Capsule())
            }

            Text("Fovea автоматически считывает модель Mac, физический размер экрана (EDID), высоту выреза (Notch) и заводские параметры камеры. Зеркало, печать шаблонов и линейка не требуются.")
                .font(.caption)
                .foregroundStyle(.secondary)

            Divider()

            Grid(alignment: .leading, horizontalSpacing: 20, verticalSpacing: 8) {
                geometryRow("Модель Mac", "\(viewModel.deviceModelName) (\(viewModel.deviceModelIdentifier))")
                geometryRow("Дисплей", viewModel.autoDisplaySummary)
                geometryRow("Вырез и камера", viewModel.displayNotchSummary)
                geometryRow("Интринсики камеры", viewModel.intrinsicsProvenanceSummary)
                geometryRow(
                    "Датчик угла крышки",
                    viewModel.effectiveLidAngleDegrees.map { String(format: "Активен • %.0f° (IOKit HID)", $0) }
                        ?? (viewModel.lidSensorAvailable ? "Активен (ожидание кадра)" : "Недоступен на настольном Mac")
                )
            }
        }
        .padding(18)
        .background(cardBackground)
    }

    private func geometryRow(_ title: String, _ value: String) -> some View {
        GridRow {
            Text(title)
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .frame(width: 155, alignment: .leading)
            Text(value)
                .font(.subheadline.monospacedDigit())
                .foregroundStyle(.primary)
                .textSelection(.enabled)
        }
    }

    // MARK: - 3 One-Click No-Props Calibration Presets

    private var calibrationPresetsSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Персональная калибровка (Слой A + Слой B)")
                    .font(.headline)
                Spacer()
                if viewModel.isCalibrating {
                    Button(role: .destructive) {
                        viewModel.cancelCalibration()
                    } label: {
                        Label("Отменить калибровку", systemImage: "xmark.circle")
                    }
                    .buttonStyle(.bordered)
                }
            }

            LazyVGrid(
                columns: [
                    GridItem(.flexible(minimum: 220), spacing: 14),
                    GridItem(.flexible(minimum: 220), spacing: 14),
                    GridItem(.flexible(minimum: 220), spacing: 14)
                ],
                spacing: 14
            ) {
                presetCard(
                    preset: .quick,
                    title: "Быстрая",
                    duration: "25 с",
                    badge: nil,
                    accent: .cyan,
                    bullets: [
                        "5 опорных точек + плавное слежение",
                        "Паузы 2 с перед каждой фазой",
                        "Точный угол каппа и масштаб взгляда"
                    ]
                )
                presetCard(
                    preset: .standard,
                    title: "Стандартная",
                    duration: "62 с",
                    badge: "Рекомендуется",
                    accent: .mint,
                    bullets: [
                        "9 точек + Лиссажу + 6 поворотов головы",
                        "Паузы 1.6–2.2 с на чтение подсказок",
                        "Высокая точность при поворотах головы"
                    ]
                )
                presetCard(
                    preset: .precision,
                    title: "Максимальная точность",
                    duration: "86 с",
                    badge: "4 фазы",
                    accent: .indigo,
                    bullets: [
                        "9 точек + Лиссажу + позы + дистанция",
                        "Комфортные паузы и подсказки у точки",
                        "Точное разделение масштаба и каппы"
                    ]
                )
            }
        }
    }

    private func presetCard(
        preset: CalibrationPreset,
        title: String,
        duration: String,
        badge: String?,
        accent: Color,
        bullets: [String]
    ) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .font(.headline)
                    Text(duration)
                        .font(.title3.monospacedDigit().weight(.bold))
                        .foregroundStyle(accent)
                }
                Spacer()
                if let badge {
                    Text(badge)
                        .font(.caption2.weight(.bold))
                        .foregroundStyle(accent)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(accent.opacity(0.16), in: Capsule())
                }
            }

            VStack(alignment: .leading, spacing: 5) {
                ForEach(bullets, id: \.self) { item in
                    HStack(alignment: .top, spacing: 6) {
                        Image(systemName: "checkmark.circle.fill")
                            .font(.caption)
                            .foregroundStyle(accent)
                            .padding(.top, 2)
                        Text(item)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }

            Spacer(minLength: 6)

            Button {
                viewModel.startCalibration(preset: preset)
            } label: {
                Label("Запустить (\(duration))", systemImage: "scope")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .tint(preset == .standard ? .accentColor : accent)
            .disabled(viewModel.isCalibrating)
        }
        .padding(16)
        .frame(maxWidth: .infinity, minHeight: 205, alignment: .topLeading)
        .background(
            RoundedRectangle(cornerRadius: 15, style: .continuous)
                .fill(Color(nsColor: .controlBackgroundColor))
                .overlay(
                    RoundedRectangle(cornerRadius: 15, style: .continuous)
                        .stroke(
                            preset == .standard ? accent.opacity(0.45) : Color.primary.opacity(0.08),
                            lineWidth: preset == .standard ? 1.5 : 1
                        )
                )
        )
    }

    // MARK: - Implicit Click Auto-Refinement Toggle

    private var implicitCalibrationCard: some View {
        HStack(spacing: 16) {
            Image(systemName: "cursorarrow.click.badge.clock")
                .font(.title2)
                .foregroundStyle(.teal)

            VStack(alignment: .leading, spacing: 4) {
                Text("Тихая автоподстройка по кликам мыши (Implicit Refinement)")
                    .font(.subheadline.weight(.semibold))
                Text("Когда вы кликаете мышью во время фиксации взгляда, Fovea незаметно компенсирует медленный дрейф посадки и угла крышки.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                if let profile = viewModel.activeProfile, profile.implicitSampleCount > 0 {
                    Text(String(
                        format: "Накоплено автопоправок: %d • Смещение: yaw %+.2f°, pitch %+.2f°",
                        profile.implicitSampleCount,
                        profile.implicitBiasYaw.degrees.value,
                        profile.implicitBiasPitch.degrees.value
                    ))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.teal)
                }
            }

            Spacer()

            Toggle("", isOn: Binding(
                get: { viewModel.config.enableImplicitClickCalibration },
                set: { newVal in
                    viewModel.config.enableImplicitClickCalibration = newVal
                    viewModel.saveConfig()
                }
            ))
            .labelsHidden()
            .toggleStyle(.switch)
        }
        .padding(16)
        .background(cardBackground)
    }

    // MARK: - Validation Report Card

    private var validationReportCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Label("Отчёт валидации калибровки (Hold-Out 20%)", systemImage: "checkmark.seal")
                    .font(.headline)
                Spacer()
                if let report = viewModel.lastValidationReport {
                    verdictPill(report.verdict)
                }
                if viewModel.activeProfile != nil {
                    Button(role: .destructive) {
                        viewModel.resetCalibration()
                    } label: {
                        Label("Сбросить профиль", systemImage: "arrow.counterclockwise")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
            }

            Divider()

            if let report = viewModel.lastValidationReport {
                // 4 ключевые метрики отчёта
                LazyVGrid(
                    columns: [
                        GridItem(.flexible(), spacing: 12),
                        GridItem(.flexible(), spacing: 12),
                        GridItem(.flexible(), spacing: 12),
                        GridItem(.flexible(), spacing: 12)
                    ],
                    spacing: 12
                ) {
                    reportStatBox(
                        title: "Медиана",
                        value: String(format: "%.2f°", report.medianErrorDegrees.value),
                        subtitle: "Цель < 1.0°",
                        color: report.medianErrorDegrees.value < 1.0 ? .mint : .orange
                    )
                    reportStatBox(
                        title: "P95 (95-й перц.)",
                        value: String(format: "%.2f°", report.p95ErrorDegrees.value),
                        subtitle: "Цель < 2.2°",
                        color: report.p95ErrorDegrees.value < 2.5 ? .cyan : .orange
                    )
                    reportStatBox(
                        title: "На экране",
                        value: String(format: "%.1f мм", report.medianErrorMillimeters.value),
                        subtitle: String(format: "≈ %.0f pt", report.medianErrorPoints.value),
                        color: .primary
                    )
                    reportStatBox(
                        title: "Сдвиг по позе",
                        value: String(format: "%.2f°", report.headPoseBiasShiftDegrees.value),
                        subtitle: "Инвариантность Yaw",
                        color: report.headPoseBiasShiftDegrees.value <= 0.6 ? .mint : .orange
                    )
                }

                // Сводка слоёв и сэмплов
                HStack(spacing: 14) {
                    if let prof = viewModel.activeProfile {
                        Label(prof.name, systemImage: "person.crop.circle.badge.checkmark")
                    }
                    Label(
                        report.usedLayerB ? "Слой A + Слой B (Ridge 45 признаков)" : "Только Слой A (физиология)",
                        systemImage: "square.stack.3d.up"
                    )
                    Label("Сэмплов: \(report.totalSampleCount) (контроль: \(report.holdoutSampleCount))", systemImage: "chart.dots.scatter")
                }
                .font(.caption)
                .foregroundStyle(.secondary)

                // Пространственная карта точности 5×3, если есть данные
                if !report.perRegionError.isEmpty {
                    regionHeatmapView(report.perRegionError)
                }

                // Диагностические подсказки
                if !report.diagnosticHints.isEmpty {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Диагностические рекомендации")
                            .font(.subheadline.weight(.semibold))
                        ForEach(Array(report.diagnosticHints.enumerated()), id: \.offset) { _, hint in
                            VStack(alignment: .leading, spacing: 3) {
                                Text("• \(hint.symptom)")
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(.orange)
                                Text("Причина: \(hint.likelyCause)")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                Text("Действие: \(hint.recommendedAction)")
                                    .font(.caption)
                                    .foregroundStyle(.primary)
                            }
                            .padding(10)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(Color.orange.opacity(0.08), in: RoundedRectangle(cornerRadius: 10))
                        }
                    }
                }
            } else {
                HStack(spacing: 14) {
                    Image(systemName: "sparkles.rectangle.stack")
                        .font(.title2)
                        .foregroundStyle(.secondary)
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Персональный профиль ещё не создан")
                            .font(.subheadline.weight(.semibold))
                        Text("Сейчас используется автоматическая Zero-Calibration геометрия (~2–4°). Пройдите «Стандартную» калибровку (~1 мин с паузами на чтение подсказок) для высокой точности < 1.0° и устойчивости к поворотам головы.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(.vertical, 8)
            }
        }
        .padding(18)
        .background(cardBackground)
    }

    private func reportStatBox(title: String, value: String, subtitle: String, color: Color) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.caption)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.title2.monospacedDigit().weight(.bold))
                .foregroundStyle(color)
            Text(subtitle)
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 11))
    }

    private func verdictPill(_ verdict: CalibrationVerdict) -> some View {
        let color: Color = {
            switch verdict {
            case .excellent: return .mint
            case .good: return .cyan
            case .acceptable: return .orange
            case .needsRecalibration: return .red
            }
        }()
        return Text(FoveaText.verdictName(verdict))
            .font(.caption.weight(.bold))
            .foregroundStyle(color)
            .padding(.horizontal, 10)
            .padding(.vertical, 4)
            .background(color.opacity(0.16), in: Capsule())
    }

    private func regionHeatmapView(_ regions: [RegionError]) -> some View {
        let map = Dictionary(uniqueKeysWithValues: regions.map { ("\($0.row)-\($0.column)", $0) })
        return VStack(alignment: .leading, spacing: 6) {
            Text("Точность по зонам экрана (сетка 5×3)")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
            Grid(horizontalSpacing: 6, verticalSpacing: 6) {
                ForEach(0..<3, id: \.self) { row in
                    GridRow {
                        ForEach(0..<5, id: \.self) { col in
                            if let cell = map["\(row)-\(col)"] {
                                let deg = cell.medianErrorDegrees.value
                                let tint: Color = deg < 0.8 ? .mint : (deg < 1.5 ? .cyan : (deg < 2.2 ? .orange : .red))
                                Text(String(format: "%.2f°", deg))
                                    .font(.caption.monospacedDigit().weight(.semibold))
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 8)
                                    .background(tint.opacity(0.18), in: RoundedRectangle(cornerRadius: 7))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 7)
                                            .stroke(tint.opacity(0.45), lineWidth: 1)
                                    )
                            } else {
                                Text("—")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 8)
                                    .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 7))
                            }
                        }
                    }
                }
            }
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
