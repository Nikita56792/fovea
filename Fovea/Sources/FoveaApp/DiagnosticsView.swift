import SwiftUI
import CoreGraphics
import simd
import FoveaCore
import FoveaGeometry
import FoveaVision
import FoveaEngine

/// Раздел «Диагностика» — превью камеры/видео с 478 лендмарками и 10 точками радужки,
/// профилировщик задержек ANE/Metal, статус локального WebSocket IPC и синтетический бенчмарк точности.
struct DiagnosticsView: View {
    @Bindable var viewModel: AppViewModel

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                livePreviewCard

                HStack(alignment: .top, spacing: 16) {
                    stageLatencyChartCard
                        .frame(maxWidth: .infinity)
                    ipcWebSocketCard
                        .frame(width: 310)
                }

                syntheticEvaluationCard
            }
            .padding(22)
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }

    // MARK: - Live Camera / Video Preview Canvas with 478 Face Mesh & 10 Cyan Iris Landmarks

    private var livePreviewCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 10) {
                Label("Превью камеры и 478 лендмарков лица + радужка", systemImage: "camera.metering.center.weighted")
                    .font(.headline)

                Spacer()

                Button {
                    viewModel.runDemoVideo()
                } label: {
                    Label("Демо-видео 60 fps", systemImage: "film.fill")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                Button {
                    viewModel.pickAndRunVideoFile()
                } label: {
                    Label("Загрузить видео (.mp4/.mov)", systemImage: "folder")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                if viewModel.isRunning {
                    Button(role: .destructive) {
                        viewModel.stopTracking()
                    } label: {
                        Label("Стоп", systemImage: "stop.fill")
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.red)
                    .controlSize(.small)
                } else {
                    Button {
                        viewModel.startLiveTracking()
                    } label: {
                        Label("Камера (Live)", systemImage: "video.fill")
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                }
            }

            ZStack(alignment: .topLeading) {
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .fill(Color(red: 0.05, green: 0.065, blue: 0.095))

                if let cgImage = viewModel.previewImage {
                    LandmarkPreviewCanvas(
                        image: cgImage,
                        landmarks: viewModel.previewLandmarks
                    )
                    .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                } else {
                    VStack(spacing: 10) {
                        Image(systemName: "faceid")
                            .font(.system(size: 40))
                            .foregroundStyle(.secondary)
                        Text("Нет активного видеопотока")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(.secondary)
                        Text("Нажмите «Камера (Live)» или «Демо-видео 60 fps», чтобы увидеть 478 точек лица, 10 бирюзовых точек радужки и живые тайминги ANE.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .multilineTextAlignment(.center)
                            .frame(maxWidth: 460)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }

                // HUD-бейдж поверх видеопотока
                HStack(spacing: 10) {
                    let sample = viewModel.previewGazeSample ?? viewModel.telemetry.gazeSample
                    Circle()
                        .fill(sample.state == .tracking ? Color.mint : Color.orange)
                        .frame(width: 8, height: 8)
                    Text(FoveaText.trackingStateLabel(sample.state))
                        .fontWeight(.semibold)
                    Text("•")
                    Text("Точек: \(viewModel.previewLandmarks.count)")
                    if viewModel.previewLandmarks.count >= CanonicalFaceMesh.totalLandmarkCount {
                        Text("(468 + 10 радужка)")
                            .foregroundStyle(.cyan)
                    }
                    Text("•")
                    Text(String(format: "Увер.: %.0f%%", sample.confidence * 100))
                    Text("•")
                    Text(String(format: "%.1f FPS", viewModel.telemetry.pipelineFPS))
                }
                .font(.caption.monospacedDigit())
                .foregroundStyle(.white)
                .padding(.horizontal, 12)
                .padding(.vertical, 6)
                .background(Color.black.opacity(0.68), in: Capsule())
                .padding(12)
            }
            .frame(height: 330)
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .stroke(Color.primary.opacity(0.10), lineWidth: 1)
            )
        }
        .padding(18)
        .background(cardBackground)
    }

    // MARK: - Per-Stage ANE / Metal Latency Bar Chart

    private var stageLatencyChartCard: some View {
        let t = viewModel.telemetry.stageTimings
        let total = max(viewModel.telemetry.pipelineLatencyMs, t.totalMs)
        let scaleMax = max(16.7, total * 1.15)

        let stages: [(name: String, ms: Double, color: Color)] = [
            ("FaceDetector", t.detectMs, .blue),
            ("FaceLandmarker", t.landmarkMs, .cyan),
            ("Blendshapes", t.blendshapeMs, .teal),
            ("Metal GPU", t.normalizeMs, .purple),
            ("GazeNet (ANE)", t.gazeMs, .mint),
            ("Всего (Total ms)", total, total <= 16.6 ? .mint : (total <= 33.3 ? .orange : .red))
        ]

        return VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("Задержка пайплайна по этапам (ANE / Metal)", systemImage: "chart.bar.xaxis")
                    .font(.headline)
                Spacer()
                Text(String(format: "Бюджет 60 fps: 16.7 мс • Текущая: %.1f мс", total))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(total <= 16.7 ? .mint : .secondary)
            }

            Divider()

            VStack(spacing: 9) {
                ForEach(stages, id: \.name) { stage in
                    HStack(spacing: 10) {
                        Text(stage.name)
                            .font(.caption.weight(stage.name.hasPrefix("Всего") ? .bold : .regular))
                            .foregroundStyle(stage.name.hasPrefix("Всего") ? .primary : .secondary)
                            .frame(width: 118, alignment: .leading)

                        GeometryReader { geo in
                            let w = geo.size.width
                            let frac = min(max(stage.ms / scaleMax, 0), 1)
                            let budget60X = min(w, w * CGFloat(16.67 / scaleMax))

                            ZStack(alignment: .leading) {
                                Capsule()
                                    .fill(Color.secondary.opacity(0.14))
                                    .frame(height: 10)
                                Capsule()
                                    .fill(stage.color)
                                    .frame(width: max(stage.ms > 0.01 ? 4 : 0, w * CGFloat(frac)), height: 10)
                                    .animation(.easeOut(duration: 0.12), value: stage.ms)
                                Rectangle()
                                    .fill(Color.cyan.opacity(0.45))
                                    .frame(width: 1, height: 14)
                                    .offset(x: budget60X)
                            }
                        }
                        .frame(height: 14)

                        Text(String(format: "%.2f мс", stage.ms))
                            .font(.caption.monospacedDigit().weight(.semibold))
                            .frame(width: 62, alignment: .trailing)
                    }
                }
            }
        }
        .padding(18)
        .background(cardBackground)
    }

    // MARK: - IPC WebSocket Status Card

    private var ipcWebSocketCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("IPC WebSocket", systemImage: "network")
                    .font(.headline)
                Spacer()
                HStack(spacing: 5) {
                    Circle()
                        .fill(viewModel.ipcServerRunning ? Color.mint : Color.secondary)
                        .frame(width: 8, height: 8)
                    Text(viewModel.ipcServerRunning ? "Активен" : "Остановлен")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(viewModel.ipcServerRunning ? .mint : .secondary)
                }
            }

            Divider()

            VStack(alignment: .leading, spacing: 6) {
                Text("Локальный адрес (только loopback)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                HStack {
                    Text(viewModel.webSocketEndpointURLString)
                        .font(.system(.subheadline, design: .monospaced).weight(.semibold))
                        .textSelection(.enabled)
                    Spacer()
                    Button {
                        viewModel.copyWebSocketEndpoint()
                    } label: {
                        Image(systemName: "doc.on.doc")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .help("Скопировать адрес WebSocket")
                }
            }

            Toggle("Включить локальный IPC-сервер", isOn: Binding(
                get: { viewModel.config.enableLocalWebSocket },
                set: { newVal in
                    viewModel.config.enableLocalWebSocket = newVal
                    viewModel.saveConfig()
                }
            ))
            .toggleStyle(.switch)
            .controlSize(.small)

            Spacer(minLength: 0)

            Text("Стримит JSON и бинарные кадры (60–120 Гц) локальным клиентам. Внешний сетевой доступ закрыт на уровне биндинга 127.0.0.1.")
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
        .padding(18)
        .frame(minHeight: 215, alignment: .topLeading)
        .background(cardBackground)
    }

    // MARK: - Synthetic Accuracy Evaluation Card (Protocol 3.1 / 3.2 vs WebGazer 2D)

    private var syntheticEvaluationCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                VStack(alignment: .leading, spacing: 3) {
                    Label("Синтетический бенчмарк точности (Protocol 3.1 / 3.2)", systemImage: "chart.xyaxis.line")
                        .font(.headline)
                    Text("Прогоняет реальный PnP, двухслойную калибровку, фильтр и часовой стресс-тест жестов против 2D-бейзлайна WebGazer.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                Spacer()

                if viewModel.lastEvaluationReportURL != nil {
                    Button {
                        viewModel.openLastEvaluationReport()
                    } label: {
                        Label("Открыть HTML-отчёт", systemImage: "safari")
                    }
                    .buttonStyle(.bordered)
                }

                Button {
                    viewModel.runOfflineEvaluation()
                } label: {
                    if viewModel.isRunningEvaluation {
                        HStack(spacing: 8) {
                            ProgressView()
                                .controlSize(.small)
                            Text("Выполняется…")
                        }
                    } else {
                        Label("Запустить синтетический бенчмарк точности (Protocol 3.1/3.2)", systemImage: "play.circle.fill")
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(viewModel.isRunningEvaluation)
            }

            if let s = viewModel.lastEvaluationSummary {
                Divider()

                let gain = s.calibratedMedianDeg > 1e-4 ? (s.baseline2DMedianDeg / s.calibratedMedianDeg) : 1.0

                // 4 KPI-карточки
                LazyVGrid(
                    columns: [
                        GridItem(.flexible(), spacing: 12),
                        GridItem(.flexible(), spacing: 12),
                        GridItem(.flexible(), spacing: 12),
                        GridItem(.flexible(), spacing: 12)
                    ],
                    spacing: 12
                ) {
                    evalKPIBox(
                        title: "Protocol 3.1 (5×5)",
                        value: String(format: "%.2f°", s.gridMedianDeg),
                        detail: String(format: "P95 %.2f° • %.1f мм / %.0f pt", s.gridP95Deg, s.gridMedianMM, s.gridMedianPt),
                        pass: s.gridMedianDeg <= 1.0 && s.gridP95Deg <= 2.2
                    )
                    evalKPIBox(
                        title: "Ключевой KPI • Yaw Shift",
                        value: String(format: "%.2f°", s.yawBiasShiftDeg),
                        detail: String(format: "−30°…+30° • 2D: %.2f°", s.baseline2DYawShiftDeg),
                        pass: s.yawBiasShiftDeg <= 0.5
                    )
                    evalKPIBox(
                        title: "Точность фиксаций (SD)",
                        value: String(format: "%.2f°", s.gridPrecisionSDDeg),
                        detail: "Kalman + 1€ стабильность",
                        pass: s.gridPrecisionSDDeg <= 0.25
                    )
                    evalKPIBox(
                        title: "1 ч стресс-тест жестов",
                        value: String(format: "%.2f /ч", s.gestureFalsePositivesPerHour),
                        detail: String(format: "Полнота (Recall): %.1f%%", s.gestureRecall * 100),
                        pass: s.gestureFalsePositivesPerHour <= 0.01 && s.gestureRecall >= 0.95
                    )
                }

                // Сравнение Fovea 3D vs Zero-Cal vs WebGazer 2D
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("Сравнение на траектории свободного движения головы (Protocol 3.2)")
                            .font(.subheadline.weight(.semibold))
                        Spacer()
                        Text(String(format: "Fovea 3D в %.1f× точнее 2D WebGazer", gain))
                            .font(.caption.weight(.bold))
                            .foregroundStyle(.mint)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 3)
                            .background(.mint.opacity(0.15), in: Capsule())
                    }

                    Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 6) {
                        GridRow {
                            Text("Метод").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                            Text("Медиана").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                            Text("Сдвиг Yaw").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                            Text("Сдвиги Pitch / Смещение / Дист.").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                        }
                        Divider()
                        GridRow {
                            Text("Fovea 3D (Слой A + B)").font(.subheadline.weight(.semibold)).foregroundStyle(.mint)
                            Text(String(format: "%.2f°", s.calibratedMedianDeg)).font(.subheadline.monospacedDigit().weight(.bold)).foregroundStyle(.mint)
                            Text(String(format: "%.2f°", s.yawBiasShiftDeg)).font(.subheadline.monospacedDigit().weight(.bold)).foregroundStyle(.mint)
                            Text(String(format: "%.2f° / %.2f° / %.2f°", s.pitchBiasShiftDeg, s.translationBiasShiftDeg, s.distanceBiasShiftDeg))
                                .font(.caption.monospacedDigit())
                        }
                        GridRow {
                            Text("Fovea 3D (Zero-Calibration)").font(.subheadline)
                            Text(String(format: "%.2f°", s.zeroCalMedianDeg)).font(.subheadline.monospacedDigit()).foregroundStyle(.orange)
                            Text("—").foregroundStyle(.secondary)
                            Text("Априор геометрии без персональной подстройки").font(.caption).foregroundStyle(.secondary)
                        }
                        GridRow {
                            Text("WebGazer 2D (полином 2-й ст.)").font(.subheadline).foregroundStyle(.red)
                            Text(String(format: "%.2f°", s.baseline2DMedianDeg)).font(.subheadline.monospacedDigit().weight(.semibold)).foregroundStyle(.red)
                            Text(String(format: "%.2f°", s.baseline2DYawShiftDeg)).font(.subheadline.monospacedDigit().weight(.semibold)).foregroundStyle(.red)
                            Text("Не инвариантен к повороту головы").font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    .padding(12)
                    .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 10))

                    if let reportURL = viewModel.lastEvaluationReportURL {
                        Text("HTML-отчёт сохранён: \(reportURL.path)")
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                            .textSelection(.enabled)
                    }
                }
            }
        }
        .padding(18)
        .background(cardBackground)
    }

    private func evalKPIBox(title: String, value: String, detail: String, pass: Bool) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack {
                Text(title)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                Spacer()
                Text(pass ? "PASS" : "CHECK")
                    .font(.system(size: 9, weight: .bold))
                    .foregroundStyle(pass ? .mint : .orange)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background((pass ? Color.mint : Color.orange).opacity(0.16), in: Capsule())
            }
            Text(value)
                .font(.title2.monospacedDigit().weight(.bold))
                .foregroundStyle(pass ? .mint : .orange)
            Text(detail)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .lineLimit(1)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 11))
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

// MARK: - Live Frame + 478 Face Mesh & 10 Cyan Iris Landmarks Canvas

private struct LandmarkPreviewCanvas: View {
    let image: CGImage
    let landmarks: [SIMD2<Double>]

    var body: some View {
        Canvas { ctx, size in
            let imgW = CGFloat(image.width)
            let imgH = CGFloat(image.height)
            guard imgW > 0, imgH > 0 else { return }

            let scale = min(size.width / imgW, size.height / imgH)
            let drawW = imgW * scale
            let drawH = imgH * scale
            let originX = (size.width - drawW) * 0.5
            let originY = (size.height - drawH) * 0.5
            let targetRect = CGRect(x: originX, y: originY, width: drawW, height: drawH)

            let resolved = ctx.resolve(Image(decorative: image, scale: 1.0))
            ctx.draw(resolved, in: targetRect)

            guard !landmarks.isEmpty else { return }

            func map(_ p: SIMD2<Double>) -> CGPoint {
                CGPoint(x: originX + CGFloat(p.x) * scale, y: originY + CGFloat(p.y) * scale)
            }

            // 1. 468 точек сетки лица (тонкие полупрозрачные мятные точки)
            let faceCount = min(CanonicalFaceMesh.faceVertexCount, landmarks.count)
            var meshPath = Path()
            for i in 0..<faceCount {
                let pt = map(landmarks[i])
                meshPath.addEllipse(in: CGRect(x: pt.x - 1.0, y: pt.y - 1.0, width: 2.0, height: 2.0))
            }
            ctx.fill(meshPath, with: .color(.mint.opacity(0.55)))

            // 2. Контуры век (EAR) для наглядности
            drawEyeContour(ctx: ctx, indices: CanonicalFaceMesh.rightEyeEARIndices, map: map)
            drawEyeContour(ctx: ctx, indices: CanonicalFaceMesh.leftEyeEARIndices, map: map)

            // 3. 10 бирюзовых точек радужки (индексы 468..477) + кольца лимба
            if landmarks.count >= CanonicalFaceMesh.totalLandmarkCount {
                drawIris(
                    ctx: ctx,
                    centerIndex: CanonicalFaceMesh.rightIrisCenter,
                    limbIndices: CanonicalFaceMesh.rightIrisLimb,
                    map: map
                )
                drawIris(
                    ctx: ctx,
                    centerIndex: CanonicalFaceMesh.leftIrisCenter,
                    limbIndices: CanonicalFaceMesh.leftIrisLimb,
                    map: map
                )
            }
        }
    }

    private func drawEyeContour(ctx: GraphicsContext, indices: [Int], map: (SIMD2<Double>) -> CGPoint) {
        guard indices.allSatisfy({ $0 < landmarks.count }) else { return }
        var path = Path()
        for (i, idx) in indices.enumerated() {
            let pt = map(landmarks[idx])
            if i == 0 { path.move(to: pt) } else { path.addLine(to: pt) }
        }
        path.closeSubpath()
        ctx.stroke(path, with: .color(.white.opacity(0.75)), lineWidth: 1.1)
    }

    private func drawIris(
        ctx: GraphicsContext,
        centerIndex: Int,
        limbIndices: [Int],
        map: (SIMD2<Double>) -> CGPoint
    ) {
        let center = map(landmarks[centerIndex])
        let limbPts = limbIndices.map { map(landmarks[$0]) }
        let radii = limbPts.map { hypot($0.x - center.x, $0.y - center.y) }
        let meanR = radii.isEmpty ? 4.0 : (radii.reduce(0, +) / CGFloat(radii.count))

        // Окружность радужки
        let irisRect = CGRect(x: center.x - meanR, y: center.y - meanR, width: meanR * 2, height: meanR * 2)
        ctx.stroke(Path(ellipseIn: irisRect), with: .color(.cyan), lineWidth: 1.8)

        // 4 точки лимба (бирюзовые)
        for p in limbPts {
            let r = CGRect(x: p.x - 2.0, y: p.y - 2.0, width: 4.0, height: 4.0)
            ctx.fill(Path(ellipseIn: r), with: .color(.cyan))
        }

        // Центр зрачка / радужки (яркая точка)
        let cRect = CGRect(x: center.x - 2.6, y: center.y - 2.6, width: 5.2, height: 5.2)
        ctx.fill(Path(ellipseIn: cRect), with: .color(.white))
        ctx.stroke(Path(ellipseIn: cRect), with: .color(.cyan), lineWidth: 1.5)
    }
}
