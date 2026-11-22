import AppKit
import SwiftUI
import Observation
import simd
import FoveaCore
import FoveaCalibration
import FoveaEngine

// MARK: - Key-Capturing Borderless Calibration Window

/// Полноэкранное окно калибровки без рамки, способное принимать нажатие `Esc` для отмены.
private final class CalibrationKeyWindow: NSWindow {
    var onEscapePressed: (() -> Void)?

    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { true }

    override func cancelOperation(_ sender: Any?) {
        onEscapePressed?()
    }

    override func keyDown(with event: NSEvent) {
        // 53 = Escape
        if event.keyCode == 53 {
            onEscapePressed?()
        } else {
            super.keyDown(with: event)
        }
    }
}

// MARK: - Observable Store for 60–120 Hz Calibration Canvas

@MainActor
@Observable
final class CalibrationOverlayStore {
    var liveState: CalibrationLiveState = CalibrationLiveState(
        isActive: false,
        preset: .standard,
        phase: .anchor,
        elapsedSeconds: 0,
        totalSeconds: 62,
        progress: 0,
        targetPointNormalized: SIMD2(0.5, 0.5),
        targetScreenMM: .zero,
        instructionText: "",
        collectedSamples: 0,
        coverageFraction: 0,
        isValidating: false,
        isSettling: true,
        isPhaseBriefing: true,
        pauseRemainingSeconds: 2.2,
        stepIndex: 0,
        stepCount: 9
    )
    var headYawDegrees: Double = 0
    var headPitchDegrees: Double = 0
    var neutralHeadYawDegrees: Double = 0
    var neutralHeadPitchDegrees: Double = 0
    var headDistanceMM: Double? = nil
    var pursuitTrail: [CGPoint] = []
    var pulsePhase: Double = 0
    var activeHoldFraction: Double = 0
    var pauseFractionRemaining: Double = 0

    @ObservationIgnored private var lastStepKey: String = ""
    @ObservationIgnored private var activeCaptureStartElapsed: Double = 0
    @ObservationIgnored private var wasSettling: Bool = true
    @ObservationIgnored private var stepPauseTotal: Double = 1.6
    @ObservationIgnored private var neutralYawSum: Double = 0
    @ObservationIgnored private var neutralPitchSum: Double = 0
    @ObservationIgnored private var neutralPoseCount: Int = 0

    func update(
        state: CalibrationLiveState,
        headEuler: (yaw: Double, pitch: Double, roll: Double)?,
        headDistanceMM: Double?
    ) {
        self.liveState = state
        if let euler = headEuler {
            self.headYawDegrees = euler.yaw
            self.headPitchDegrees = euler.pitch
            // Запоминаем естественную «нейтральную» посадку пользователя во время фазы 1 (.anchor),
            // чтобы на фазе .headPose индикаторы показывали смещение относительно реальной посадки
            // (например, на ноутбуке нейтральный pitch обычно ≈ −12…−15°, а не 0°).
            if state.phase == .anchor && !state.isSettling && !state.isPhaseBriefing {
                neutralYawSum += euler.yaw
                neutralPitchSum += euler.pitch
                neutralPoseCount += 1
                neutralHeadYawDegrees = neutralYawSum / Double(neutralPoseCount)
                neutralHeadPitchDegrees = neutralPitchSum / Double(neutralPoseCount)
            }
        }
        self.headDistanceMM = headDistanceMM
        self.pulsePhase = state.elapsedSeconds

        let normPt = CGPoint(x: state.targetPointNormalized.x, y: state.targetPointNormalized.y)
        if state.phase == .smoothPursuit && !state.isPhaseBriefing && !state.isSettling {
            pursuitTrail.append(normPt)
            if pursuitTrail.count > 26 {
                pursuitTrail.removeFirst(pursuitTrail.count - 26)
            }
        } else if !pursuitTrail.isEmpty {
            pursuitTrail.removeAll(keepingCapacity: true)
        }

        let stepKey = "\(state.phase.rawValue)-\(state.stepIndex)-\(state.isPhaseBriefing)"
        if stepKey != lastStepKey {
            lastStepKey = stepKey
            wasSettling = state.isSettling
            stepPauseTotal = max(0.35, state.pauseRemainingSeconds)
            activeCaptureStartElapsed = state.elapsedSeconds
        }

        if state.isSettling {
            wasSettling = true
            let denom = max(0.35, stepPauseTotal)
            pauseFractionRemaining = min(1.0, max(0.0, state.pauseRemainingSeconds / denom))
            activeHoldFraction = 0
        } else {
            if wasSettling {
                wasSettling = false
                activeCaptureStartElapsed = state.elapsedSeconds
            }
            pauseFractionRemaining = 0
            let expectedHold: Double = {
                switch state.phase {
                case .anchor: return 1.4
                case .headPose: return 2.2
                case .distance: return 2.7
                case .smoothPursuit: return 1.0
                }
            }()
            let holdSec = max(0.0, state.elapsedSeconds - activeCaptureStartElapsed)
            activeHoldFraction = min(1.0, holdSec / expectedHold)
        }
    }

    func reset() {
        pursuitTrail.removeAll(keepingCapacity: true)
        lastStepKey = ""
        activeCaptureStartElapsed = 0
        wasSettling = true
        stepPauseTotal = 1.6
        activeHoldFraction = 0
        pauseFractionRemaining = 0
        neutralYawSum = 0
        neutralPitchSum = 0
        neutralPoseCount = 0
        neutralHeadYawDegrees = 0
        neutralHeadPitchDegrees = 0
    }
}

// MARK: - Calibration Overlay Window Controller

/// Полноэкранный тёмный антибликовый оверлей персональной калибровки (60–120 Гц)
/// с вводными паузами-брифингами (2.2 с), паузами на чтение шагов (1.6–1.8 с),
/// подсказками прямо рядом с точкой (без необходимости отводить взгляд на край экрана)
/// и мгновенной отменой по клавише `Esc`.
@MainActor
public final class CalibrationOverlayWindowController {
    private var window: CalibrationKeyWindow?
    private let store = CalibrationOverlayStore()
    private var escapeMonitor: Any?
    private var cancelHandler: (() -> Void)?

    public private(set) var isVisible: Bool = false

    public init() {}

    public func show(onCancel: @escaping () -> Void) {
        self.cancelHandler = onCancel
        store.reset()

        let targetScreen = NSScreen.main ?? NSScreen.screens.first
        guard let screen = targetScreen else { return }

        if window == nil {
            let win = CalibrationKeyWindow(
                contentRect: screen.frame,
                styleMask: [.borderless],
                backing: .buffered,
                defer: false,
                screen: screen
            )
            win.isOpaque = false
            win.backgroundColor = NSColor(calibratedRed: 0.035, green: 0.045, blue: 0.070, alpha: 0.97)
            win.hasShadow = false
            win.level = .screenSaver
            win.collectionBehavior = [
                .canJoinAllSpaces,
                .fullScreenAuxiliary,
                .stationary
            ]
            win.animationBehavior = .none
            win.onEscapePressed = { [weak self] in
                self?.triggerCancel()
            }

            let rootView = CalibrationOverlayRootView(
                store: store,
                onCancel: { [weak self] in
                    self?.triggerCancel()
                }
            )
            let hostingView = NSHostingView(rootView: rootView)
            hostingView.frame = NSRect(origin: .zero, size: screen.frame.size)
            hostingView.autoresizingMask = [.width, .height]
            win.contentView = hostingView
            self.window = win
        } else if let win = window {
            win.setFrame(screen.frame, display: true)
            win.onEscapePressed = { [weak self] in
                self?.triggerCancel()
            }
        }

        installEscapeMonitor()
        isVisible = true
        window?.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    public func update(
        state: CalibrationLiveState,
        headEuler: (yaw: Double, pitch: Double, roll: Double)? = nil,
        headDistanceMM: Double? = nil
    ) {
        store.update(state: state, headEuler: headEuler, headDistanceMM: headDistanceMM)
    }

    public func hide() {
        removeEscapeMonitor()
        window?.orderOut(nil)
        isVisible = false
        store.reset()
    }

    public func teardown() {
        removeEscapeMonitor()
        window?.orderOut(nil)
        window?.close()
        window = nil
        isVisible = false
    }

    private func triggerCancel() {
        let handler = cancelHandler
        hide()
        handler?()
    }

    private func installEscapeMonitor() {
        removeEscapeMonitor()
        escapeMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            if event.keyCode == 53 {
                self?.triggerCancel()
                return nil
            }
            return event
        }
    }

    private func removeEscapeMonitor() {
        if let monitor = escapeMonitor {
            NSEvent.removeMonitor(monitor)
            escapeMonitor = nil
        }
    }
}

// MARK: - SwiftUI Fullscreen Calibration View

private struct CalibrationOverlayRootView: View {
    let store: CalibrationOverlayStore
    let onCancel: () -> Void

    private var state: CalibrationLiveState { store.liveState }

    private var targetIsNearBottom: Bool {
        state.targetPointNormalized.y > 0.78
    }

    var body: some View {
        GeometryReader { geo in
            ZStack {
                // Тёмный низкобликовый фон для стабильного зрачка и высокого контраста
                LinearGradient(
                    colors: [
                        Color(red: 0.04, green: 0.055, blue: 0.085),
                        Color(red: 0.025, green: 0.032, blue: 0.050)
                    ],
                    startPoint: .top,
                    endPoint: .bottom
                )
                .ignoresSafeArea()

                // Ориентирующая сетка + след Лиссажу + сама калибровочная мишень
                Canvas { ctx, size in
                    drawSubtleGrid(ctx: ctx, size: size)
                    if !state.isValidating {
                        drawPursuitTrail(ctx: ctx, size: size)
                        drawCalibrationTarget(ctx: ctx, size: size, dimmed: state.isPhaseBriefing)
                    }
                }
                .allowsHitTesting(false)

                // 1. Вводный полноразмерный брифинг по центру экрана (пауза 2.2 с перед каждой фазой)
                if state.isPhaseBriefing && !state.isValidating {
                    phaseBriefingCard
                        .transition(.opacity)
                }

                // 2. Компактная контрастная подсказка ПРЯМО РЯДОМ С ТОЧКОЙ
                //    (чтобы пользователь читал её и видел стрелку, не отрывая взгляд от мишени!)
                if !state.isPhaseBriefing && !state.isValidating {
                    dotAdjacentCue(in: geo.size)
                }

                // 3. Ненавязчивая строка статуса и кнопка Esc (отодвигается вверх, если точка внизу)
                VStack {
                    if targetIsNearBottom && !state.isPhaseBriefing {
                        bottomStatusBar
                            .padding(.top, 44)
                        Spacer()
                    } else {
                        Spacer()
                        bottomStatusBar
                            .padding(.bottom, 30)
                    }
                }
                .padding(.horizontal, 36)

                // 4. Индикатор расчёта и валидации по завершении сбора сэмплов
                if state.isValidating {
                    validatingCard
                }
            }
            .frame(width: geo.size.width, height: geo.size.height)
        }
    }

    // MARK: - Centered Phase Briefing Card (2.2 s Reading Pause)

    private var phaseBriefingCard: some View {
        let ord = FoveaText.calibrationPhaseOrdinal(state.phase, preset: state.preset)
        let countdownInt = max(1, Int(ceil(state.pauseRemainingSeconds)))
        let ringProgress = max(0.0, min(1.0, store.pauseFractionRemaining))

        return VStack(spacing: 20) {
            HStack(spacing: 10) {
                Image(systemName: phaseSymbol(state.phase))
                    .font(.system(size: 15, weight: .bold))
                Text("ФАЗА \(ord.index) ИЗ \(ord.total)")
                    .font(.system(size: 13, weight: .bold, design: .rounded))
                    .tracking(1.2)
            }
            .foregroundStyle(.cyan)
            .padding(.horizontal, 16)
            .padding(.vertical, 7)
            .background(.cyan.opacity(0.16), in: Capsule())

            Text(FoveaText.calibrationBriefingTitle(for: state.phase))
                .font(.system(size: 32, weight: .bold, design: .rounded))
                .foregroundStyle(.white)
                .multilineTextAlignment(.center)

            Text(FoveaText.calibrationBriefingBody(for: state.phase))
                .font(.system(size: 18, weight: .medium, design: .rounded))
                .foregroundStyle(.white.opacity(0.88))
                .multilineTextAlignment(.center)
                .lineSpacing(4)
                .frame(maxWidth: 560)

            HStack(spacing: 16) {
                ZStack {
                    Circle()
                        .stroke(Color.white.opacity(0.15), lineWidth: 5)
                        .frame(width: 54, height: 54)
                    Circle()
                        .trim(from: 0, to: CGFloat(ringProgress))
                        .stroke(Color.orange, style: StrokeStyle(lineWidth: 5, lineCap: .round))
                        .rotationEffect(.degrees(-90))
                        .frame(width: 54, height: 54)
                    Text("\(countdownInt)")
                        .font(.system(size: 22, weight: .bold, design: .monospaced))
                        .foregroundStyle(.orange)
                }

                VStack(alignment: .leading, spacing: 3) {
                    Text("Пауза для чтения — запись ещё не идёт")
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(.orange)
                    Text("Старт через \(countdownInt) с • Зелёное кольцо = идёт запись")
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(.white.opacity(0.72))
                }
            }
            .padding(.top, 6)
        }
        .padding(.horizontal, 40)
        .padding(.vertical, 34)
        .background(
            RoundedRectangle(cornerRadius: 26, style: .continuous)
                .fill(Color(red: 0.05, green: 0.07, blue: 0.11).opacity(0.92))
                .overlay(
                    RoundedRectangle(cornerRadius: 26, style: .continuous)
                        .stroke(Color.cyan.opacity(0.45), lineWidth: 1.5)
                )
                .shadow(color: .black.opacity(0.6), radius: 30, y: 12)
        )
    }

    // MARK: - Dot-Adjacent Floating Cue (Eyes Stay Locked on Target!)

    @ViewBuilder
    private func dotAdjacentCue(in size: CGSize) -> some View {
        let dotX = CGFloat(state.targetPointNormalized.x) * size.width
        let dotY = CGFloat(state.targetPointNormalized.y) * size.height

        // Автоматически располагаем подсказку строго рядом с точкой:
        // если точка в верхней половине — под ней (+76 pt), иначе — над ней (−76 pt).
        let showBelow = state.targetPointNormalized.y < 0.55
        let verticalOffset: CGFloat = (state.phase == .headPose || state.phase == .distance) ? 92 : 68
        let rawCueY = showBelow ? (dotY + verticalOffset) : (dotY - verticalOffset)
        let clampedX = min(max(dotX, 220), max(220, size.width - 220))
        let clampedY = min(max(rawCueY, 84), max(84, size.height - 125))

        let accent: Color = state.isSettling ? .orange : (state.phase == .smoothPursuit ? .cyan : .mint)
        let countdownText: String? = state.isSettling && state.pauseRemainingSeconds > 0.25
            ? String(format: "%.1f с", state.pauseRemainingSeconds)
            : nil

        VStack(spacing: 8) {
            HStack(spacing: 10) {
                if let icon = cueSymbol(for: state) {
                    Image(systemName: icon)
                        .font(.system(size: state.phase == .headPose ? 24 : 18, weight: .bold))
                        .foregroundStyle(accent)
                }

                Text(FoveaText.calibrationDotCue(for: state))
                    .font(.system(size: state.isSettling ? 18 : 15, weight: .bold, design: .rounded))
                    .foregroundStyle(.white)
                    .fixedSize(horizontal: true, vertical: false)

                if let countdownText {
                    Text("Пауза \(countdownText)")
                        .font(.system(size: 12, weight: .bold, design: .monospaced))
                        .foregroundStyle(.black)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 4)
                        .background(Color.orange, in: Capsule())
                } else if !state.isSettling {
                    HStack(spacing: 5) {
                        Circle()
                            .fill(Color.mint)
                            .frame(width: 7, height: 7)
                        Text("Запись")
                            .font(.system(size: 12, weight: .bold, design: .rounded))
                            .foregroundStyle(.mint)
                    }
                    .padding(.horizontal, 9)
                    .padding(.vertical, 4)
                    .background(Color.mint.opacity(0.16), in: Capsule())
                }
            }

            // Компактная полоса выравнивания головы — прямо под/над точкой, без отведения взгляда!
            if state.phase == .headPose {
                compactHeadPoseMeter
            } else if state.phase == .distance {
                compactDistanceMeter
            }
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 12)
        .background(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .fill(Color.black.opacity(state.isSettling ? 0.82 : 0.62))
                .overlay(
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .stroke(accent.opacity(state.isSettling ? 0.75 : 0.35), lineWidth: state.isSettling ? 1.8 : 1.0)
                )
        )
        .position(x: clampedX, y: clampedY)
        .allowsHitTesting(false)
    }

    private var compactHeadPoseMeter: some View {
        let targetYaw = state.desiredHeadYawDegrees ?? 0
        let targetPitch = state.desiredHeadPitchDegrees ?? 0
        let relYaw = store.headYawDegrees - store.neutralHeadYawDegrees
        let relPitch = store.headPitchDegrees - store.neutralHeadPitchDegrees

        let isPitchOnly = abs(targetYaw) < 4 && abs(targetPitch) >= 4
        let targetVal = isPitchOnly ? targetPitch : targetYaw
        let liveVal = isPitchOnly ? relPitch : relYaw
        let isAligned = abs(liveVal - targetVal) < 7.5

        return HStack(spacing: 12) {
            Text(isPitchOnly ? "Наклон" : "Поворот")
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(.white.opacity(0.7))

            GeometryReader { barGeo in
                let w = barGeo.size.width
                let span = isPitchOnly ? 22.0 : 30.0
                let targetNorm = min(max((targetVal + span) / (2.0 * span), 0.08), 0.92)
                let liveNorm = min(max((liveVal + span) / (2.0 * span), 0.04), 0.96)
                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(Color.white.opacity(0.16))
                        .frame(height: 6)
                    Circle()
                        .stroke(Color.cyan, lineWidth: 2)
                        .frame(width: 14, height: 14)
                        .offset(x: w * targetNorm - 7)
                    Circle()
                        .fill(isAligned ? Color.mint : Color.white)
                        .frame(width: 9, height: 9)
                        .offset(x: w * liveNorm - 4.5)
                }
            }
            .frame(width: 170, height: 14)

            Text(isAligned ? "✓ Отлично" : String(format: "%+.0f° / %+.0f°", liveVal, targetVal))
                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                .foregroundStyle(isAligned ? .mint : .white.opacity(0.8))
        }
    }

    private var compactDistanceMeter: some View {
        let targetMM = state.desiredDistanceMM ?? 550
        let targetCM = targetMM / 10.0
        let liveCM = (store.headDistanceMM ?? 550) / 10.0
        let isNear = abs(liveCM - targetCM) <= 7.0

        return HStack(spacing: 10) {
            Text(String(format: "Сейчас %.0f см", liveCM))
                .font(.system(size: 12, weight: .semibold, design: .monospaced))
                .foregroundStyle(isNear ? .mint : .orange)
            Text(isNear ? "✓ Держите" : String(format: "→ цель %.0f см", targetCM))
                .font(.system(size: 12, weight: .semibold, design: .monospaced))
                .foregroundStyle(.white.opacity(0.85))
        }
    }

    private func cueSymbol(for state: CalibrationLiveState) -> String? {
        switch state.phase {
        case .anchor:
            return state.isSettling ? "eye" : "scope"
        case .smoothPursuit:
            return "point.topleft.down.to.point.bottomright.curvepath"
        case .headPose:
            let yaw = state.desiredHeadYawDegrees ?? 0
            let pitch = state.desiredHeadPitchDegrees ?? 0
            if abs(yaw) > 5 && abs(pitch) > 3 {
                if yaw > 0 && pitch < 0 { return "arrow.up.right.circle.fill" }
                if yaw < 0 && pitch > 0 { return "arrow.down.left.circle.fill" }
            }
            if yaw < -4 { return "arrow.left.circle.fill" }
            if yaw > 4 { return "arrow.right.circle.fill" }
            if pitch < -4 { return "arrow.up.circle.fill" }
            if pitch > 4 { return "arrow.down.circle.fill" }
            return "face.smiling"
        case .distance:
            let targetMM = state.desiredDistanceMM ?? 550
            return targetMM <= 510
                ? "arrow.down.forward.and.arrow.up.backward"
                : "arrow.up.backward.and.arrow.down.forward"
        }
    }

    // MARK: - Quiet Bottom Progress Bar & Esc Hint

    private var bottomStatusBar: some View {
        let ord = FoveaText.calibrationPhaseOrdinal(state.phase, preset: state.preset)

        return HStack(spacing: 20) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 12) {
                    Text("Фаза \(ord.index)/\(ord.total): \(FoveaText.calibrationBriefingTitle(for: state.phase))")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(.cyan)

                    Text(String(format: "• %.0f%%", state.progress * 100))
                        .font(.system(size: 12, weight: .semibold, design: .monospaced))
                        .foregroundStyle(.white)

                    Text(String(format: "%.0f / %.0f с", state.elapsedSeconds, state.totalSeconds))
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.7))

                    Text("• Сэмплы: \(state.collectedSamples)")
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(.mint)
                }

                ProgressView(value: min(max(state.progress, 0), 1))
                    .progressViewStyle(.linear)
                    .tint(state.isSettling ? .orange : .mint)
                    .frame(width: 440)
            }

            Spacer()

            Button(action: onCancel) {
                HStack(spacing: 6) {
                    Text("Esc")
                        .font(.system(size: 11, weight: .bold, design: .monospaced))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.white.opacity(0.16), in: RoundedRectangle(cornerRadius: 4))
                    Text("Отмена")
                        .font(.system(size: 13, weight: .medium))
                }
                .foregroundStyle(.white.opacity(0.9))
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(Color.white.opacity(0.10), in: Capsule())
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 22)
        .padding(.vertical, 12)
        .background(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .fill(Color.black.opacity(0.55))
                .overlay(
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .stroke(Color.white.opacity(0.12), lineWidth: 1)
                )
        )
        .frame(maxWidth: 780)
    }

    private var validatingCard: some View {
        VStack(spacing: 16) {
            ProgressView()
                .controlSize(.large)
                .tint(.cyan)
            Text("Обучение 3D-модели калибровки…")
                .font(.title3.weight(.semibold))
                .foregroundStyle(.white)
            Text("Слой A (угол каппа и масштаб лица) + Слой B (Ridge-регрессия по позе) + hold-out проверка")
                .font(.subheadline)
                .foregroundStyle(.white.opacity(0.72))
                .multilineTextAlignment(.center)
                .frame(maxWidth: 420)
        }
        .padding(32)
        .background(
            RoundedRectangle(cornerRadius: 22, style: .continuous)
                .fill(Color.black.opacity(0.82))
                .overlay(
                    RoundedRectangle(cornerRadius: 22, style: .continuous)
                        .stroke(Color.cyan.opacity(0.45), lineWidth: 1.5)
                )
        )
    }

    // MARK: - High-Rate Canvas Target Rendering

    private func drawSubtleGrid(ctx: GraphicsContext, size: CGSize) {
        var path = Path()
        let cols = 5
        let rows = 3
        for c in 1..<cols {
            let x = size.width * CGFloat(c) / CGFloat(cols)
            path.move(to: CGPoint(x: x, y: 0))
            path.addLine(to: CGPoint(x: x, y: size.height))
        }
        for r in 1..<rows {
            let y = size.height * CGFloat(r) / CGFloat(rows)
            path.move(to: CGPoint(x: 0, y: y))
            path.addLine(to: CGPoint(x: size.width, y: y))
        }
        ctx.stroke(path, with: .color(.white.opacity(0.035)), lineWidth: 1)
    }

    private func drawPursuitTrail(ctx: GraphicsContext, size: CGSize) {
        let trail = store.pursuitTrail
        guard trail.count >= 2 else { return }
        for i in 1..<trail.count {
            let p0 = CGPoint(x: trail[i - 1].x * size.width, y: trail[i - 1].y * size.height)
            let p1 = CGPoint(x: trail[i].x * size.width, y: trail[i].y * size.height)
            let frac = Double(i) / Double(trail.count)
            var seg = Path()
            seg.move(to: p0)
            seg.addLine(to: p1)
            ctx.stroke(
                seg,
                with: .color(.cyan.opacity(0.35 * frac)),
                style: StrokeStyle(lineWidth: CGFloat(2.0 + 4.0 * frac), lineCap: .round)
            )
        }
    }

    private func drawCalibrationTarget(ctx: GraphicsContext, size: CGSize, dimmed: Bool) {
        let center = CGPoint(
            x: CGFloat(state.targetPointNormalized.x) * size.width,
            y: CGFloat(state.targetPointNormalized.y) * size.height
        )

        let alphaScale: Double = dimmed ? 0.35 : 1.0
        let pulse = 0.5 + 0.5 * sin(store.pulsePhase * 6.0)
        let accent: Color = state.isSettling ? .orange : (state.phase == .smoothPursuit ? .cyan : .mint)

        // 1. Внешний ореол:
        //    - Во время паузы (isSettling): янтарная дуга обратного отсчёта
        //    - Во время записи: плавно сжимающееся изумрудное кольцо фиксации
        let outerRadius: CGFloat
        if state.isSettling {
            outerRadius = CGFloat(34.0 + 3.0 * pulse)
        } else if state.phase == .smoothPursuit {
            outerRadius = CGFloat(24.0 + 5.0 * pulse)
        } else {
            let shrink = CGFloat(1.0 - store.activeHoldFraction)
            outerRadius = CGFloat(15.0 + 24.0 * shrink + 2.0 * pulse)
        }

        let haloRect = CGRect(
            x: center.x - outerRadius,
            y: center.y - outerRadius,
            width: outerRadius * 2,
            height: outerRadius * 2
        )
        ctx.fill(Path(ellipseIn: haloRect), with: .color(accent.opacity(0.14 * alphaScale)))

        if state.isSettling && !dimmed {
            // Фоновое тусклое кольцо + яркая янтарная дуга оставшейся паузы
            ctx.stroke(Path(ellipseIn: haloRect), with: .color(Color.orange.opacity(0.25)), lineWidth: 2.5)
            let frac = max(0.02, min(1.0, store.pauseFractionRemaining))
            var arc = Path()
            arc.addArc(
                center: center,
                radius: outerRadius,
                startAngle: .degrees(-90),
                endAngle: .degrees(-90 + 360.0 * frac),
                clockwise: false
            )
            ctx.stroke(arc, with: .color(.orange), style: StrokeStyle(lineWidth: 3.5, lineCap: .round))
        } else {
            ctx.stroke(Path(ellipseIn: haloRect), with: .color(accent.opacity(0.90 * alphaScale)), lineWidth: 2.6)
        }

        // 2. Высококонтрастное белое кольцо мишени
        let midR: CGFloat = 12.5
        let midRect = CGRect(x: center.x - midR, y: center.y - midR, width: midR * 2, height: midR * 2)
        ctx.fill(Path(ellipseIn: midRect), with: .color(.white.opacity(alphaScale)))
        ctx.stroke(Path(ellipseIn: midRect), with: .color(accent.opacity(alphaScale)), lineWidth: 2.8)

        // 3. Центральный фовеальный «яблочко»-маркер (3 pt) для точной фиксации взгляда
        let coreR: CGFloat = 3.0
        let coreRect = CGRect(x: center.x - coreR, y: center.y - coreR, width: coreR * 2, height: coreR * 2)
        ctx.fill(Path(ellipseIn: coreRect), with: .color(Color(red: 0.05, green: 0.08, blue: 0.14).opacity(alphaScale)))
    }

    private func phaseSymbol(_ phase: CalibrationPhase) -> String {
        switch phase {
        case .anchor: return "scope"
        case .smoothPursuit: return "point.topleft.down.to.point.bottomright.curvepath"
        case .headPose: return "arrow.left.and.right.circle"
        case .distance: return "arrow.up.left.and.arrow.down.right"
        }
    }
}
