import SwiftUI
import AppKit
import FoveaCore
import FoveaCalibration
import FoveaEngine

// MARK: - Application Delegate (Ensures Native Regular Activation via SwiftPM or .app)

@MainActor
final class FoveaAppDelegate: NSObject, NSApplicationDelegate {
    weak var viewModel: AppViewModel?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationWillTerminate(_ notification: Notification) {
        viewModel?.teardown()
    }
}

// MARK: - Main Entry Point

@main
struct FoveaApp: App {
    @NSApplicationDelegateAdaptor(FoveaAppDelegate.self) private var appDelegate
    @State private var viewModel = AppViewModel()

    var body: some Scene {
        WindowGroup("Fovea Eye Tracker", id: "main") {
            MainWorkspaceView(viewModel: viewModel)
                .onAppear {
                    appDelegate.viewModel = viewModel
                }
        }
        .defaultSize(width: 1080, height: 740)
        .windowResizability(.contentMinSize)

        MenuBarExtra {
            MenuBarPanelView(viewModel: viewModel)
                .onAppear {
                    appDelegate.viewModel = viewModel
                }
        } label: {
            Image(systemName: viewModel.menuBarSymbolName)
                .symbolRenderingMode(.hierarchical)
        }
        .menuBarExtraStyle(.window)
    }
}

// MARK: - Main NavigationSplitView Window

private struct MainWorkspaceView: View {
    @Bindable var viewModel: AppViewModel

    var body: some View {
        NavigationSplitView {
            VStack(spacing: 0) {
                List(FoveaSection.allCases, selection: $viewModel.selectedSection) { section in
                    NavigationLink(value: section) {
                        HStack(spacing: 9) {
                            Image(systemName: section.symbol)
                                .foregroundStyle(sectionAccent(section))
                                .frame(width: 18)
                            Text(section.title)
                                .font(.body)
                            Spacer()
                            if section == .gesturesMusic && viewModel.config.gestureMode == .music {
                                Text("🎵")
                                    .font(.caption)
                            } else if section == .calibration && viewModel.activeProfile != nil {
                                Circle()
                                    .fill(Color.mint)
                                    .frame(width: 7, height: 7)
                            }
                        }
                    }
                }
                .listStyle(.sidebar)

                Divider()

                // Компактная живая строка статуса внизу боковой панели
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 8) {
                        Circle()
                            .fill(viewModel.isRunning ? Color.mint : Color.secondary)
                            .frame(width: 8, height: 8)
                        Text(FoveaText.engineStateLabel(viewModel.telemetry.state))
                            .font(.caption.weight(.semibold))
                            .lineLimit(1)
                        Spacer()
                        if viewModel.isRunning {
                            Text(String(format: "%.0f Гц", viewModel.telemetry.outputFPS))
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                    }

                    HStack(spacing: 6) {
                        Text(viewModel.activeCalibrationSummaryText)
                            .font(.caption2.monospacedDigit().weight(.semibold))
                            .foregroundStyle(viewModel.activeProfile != nil ? .mint : .orange)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2)
                            .background(Color.primary.opacity(0.06), in: Capsule())

                        if let lid = viewModel.effectiveLidAngleDegrees {
                            Text(String(format: "Крышка %.0f°", lid))
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                    }

                    if viewModel.config.cursorMode != .off {
                        Button(role: .destructive) {
                            viewModel.triggerKillSwitch()
                        } label: {
                            Label("Стоп курсора (⌃⌥⌘G)", systemImage: "hand.raised.fill")
                                .font(.caption.weight(.semibold))
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.red)
                        .controlSize(.small)
                    }
                }
                .padding(12)
            }
            .navigationSplitViewColumnWidth(min: 205, ideal: 225, max: 260)
        } detail: {
            Group {
                switch viewModel.selectedSection {
                case .dashboard:
                    DashboardView(viewModel: viewModel)
                case .calibration:
                    CalibrationView(viewModel: viewModel)
                case .gesturesMusic:
                    GesturesMusicView(viewModel: viewModel)
                case .diagnostics:
                    DiagnosticsView(viewModel: viewModel)
                case .settings:
                    SettingsView(viewModel: viewModel)
                }
            }
            .frame(minWidth: 760, minHeight: 560)
            .navigationTitle("Fovea • \(viewModel.selectedSection.title)")
        }
    }

    private func sectionAccent(_ section: FoveaSection) -> Color {
        switch section {
        case .dashboard: return .cyan
        case .calibration: return .mint
        case .gesturesMusic: return .pink
        case .diagnostics: return .indigo
        case .settings: return .secondary
        }
    }
}

// MARK: - Menu Bar Extra Popover Panel

private struct MenuBarPanelView: View {
    @Bindable var viewModel: AppViewModel
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        VStack(alignment: .leading, spacing: 11) {
            // 1. Live Status Header (State, FPS, Calibration °, Lid Angle °)
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Circle()
                        .fill(viewModel.isRunning ? Color.mint : Color.secondary)
                        .frame(width: 9, height: 9)
                    Text("Fovea")
                        .font(.headline)
                    Text("• \(FoveaText.engineStateLabel(viewModel.telemetry.state))")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                    Spacer()
                }

                HStack(spacing: 10) {
                    statusChip(
                        icon: "speedometer",
                        text: String(format: "%.0f / %.0f Гц", viewModel.telemetry.pipelineFPS, viewModel.telemetry.outputFPS)
                    )
                    statusChip(
                        icon: "scope",
                        text: viewModel.activeCalibrationSummaryText
                    )
                    if let lid = viewModel.effectiveLidAngleDegrees {
                        statusChip(
                            icon: "laptopcomputer",
                            text: String(format: "%.0f°", lid)
                        )
                    }
                }
            }
            .padding(10)
            .background(Color.primary.opacity(0.05), in: RoundedRectangle(cornerRadius: 10))

            // 2. Start / Stop Tracking + Overlay Toggle
            HStack(spacing: 8) {
                if viewModel.isRunning {
                    Button(role: .destructive) {
                        viewModel.stopTracking()
                    } label: {
                        Label("Стоп трекинга", systemImage: "stop.fill")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.red)
                } else {
                    Button {
                        viewModel.startLiveTracking()
                    } label: {
                        Label("Старт трекинга", systemImage: "play.fill")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                }

                Button {
                    viewModel.toggleOverlay()
                } label: {
                    Label(
                        viewModel.config.showGazeOverlay ? "Оверлей" : "Скрыт",
                        systemImage: viewModel.config.showGazeOverlay ? "eye.fill" : "eye.slash"
                    )
                }
                .buttonStyle(.bordered)
                .tint(viewModel.config.showGazeOverlay ? .cyan : .secondary)
            }

            Divider()

            // 3. Quick Cursor Mode Picker
            VStack(alignment: .leading, spacing: 5) {
                Text("Режим курсора")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                Picker("Режим курсора", selection: Binding(
                    get: { viewModel.config.cursorMode },
                    set: { viewModel.setCursorMode($0) }
                )) {
                    ForEach(CursorControlMode.allCases, id: \.self) { mode in
                        Text(FoveaText.cursorModeName(mode)).tag(mode)
                    }
                }
                .labelsHidden()
                .pickerStyle(.segmented)
            }

            // 4. Quick Gesture Mode Picker
            VStack(alignment: .leading, spacing: 5) {
                Text("Режим жестов")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                Picker("Режим жестов", selection: Binding(
                    get: { viewModel.config.gestureMode },
                    set: { viewModel.setGestureMode($0) }
                )) {
                    ForEach(GestureOperatingMode.allCases, id: \.self) { mode in
                        Text(FoveaText.gestureModeName(mode)).tag(mode)
                    }
                }
                .labelsHidden()
                .pickerStyle(.menu)
                .frame(maxWidth: .infinity)
            }

            // 5. Quick Music Mode Toggle & Calibration Submenu
            Button {
                viewModel.toggleMusicMode()
            } label: {
                HStack {
                    Image(systemName: "music.note.list")
                    Text("🎵 Переключить музыкальный режим")
                    Spacer()
                    Text(viewModel.config.gestureMode == .music ? "ВКЛ" : "ВЫКЛ")
                        .font(.caption2.weight(.bold))
                        .foregroundStyle(viewModel.config.gestureMode == .music ? .pink : .secondary)
                }
                .frame(maxWidth: .infinity)
            }
            .buttonStyle(.bordered)
            .tint(viewModel.config.gestureMode == .music ? .pink : .accentColor)

            Menu {
                Button {
                    viewModel.startCalibration(preset: .quick)
                } label: {
                    Label("Быстрая калибровка (18 с)", systemImage: "hare")
                }
                Button {
                    viewModel.startCalibration(preset: .standard)
                } label: {
                    Label("Стандартная калибровка (45 с • рекомендуется)", systemImage: "scope")
                }
                Button {
                    viewModel.startCalibration(preset: .precision)
                } label: {
                    Label("Максимальная точность (70 с)", systemImage: "target")
                }
                if viewModel.isCalibrating {
                    Divider()
                    Button(role: .destructive) {
                        viewModel.cancelCalibration()
                    } label: {
                        Label("Отменить текущую калибровку", systemImage: "xmark.circle")
                    }
                }
            } label: {
                HStack {
                    Image(systemName: "scope")
                    Text("Калибровка (18 с / 45 с)")
                    Spacer()
                }
            }
            .menuStyle(.borderedButton)

            // 6. Red Emergency Kill-Switch Button
            Button(role: .destructive) {
                viewModel.triggerKillSwitch()
            } label: {
                HStack {
                    Image(systemName: "hand.raised.fill")
                    Text("Аварийный стоп курсора (⌃⌥⌘G)")
                        .fontWeight(.semibold)
                }
                .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .tint(.red)

            Divider()

            // 7. Open Main Window + Quit
            HStack {
                Button {
                    openWindow(id: "main")
                    NSApp.activate(ignoringOtherApps: true)
                } label: {
                    Label("Открыть окно Fovea", systemImage: "macwindow")
                }
                .buttonStyle(.borderless)

                Spacer()

                Button {
                    viewModel.teardown()
                    NSApp.terminate(nil)
                } label: {
                    Label("Выход", systemImage: "power")
                }
                .buttonStyle(.borderless)
                .foregroundStyle(.secondary)
            }
            .font(.subheadline)
        }
        .padding(14)
        .frame(width: 326)
    }

    private func statusChip(icon: String, text: String) -> some View {
        HStack(spacing: 4) {
            Image(systemName: icon)
                .font(.caption2)
                .foregroundStyle(.cyan)
            Text(text)
                .font(.caption2.monospacedDigit().weight(.medium))
        }
        .padding(.horizontal, 7)
        .padding(.vertical, 3)
        .background(Color.primary.opacity(0.06), in: Capsule())
    }
}
