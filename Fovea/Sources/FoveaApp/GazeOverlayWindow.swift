import AppKit
import SwiftUI
import QuartzCore

/// Данные одного кадра визуального оверлея взгляда и жестов (60–120 Гц).
public struct GazeOverlaySnapshot: Sendable {
    public var screenPoint: CGPoint?
    public var uncertaintyRadiusPoints: CGFloat
    public var confidence: Double
    public var isFixation: Bool
    public var isBlinking: Bool
    public var trail: [CGPoint]
    /// Прогресс dwell-клика (0…1), если активен.
    public var dwellProgress: Double
    public var dwellTargetRect: CGRect?
    /// Обратная связь взведения жеста (например, удержание подмигивания/долгого моргания).
    public var gestureArmingLabel: String?
    public var gestureArmingProgress: Double
    /// Режим «Точный зум ×4» (координата центра лупы).
    public var precisionZoomCenter: CGPoint?
    public var precisionZoomScale: CGFloat
    /// Краткое уведомление HUD (например, «🎵 Музыка: Пауза», «Режим жестов: ВКЛ»).
    public var hudToastText: String?
    public var hudToastSymbol: String?
    public var hudToastTimestamp: TimeInterval
    /// Активен ли режим управления музыкой или курсором (ненавязчивый уголковый бейдж).
    public var activeModeBadge: String?
    public var opacity: Double
    public var showTrail: Bool
    public var showUncertaintyHalo: Bool

    public init(
        screenPoint: CGPoint? = nil,
        uncertaintyRadiusPoints: CGFloat = 24,
        confidence: Double = 0,
        isFixation: Bool = false,
        isBlinking: Bool = false,
        trail: [CGPoint] = [],
        dwellProgress: Double = 0,
        dwellTargetRect: CGRect? = nil,
        gestureArmingLabel: String? = nil,
        gestureArmingProgress: Double = 0,
        precisionZoomCenter: CGPoint? = nil,
        precisionZoomScale: CGFloat = 4.0,
        hudToastText: String? = nil,
        hudToastSymbol: String? = nil,
        hudToastTimestamp: TimeInterval = 0,
        activeModeBadge: String? = nil,
        opacity: Double = 0.85,
        showTrail: Bool = true,
        showUncertaintyHalo: Bool = true
    ) {
        self.screenPoint = screenPoint
        self.uncertaintyRadiusPoints = uncertaintyRadiusPoints
        self.confidence = confidence
        self.isFixation = isFixation
        self.isBlinking = isBlinking
        self.trail = trail
        self.dwellProgress = dwellProgress
        self.dwellTargetRect = dwellTargetRect
        self.gestureArmingLabel = gestureArmingLabel
        self.gestureArmingProgress = gestureArmingProgress
        self.precisionZoomCenter = precisionZoomCenter
        self.precisionZoomScale = precisionZoomScale
        self.hudToastText = hudToastText
        self.hudToastSymbol = hudToastSymbol
        self.hudToastTimestamp = hudToastTimestamp
        self.activeModeBadge = activeModeBadge
        self.opacity = opacity
        self.showTrail = showTrail
        self.showUncertaintyHalo = showUncertaintyHalo
    }
}

/// Прозрачное click-through окно оверлея поверх всех рабочих столов и полноэкранных приложений.
/// Отрисовка выполняется через аппаратно ускоренный слой CoreAnimation / Metal-backed CALayer
/// без перехвата событий мыши и клавиатуры.
@MainActor
public final class GazeOverlayWindowController {
    private var windows: [CGDirectDisplayID: (window: NSWindow, view: GazeOverlayCanvasView)] = [:]
    private var isVisible = false

    public init() {}

    public func setVisible(_ visible: Bool) {
        isVisible = visible
        if visible {
            rebuildWindowsIfNeeded()
            for entry in windows.values {
                entry.window.orderFrontRegardless()
            }
        } else {
            for entry in windows.values {
                entry.window.orderOut(nil)
            }
        }
    }

    public func update(_ snapshot: GazeOverlaySnapshot) {
        guard isVisible else { return }
        if windows.isEmpty { rebuildWindowsIfNeeded() }
        for entry in windows.values {
            entry.view.snapshot = snapshot
            entry.view.needsDisplay = true
        }
    }

    public func rebuildWindowsIfNeeded() {
        var currentIDs = Set<CGDirectDisplayID>()
        for screen in NSScreen.screens {
            guard let id = (screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber).map({ CGDirectDisplayID($0.uint32Value) }) else {
                continue
            }
            currentIDs.insert(id)
            if let existing = windows[id] {
                existing.window.setFrame(screen.frame, display: false)
                existing.view.screenFrame = screen.frame
                continue
            }
            let window = NSWindow(
                contentRect: screen.frame,
                styleMask: [.borderless],
                backing: .buffered,
                defer: false,
                screen: screen
            )
            window.isOpaque = false
            window.backgroundColor = .clear
            window.hasShadow = false
            window.ignoresMouseEvents = true
            window.level = .screenSaver
            window.collectionBehavior = [
                .canJoinAllSpaces,
                .fullScreenAuxiliary,
                .stationary,
                .ignoresCycle
            ]
            window.animationBehavior = .none

            let view = GazeOverlayCanvasView(frame: NSRect(origin: .zero, size: screen.frame.size))
            view.screenFrame = screen.frame
            view.wantsLayer = true
            view.layer?.drawsAsynchronously = true
            window.contentView = view
            windows[id] = (window, view)
        }
        for staleID in windows.keys where !currentIDs.contains(staleID) {
            windows[staleID]?.window.orderOut(nil)
            windows.removeValue(forKey: staleID)
        }
    }

    public func teardown() {
        for entry in windows.values {
            entry.window.orderOut(nil)
            entry.window.close()
        }
        windows.removeAll()
        isVisible = false
    }
}

/// Высокочастотный слой отрисовки точки взгляда, хвоста, ореола 1σ, кольца dwell,
/// прогресса взведения жестов и HUD-уведомлений.
final class GazeOverlayCanvasView: NSView {
    var screenFrame: CGRect = .zero
    var snapshot = GazeOverlaySnapshot()

    override var isOpaque: Bool { false }

    override func draw(_ dirtyRect: NSRect) {
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }
        ctx.clear(bounds)

        let alpha = CGFloat(max(0.05, min(1.0, snapshot.opacity)))

        // 1. Хвост траектории взгляда
        if snapshot.showTrail, snapshot.trail.count >= 2 {
            let count = snapshot.trail.count
            for i in 1..<count {
                let p0 = localPoint(fromGlobal: snapshot.trail[i - 1])
                let p1 = localPoint(fromGlobal: snapshot.trail[i])
                guard bounds.insetBy(dx: -80, dy: -80).contains(p0) || bounds.insetBy(dx: -80, dy: -80).contains(p1) else {
                    continue
                }
                let t = CGFloat(i) / CGFloat(count)
                ctx.setStrokeColor(NSColor.systemCyan.withAlphaComponent(0.38 * t * alpha).cgColor)
                ctx.setLineWidth(1.5 + 2.5 * t)
                ctx.setLineCap(.round)
                ctx.beginPath()
                ctx.move(to: p0)
                ctx.addLine(to: p1)
                ctx.strokePath()
            }
        }

        // 2. Подсветка AX-элемента для dwell / snapping
        if let rect = snapshot.dwellTargetRect {
            let localRect = CGRect(
                x: rect.minX - screenFrame.minX,
                y: rect.minY - screenFrame.minY,
                width: rect.width,
                height: rect.height
            )
            if bounds.intersects(localRect) {
                let path = CGPath(roundedRect: localRect.insetBy(dx: -3, dy: -3), cornerWidth: 8, cornerHeight: 8, transform: nil)
                ctx.setStrokeColor(NSColor.systemMint.withAlphaComponent(0.75 * alpha).cgColor)
                ctx.setLineWidth(2.0)
                ctx.addPath(path)
                ctx.strokePath()
            }
        }

        // 3. Точка взгляда + ореол неопределённости 1σ + кольцо dwell / взведения жеста
        if let globalPt = snapshot.screenPoint {
            let pt = localPoint(fromGlobal: globalPt)
            if bounds.insetBy(dx: -120, dy: -120).contains(pt) {
                let radius = max(10, min(90, snapshot.uncertaintyRadiusPoints))
                let baseColor: NSColor = snapshot.isBlinking
                    ? .systemOrange
                    : (snapshot.isFixation ? .systemMint : .systemCyan)

                if snapshot.showUncertaintyHalo {
                    let haloRect = CGRect(x: pt.x - radius, y: pt.y - radius, width: radius * 2, height: radius * 2)
                    ctx.setFillColor(baseColor.withAlphaComponent(0.10 * alpha).cgColor)
                    ctx.fillEllipse(in: haloRect)
                    ctx.setStrokeColor(baseColor.withAlphaComponent(0.45 * alpha).cgColor)
                    ctx.setLineWidth(1.5)
                    ctx.strokeEllipse(in: haloRect)
                }

                // Кольцо прогресса dwell-клика
                if snapshot.dwellProgress > 0.02 {
                    drawProgressRing(
                        ctx: ctx,
                        center: pt,
                        radius: radius + 6,
                        progress: snapshot.dwellProgress,
                        color: NSColor.systemGreen.withAlphaComponent(0.95 * alpha),
                        lineWidth: 3.5
                    )
                }

                // Кольцо взведения жеста (анти-ложный визуальный фидбэк)
                if snapshot.gestureArmingProgress > 0.02 {
                    drawProgressRing(
                        ctx: ctx,
                        center: pt,
                        radius: radius + 12,
                        progress: snapshot.gestureArmingProgress,
                        color: NSColor.systemPurple.withAlphaComponent(0.95 * alpha),
                        lineWidth: 3.5
                    )
                }

                // Центральное перекрестие (точная точка)
                let dotR: CGFloat = snapshot.isFixation ? 5.0 : 6.0
                let dotRect = CGRect(x: pt.x - dotR, y: pt.y - dotR, width: dotR * 2, height: dotR * 2)
                ctx.setFillColor(NSColor.white.withAlphaComponent(0.95 * alpha).cgColor)
                ctx.fillEllipse(in: dotRect)
                ctx.setStrokeColor(baseColor.withAlphaComponent(0.95 * alpha).cgColor)
                ctx.setLineWidth(2.0)
                ctx.strokeEllipse(in: dotRect)
            }
        }

        // 4. Визуальная рамка Precision Zoom ×4
        if let zoomCenter = snapshot.precisionZoomCenter {
            let local = localPoint(fromGlobal: zoomCenter)
            if bounds.contains(local) {
                let box = CGRect(x: local.x - 150, y: local.y - 150, width: 300, height: 300)
                let path = CGPath(roundedRect: box, cornerWidth: 18, cornerHeight: 18, transform: nil)
                ctx.setFillColor(NSColor.black.withAlphaComponent(0.28).cgColor)
                ctx.addPath(path)
                ctx.fillPath()
                ctx.setStrokeColor(NSColor.systemYellow.withAlphaComponent(0.9).cgColor)
                ctx.setLineWidth(2.5)
                ctx.addPath(path)
                ctx.strokePath()
                drawPillText(
                    ctx: ctx,
                    text: "Точный зум ×\(Int(snapshot.precisionZoomScale)) — посмотрите на цель и моргните",
                    center: CGPoint(x: local.x, y: box.maxY + 20),
                    tint: .systemYellow
                )
            }
        }

        // 5. Индикатор взведения жеста или HUD-уведомление в верхней части экрана
        let isMainScreen = screenFrame.origin == .zero
        if isMainScreen {
            if let toast = snapshot.hudToastText,
               Date().timeIntervalSinceReferenceDate - snapshot.hudToastTimestamp < 2.2 {
                drawPillText(
                    ctx: ctx,
                    text: toast,
                    center: CGPoint(x: bounds.midX, y: bounds.maxY - 82),
                    tint: .systemIndigo
                )
            } else if let armLabel = snapshot.gestureArmingLabel, snapshot.gestureArmingProgress > 0.05 {
                let pct = Int((snapshot.gestureArmingProgress * 100).rounded())
                drawPillText(
                    ctx: ctx,
                    text: "\(armLabel) \(pct)%",
                    center: CGPoint(x: bounds.midX, y: bounds.maxY - 82),
                    tint: .systemPurple
                )
            }

            if let badge = snapshot.activeModeBadge {
                drawPillText(
                    ctx: ctx,
                    text: badge,
                    center: CGPoint(x: bounds.maxX - 135, y: bounds.maxY - 58),
                    tint: .systemTeal,
                    fontSize: 12
                )
            }
        }
    }

    private func localPoint(fromGlobal p: CGPoint) -> CGPoint {
        CGPoint(x: p.x - screenFrame.minX, y: p.y - screenFrame.minY)
    }

    private func drawProgressRing(ctx: CGContext, center: CGPoint, radius: CGFloat, progress: Double, color: NSColor, lineWidth: CGFloat) {
        let clamped = max(0, min(1, progress))
        let startAngle = CGFloat.pi / 2
        let endAngle = startAngle - CGFloat(clamped * 2 * .pi)
        ctx.setStrokeColor(color.cgColor)
        ctx.setLineWidth(lineWidth)
        ctx.setLineCap(.round)
        ctx.beginPath()
        ctx.addArc(center: center, radius: radius, startAngle: startAngle, endAngle: endAngle, clockwise: true)
        ctx.strokePath()
    }

    private func drawPillText(ctx: CGContext, text: String, center: CGPoint, tint: NSColor, fontSize: CGFloat = 14) {
        let attrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: fontSize, weight: .semibold),
            .foregroundColor: NSColor.white
        ]
        let attributed = NSAttributedString(string: text, attributes: attrs)
        let size = attributed.size()
        let padX: CGFloat = 16
        let padY: CGFloat = 8
        let pillRect = CGRect(
            x: center.x - size.width / 2 - padX,
            y: center.y - size.height / 2 - padY,
            width: size.width + padX * 2,
            height: size.height + padY * 2
        )
        let path = CGPath(roundedRect: pillRect, cornerWidth: pillRect.height / 2, cornerHeight: pillRect.height / 2, transform: nil)
        ctx.setFillColor(NSColor.black.withAlphaComponent(0.76).cgColor)
        ctx.addPath(path)
        ctx.fillPath()
        ctx.setStrokeColor(tint.withAlphaComponent(0.85).cgColor)
        ctx.setLineWidth(1.5)
        ctx.addPath(path)
        ctx.strokePath()

        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(cgContext: ctx, flipped: false)
        attributed.draw(at: CGPoint(x: pillRect.minX + padX, y: pillRect.minY + padY))
        NSGraphicsContext.restoreGraphicsState()
    }
}
