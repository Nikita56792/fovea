import Foundation
import simd
import CoreGraphics
import AppKit
import ApplicationServices
import Carbon
import FoveaCore

// MARK: - Coordinate Space & Accessibility Target

/// Screen coordinate convention used by ``CoreGraphicsEventInjector`` and ``MacAccessibilityProvider``.
public enum ScreenCoordinateSpace: String, Sendable, Codable {
    /// AppKit global screen coordinates (origin at bottom-left of primary display, Y upward).
    /// Matches ``PointOfRegard/pointsX`` and ``PointOfRegard/pointsY``.
    case appKitBottomLeft
    /// CoreGraphics / Accessibility coordinates (origin at top-left of primary display, Y downward).
    case coreGraphicsTopLeft

    func toCoreGraphics(_ point: CGPoint) -> CGPoint {
        switch self {
        case .coreGraphicsTopLeft:
            return point
        case .appKitBottomLeft:
            let mainHeight = CGDisplayBounds(CGMainDisplayID()).height
            return CGPoint(x: point.x, y: mainHeight - point.y)
        }
    }

    func fromCoreGraphics(_ point: CGPoint) -> CGPoint {
        toCoreGraphics(point) // Self-inverse reflection across `mainHeight`.
    }

    func fromCoreGraphics(_ rect: CGRect) -> CGRect {
        switch self {
        case .coreGraphicsTopLeft:
            return rect
        case .appKitBottomLeft:
            let mainHeight = CGDisplayBounds(CGMainDisplayID()).height
            return CGRect(
                x: rect.origin.x,
                y: mainHeight - rect.origin.y - rect.height,
                width: rect.width,
                height: rect.height
            )
        }
    }
}

/// Interactive macOS UI target discovered via the Accessibility API (`AXUIElement`).
public struct AccessibilityTarget: Sendable, Equatable {
    public let frame: CGRect
    public let role: String
    public let title: String?
    /// Stable identifier used to lock dwell progress onto the same element across jitter.
    public let identifier: String

    public init(frame: CGRect, role: String, title: String? = nil, identifier: String? = nil) {
        self.frame = frame
        self.role = role
        self.title = title
        self.identifier = identifier ?? "\(role)|\(title ?? "")|\(Int(frame.origin.x.rounded()))x\(Int(frame.origin.y.rounded()))"
    }

    public var center: CGPoint {
        CGPoint(x: frame.midX, y: frame.midY)
    }

    public func contains(_ point: CGPoint, margin: Double = 0) -> Bool {
        frame.insetBy(dx: -margin, dy: -margin).contains(point)
    }
}

// MARK: - Event Injection & Accessibility Protocols

/// System event injection abstraction (backed by CoreGraphics in production, mockable in tests).
public protocol SystemEventInjecting: Sendable {
    func currentMouseLocation() -> CGPoint
    @discardableResult func moveCursor(to point: CGPoint) -> Bool
    @discardableResult func leftClick(at point: CGPoint) -> Bool
    @discardableResult func rightClick(at point: CGPoint) -> Bool
    @discardableResult func doubleClick(at point: CGPoint) -> Bool
    @discardableResult func scroll(deltaX: Double, deltaY: Double, at point: CGPoint) -> Bool
    @discardableResult func postShortcut(keyCode: UInt16, modifiers: UInt64) -> Bool
}

/// Queries clickable macOS UI elements near a screen coordinate.
public protocol AccessibilityElementProviding: Sendable {
    func clickableElement(near point: CGPoint, searchRadius: Double) -> AccessibilityTarget?
}

// MARK: - Production macOS Implementations

/// Live CoreGraphics event injector (`CGEvent` posting to `.cghidEventTap`).
public struct CoreGraphicsEventInjector: SystemEventInjecting, Sendable {
    public let coordinateSpace: ScreenCoordinateSpace

    public init(coordinateSpace: ScreenCoordinateSpace = .appKitBottomLeft) {
        self.coordinateSpace = coordinateSpace
    }

    public func currentMouseLocation() -> CGPoint {
        let cgLoc = CGEvent(source: nil)?.location ?? .zero
        return coordinateSpace.fromCoreGraphics(cgLoc)
    }

    @discardableResult
    public func moveCursor(to point: CGPoint) -> Bool {
        let cgPt = coordinateSpace.toCoreGraphics(point)
        guard let event = CGEvent(
            mouseEventSource: nil,
            mouseType: .mouseMoved,
            mouseCursorPosition: cgPt,
            mouseButton: .left
        ) else { return false }
        event.post(tap: .cghidEventTap)
        return true
    }

    @discardableResult
    public func leftClick(at point: CGPoint) -> Bool {
        postClick(at: point, downType: .leftMouseDown, upType: .leftMouseUp, button: .left, clickState: 1)
    }

    @discardableResult
    public func rightClick(at point: CGPoint) -> Bool {
        postClick(at: point, downType: .rightMouseDown, upType: .rightMouseUp, button: .right, clickState: 1)
    }

    @discardableResult
    public func doubleClick(at point: CGPoint) -> Bool {
        let first = postClick(at: point, downType: .leftMouseDown, upType: .leftMouseUp, button: .left, clickState: 1)
        let second = postClick(at: point, downType: .leftMouseDown, upType: .leftMouseUp, button: .left, clickState: 2)
        return first && second
    }

    @discardableResult
    public func scroll(deltaX: Double, deltaY: Double, at point: CGPoint) -> Bool {
        let cgPt = coordinateSpace.toCoreGraphics(point)
        guard let event = CGEvent(
            scrollWheelEvent2Source: nil,
            units: .pixel,
            wheelCount: 2,
            wheel1: Int32(deltaY.rounded()),
            wheel2: Int32(deltaX.rounded()),
            wheel3: 0
        ) else { return false }
        event.location = cgPt
        event.post(tap: .cghidEventTap)
        return true
    }

    @discardableResult
    public func postShortcut(keyCode: UInt16, modifiers: UInt64) -> Bool {
        guard let down = CGEvent(keyboardEventSource: nil, virtualKey: CGKeyCode(keyCode), keyDown: true),
              let up = CGEvent(keyboardEventSource: nil, virtualKey: CGKeyCode(keyCode), keyDown: false)
        else { return false }
        let flags = CGEventFlags(rawValue: modifiers)
        down.flags = flags
        up.flags = flags
        down.post(tap: .cghidEventTap)
        up.post(tap: .cghidEventTap)
        return true
    }

    private func postClick(
        at point: CGPoint,
        downType: CGEventType,
        upType: CGEventType,
        button: CGMouseButton,
        clickState: Int64
    ) -> Bool {
        let cgPt = coordinateSpace.toCoreGraphics(point)
        guard let down = CGEvent(mouseEventSource: nil, mouseType: downType, mouseCursorPosition: cgPt, mouseButton: button),
              let up = CGEvent(mouseEventSource: nil, mouseType: upType, mouseCursorPosition: cgPt, mouseButton: button)
        else { return false }
        down.setIntegerValueField(.mouseEventClickState, value: clickState)
        up.setIntegerValueField(.mouseEventClickState, value: clickState)
        down.post(tap: .cghidEventTap)
        up.post(tap: .cghidEventTap)
        return true
    }
}

/// Live macOS Accessibility API (`AXUIElement`) provider for cursor snapping & target-locked dwell.
public struct MacAccessibilityProvider: AccessibilityElementProviding, Sendable {
    public let coordinateSpace: ScreenCoordinateSpace

    private static let interactiveRoles: Set<String> = [
        "AXButton", "AXLink", "AXMenuItem", "AXMenuBarItem", "AXCheckBox",
        "AXRadioButton", "AXPopUpButton", "AXTab", "AXTextField", "AXTextArea",
        "AXSearchField", "AXDisclosureTriangle", "AXComboBox", "AXSlider",
        "AXSegmentedControl", "AXDockItem", "AXToolbarButton"
    ]

    public init(coordinateSpace: ScreenCoordinateSpace = .appKitBottomLeft) {
        self.coordinateSpace = coordinateSpace
    }

    public func clickableElement(near point: CGPoint, searchRadius: Double) -> AccessibilityTarget? {
        guard AXIsProcessTrusted() else { return nil }
        let systemWide = AXUIElementCreateSystemWide()
        let cgCenter = coordinateSpace.toCoreGraphics(point)

        // Probe exact point first.
        if let direct = queryClickableElement(atCGPoint: cgCenter, systemWide: systemWide) {
            return direct
        }

        // If exact hit missed a clickable element, probe a compact 4-point ring within `searchRadius`.
        guard searchRadius > 2.0 else { return nil }
        let r = searchRadius * 0.65
        let offsets: [CGPoint] = [
            CGPoint(x: r, y: 0),
            CGPoint(x: -r, y: 0),
            CGPoint(x: 0, y: r),
            CGPoint(x: 0, y: -r),
        ]

        var bestTarget: AccessibilityTarget?
        var bestDist = Double.infinity

        for offset in offsets {
            let probe = CGPoint(x: cgCenter.x + offset.x, y: cgCenter.y + offset.y)
            if let candidate = queryClickableElement(atCGPoint: probe, systemWide: systemWide) {
                let d = hypot(candidate.center.x - point.x, candidate.center.y - point.y)
                if d <= searchRadius && d < bestDist {
                    bestDist = d
                    bestTarget = candidate
                }
            }
        }
        return bestTarget
    }

    private func queryClickableElement(atCGPoint cgPoint: CGPoint, systemWide: AXUIElement) -> AccessibilityTarget? {
        var rawElement: AXUIElement?
        let err = AXUIElementCopyElementAtPosition(systemWide, Float(cgPoint.x), Float(cgPoint.y), &rawElement)
        guard err == .success, var current = rawElement else { return nil }

        // Walk up to 3 ancestor levels so hitting an inner `AXStaticText` resolves its enclosing `AXButton`/`AXLink`.
        for _ in 0..<4 {
            if let target = extractInteractiveTarget(from: current) {
                return target
            }
            guard let parent = copyElementAttribute(current, attribute: kAXParentAttribute) else { break }
            current = parent
        }
        return nil
    }

    private func extractInteractiveTarget(from element: AXUIElement) -> AccessibilityTarget? {
        let role = copyStringAttribute(element, attribute: kAXRoleAttribute) ?? ""
        let hasPressAction = copyActions(element).contains(kAXPressAction)
        guard Self.interactiveRoles.contains(role) || hasPressAction else { return nil }

        guard let pos = copyPointAttribute(element, attribute: kAXPositionAttribute),
              let size = copySizeAttribute(element, attribute: kAXSizeAttribute),
              size.width >= 6, size.height >= 6,
              size.width <= 900, size.height <= 400
        else { return nil }

        let cgRect = CGRect(origin: pos, size: size)
        let frame = coordinateSpace.fromCoreGraphics(cgRect)
        let title = copyStringAttribute(element, attribute: kAXTitleAttribute)
            ?? copyStringAttribute(element, attribute: kAXDescriptionAttribute)
        return AccessibilityTarget(frame: frame, role: role, title: title)
    }

    private func copyStringAttribute(_ element: AXUIElement, attribute: String) -> String? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attribute as CFString, &value) == .success,
              let str = value as? String, !str.isEmpty
        else { return nil }
        return str
    }

    private func copyElementAttribute(_ element: AXUIElement, attribute: String) -> AXUIElement? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attribute as CFString, &value) == .success,
              let cfVal = value,
              CFGetTypeID(cfVal) == AXUIElementGetTypeID()
        else { return nil }
        return unsafeDowncast(cfVal, to: AXUIElement.self)
    }

    private func copyPointAttribute(_ element: AXUIElement, attribute: String) -> CGPoint? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attribute as CFString, &value) == .success,
              let cfVal = value,
              CFGetTypeID(cfVal) == AXValueGetTypeID()
        else { return nil }
        var pt = CGPoint.zero
        let axVal = unsafeDowncast(cfVal, to: AXValue.self)
        return AXValueGetValue(axVal, .cgPoint, &pt) ? pt : nil
    }

    private func copySizeAttribute(_ element: AXUIElement, attribute: String) -> CGSize? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attribute as CFString, &value) == .success,
              let cfVal = value,
              CFGetTypeID(cfVal) == AXValueGetTypeID()
        else { return nil }
        var sz = CGSize.zero
        let axVal = unsafeDowncast(cfVal, to: AXValue.self)
        return AXValueGetValue(axVal, .cgSize, &sz) ? sz : nil
    }

    private func copyActions(_ element: AXUIElement) -> [String] {
        var names: CFArray?
        guard AXUIElementCopyActionNames(element, &names) == .success,
              let list = names as? [String]
        else { return [] }
        return list
    }
}

// MARK: - Thread-Safe Mocks for Testing

/// Recorded system event emitted through ``MockEventInjector``.
public enum MockInjectedEvent: Sendable, Equatable {
    case move(CGPoint)
    case leftClick(CGPoint)
    case rightClick(CGPoint)
    case doubleClick(CGPoint)
    case scroll(deltaX: Double, deltaY: Double, point: CGPoint)
    case shortcut(keyCode: UInt16, modifiers: UInt64)
}

/// Thread-safe mock ``SystemEventInjecting`` implementation for deterministic unit tests.
public final class MockEventInjector: SystemEventInjecting, @unchecked Sendable {
    private let lock = NSLock()
    private var _mouseLocation: CGPoint
    private var _events: [MockInjectedEvent] = []

    public init(initialMouseLocation: CGPoint = .zero) {
        self._mouseLocation = initialMouseLocation
    }

    public func currentMouseLocation() -> CGPoint {
        lock.lock()
        defer { lock.unlock() }
        return _mouseLocation
    }

    /// Simulates physical hand movement of the mouse/trackpad without logging a synthetic event.
    public func simulatePhysicalMouseMove(to point: CGPoint) {
        lock.lock()
        defer { lock.unlock() }
        _mouseLocation = point
    }

    @discardableResult
    public func moveCursor(to point: CGPoint) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        _mouseLocation = point
        _events.append(.move(point))
        return true
    }

    @discardableResult
    public func leftClick(at point: CGPoint) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        _mouseLocation = point
        _events.append(.leftClick(point))
        return true
    }

    @discardableResult
    public func rightClick(at point: CGPoint) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        _mouseLocation = point
        _events.append(.rightClick(point))
        return true
    }

    @discardableResult
    public func doubleClick(at point: CGPoint) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        _mouseLocation = point
        _events.append(.doubleClick(point))
        return true
    }

    @discardableResult
    public func scroll(deltaX: Double, deltaY: Double, at point: CGPoint) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        _events.append(.scroll(deltaX: deltaX, deltaY: deltaY, point: point))
        return true
    }

    @discardableResult
    public func postShortcut(keyCode: UInt16, modifiers: UInt64) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        _events.append(.shortcut(keyCode: keyCode, modifiers: modifiers))
        return true
    }

    public var events: [MockInjectedEvent] {
        lock.lock()
        defer { lock.unlock() }
        return _events
    }

    public func reset() {
        lock.lock()
        defer { lock.unlock() }
        _events.removeAll(keepingCapacity: true)
    }
}

/// Thread-safe mock ``AccessibilityElementProviding`` for unit tests.
public final class MockAccessibilityProvider: AccessibilityElementProviding, @unchecked Sendable {
    private let lock = NSLock()
    private var _targets: [AccessibilityTarget]

    public init(targets: [AccessibilityTarget] = []) {
        self._targets = targets
    }

    public var targets: [AccessibilityTarget] {
        get {
            lock.lock()
            defer { lock.unlock() }
            return _targets
        }
        set {
            lock.lock()
            defer { lock.unlock() }
            _targets = newValue
        }
    }

    public func clickableElement(near point: CGPoint, searchRadius: Double) -> AccessibilityTarget? {
        lock.lock()
        let snapshot = _targets
        lock.unlock()

        // Prefer an element directly containing the point.
        if let containing = snapshot.first(where: { $0.frame.contains(point) }) {
            return containing
        }
        // Otherwise pick the closest element whose bounds lie within `searchRadius`.
        var best: AccessibilityTarget?
        var bestDist = Double.infinity
        for target in snapshot {
            let clampedX = min(max(point.x, target.frame.minX), target.frame.maxX)
            let clampedY = min(max(point.y, target.frame.minY), target.frame.maxY)
            let d = hypot(point.x - clampedX, point.y - clampedY)
            if d <= searchRadius && d < bestDist {
                bestDist = d
                best = target
            }
        }
        return best
    }
}

// MARK: - Cursor Mode

/// Operating mode for gaze-assisted cursor control.
public enum CursorMode: String, Codable, Sendable, CaseIterable {
    /// Default safe mode on launch: gaze tracking runs, cursor is never moved.
    case off
    /// MAGIC pointing: cursor teleports toward gaze ONLY when physical mouse motion begins
    /// and gaze is further than the teleport threshold (`110 pt`).
    case magic
    /// Direct accessibility tracking with `AXUIElement` snapping and speed limiting.
    case absolute
    /// MAGIC pointing by default, temporarily elevating to `.absolute` while a modifier is held.
    case hybrid
}

// MARK: - Dwell Click Engine

/// Live state exposed to the Metal overlay ring during dwell arming.
public struct DwellProgress: Sendable, Equatable {
    public let center: CGPoint
    /// Normalized fill ratio `0...1` for the visual ring.
    public let progress: Double
    /// Human-readable label of the locked Accessibility element (if any).
    public let targetLabel: String?
    /// Bounding rectangle of the locked Accessibility element (if any).
    public let targetBounds: CGRect?
    /// True while inside the post-click refractory window (suppressing auto-repeat).
    public let isRefractory: Bool
    /// True on the exact frame the dwell click triggered.
    public let didTriggerClick: Bool

    public init(
        center: CGPoint,
        progress: Double,
        targetLabel: String?,
        targetBounds: CGRect? = nil,
        isRefractory: Bool = false,
        didTriggerClick: Bool = false
    ) {
        self.center = center
        self.progress = progress
        self.targetLabel = targetLabel
        self.targetBounds = targetBounds
        self.isRefractory = isRefractory
        self.didTriggerClick = didTriggerClick
    }
}

/// Adaptive dwell-click state machine (`550–1000 ms`) with `AXUIElement` target locking,
/// `36 pt` circular fallback lock, and `900 ms` post-click refractory guard.
public struct DwellClickEngine: Sendable {

    public struct Configuration: Sendable, Equatable, Codable {
        public var minDwellDuration: Seconds
        public var maxDwellDuration: Seconds
        public var initialDwellDuration: Seconds
        /// Fallback lock circle radius when no clickable `AXUIElement` is present.
        public var fallbackLockRadius: Points
        /// Extra hysteresis margin around an `AXUIElement` rect so border tremor does not reset dwell.
        public var targetMargin: Points
        /// Post-click refractory period preventing repeated clicks on the same target.
        public var refractoryDuration: Seconds
        /// Minimum gaze dwell duration before showing the visual progress ring (avoids visual noise during reading).
        public var visualRevealDelay: Seconds

        public init(
            minDwellDuration: Seconds = .milliseconds(550),
            maxDwellDuration: Seconds = .milliseconds(1000),
            initialDwellDuration: Seconds = .milliseconds(720),
            fallbackLockRadius: Points = Points(36),
            targetMargin: Points = Points(8),
            refractoryDuration: Seconds = .milliseconds(900),
            visualRevealDelay: Seconds = .milliseconds(100)
        ) {
            self.minDwellDuration = minDwellDuration
            self.maxDwellDuration = max(minDwellDuration, maxDwellDuration)
            self.initialDwellDuration = initialDwellDuration.clamped(to: minDwellDuration...max(minDwellDuration, maxDwellDuration))
            self.fallbackLockRadius = fallbackLockRadius
            self.targetMargin = targetMargin
            self.refractoryDuration = refractoryDuration
            self.visualRevealDelay = visualRevealDelay
        }
    }

    public var config: Configuration
    public private(set) var adaptiveDwellDuration: Seconds

    private var anchorCenter: CGPoint?
    private var lockedTarget: AccessibilityTarget?
    private var dwellStart: Seconds?
    private var peakProgress: Double = 0
    private var refractoryUntil: Seconds = .zero
    private var lastClickedTargetID: String?
    private var lastClickedCenter: CGPoint?

    public init(config: Configuration = Configuration()) {
        self.config = config
        self.adaptiveDwellDuration = config.initialDwellDuration
    }

    public mutating func reset() {
        anchorCenter = nil
        lockedTarget = nil
        dwellStart = nil
        peakProgress = 0
        refractoryUntil = .zero
        lastClickedTargetID = nil
        lastClickedCenter = nil
    }

    /// Steps the dwell engine for the current gaze point and optional `AXUIElement` target.
    public mutating func update(
        gazePoint: CGPoint?,
        target: AccessibilityTarget?,
        isTrackingValid: Bool,
        timestamp: Seconds
    ) -> DwellProgress? {
        guard isTrackingValid, let gaze = gazePoint else {
            recordCancellationIfLate()
            clearActiveDwell()
            return nil
        }

        // Check post-click refractory period on the same target / zone.
        if timestamp < refractoryUntil {
            let sameZone: Bool = {
                if let prevID = lastClickedTargetID, let currID = target?.identifier, prevID == currID {
                    return true
                }
                if let prevCenter = lastClickedCenter {
                    return hypot(gaze.x - prevCenter.x, gaze.y - prevCenter.y) <= config.fallbackLockRadius.value
                }
                return false
            }()

            if sameZone {
                let center = target?.center ?? lastClickedCenter ?? gaze
                return DwellProgress(
                    center: center,
                    progress: 0,
                    targetLabel: target?.title ?? target?.role,
                    targetBounds: target?.frame,
                    isRefractory: true,
                    didTriggerClick: false
                )
            } else {
                // User looked away to a new target: exit refractory early.
                refractoryUntil = .zero
                lastClickedTargetID = nil
                lastClickedCenter = nil
            }
        }

        // Verify whether gaze stays inside the currently locked AXUIElement or 36 pt circle.
        let stayedLocked: Bool = {
            guard dwellStart != nil else { return false }
            if let locked = lockedTarget {
                if let incoming = target, incoming.identifier == locked.identifier {
                    return true
                }
                return locked.contains(gaze, margin: config.targetMargin.value)
            }
            if let anchor = anchorCenter {
                return hypot(gaze.x - anchor.x, gaze.y - anchor.y) <= config.fallbackLockRadius.value
            }
            return false
        }()

        if !stayedLocked {
            recordCancellationIfLate()
            // Start a fresh dwell lock on the new element or 36 pt circle.
            dwellStart = timestamp
            peakProgress = 0
            lockedTarget = target
            anchorCenter = target?.center ?? gaze
            return nil
        }

        // Upgrade a circular anchor to an AX target if one resolves cleanly over the same spot.
        if lockedTarget == nil, let incoming = target,
           let anchor = anchorCenter,
           incoming.contains(anchor, margin: config.targetMargin.value)
        {
            lockedTarget = incoming
            anchorCenter = incoming.center
        } else if lockedTarget == nil, let anchor = anchorCenter {
            // Gently refine circular anchor toward steady gaze centroid during early dwell.
            anchorCenter = CGPoint(x: 0.9 * anchor.x + 0.1 * gaze.x, y: 0.9 * anchor.y + 0.1 * gaze.y)
        }

        let start = dwellStart ?? timestamp
        let elapsed = max(.zero, timestamp - start)
        let center = lockedTarget?.center ?? anchorCenter ?? gaze
        let label = lockedTarget?.title ?? lockedTarget?.role
        let bounds = lockedTarget?.frame

        let progress = min(1.0, elapsed.value / max(adaptiveDwellDuration.value, 0.1))
        peakProgress = max(peakProgress, progress)

        if elapsed >= adaptiveDwellDuration {
            // Dwell completed! Enter refractory and gently speed up adaptive dwell.
            let clickedID = lockedTarget?.identifier
            let clickedCenter = center
            refractoryUntil = timestamp + config.refractoryDuration
            lastClickedTargetID = clickedID
            lastClickedCenter = clickedCenter
            clearActiveDwell()
            adaptDwellOnCompletion()

            return DwellProgress(
                center: clickedCenter,
                progress: 1.0,
                targetLabel: label,
                targetBounds: bounds,
                isRefractory: false,
                didTriggerClick: true
            )
        }

        guard elapsed >= config.visualRevealDelay else { return nil }
        return DwellProgress(
            center: center,
            progress: progress,
            targetLabel: label,
            targetBounds: bounds,
            isRefractory: false,
            didTriggerClick: false
        )
    }

    private mutating func clearActiveDwell() {
        dwellStart = nil
        anchorCenter = nil
        lockedTarget = nil
        peakProgress = 0
    }

    private mutating func recordCancellationIfLate() {
        // Looking away after > 55% progress signals the dwell felt slightly too hasty → lengthen slightly.
        if peakProgress >= 0.55 && peakProgress < 1.0 {
            adaptiveDwellDuration = (adaptiveDwellDuration + .milliseconds(35))
                .clamped(to: config.minDwellDuration...config.maxDwellDuration)
        }
    }

    private mutating func adaptDwellOnCompletion() {
        // Smooth completion nudges adaptive dwell slightly faster toward `minDwellDuration`.
        adaptiveDwellDuration = (adaptiveDwellDuration - .milliseconds(15))
            .clamped(to: config.minDwellDuration...config.maxDwellDuration)
    }
}

// MARK: - Precision Zoom Controller (2-step ×4 Loupe)

/// 2-step ×4 magnifying loupe state machine enabling sub-pixel selection of tiny UI controls.
///
/// Step 1: Activate loupe around the initial gaze fixation (`roiCenter`, `scale = 4.0`).
/// Step 2: Second gaze fixation inside the magnified loupe maps back to the exact sub-pixel
/// original screen coordinate:
/// `exactPoint = roiCenter + (loupeGaze - overlayCenter) / scale`.
public struct PrecisionZoomController: Sendable, Equatable {

    public enum State: Sendable, Equatable {
        case inactive
        case active(roiCenter: CGPoint, scale: Double)
    }

    public var defaultScale: Double
    /// Size of the rendered magnified loupe overlay in screen points.
    public var overlaySize: CGSize
    public private(set) var state: State = .inactive
    /// Screen rectangle where the magnified loupe overlay is drawn (clamped inside screen bounds).
    public private(set) var overlayRect: CGRect = .zero

    public init(defaultScale: Double = 4.0, overlaySize: CGSize = CGSize(width: 320, height: 320)) {
        self.defaultScale = max(1.5, defaultScale)
        self.overlaySize = overlaySize
    }

    public var isActive: Bool {
        if case .active = state { return true }
        return false
    }

    /// Source ROI rectangle (in original screen coordinates) captured and magnified by the loupe.
    public var sourceROIRect: CGRect? {
        guard case let .active(roiCenter, scale) = state else { return nil }
        let w = overlaySize.width / scale
        let h = overlaySize.height / scale
        return CGRect(x: roiCenter.x - w * 0.5, y: roiCenter.y - h * 0.5, width: w, height: h)
    }

    /// Enters `.active` state centered on `roiCenter`, optionally clamping the overlay rect
    /// inside `screenBounds` while keeping `roiCenter` exact.
    public mutating func activate(at roiCenter: CGPoint, scale: Double? = nil, screenBounds: CGRect? = nil) {
        let s = max(1.5, scale ?? defaultScale)
        state = .active(roiCenter: roiCenter, scale: s)

        var originX = roiCenter.x - overlaySize.width * 0.5
        var originY = roiCenter.y - overlaySize.height * 0.5
        if let bounds = screenBounds, bounds.width >= overlaySize.width, bounds.height >= overlaySize.height {
            originX = min(max(originX, bounds.minX), bounds.maxX - overlaySize.width)
            originY = min(max(originY, bounds.minY), bounds.maxY - overlaySize.height)
        }
        overlayRect = CGRect(x: originX, y: originY, width: overlaySize.width, height: overlaySize.height)
    }

    /// Toggles loupe active/inactive at `gazePoint`.
    @discardableResult
    public mutating func toggle(at gazePoint: CGPoint, screenBounds: CGRect? = nil) -> State {
        if isActive {
            cancel()
        } else {
            activate(at: gazePoint, screenBounds: screenBounds)
        }
        return state
    }

    /// Cancels precision zoom without clicking.
    public mutating func cancel() {
        state = .inactive
        overlayRect = .zero
    }

    /// Maps a second gaze fixation inside the magnified loupe back to the exact original
    /// screen coordinate without leaving `.active` state.
    public func resolveScreenPoint(fromLoupeGaze gazePoint: CGPoint) -> CGPoint? {
        guard case let .active(roiCenter, scale) = state else { return nil }
        let overlayCenter = CGPoint(x: overlayRect.midX, y: overlayRect.midY)
        let dx = (gazePoint.x - overlayCenter.x) / scale
        let dy = (gazePoint.y - overlayCenter.y) / scale
        return CGPoint(x: roiCenter.x + dx, y: roiCenter.y + dy)
    }

    /// Resolves the exact sub-pixel screen coordinate and closes the loupe.
    public mutating func confirmSelection(atLoupeGaze gazePoint: CGPoint) -> CGPoint? {
        let resolved = resolveScreenPoint(fromLoupeGaze: gazePoint)
        cancel()
        return resolved
    }
}

// MARK: - Global Kill-Switch Hotkey (`⌃⌥⌘G`)

private final class KillSwitchRegistry: @unchecked Sendable {
    static let shared = KillSwitchRegistry()
    private let lock = NSLock()
    private var nextID: UInt32 = 1
    private var handlers: [UInt32: @Sendable () -> Void] = [:]

    func register(_ handler: @escaping @Sendable () -> Void) -> UInt32 {
        lock.lock()
        defer { lock.unlock() }
        let id = nextID
        nextID &+= 1
        if nextID == 0 { nextID = 1 }
        handlers[id] = handler
        return id
    }

    func unregister(_ id: UInt32) {
        lock.lock()
        defer { lock.unlock() }
        handlers.removeValue(forKey: id)
    }

    func invoke(_ id: UInt32) {
        lock.lock()
        let handler = handlers[id]
        lock.unlock()
        handler?()
    }
}

/// Registers the global macOS Carbon emergency kill-switch hotkey (`⌃⌥⌘G`) that immediately
/// disengages gaze cursor control from any application.
public final class GlobalKillSwitchHotKey: @unchecked Sendable {
    /// FourCC signature `'FVKW'` (`Fovea Kill-Switch`).
    private static let signature: OSType = 0x46564B57
    /// Virtual key code for ANSI `G` (`kVK_ANSI_G = 0x05`).
    public static let defaultKeyCode: UInt32 = UInt32(kVK_ANSI_G)
    /// `⌃⌥⌘` modifier mask (`controlKey | optionKey | cmdKey`).
    public static let defaultModifiers: UInt32 = UInt32(controlKey | optionKey | cmdKey)

    private let lock = NSLock()
    private var hotKeyRef: EventHotKeyRef?
    private var eventHandlerRef: EventHandlerRef?
    private var registryID: UInt32?

    public init() {}

    deinit {
        uninstall()
    }

    /// Installs the system-wide hotkey (`⌃⌥⌘G` by default). Must be called on a process with
    /// an active Carbon/AppKit run loop; safe to skip in headless unit tests.
    @discardableResult
    public func install(
        keyCode: UInt32 = GlobalKillSwitchHotKey.defaultKeyCode,
        modifiers: UInt32 = GlobalKillSwitchHotKey.defaultModifiers,
        onTrigger: @escaping @Sendable () -> Void
    ) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        uninstallLocked()

        let id = KillSwitchRegistry.shared.register(onTrigger)
        var eventSpec = EventTypeSpec(
            eventClass: OSType(kEventClassKeyboard),
            eventKind: UInt32(kEventHotKeyPressed)
        )

        var installedHandler: EventHandlerRef?
        let handlerStatus = InstallEventHandler(
            GetApplicationEventTarget(),
            { _, event, _ -> OSStatus in
                guard let event else { return noErr }
                var hotKeyID = EventHotKeyID()
                let status = GetEventParameter(
                    event,
                    EventParamName(kEventParamDirectObject),
                    EventParamType(typeEventHotKeyID),
                    nil,
                    MemoryLayout<EventHotKeyID>.size,
                    nil,
                    &hotKeyID
                )
                if status == noErr && hotKeyID.signature == GlobalKillSwitchHotKey.signature {
                    KillSwitchRegistry.shared.invoke(hotKeyID.id)
                }
                return noErr
            },
            1,
            &eventSpec,
            nil,
            &installedHandler
        )

        guard handlerStatus == noErr else {
            KillSwitchRegistry.shared.unregister(id)
            return false
        }

        let hkID = EventHotKeyID(signature: Self.signature, id: id)
        var installedHotKey: EventHotKeyRef?
        let regStatus = RegisterEventHotKey(
            keyCode,
            modifiers,
            hkID,
            GetApplicationEventTarget(),
            0,
            &installedHotKey
        )

        guard regStatus == noErr else {
            if let h = installedHandler { RemoveEventHandler(h) }
            KillSwitchRegistry.shared.unregister(id)
            return false
        }

        registryID = id
        eventHandlerRef = installedHandler
        hotKeyRef = installedHotKey
        return true
    }

    /// Unregisters the global hotkey.
    public func uninstall() {
        lock.lock()
        defer { lock.unlock() }
        uninstallLocked()
    }

    private func uninstallLocked() {
        if let hk = hotKeyRef {
            UnregisterEventHotKey(hk)
            hotKeyRef = nil
        }
        if let h = eventHandlerRef {
            RemoveEventHandler(h)
            eventHandlerRef = nil
        }
        if let id = registryID {
            KillSwitchRegistry.shared.unregister(id)
            registryID = nil
        }
    }
}

// MARK: - Safe Cursor Controller

/// Per-frame output returned by ``CursorController/process(_:)``.
public struct CursorStepResult: Sendable, Equatable {
    public let mode: CursorMode
    /// True when gaze cursor movement is actively engaged (not `.off`, not mouse-paused, not watchdog-disengaged).
    public let isActiveMovementEngaged: Bool
    public let isPausedByPhysicalMouse: Bool
    public let mouseCooldownRemaining: Seconds
    public let isWatchdogDisengaged: Bool
    public let cursorPosition: CGPoint?
    public let snappedTarget: AccessibilityTarget?
    public let didTeleportMagic: Bool
    public let dwellProgress: DwellProgress?
    public let precisionZoomState: PrecisionZoomController.State
    public let didClick: Bool

    public init(
        mode: CursorMode,
        isActiveMovementEngaged: Bool,
        isPausedByPhysicalMouse: Bool,
        mouseCooldownRemaining: Seconds,
        isWatchdogDisengaged: Bool,
        cursorPosition: CGPoint?,
        snappedTarget: AccessibilityTarget?,
        didTeleportMagic: Bool,
        dwellProgress: DwellProgress?,
        precisionZoomState: PrecisionZoomController.State,
        didClick: Bool
    ) {
        self.mode = mode
        self.isActiveMovementEngaged = isActiveMovementEngaged
        self.isPausedByPhysicalMouse = isPausedByPhysicalMouse
        self.mouseCooldownRemaining = mouseCooldownRemaining
        self.isWatchdogDisengaged = isWatchdogDisengaged
        self.cursorPosition = cursorPosition
        self.snappedTarget = snappedTarget
        self.didTeleportMagic = didTeleportMagic
        self.dwellProgress = dwellProgress
        self.precisionZoomState = precisionZoomState
        self.didClick = didClick
    }
}

/// Safe macOS gaze cursor controller implementing MAGIC pointing, AX-snapped absolute mode,
/// adaptive dwell clicking, 2-step ×4 precision zoom, physical mouse priority takeover,
/// 1.5 s gaze watchdog, 4000 pt/s spike speed clamping, and global `⌃⌥⌘G` kill-switch.
public struct CursorController: Sendable {

    public struct Configuration: Sendable, Equatable, Codable {
        /// Minimum gaze-to-cursor distance (`pt`) required to trigger a MAGIC pointing teleport.
        public var magicTeleportThreshold: Points
        /// Pause duration after physical mouse/trackpad movement before MAGIC can teleport again.
        public var magicHandIdleReset: Seconds
        /// Cooldown duration (`2.0 s`) during which physical mouse movement immediately pauses gaze control.
        public var mouseTakeoverCooldown: Seconds
        /// Minimum pointer delta (`pt`) from our last injected coordinate treated as physical hand motion.
        public var physicalMouseMoveEpsilon: Points
        /// Maximum continuous cursor speed (`4000 pt/s`) protecting against tracker jump spikes.
        public var maxCursorSpeedPtPerSec: Double
        /// Watchdog timeout (`1.5 s`) without actionable gaze before active cursor movement disengages.
        public var watchdogTimeout: Seconds
        /// Search radius (`pt`) for `AXUIElement` snapping in `.absolute` / dwell modes.
        public var accessibilitySnapRadius: Points
        /// Whether dwell clicking is enabled in `.absolute` (or `.hybrid` when absolute is engaged).
        public var dwellClickEnabled: Bool
        /// Scroll step magnitude (`px`) for `.scrollUp` / `.scrollDown` gesture actions.
        public var gestureScrollPixels: Double
        /// Dwell engine configuration.
        public var dwell: DwellClickEngine.Configuration

        public init(
            magicTeleportThreshold: Points = Points(110),
            magicHandIdleReset: Seconds = .milliseconds(250),
            mouseTakeoverCooldown: Seconds = Seconds(2.0),
            physicalMouseMoveEpsilon: Points = Points(4.0),
            maxCursorSpeedPtPerSec: Double = 4_000.0,
            watchdogTimeout: Seconds = Seconds(1.5),
            accessibilitySnapRadius: Points = Points(32),
            dwellClickEnabled: Bool = false,
            gestureScrollPixels: Double = 180.0,
            dwell: DwellClickEngine.Configuration = .init()
        ) {
            self.magicTeleportThreshold = magicTeleportThreshold
            self.magicHandIdleReset = magicHandIdleReset
            self.mouseTakeoverCooldown = mouseTakeoverCooldown
            self.physicalMouseMoveEpsilon = physicalMouseMoveEpsilon
            self.maxCursorSpeedPtPerSec = max(100.0, maxCursorSpeedPtPerSec)
            self.watchdogTimeout = watchdogTimeout
            self.accessibilitySnapRadius = accessibilitySnapRadius
            self.dwellClickEnabled = dwellClickEnabled
            self.gestureScrollPixels = gestureScrollPixels
            self.dwell = dwell
        }
    }

    public var config: Configuration
    /// Current cursor mode. Always defaults to `.off` on launch!
    public private(set) var mode: CursorMode = .off
    /// In `.hybrid` mode, setting this true temporarily engages `.absolute` tracking.
    public var isHybridAbsoluteModifierHeld: Bool = false
    /// Optional screen bounds used to clamp precision zoom loupe placement.
    public var screenBounds: CGRect?

    public let eventInjector: any SystemEventInjecting
    public let accessibilityProvider: any AccessibilityElementProviding
    public private(set) var dwellEngine: DwellClickEngine
    public private(set) var precisionZoom: PrecisionZoomController

    // Safety & continuity state.
    private var lastTimestamp: Seconds?
    private var lastActionableGazeTimestamp: Seconds?
    private var lastActionableGazePoint: CGPoint?
    private var lastInjectedCursorPosition: CGPoint?
    private var lastObservedMousePosition: CGPoint?
    private var lastPhysicalMouseMoveTimestamp: Seconds?
    private var mousePauseUntil: Seconds = .zero
    private var magicTeleportReady: Bool = true
    private var watchdogDisengaged: Bool = false
    private var killSwitchCount: Int = 0

    public init(
        config: Configuration = Configuration(),
        eventInjector: any SystemEventInjecting = CoreGraphicsEventInjector(),
        accessibilityProvider: any AccessibilityElementProviding = MacAccessibilityProvider(),
        screenBounds: CGRect? = nil
    ) {
        self.config = config
        self.mode = .off // Safety invariant: NEVER enabled automatically on launch.
        self.eventInjector = eventInjector
        self.accessibilityProvider = accessibilityProvider
        self.dwellEngine = DwellClickEngine(config: config.dwell)
        self.precisionZoom = PrecisionZoomController()
        self.screenBounds = screenBounds
    }

    /// Explicitly switches cursor mode.
    public mutating func setMode(_ newMode: CursorMode) {
        mode = newMode
        dwellEngine.reset()
        if newMode == .off {
            precisionZoom.cancel()
            watchdogDisengaged = false
        }
        lastTimestamp = nil
        lastObservedMousePosition = eventInjector.currentMouseLocation()
        lastInjectedCursorPosition = nil
        magicTeleportReady = true
    }

    /// Global emergency kill-switch (`⌃⌥⌘G` or programmatic): immediately switches mode to `.off`,
    /// cancels precision zoom, resets dwell, and stops all cursor control.
    public mutating func triggerKillSwitch() {
        killSwitchCount += 1
        mode = .off
        isHybridAbsoluteModifierHeld = false
        watchdogDisengaged = false
        precisionZoom.cancel()
        dwellEngine.reset()
        lastInjectedCursorPosition = nil
    }

    public var totalKillSwitchActivations: Int { killSwitchCount }

    /// Explicitly notifies the controller that physical mouse/trackpad movement occurred
    /// (useful when hooked to an `NSEvent` / `CGEventTap` monitor in addition to location polling).
    public mutating func notifyPhysicalMouseMoved(to location: CGPoint, at timestamp: Seconds) {
        lastObservedMousePosition = location
        lastPhysicalMouseMoveTimestamp = timestamp
        if effectiveMode == .absolute {
            mousePauseUntil = timestamp + config.mouseTakeoverCooldown
            dwellEngine.reset()
        }
    }

    /// Processes one filtered/predicted ``GazeSample`` and applies safety invariants,
    /// MAGIC/absolute cursor control, accessibility snapping, dwell clicking, and precision zoom.
    public mutating func process(_ sample: GazeSample) -> CursorStepResult {
        let t = sample.timestamp
        let dt: Double = {
            guard let prev = lastTimestamp else { return 1.0 / 60.0 }
            let raw = (t - prev).value
            return raw > 0 ? min(raw, 0.1) : 1.0 / 60.0
        }()
        defer { lastTimestamp = t }

        let currentMouse = eventInjector.currentMouseLocation()
        let physicalMouseMoved = detectPhysicalMouseMovement(currentMouse: currentMouse, timestamp: t)

        // Update actionable gaze tracking & watchdog (`1.5 s`).
        let gazePoint: CGPoint?
        if sample.state.isActionable, let por = sample.pointOfRegard {
            let pt = CGPoint(x: por.pointsX.value, y: por.pointsY.value)
            gazePoint = pt
            lastActionableGazeTimestamp = t
            lastActionableGazePoint = pt
            watchdogDisengaged = false
        } else {
            gazePoint = nil
            if mode != .off {
                let referenceTime = lastActionableGazeTimestamp ?? t
                if lastActionableGazeTimestamp == nil {
                    lastActionableGazeTimestamp = t
                }
                if (t - referenceTime) >= config.watchdogTimeout {
                    watchdogDisengaged = true
                    dwellEngine.reset()
                }
            }
        }

        // Mode `.off`: observe only, never move cursor.
        if mode == .off {
            return CursorStepResult(
                mode: .off,
                isActiveMovementEngaged: false,
                isPausedByPhysicalMouse: false,
                mouseCooldownRemaining: .zero,
                isWatchdogDisengaged: false,
                cursorPosition: currentMouse,
                snappedTarget: nil,
                didTeleportMagic: false,
                dwellProgress: nil,
                precisionZoomState: precisionZoom.state,
                didClick: false
            )
        }

        // Watchdog disengaged active cursor movement until actionable gaze returns.
        if watchdogDisengaged {
            return CursorStepResult(
                mode: mode,
                isActiveMovementEngaged: false,
                isPausedByPhysicalMouse: false,
                mouseCooldownRemaining: .zero,
                isWatchdogDisengaged: true,
                cursorPosition: currentMouse,
                snappedTarget: nil,
                didTeleportMagic: false,
                dwellProgress: nil,
                precisionZoomState: precisionZoom.state,
                didClick: false
            )
        }

        let activeMode = effectiveMode

        // Re-arm MAGIC teleport once the user's hand has stopped moving for `magicHandIdleReset`.
        if let lastMove = lastPhysicalMouseMoveTimestamp,
           (t - lastMove) >= config.magicHandIdleReset
        {
            magicTeleportReady = true
        }

        // --- Physical mouse takeover cooldown check ---
        if activeMode == .absolute && physicalMouseMoved {
            mousePauseUntil = t + config.mouseTakeoverCooldown
            dwellEngine.reset()
        }
        let mouseCooldownRemaining = max(.zero, mousePauseUntil - t)
        let isPausedByMouse = (activeMode == .absolute) && (mouseCooldownRemaining > .zero)

        if isPausedByMouse {
            return CursorStepResult(
                mode: mode,
                isActiveMovementEngaged: false,
                isPausedByPhysicalMouse: true,
                mouseCooldownRemaining: mouseCooldownRemaining,
                isWatchdogDisengaged: false,
                cursorPosition: currentMouse,
                snappedTarget: nil,
                didTeleportMagic: false,
                dwellProgress: nil,
                precisionZoomState: precisionZoom.state,
                didClick: false
            )
        }

        // Resolve target point (precision zoom maps loupe gaze back to sub-pixel original coords).
        let effectiveGazePoint: CGPoint? = {
            guard let raw = gazePoint else { return nil }
            if precisionZoom.isActive, let mapped = precisionZoom.resolveScreenPoint(fromLoupeGaze: raw) {
                return mapped
            }
            return raw
        }()

        var didTeleportMagic = false
        var snappedTarget: AccessibilityTarget? = nil
        var resultingCursor = currentMouse
        var dwellProgress: DwellProgress? = nil
        var didClick = false

        switch activeMode {
        case .off:
            break

        case .magic:
            // MAGIC pointing: teleport ONLY at onset of physical mouse movement when gaze is
            // settled (not mid-saccade) and further than `magicTeleportThreshold` (`110 pt`).
            let isMidSaccade = sample.event?.type == .saccade
            if physicalMouseMoved && magicTeleportReady && !isMidSaccade, let targetPt = effectiveGazePoint {
                let dist = hypot(targetPt.x - currentMouse.x, targetPt.y - currentMouse.y)
                if dist > config.magicTeleportThreshold.value {
                    let ax = accessibilityProvider.clickableElement(
                        near: targetPt,
                        searchRadius: config.accessibilitySnapRadius.value
                    )
                    snappedTarget = ax
                    let destination = ax?.center ?? targetPt
                    if eventInjector.moveCursor(to: destination) {
                        lastInjectedCursorPosition = destination
                        lastObservedMousePosition = destination
                        resultingCursor = destination
                        didTeleportMagic = true
                        magicTeleportReady = false
                    }
                }
            }

        case .absolute:
            if let targetPt = effectiveGazePoint {
                // Accessibility snapping when not inside precision zoom (precision zoom gives exact sub-pixel control).
                let destination: CGPoint
                if !precisionZoom.isActive,
                   let ax = accessibilityProvider.clickableElement(
                       near: targetPt,
                       searchRadius: config.accessibilitySnapRadius.value
                   )
                {
                    snappedTarget = ax
                    destination = ax.center
                } else {
                    destination = targetPt
                }

                // Speed clamp (`4000 pt/s`) against spike jumps.
                let clampedDestination = clampStep(from: currentMouse, toward: destination, dt: dt)
                if eventInjector.moveCursor(to: clampedDestination) {
                    lastInjectedCursorPosition = clampedDestination
                    lastObservedMousePosition = clampedDestination
                    resultingCursor = clampedDestination
                }

                // Optional adaptive dwell clicking.
                if config.dwellClickEnabled {
                    dwellProgress = dwellEngine.update(
                        gazePoint: targetPt,
                        target: snappedTarget,
                        isTrackingValid: true,
                        timestamp: t
                    )
                    if let dp = dwellProgress, dp.didTriggerClick {
                        let clickPoint: CGPoint
                        if precisionZoom.isActive, let raw = gazePoint,
                           let confirmed = precisionZoom.confirmSelection(atLoupeGaze: raw)
                        {
                            clickPoint = confirmed
                        } else {
                            clickPoint = dp.center
                        }
                        if eventInjector.leftClick(at: clickPoint) {
                            lastInjectedCursorPosition = clickPoint
                            lastObservedMousePosition = clickPoint
                            resultingCursor = clickPoint
                            didClick = true
                        }
                    }
                }
            } else if config.dwellClickEnabled {
                _ = dwellEngine.update(gazePoint: nil, target: nil, isTrackingValid: false, timestamp: t)
            }

        case .hybrid:
            // Resolved by `effectiveMode` above; unreachable here.
            break
        }

        return CursorStepResult(
            mode: mode,
            isActiveMovementEngaged: true,
            isPausedByPhysicalMouse: false,
            mouseCooldownRemaining: .zero,
            isWatchdogDisengaged: false,
            cursorPosition: resultingCursor,
            snappedTarget: snappedTarget,
            didTeleportMagic: didTeleportMagic,
            dwellProgress: dwellProgress,
            precisionZoomState: precisionZoom.state,
            didClick: didClick
        )
    }

    /// Executes a confirmed ``GestureAction`` using the controller's cursor / precision zoom
    /// state and optional ``MediaKeyControlling`` dispatcher.
    @discardableResult
    public mutating func executeGestureAction(
        _ action: GestureAction,
        mediaKeys: (any MediaKeyControlling)? = nil
    ) -> Bool {
        let clickTarget: CGPoint = {
            if precisionZoom.isActive, let gaze = lastActionableGazePoint,
               let confirmed = precisionZoom.confirmSelection(atLoupeGaze: gaze)
            {
                return confirmed
            }
            if mode == .off {
                return eventInjector.currentMouseLocation()
            }
            return lastActionableGazePoint ?? eventInjector.currentMouseLocation()
        }()

        switch action {
        case .none, .toggleMusicMode, .toggleArmWindow:
            return false
        case .leftClick:
            lastInjectedCursorPosition = clickTarget
            lastObservedMousePosition = clickTarget
            return eventInjector.leftClick(at: clickTarget)
        case .rightClick:
            lastInjectedCursorPosition = clickTarget
            lastObservedMousePosition = clickTarget
            return eventInjector.rightClick(at: clickTarget)
        case .doubleClick:
            lastInjectedCursorPosition = clickTarget
            lastObservedMousePosition = clickTarget
            return eventInjector.doubleClick(at: clickTarget)
        case .togglePrecisionZoom:
            let center = lastActionableGazePoint ?? eventInjector.currentMouseLocation()
            _ = precisionZoom.toggle(at: center, screenBounds: screenBounds)
            return true
        case .mediaPlayPause:
            return mediaKeys?.send(.playPause) ?? false
        case .mediaNextTrack:
            return mediaKeys?.send(.nextTrack) ?? false
        case .mediaPreviousTrack:
            return mediaKeys?.send(.previousTrack) ?? false
        case .mediaVolumeUp:
            return mediaKeys?.send(.volumeUp) ?? false
        case .mediaVolumeDown:
            return mediaKeys?.send(.volumeDown) ?? false
        case .scrollUp:
            return eventInjector.scroll(deltaX: 0, deltaY: config.gestureScrollPixels, at: clickTarget)
        case .scrollDown:
            return eventInjector.scroll(deltaX: 0, deltaY: -config.gestureScrollPixels, at: clickTarget)
        case .missionControl:
            // Default macOS Mission Control shortcut: Control + Up Arrow (`kVK_UpArrow = 126`).
            return eventInjector.postShortcut(
                keyCode: UInt16(kVK_UpArrow),
                modifiers: CGEventFlags.maskControl.rawValue
            )
        case .escape:
            if precisionZoom.isActive {
                precisionZoom.cancel()
                return true
            }
            return eventInjector.postShortcut(keyCode: UInt16(kVK_Escape), modifiers: 0)
        case let .customShortcut(keyCode, modifiers):
            return eventInjector.postShortcut(keyCode: keyCode, modifiers: modifiers)
        }
    }

    // MARK: - Safety Helpers

    private var effectiveMode: CursorMode {
        switch mode {
        case .off: return .off
        case .magic: return .magic
        case .absolute: return .absolute
        case .hybrid: return isHybridAbsoluteModifierHeld ? .absolute : .magic
        }
    }

    private mutating func detectPhysicalMouseMovement(currentMouse: CGPoint, timestamp: Seconds) -> Bool {
        let reference = lastInjectedCursorPosition ?? lastObservedMousePosition
        defer { lastObservedMousePosition = currentMouse }

        guard let ref = reference else { return false }
        let delta = hypot(currentMouse.x - ref.x, currentMouse.y - ref.y)
        if delta > config.physicalMouseMoveEpsilon.value {
            lastPhysicalMouseMoveTimestamp = timestamp
            lastInjectedCursorPosition = nil
            return true
        }
        return false
    }

    private func clampStep(from current: CGPoint, toward target: CGPoint, dt: Double) -> CGPoint {
        let dx = target.x - current.x
        let dy = target.y - current.y
        let dist = hypot(dx, dy)
        let maxStep = config.maxCursorSpeedPtPerSec * max(dt, 1.0 / 240.0)
        guard dist > maxStep && dist > 1e-6 else { return target }
        let ratio = maxStep / dist
        return CGPoint(x: current.x + dx * ratio, y: current.y + dy * ratio)
    }
}
