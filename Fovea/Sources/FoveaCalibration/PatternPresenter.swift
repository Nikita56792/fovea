import Foundation
import AppKit
import CoreGraphics
import FoveaCore

/// Полноэкранный показ паттернов структурированного света.
///
/// Все паттерны одномерны: яркость зависит только от `x` либо только от `y`. Поэтому
/// растр строится как полоска 1×H или W×1 и растягивается на весь экран **вдоль той оси,
/// по которой он постоянен**. Ресемплинга по значащей оси не происходит, а значит
/// границы полос ложатся ровно на физические пиксели — иначе субпиксельная фаза
/// была бы испорчена ещё до съёмки.
@MainActor
public final class PatternPresenter {

    private let window: NSWindow
    private let imageView: PatternView
    public let screen: NSScreen
    /// Размер экрана в физических пикселях — в них же заданы координаты паттернов.
    public let pixelWidth: Int
    public let pixelHeight: Int

    public init(screen: NSScreen) {
        self.screen = screen
        let scale = screen.backingScaleFactor
        pixelWidth = Int((screen.frame.width * scale).rounded())
        pixelHeight = Int((screen.frame.height * scale).rounded())

        imageView = PatternView(frame: NSRect(origin: .zero, size: screen.frame.size))
        window = NSWindow(contentRect: screen.frame,
                          styleMask: [.borderless],
                          backing: .buffered,
                          defer: false,
                          screen: screen)
        window.contentView = imageView
        window.isOpaque = true
        window.backgroundColor = .black
        window.hasShadow = false
        // Выше всего, включая Dock и меню-бар: любая перекрывающая панель испортила бы
        // соответствия в закрытой ею области.
        window.level = .screenSaver
        window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        window.ignoresMouseEvents = true
    }

    public func open() {
        window.setFrame(screen.frame, display: true)
        window.orderFrontRegardless()
        NSCursor.hide()
    }

    public func close() {
        NSCursor.unhide()
        window.orderOut(nil)
    }

    /// Показывает паттерн. Возврат происходит после того, как отрисовка отправлена
    /// в оконный сервер; физический отклик матрицы ждёт вызывающая сторона.
    public func show(_ pattern: LightPattern, plan: StructuredLightPlan) {
        imageView.image = Self.makeImage(pattern: pattern, plan: plan,
                                         pixelWidth: pixelWidth, pixelHeight: pixelHeight)
        imageView.needsDisplay = true
        window.display()
        CATransaction.flush()
    }

    /// Строит растр паттерна.
    static func makeImage(pattern: LightPattern, plan: StructuredLightPlan,
                          pixelWidth: Int, pixelHeight: Int) -> CGImage? {
        let colorSpace = CGColorSpaceCreateDeviceGray()

        func makeStrip(length: Int, horizontal: Bool, value: (Int) -> Double) -> CGImage? {
            var bytes = [UInt8](repeating: 0, count: length)
            for i in 0..<length {
                bytes[i] = UInt8(max(0, min(255, (value(i) * 255).rounded())))
            }
            let width = horizontal ? length : 1
            let height = horizontal ? 1 : length
            guard let provider = CGDataProvider(data: Data(bytes) as CFData) else { return nil }
            return CGImage(width: width, height: height,
                           bitsPerComponent: 8, bitsPerPixel: 8,
                           bytesPerRow: width,
                           space: colorSpace,
                           bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                           provider: provider, decode: nil,
                           shouldInterpolate: false,
                           intent: .defaultIntent)
        }

        switch pattern {
        case .uniform(let level):
            return makeStrip(length: 1, horizontal: true) { _ in level }

        case .grayCode(let axis, _, _), .phaseShift(let axis, _):
            let horizontal = axis == .horizontal
            let length = horizontal ? pixelWidth : pixelHeight
            return makeStrip(length: length, horizontal: horizontal) { i in
                pattern.intensity(x: horizontal ? i : 0, y: horizontal ? 0 : i, plan: plan)
            }
        }
    }
}

/// Вью, рисующее растр без интерполяции.
private final class PatternView: NSView {
    var image: CGImage?

    override var isFlipped: Bool { true }

    override func draw(_ dirtyRect: NSRect) {
        guard let context = NSGraphicsContext.current?.cgContext else { return }
        context.setFillColor(NSColor.black.cgColor)
        context.fill(bounds)
        guard let image else { return }
        // Интерполяция запрещена: она размыла бы границы полос и добавила бы в фазу
        // систематическую ошибку, которую потом невозможно отличить от дисторсии.
        context.interpolationQuality = .none
        context.draw(image, in: bounds)
    }
}
