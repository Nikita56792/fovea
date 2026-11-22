import Foundation
import AppKit
import CoreGraphics
import CoreAudio
import AudioToolbox

/// Standard macOS hardware media keys sent through system media control / HID events.
///
/// Raw values correspond directly to `NX_KEYTYPE_*` constants in `<IOKit/hidsystem/ev_keymap.h>`.
public enum MediaKey: Int32, Sendable, CaseIterable, Codable, Hashable {
    /// Play / Pause (`NX_KEYTYPE_PLAY`).
    case playPause = 16
    /// Next track / fast-forward (`NX_KEYTYPE_NEXT`).
    case nextTrack = 17
    /// Previous track / rewind (`NX_KEYTYPE_PREVIOUS`).
    case previousTrack = 18
    /// Volume up (`NX_KEYTYPE_SOUND_UP`).
    case volumeUp = 0
    /// Volume down (`NX_KEYTYPE_SOUND_DOWN`).
    case volumeDown = 1
    /// Mute toggle (`NX_KEYTYPE_MUTE`).
    case mute = 7

    /// Human-readable label for HUD notifications and settings UI.
    public var displayName: String {
        switch self {
        case .playPause: return "Play / Pause"
        case .nextTrack: return "Next Track"
        case .previousTrack: return "Previous Track"
        case .volumeUp: return "Volume Up"
        case .volumeDown: return "Volume Down"
        case .mute: return "Mute"
        }
    }
}

/// Abstraction for dispatching macOS media control keys (enables deterministic unit tests).
public protocol MediaKeyControlling: Sendable {
    /// Dispatches the media action for `key`.
    /// Returns `true` if the command was successfully dispatched.
    @discardableResult
    func send(_ key: MediaKey) -> Bool
}

// MARK: - Private MediaRemote.framework Bridge (Works Without Accessibility!)

/// Dynamic bridge to Apple's `MediaRemote.framework` (`mediaremoted` Now Playing daemon).
///
/// Controls any active macOS Now Playing session (Apple Music, Spotify, Google Chrome / YouTube /
/// Yandex Music, Safari, VLC, IINA) using the exact same daemon used by Control Center, AirPods,
/// and hardware keyboard media keys — without requiring Accessibility permissions.
private enum MediaRemoteBridge {
    // MRMediaRemoteCommand values from Apple's MediaRemote.h
    static let commandTogglePlayPause: UInt32 = 2
    static let commandNextTrack: UInt32 = 4
    static let commandPreviousTrack: UInt32 = 5

    private typealias SendCommandFn = @convention(c) (UInt32, CFDictionary?) -> Bool

    private static let sendCommandFn: SendCommandFn? = {
        guard let handle = dlopen(
            "/System/Library/PrivateFrameworks/MediaRemote.framework/MediaRemote",
            RTLD_LAZY
        ),
        let sym = dlsym(handle, "MRMediaRemoteSendCommand") else {
            return nil
        }
        return unsafeBitCast(sym, to: SendCommandFn.self)
    }()

    static func send(_ key: MediaKey) -> Bool {
        guard let fn = sendCommandFn else { return false }
        let cmd: UInt32
        switch key {
        case .playPause: cmd = commandTogglePlayPause
        case .nextTrack: cmd = commandNextTrack
        case .previousTrack: cmd = commandPreviousTrack
        case .volumeUp, .volumeDown, .mute: return false
        }
        return fn(cmd, nil)
    }
}

// MARK: - Native CoreAudio System Volume Controller (Works Without Accessibility!)

/// Adjusts the default macOS output device's virtual main volume / mute directly via CoreAudio.
///
/// Steps by exact `1/16` (`0.0625`) increments matching Apple's 16-bar keyboard volume keys,
/// works in < 0.2 ms in-process, and does not require Accessibility permissions.
private enum CoreAudioVolumeController {
    private static let volumeStep: Float32 = 1.0 / 16.0

    static func handle(_ key: MediaKey) -> Bool {
        guard let deviceID = defaultOutputDeviceID() else { return false }
        switch key {
        case .volumeUp:
            return adjustVolume(deviceID: deviceID, delta: volumeStep, unmuteIfUp: true)
        case .volumeDown:
            return adjustVolume(deviceID: deviceID, delta: -volumeStep, unmuteIfUp: false)
        case .mute:
            return toggleMute(deviceID: deviceID)
        case .playPause, .nextTrack, .previousTrack:
            return false
        }
    }

    private static func defaultOutputDeviceID() -> AudioDeviceID? {
        var devID = AudioDeviceID(0)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let status = AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject),
            &addr, 0, nil, &size, &devID
        )
        return (status == noErr && devID != kAudioObjectUnknown) ? devID : nil
    }

    private static func adjustVolume(deviceID: AudioDeviceID, delta: Float32, unmuteIfUp: Bool) -> Bool {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwareServiceDeviceProperty_VirtualMainVolume,
            mScope: kAudioDevicePropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain
        )
        guard AudioObjectHasProperty(deviceID, &addr) else { return false }
        var settable: DarwinBoolean = false
        guard AudioObjectIsPropertySettable(deviceID, &addr, &settable) == noErr,
              settable.boolValue else { return false }

        var currentVol: Float32 = 0
        var size = UInt32(MemoryLayout<Float32>.size)
        guard AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &size, &currentVol) == noErr else {
            return false
        }

        if unmuteIfUp {
            setMute(deviceID: deviceID, muted: false)
        }

        var nextVol = min(max(currentVol + delta, 0.0), 1.0)
        let status = AudioObjectSetPropertyData(deviceID, &addr, 0, nil, size, &nextVol)
        return status == noErr
    }

    private static func toggleMute(deviceID: AudioDeviceID) -> Bool {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyMute,
            mScope: kAudioDevicePropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain
        )
        guard AudioObjectHasProperty(deviceID, &addr) else { return false }
        var settable: DarwinBoolean = false
        guard AudioObjectIsPropertySettable(deviceID, &addr, &settable) == noErr,
              settable.boolValue else { return false }

        var muted: UInt32 = 0
        var size = UInt32(MemoryLayout<UInt32>.size)
        guard AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &size, &muted) == noErr else {
            return false
        }
        return setMute(deviceID: deviceID, muted: muted == 0)
    }

    @discardableResult
    private static func setMute(deviceID: AudioDeviceID, muted: Bool) -> Bool {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyMute,
            mScope: kAudioDevicePropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain
        )
        guard AudioObjectHasProperty(deviceID, &addr) else { return false }
        var settable: DarwinBoolean = false
        guard AudioObjectIsPropertySettable(deviceID, &addr, &settable) == noErr,
              settable.boolValue else { return false }
        var value: UInt32 = muted ? 1 : 0
        let size = UInt32(MemoryLayout<UInt32>.size)
        return AudioObjectSetPropertyData(deviceID, &addr, 0, nil, size, &value) == noErr
    }
}

// MARK: - Production macOS Media Key Sender

/// Dispatches macOS media playback and volume commands reliably across all players
/// (Apple Music, Spotify, Chrome/YouTube/Yandex Music, Safari, VLC, IINA):
///
/// 1. **Playback (`playPause`, `nextTrack`, `previousTrack`)**:
///    Uses Apple's `MediaRemote.framework` (`MRMediaRemoteSendCommand`) directly to `mediaremoted`,
///    working even when Accessibility permission has not been granted, with automatic fallback to
///    `CGEvent` HID tap events.
/// 2. **Volume (`volumeUp`, `volumeDown`, `mute`)**:
///    Adjusts system audio directly via `CoreAudio` (`VirtualMainVolume` / `Mute`) in exact 1/16
///    steps without requiring Accessibility, falling back to `CGEvent` on fixed digital outputs.
public struct SystemMediaKeySender: MediaKeyControlling, Sendable {
    /// `NX_SUBTYPE_AUX_CONTROL_BUTTONS`
    private static let auxControlButtonsSubtype: Int16 = 8
    /// HID auxiliary key-down flags (`0xa00`).
    private static let keyDownFlags: Int = 0xa00
    /// HID auxiliary key-up flags (`0xb00`).
    private static let keyUpFlags: Int = 0xb00

    public init() {}

    @discardableResult
    public func send(_ key: MediaKey) -> Bool {
        switch key {
        case .playPause, .nextTrack, .previousTrack:
            // Primary: MediaRemote directly controls any macOS Now Playing session (Chrome, Music, Spotify, etc.)
            // without requiring Accessibility permissions.
            if MediaRemoteBridge.send(key) {
                return true
            }
            // Fallback: CoreGraphics HID tap event.
            return postCGEventAuxKey(key)

        case .volumeUp, .volumeDown, .mute:
            // Primary: direct CoreAudio virtual main volume / mute (guaranteed even without Accessibility).
            if CoreAudioVolumeController.handle(key) {
                return true
            }
            return postCGEventAuxKey(key)
        }
    }

    private func postCGEventAuxKey(_ key: MediaKey) -> Bool {
        if Thread.isMainThread {
            let downPosted = postCGEventAux(key: key, flags: Self.keyDownFlags)
            let upPosted = postCGEventAux(key: key, flags: Self.keyUpFlags)
            return downPosted && upPosted
        }
        return DispatchQueue.main.sync {
            let downPosted = postCGEventAux(key: key, flags: Self.keyDownFlags)
            let upPosted = postCGEventAux(key: key, flags: Self.keyUpFlags)
            return downPosted && upPosted
        }
    }

    private func postCGEventAux(key: MediaKey, flags: Int) -> Bool {
        let data1 = (Int(key.rawValue) << 16) | flags
        let modifierFlags = NSEvent.ModifierFlags(rawValue: UInt(flags))
        guard let nsEvent = NSEvent.otherEvent(
            with: .systemDefined,
            location: .zero,
            modifierFlags: modifierFlags,
            timestamp: 0,
            windowNumber: 0,
            context: nil,
            subtype: Self.auxControlButtonsSubtype,
            data1: data1,
            data2: -1
        ),
        let cgEvent = nsEvent.cgEvent else {
            return false
        }
        cgEvent.post(tap: .cghidEventTap)
        return true
    }
}

/// Thread-safe mock implementation of ``MediaKeyControlling`` for unit & integration tests.
public final class MockMediaKeySender: MediaKeyControlling, @unchecked Sendable {
    private let lock = NSLock()
    private var _sentKeys: [MediaKey] = []
    private var _shouldSucceed: Bool

    public init(shouldSucceed: Bool = true) {
        self._shouldSucceed = shouldSucceed
    }

    @discardableResult
    public func send(_ key: MediaKey) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard _shouldSucceed else { return false }
        _sentKeys.append(key)
        return true
    }

    /// Snapshot of all media keys sent so far in chronological order.
    public var sentKeys: [MediaKey] {
        lock.lock()
        defer { lock.unlock() }
        return _sentKeys
    }

    /// Configures whether future `send(_:)` calls succeed or simulate failure.
    public var shouldSucceed: Bool {
        get {
            lock.lock()
            defer { lock.unlock() }
            return _shouldSucceed
        }
        set {
            lock.lock()
            defer { lock.unlock() }
            _shouldSucceed = newValue
        }
    }

    /// Number of times a specific key was recorded.
    public func count(of key: MediaKey) -> Int {
        lock.lock()
        defer { lock.unlock() }
        return _sentKeys.reduce(0) { $0 + ($1 == key ? 1 : 0) }
    }

    /// Clears all recorded keys.
    public func reset() {
        lock.lock()
        defer { lock.unlock() }
        _sentKeys.removeAll(keepingCapacity: true)
    }
}
