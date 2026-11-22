import Foundation
import Network
import Darwin
import FoveaCore

// MARK: - Конфигурация и ошибки сервера

public struct FoveaServerConfig: Sendable {
    /// Адрес привязки. По умолчанию строго loopback `127.0.0.1` (docs/PROTOCOL.md §2.2).
    public var host: String
    /// TCP-порт WebSocket-сервера (`0` — выбрать свободный эфемерный порт, удобно для тестов).
    public var port: UInt16
    /// Разрешить не-loopback подключения (требует непустого набора токенов в `tokenValidator`).
    public var allowExternalConnections: Bool
    /// Опциональный путь к Unix domain socket для ультранизколатентного бинарного потока `FVG1`.
    public var unixSocketPath: String?
    public var tokenValidator: IPCTokenValidator
    /// Верхний потолок частоты рассылки, Гц.
    public var maxStreamRateHz: Double
    public var sessionInfo: IPCSessionInfo

    public static func defaultUnixSocketPath() -> String {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Fovea", isDirectory: true)
            .appendingPathComponent("fovead.sock")
            .path
    }

    public init(host: String = "127.0.0.1",
                port: UInt16 = 8420,
                allowExternalConnections: Bool = false,
                unixSocketPath: String? = nil,
                tokenValidator: IPCTokenValidator = IPCTokenValidator(),
                maxStreamRateHz: Double = 120,
                sessionInfo: IPCSessionInfo = .default) {
        self.host = host
        self.port = port
        self.allowExternalConnections = allowExternalConnections
        self.unixSocketPath = unixSocketPath
        self.tokenValidator = tokenValidator
        self.maxStreamRateHz = maxStreamRateHz
        self.sessionInfo = sessionInfo
    }
}

public enum FoveaIPCError: Error, CustomStringConvertible {
    case externalBindingRequiresTokens
    case invalidEndpoint(String)
    case listenerFailed(String)
    case unixSocketFailed(String)
    case clientDisconnected
    case unexpectedMessage(String)

    public var description: String {
        switch self {
        case .externalBindingRequiresTokens:
            return "Внешние подключения разрешены только при настроенных Bearer-токенах"
        case .invalidEndpoint(let detail):
            return "Неверный адрес сервера: \(detail)"
        case .listenerFailed(let reason):
            return "Ошибка запуска IPC-сервера: \(reason)"
        case .unixSocketFailed(let reason):
            return "Ошибка Unix domain socket: \(reason)"
        case .clientDisconnected:
            return "Клиент отключён от сервера Fovea"
        case .unexpectedMessage(let detail):
            return "Неожиданное сообщение протокола: \(detail)"
        }
    }
}

// MARK: - FoveaServer (WebSocket через Network.framework + опциональный Unix socket)

/// Нативный IPC-сервер без внешних зависимостей (`Network.framework` WebSocket + Unix socket).
///
/// Поддерживает:
/// - строгую привязку к `127.0.0.1:8420` по умолчанию;
/// - JSON-поток и 128-байтный бинарный поток `FVG1` до 120 Гц;
/// - поканальный downsampling по запросу каждого клиента (`rate`);
/// - backpressure с политикой drop-oldest (очередь строго O(1) на клиента, без накопления задержки);
/// - разграничение прав `read` / `control` по Bearer-токенам.
public final class FoveaServer: @unchecked Sendable {

    public typealias ControlHandler = @Sendable (ControlCommand) async -> Result<String, Error>
    public typealias DiagnosticsProvider = @Sendable () -> DiagnosticsMessage

    public let config: FoveaServerConfig
    private let controlHandler: ControlHandler?
    private let diagnosticsProvider: DiagnosticsProvider?

    private let queue = DispatchQueue(label: "dev.fovea.ipc.server", qos: .userInteractive)
    private let lock = NSLock()
    private var listener: NWListener?
    private var _listeningPort: UInt16?
    private var _sessionInfo: IPCSessionInfo
    private var clients: [UUID: WebSocketClientSession] = [:]
    private var pendingScopes: [IPCAuthScope] = []

    // Опциональный Unix domain socket (чистый поток 128B FVG1-кадров).
    private var unixListenFD: Int32 = -1
    private var unixAcceptSource: DispatchSourceRead?
    private var unixClientFDs: Set<Int32> = []
    private var activeUnixSocketPath: String?

    private let jsonEncoder: JSONEncoder = {
        let e = JSONEncoder()
        e.outputFormatting = [.sortedKeys]
        return e
    }()
    private let jsonDecoder = JSONDecoder()

    public var listeningPort: UInt16? { lock.withLock { _listeningPort } }

    public var connectedClientCount: Int {
        lock.withLock { clients.count + unixClientFDs.count }
    }

    public init(config: FoveaServerConfig = FoveaServerConfig(),
                onControlCommand: ControlHandler? = nil,
                diagnosticsProvider: DiagnosticsProvider? = nil) {
        self.config = config
        self._sessionInfo = config.sessionInfo
        self.controlHandler = onControlCommand
        self.diagnosticsProvider = diagnosticsProvider
    }

    deinit {
        stop()
    }

    public func updateSessionInfo(_ info: IPCSessionInfo) {
        lock.withLock { _sessionInfo = info }
    }

    /// Запускает WebSocket-слушатель (и Unix domain socket, если указан `unixSocketPath`).
    public func start() async throws {
        let isLoopbackHost = config.host == "127.0.0.1" || config.host == "::1" || config.host == "localhost"
        if !isLoopbackHost {
            guard config.allowExternalConnections,
                  (!config.tokenValidator.readTokens.isEmpty || !config.tokenValidator.controlTokens.isEmpty) else {
                throw FoveaIPCError.externalBindingRequiresTokens
            }
        }

        let wsOptions = NWProtocolWebSocket.Options()
        wsOptions.autoReplyPing = true
        wsOptions.setClientRequestHandler(queue) { [weak self] _, additionalHeaders in
            guard let self else {
                return NWProtocolWebSocket.Response(status: .reject, subprotocol: nil)
            }
            let authHeader = additionalHeaders.first { $0.name.lowercased() == "authorization" }?.value
            let token = authHeader.flatMap(IPCTokenValidator.extractBearerToken(fromAuthorizationHeader:))
            let scope = self.config.tokenValidator.scope(forToken: token, isLoopback: isLoopbackHost)
            guard let scope else {
                return NWProtocolWebSocket.Response(status: .reject, subprotocol: nil)
            }
            self.lock.withLock {
                self.pendingScopes.append(scope)
            }
            return NWProtocolWebSocket.Response(status: .accept, subprotocol: nil)
        }

        let parameters = NWParameters.tcp
        parameters.allowLocalEndpointReuse = true
        parameters.defaultProtocolStack.applicationProtocols.insert(wsOptions, at: 0)

        if isLoopbackHost {
            let nwPort: NWEndpoint.Port = config.port == 0
                ? .any
                : (NWEndpoint.Port(rawValue: config.port) ?? .any)
            parameters.requiredLocalEndpoint = .hostPort(host: .ipv4(.loopback), port: nwPort)
        } else {
            guard let nwPort = config.port == 0 ? NWEndpoint.Port.any : NWEndpoint.Port(rawValue: config.port) else {
                throw FoveaIPCError.invalidEndpoint("\(config.host):\(config.port)")
            }
            parameters.requiredLocalEndpoint = .hostPort(host: NWEndpoint.Host(config.host), port: nwPort)
        }

        let newListener: NWListener
        do {
            newListener = try NWListener(using: parameters)
        } catch {
            throw FoveaIPCError.listenerFailed(error.localizedDescription)
        }

        if let socketPath = config.unixSocketPath {
            try startUnixSocket(at: socketPath)
        }

        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            final class OnceFlag: @unchecked Sendable {
                private let lock = NSLock()
                private var resumed = false
                func claim() -> Bool {
                    lock.withLock {
                        guard !resumed else { return false }
                        resumed = true
                        return true
                    }
                }
            }
            let once = OnceFlag()

            newListener.stateUpdateHandler = { [weak self] state in
                switch state {
                case .ready:
                    let boundPort = newListener.port?.rawValue
                    self?.lock.withLock { self?._listeningPort = boundPort }
                    Log.ipc.info("FoveaServer запущен на \(self?.config.host ?? "127.0.0.1", privacy: .public):\(boundPort ?? 0, privacy: .public)")
                    if once.claim() { continuation.resume() }
                case .failed(let error):
                    Log.ipc.error("FoveaServer завершился с ошибкой: \(error.localizedDescription, privacy: .public)")
                    if once.claim() {
                        continuation.resume(throwing: FoveaIPCError.listenerFailed(error.localizedDescription))
                    }
                case .cancelled:
                    if once.claim() {
                        continuation.resume(throwing: FoveaIPCError.listenerFailed("отменено"))
                    }
                default:
                    break
                }
            }

            newListener.newConnectionHandler = { [weak self] connection in
                self?.acceptWebSocket(connection)
            }

            self.lock.withLock { self.listener = newListener }
            newListener.start(queue: queue)
        }
    }

    public func stop() {
        let (activeListener, activeClients, unixSource, unixFD, clientFDs, sockPath) = lock.withLock {
            let l = listener
            let c = Array(clients.values)
            let us = unixAcceptSource
            let ufd = unixListenFD
            let cfds = Array(unixClientFDs)
            let path = activeUnixSocketPath
            listener = nil
            _listeningPort = nil
            clients.removeAll()
            pendingScopes.removeAll()
            unixAcceptSource = nil
            unixListenFD = -1
            unixClientFDs.removeAll()
            activeUnixSocketPath = nil
            return (l, c, us, ufd, cfds, path)
        }

        activeListener?.cancel()
        for client in activeClients { client.close() }
        unixSource?.cancel()
        if unixFD >= 0 && unixSource == nil { Darwin.close(unixFD) }
        for fd in clientFDs { Darwin.close(fd) }
        if let sockPath { unlink(sockPath) }
    }

    // MARK: - Публикация потоков (горячий путь до 120 Гц)

    /// Рассылает `GazeSample` всем подписанным WebSocket и Unix socket клиентам.
    ///
    /// - Лениво кодирует JSON и/или 128B `FVG1` только если есть клиенты соответствующего формата.
    /// - Для каждого клиента соблюдает запрошенный `rate` (downsampling) и drop-oldest backpressure.
    public func publish(sample: GazeSample) {
        let (wsClients, unixFDs) = lock.withLock {
            (Array(clients.values), Array(unixClientFDs))
        }
        guard !wsClients.isEmpty || !unixFDs.isEmpty else { return }

        var cachedBinary: Data?
        var cachedJSON: Data?

        // 1. Unix domain socket клиенты (всегда бинарный 128-байтный FVG1).
        if !unixFDs.isEmpty {
            let bin = BinaryFrame.encode(sample)
            cachedBinary = bin
            writeBinaryToUnixClients(bin, fds: unixFDs)
        }

        // 2. WebSocket клиенты.
        let sampleTime = sample.timestamp.value
        for client in wsClients {
            guard client.shouldDeliverGaze(at: sampleTime) else { continue }
            switch client.format {
            case .binary:
                if cachedBinary == nil { cachedBinary = BinaryFrame.encode(sample) }
                if let payload = cachedBinary {
                    client.enqueueDropOldest(data: payload, opcode: .binary)
                }
            case .json:
                if cachedJSON == nil {
                    cachedJSON = try? jsonEncoder.encode(GazeStreamMessage(sample: sample))
                }
                if let payload = cachedJSON {
                    client.enqueueDropOldest(data: payload, opcode: .text)
                }
            }
        }
    }

    public func publish(gesture: GestureEventMessage) {
        let wsClients = lock.withLock { Array(clients.values) }
        let targets = wsClients.filter { $0.isSubscribed(to: .gestures) }
        guard !targets.isEmpty, let payload = try? jsonEncoder.encode(gesture) else { return }
        for client in targets {
            client.sendControlText(payload)
        }
    }

    public func publish(diagnostics: DiagnosticsMessage) {
        let wsClients = lock.withLock { Array(clients.values) }
        let targets = wsClients.filter { $0.isSubscribed(to: .diagnostics) }
        guard !targets.isEmpty, let payload = try? jsonEncoder.encode(diagnostics) else { return }
        for client in targets {
            client.sendControlText(payload)
        }
    }

    // MARK: - Управление WebSocket-клиентами

    private func acceptWebSocket(_ connection: NWConnection) {
        let id = UUID()
        let isLoopback = Self.isLoopbackEndpoint(connection.endpoint)
        let session = WebSocketClientSession(
            id: id,
            connection: connection,
            isLoopback: isLoopback,
            maxRateHz: config.maxStreamRateHz)

        lock.withLock { clients[id] = session }

        connection.stateUpdateHandler = { [weak self] state in
            guard let self else { return }
            switch state {
            case .ready:
                let resolvedScope = self.lock.withLock { () -> IPCAuthScope in
                    if !self.pendingScopes.isEmpty {
                        return self.pendingScopes.removeFirst()
                    }
                    return self.config.tokenValidator.scope(forToken: nil, isLoopback: isLoopback) ?? .read
                }
                session.setScope(resolvedScope)
                let hello = HelloMessage(scope: resolvedScope,
                                         session: self.lock.withLock { self._sessionInfo })
                if let data = try? self.jsonEncoder.encode(hello) {
                    session.sendControlText(data)
                }
                self.receiveNextMessage(from: session)

            case .failed, .cancelled:
                self.removeClient(id: id)

            default:
                break
            }
        }

        connection.start(queue: queue)
    }

    private func removeClient(id: UUID) {
        let removed = lock.withLock { clients.removeValue(forKey: id) }
        removed?.close()
    }

    private func receiveNextMessage(from session: WebSocketClientSession) {
        session.connection.receiveMessage { [weak self] data, context, _, error in
            guard let self else { return }
            if error != nil {
                self.removeClient(id: session.id)
                return
            }

            if let metadata = context?.protocolMetadata(definition: NWProtocolWebSocket.definition) as? NWProtocolWebSocket.Metadata,
               metadata.opcode == .close {
                self.removeClient(id: session.id)
                return
            }

            if let data, !data.isEmpty {
                self.handleIncomingClientMessage(data, from: session)
            }

            self.receiveNextMessage(from: session)
        }
    }

    private func handleIncomingClientMessage(_ data: Data, from session: WebSocketClientSession) {
        struct OpPeek: Decodable { let op: String }
        guard let peek = try? jsonDecoder.decode(OpPeek.self, from: data) else {
            sendError(code: "bad_json", message: "Некорректный JSON-запрос", to: session)
            return
        }

        if peek.op == "subscribe" {
            guard let req = try? jsonDecoder.decode(SubscribeRequest.self, from: data) else {
                sendError(code: "invalid_subscribe", message: "Неверные поля subscribe", to: session)
                return
            }
            if let token = req.token {
                guard let upgraded = config.tokenValidator.scope(forToken: token, isLoopback: session.isLoopback) else {
                    sendError(code: "unauthorized", message: "Недействительный токен авторизации", to: session)
                    return
                }
                session.setScope(upgraded)
            }
            session.apply(subscription: req)
            if let ack = try? jsonEncoder.encode(AckMessage(forOp: "subscribe", ok: true)) {
                session.sendControlText(ack)
            }
            return
        }

        // Остальные операции — управляющие команды из docs/PROTOCOL.md §6.
        guard let command = try? jsonDecoder.decode(ControlCommand.self, from: data) else {
            sendError(code: "unknown_op", message: "Неизвестная операция: \(peek.op)", to: session)
            return
        }

        if command.requiresControlScope && session.scope != .control {
            sendError(code: "forbidden",
                      message: "Операция '\(command.opName)' требует токен с областью 'control'",
                      to: session)
            return
        }

        if case .getDiagnostics = command, let provider = diagnosticsProvider {
            let diag = provider()
            if let encoded = try? jsonEncoder.encode(diag) {
                session.sendControlText(encoded)
            }
            return
        }

        guard let handler = controlHandler else {
            sendError(code: "unsupported",
                      message: "Обработчик команд управления не подключён",
                      to: session)
            return
        }

        let encoder = jsonEncoder
        Task {
            let result = await handler(command)
            switch result {
            case .success(let detail):
                if let ack = try? encoder.encode(AckMessage(forOp: command.opName, ok: true, detail: detail)) {
                    session.sendControlText(ack)
                }
            case .failure(let error):
                if let err = try? encoder.encode(ErrorMessage(code: "command_failed", message: error.localizedDescription)) {
                    session.sendControlText(err)
                }
            }
        }
    }

    private func sendError(code: String, message: String, to session: WebSocketClientSession) {
        if let payload = try? jsonEncoder.encode(ErrorMessage(code: code, message: message)) {
            session.sendControlText(payload)
        }
    }

    private static func isLoopbackEndpoint(_ endpoint: NWEndpoint) -> Bool {
        switch endpoint {
        case .hostPort(let host, _):
            switch host {
            case .ipv4(let addr):
                return addr == .loopback
            case .ipv6(let addr):
                return addr == .loopback
            case .name(let name, _):
                return name == "localhost" || name == "127.0.0.1" || name == "::1"
            @unknown default:
                return false
            }
        case .unix:
            return true
        default:
            return false
        }
    }

    // MARK: - Unix domain socket (POSIX AF_UNIX, бинарные кадры FVG1)

    private func startUnixSocket(at path: String) throws {
        let dir = URL(fileURLWithPath: path).deletingLastPathComponent()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        unlink(path)

        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else {
            throw FoveaIPCError.unixSocketFailed("socket() errno=\(errno)")
        }

        var noSigPipe: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))
        _ = fcntl(fd, F_SETFL, O_NONBLOCK)

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let pathUTF8 = Array(path.utf8)
        let maxLen = MemoryLayout.size(ofValue: addr.sun_path)
        guard pathUTF8.count < maxLen else {
            Darwin.close(fd)
            throw FoveaIPCError.unixSocketFailed("Слишком длинный путь сокета: \(path)")
        }
        withUnsafeMutableBytes(of: &addr.sun_path) { rawBuf in
            for i in 0..<pathUTF8.count {
                rawBuf[i] = pathUTF8[i]
            }
            rawBuf[pathUTF8.count] = 0
        }

        let bindResult = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
                Darwin.bind(fd, sockPtr, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard bindResult == 0 else {
            let err = errno
            Darwin.close(fd)
            throw FoveaIPCError.unixSocketFailed("bind(\(path)) errno=\(err)")
        }
        guard Darwin.listen(fd, 16) == 0 else {
            let err = errno
            Darwin.close(fd)
            unlink(path)
            throw FoveaIPCError.unixSocketFailed("listen() errno=\(err)")
        }

        let source = DispatchSource.makeReadSource(fileDescriptor: fd, queue: queue)
        source.setEventHandler { [weak self] in
            self?.acceptUnixClients(listenFD: fd)
        }
        source.setCancelHandler {
            Darwin.close(fd)
        }

        lock.withLock {
            unixListenFD = fd
            unixAcceptSource = source
            activeUnixSocketPath = path
        }
        source.resume()
        Log.ipc.info("Unix domain socket активен: \(path, privacy: .public)")
    }

    private func acceptUnixClients(listenFD: Int32) {
        while true {
            let clientFD = Darwin.accept(listenFD, nil, nil)
            if clientFD < 0 { break }
            var noSigPipe: Int32 = 1
            setsockopt(clientFD, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))
            _ = fcntl(clientFD, F_SETFL, O_NONBLOCK)
            lock.withLock { _ = unixClientFDs.insert(clientFD) }
        }
    }

    private func writeBinaryToUnixClients(_ data: Data, fds: [Int32]) {
        var deadFDs: [Int32] = []
        data.withUnsafeBytes { rawBuf in
            guard let base = rawBuf.baseAddress else { return }
            let count = rawBuf.count
            for fd in fds {
                let written = Darwin.send(fd, base, count, 0)
                if written < 0 {
                    let err = errno
                    // EAGAIN/EWOULDBLOCK — клиент не успел прочитать, пропускаем кадр (drop-oldest).
                    if err != EAGAIN && err != EWOULDBLOCK {
                        deadFDs.append(fd)
                    }
                }
            }
        }
        if !deadFDs.isEmpty {
            lock.withLock {
                for fd in deadFDs { unixClientFDs.remove(fd) }
            }
            for fd in deadFDs { Darwin.close(fd) }
        }
    }
}

// MARK: - Состояние одного WebSocket-клиента (downsampling + drop-oldest backpressure)

private final class WebSocketClientSession: @unchecked Sendable {
    let id: UUID
    let connection: NWConnection
    let isLoopback: Bool
    private let maxRateHz: Double

    private let lock = NSLock()
    private var _scope: IPCAuthScope = .read
    private var _topics: Set<IPCStreamTopic> = [.gaze]
    private var _format: IPCStreamFormat = .json
    private var _minInterval: Double = 0
    private var _lastGazeTimestamp: Double = -.infinity
    private var _inFlight = false
    private var _pendingFrame: (data: Data, opcode: NWProtocolWebSocket.Opcode)?
    private var _closed = false

    var scope: IPCAuthScope { lock.withLock { _scope } }
    var format: IPCStreamFormat { lock.withLock { _format } }

    init(id: UUID, connection: NWConnection, isLoopback: Bool, maxRateHz: Double) {
        self.id = id
        self.connection = connection
        self.isLoopback = isLoopback
        self.maxRateHz = maxRateHz
        self._minInterval = maxRateHz > 0 ? (1.0 / maxRateHz) : 0
    }

    func setScope(_ newScope: IPCAuthScope) {
        lock.withLock { _scope = newScope }
    }

    func apply(subscription req: SubscribeRequest) {
        lock.withLock {
            _topics = Set(req.streams)
            if let fmt = req.format { _format = fmt }
            let requestedRate = req.rate ?? maxRateHz
            let clamped = min(max(requestedRate, 0.5), maxRateHz)
            _minInterval = 1.0 / clamped
        }
    }

    func isSubscribed(to topic: IPCStreamTopic) -> Bool {
        lock.withLock { !_closed && _topics.contains(topic) }
    }

    func shouldDeliverGaze(at timestamp: Double) -> Bool {
        lock.withLock {
            guard !_closed, _topics.contains(.gaze) else { return false }
            if _minInterval > 0 && (timestamp - _lastGazeTimestamp) < (_minInterval * 0.92) {
                return false
            }
            _lastGazeTimestamp = timestamp
            return true
        }
    }

    /// Backpressure с политикой drop-oldest: если предыдущий кадр ещё отправляется по сокету,
    /// единственный слот ожидания перезаписывается самым свежим кадром.
    func enqueueDropOldest(data: Data, opcode: NWProtocolWebSocket.Opcode) {
        let shouldSendNow: Bool = lock.withLock {
            guard !_closed else { return false }
            if _inFlight {
                _pendingFrame = (data, opcode)
                return false
            }
            _inFlight = true
            return true
        }
        if shouldSendNow {
            sendStreamPayload(data: data, opcode: opcode)
        }
    }

    private func sendStreamPayload(data: Data, opcode: NWProtocolWebSocket.Opcode) {
        let metadata = NWProtocolWebSocket.Metadata(opcode: opcode)
        let context = NWConnection.ContentContext(identifier: "fovea.stream", metadata: [metadata])
        connection.send(content: data, contentContext: context, isComplete: true, completion: .contentProcessed { [weak self] _ in
            guard let self else { return }
            let next: (data: Data, opcode: NWProtocolWebSocket.Opcode)? = self.lock.withLock {
                guard !self._closed else {
                    self._inFlight = false
                    self._pendingFrame = nil
                    return nil
                }
                if let pending = self._pendingFrame {
                    self._pendingFrame = nil
                    return pending
                }
                self._inFlight = false
                return nil
            }
            if let next {
                self.sendStreamPayload(data: next.data, opcode: next.opcode)
            }
        })
    }

    func sendControlText(_ data: Data) {
        guard !lock.withLock({ _closed }) else { return }
        let metadata = NWProtocolWebSocket.Metadata(opcode: .text)
        let context = NWConnection.ContentContext(identifier: "fovea.control", metadata: [metadata])
        connection.send(content: data, contentContext: context, isComplete: true, completion: .idempotent)
    }

    func close() {
        let alreadyClosed: Bool = lock.withLock {
            if _closed { return true }
            _closed = true
            _pendingFrame = nil
            return false
        }
        if !alreadyClosed {
            connection.cancel()
        }
    }
}

// MARK: - FoveaClient (лёгкий асинхронный клиент на URLSessionWebSocketTask)

/// Лёгкий Swift-клиент для внешних приложений и CLI-утилит.
/// Автоматически декодирует как JSON (`GazeStreamMessage`), так и 128-байтные бинарные кадры `FVG1`.
public final class FoveaClient: @unchecked Sendable {

    public let url: URL
    public let bearerToken: String?

    private let session: URLSession
    private let lock = NSLock()
    private var task: URLSessionWebSocketTask?
    private let encoder = JSONEncoder()
    private let decoder = JSONDecoder()

    public init(url: URL = URL(string: "ws://127.0.0.1:8420")!,
                bearerToken: String? = nil,
                session: URLSession = .shared) {
        self.url = url
        self.bearerToken = bearerToken
        self.session = session
    }

    deinit {
        disconnect()
    }

    /// Подключается к серверу и ожидает приветственное сообщение `HelloMessage`.
    public func connect() async throws -> HelloMessage {
        var request = URLRequest(url: url)
        if let bearerToken, !bearerToken.isEmpty {
            request.setValue("Bearer \(bearerToken)", forHTTPHeaderField: "Authorization")
        }
        let wsTask = session.webSocketTask(with: request)
        lock.withLock { self.task = wsTask }
        wsTask.resume()

        let first = try await wsTask.receive()
        switch first {
        case .string(let text):
            guard let data = text.data(using: .utf8),
                  let hello = try? decoder.decode(HelloMessage.self, from: data),
                  hello.op == "hello" else {
                throw FoveaIPCError.unexpectedMessage(text)
            }
            return hello
        case .data(let data):
            guard let hello = try? decoder.decode(HelloMessage.self, from: data),
                  hello.op == "hello" else {
                throw FoveaIPCError.unexpectedMessage("binary hello (\(data.count) bytes)")
            }
            return hello
        @unknown default:
            throw FoveaIPCError.unexpectedMessage("unknown frame")
        }
    }

    /// Отправляет запрос подписки на выбранные потоки, частоту и формат (`json` или `binary`).
    public func subscribe(streams: [IPCStreamTopic] = [.gaze],
                          rate: Double? = nil,
                          format: IPCStreamFormat = .json) async throws {
        let req = SubscribeRequest(streams: streams, rate: rate, format: format, token: bearerToken)
        try await sendEncodable(req)
    }

    /// Отправляет управляющую команду (`calibrate`, `setCursorMode`, `pause`, `resume`, `getDiagnostics`, ...).
    public func send(command: ControlCommand) async throws {
        try await sendEncodable(command)
    }

    /// Возвращает асинхронный поток `GazeSample` (поддерживает и JSON, и 128B `FVG1` бинарные кадры).
    public func samples() -> AsyncStream<GazeSample> {
        AsyncStream { continuation in
            let readerTask = Task { [weak self] in
                guard let self else {
                    continuation.finish()
                    return
                }
                while !Task.isCancelled {
                    guard let wsTask = self.lock.withLock({ self.task }) else { break }
                    do {
                        let message = try await wsTask.receive()
                        switch message {
                        case .data(let data):
                            if let frame = try? BinaryFrame.decode(data) {
                                continuation.yield(frame.toGazeSample())
                            }
                        case .string(let text):
                            if let data = text.data(using: .utf8),
                               let streamMsg = try? self.decoder.decode(GazeStreamMessage.self, from: data),
                               streamMsg.op == "gaze" {
                                continuation.yield(streamMsg.d.toGazeSample())
                            }
                        @unknown default:
                            break
                        }
                    } catch {
                        break
                    }
                }
                continuation.finish()
            }
            continuation.onTermination = { _ in
                readerTask.cancel()
            }
        }
    }

    public func disconnect() {
        let existing = lock.withLock { () -> URLSessionWebSocketTask? in
            let t = task
            task = nil
            return t
        }
        existing?.cancel(with: .goingAway, reason: nil)
    }

    private func sendEncodable<T: Encodable>(_ value: T) async throws {
        guard let wsTask = lock.withLock({ task }) else {
            throw FoveaIPCError.clientDisconnected
        }
        let data = try encoder.encode(value)
        guard let text = String(data: data, encoding: .utf8) else {
            throw FoveaIPCError.unexpectedMessage("UTF-8 encoding failed")
        }
        try await wsTask.send(.string(text))
    }
}
