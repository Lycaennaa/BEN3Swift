import Foundation

final class MockModelURLProtocol: URLProtocol {
    enum Behavior {
        case stream(data: Data, chunkSize: Int, onBeforeFinish: (() -> Void)? = nil)
        case redirect(to: URL)
        case status(Int)
    }

    private static let lock = NSLock()
    private static var behaviors: [URL: Behavior] = [:]
    private static var _requestCount: Int = 0

    static var requestCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return _requestCount
    }

    static func reset() {
        lock.lock()
        defer { lock.unlock() }
        behaviors.removeAll()
        _requestCount = 0
    }

    static func register(url: URL, behavior: Behavior) {
        lock.lock()
        defer { lock.unlock() }
        behaviors[url] = behavior
    }

    static func makeSessionConfiguration() -> URLSessionConfiguration {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [MockModelURLProtocol.self]
        config.urlCache = nil
        return config
    }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let url = request.url else {
            client?.urlProtocol(self, didFailWithError: URLError(.badURL))
            return
        }
        let behavior: Behavior?
        Self.lock.lock()
        Self._requestCount += 1
        behavior = Self.behaviors[url]
        Self.lock.unlock()

        guard let behavior else {
            let resp = HTTPURLResponse(url: url, statusCode: 404, httpVersion: "HTTP/1.1", headerFields: nil)!
            client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
            client?.urlProtocolDidFinishLoading(self)
            return
        }

        switch behavior {
        case .status(let code):
            let resp = HTTPURLResponse(url: url, statusCode: code, httpVersion: "HTTP/1.1", headerFields: nil)!
            client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
            client?.urlProtocolDidFinishLoading(self)

        case .redirect(let target):
            let resp = HTTPURLResponse(
                url: url,
                statusCode: 302,
                httpVersion: "HTTP/1.1",
                headerFields: ["Location": target.absoluteString]
            )!
            client?.urlProtocol(self, wasRedirectedTo: URLRequest(url: target), redirectResponse: resp)
            client?.urlProtocolDidFinishLoading(self)

        case .stream(let data, let chunkSize, let onBeforeFinish):
            let resp = HTTPURLResponse(
                url: url,
                statusCode: 200,
                httpVersion: "HTTP/1.1",
                headerFields: ["Content-Length": "\(data.count)"]
            )!
            client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
            var offset = 0
            while offset < data.count {
                let end = min(offset + chunkSize, data.count)
                client?.urlProtocol(self, didLoad: data[offset..<end])
                offset = end
            }
            onBeforeFinish?()
            client?.urlProtocolDidFinishLoading(self)
        }
    }

    override func stopLoading() {}
}
