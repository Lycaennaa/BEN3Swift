import CryptoKit
import Darwin
import Foundation

/// Atomically publishes staged temporary files with explicit force/no-replace semantics.
enum AtomicFilePublisher {
    enum PublishResult: Equatable, Sendable {
        case published
        case destinationAlreadyExists
    }

    static func publish(
        stagedURL: URL,
        to destinationURL: URL,
        overwrite: Bool
    ) throws -> PublishResult {
        if overwrite {
            guard rename(stagedURL.path, destinationURL.path) == 0 else {
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            return .published
        }

        if renamex_np(stagedURL.path, destinationURL.path, UInt32(RENAME_EXCL)) == 0 {
            return .published
        }
        let err = errno
        if err == EEXIST {
            return .destinationAlreadyExists
        }
        if err == ENOTSUP {
            if link(stagedURL.path, destinationURL.path) == 0 {
                _ = unlink(stagedURL.path)
                return .published
            }
            let linkErr = errno
            if linkErr == EEXIST {
                return .destinationAlreadyExists
            }
            throw POSIXError(POSIXErrorCode(rawValue: linkErr) ?? .EIO)
        }
        throw POSIXError(POSIXErrorCode(rawValue: err) ?? .EIO)
    }
}

/// Streams an HTTPS response directly to a file descriptor while computing SHA-256 in O(1) memory.
enum StreamingHTTPDownloader {
    struct TransferResult {
        let bytesReceived: Int64
        let sha256Hex: String
    }

    static func download(
        from sourceURL: URL,
        into fileHandle: FileHandle,
        maxByteCount: Int64,
        sessionConfiguration: URLSessionConfiguration?,
        progressHandler: ((BEN3ModelStore.DownloadProgress) -> Void)?
    ) throws -> TransferResult {
        let delegate = StreamingDownloadDelegate(
            sourceURL: sourceURL,
            fileHandle: fileHandle,
            maxByteCount: maxByteCount,
            progressHandler: progressHandler
        )

        let config = sessionConfiguration ?? {
            let cfg = URLSessionConfiguration.ephemeral
            cfg.urlCache = nil
            cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
            cfg.waitsForConnectivity = false
            cfg.timeoutIntervalForRequest = 60
            cfg.timeoutIntervalForResource = 3600
            return cfg
        }()

        let queue = OperationQueue()
        queue.maxConcurrentOperationCount = 1
        queue.name = "ben3.model-download"

        let session = URLSession(configuration: config, delegate: delegate, delegateQueue: queue)
        var request = URLRequest(url: sourceURL)
        request.cachePolicy = .reloadIgnoringLocalCacheData
        request.setValue("BEN3Native/1.0", forHTTPHeaderField: "User-Agent")

        let task = session.dataTask(with: request)
        task.resume()
        delegate.wait()
        session.finishTasksAndInvalidate()

        if let error = delegate.transferError {
            throw error
        }
        if let expectedLength = delegate.expectedContentLength, expectedLength > 0,
           delegate.bytesReceived != expectedLength {
            throw BEN3ModelStore.ModelStoreError.transferFailed(
                "Incomplete download: received \(delegate.bytesReceived) of \(expectedLength) bytes."
            )
        }
        guard let actualSHA256 = delegate.actualSHA256 else {
            throw BEN3ModelStore.ModelStoreError.transferFailed(
                "Download completed without producing a SHA-256 digest."
            )
        }
        return TransferResult(bytesReceived: delegate.bytesReceived, sha256Hex: actualSHA256)
    }

    static func isValidHTTPSURL(_ url: URL) -> Bool {
        url.scheme?.lowercased() == "https" && !(url.host?.isEmpty ?? true)
    }

    static func formatDigest(_ digest: SHA256.Digest) -> String {
        digest.map { String(format: "%02x", $0) }.joined()
    }

    private final class StreamingDownloadDelegate: NSObject, URLSessionDataDelegate, @unchecked Sendable {
        private let sourceURL: URL
        private let fileHandle: FileHandle
        private let maxByteCount: Int64
        private let progressHandler: ((BEN3ModelStore.DownloadProgress) -> Void)?
        private let semaphore = DispatchSemaphore(value: 0)

        private var hasher = SHA256()
        private var redirectCount = 0
        private var lastProgressEmitTime: CFAbsoluteTime = 0
        private var fileClosed = false

        private(set) var expectedContentLength: Int64?
        private(set) var bytesReceived: Int64 = 0
        private(set) var actualSHA256: String?
        private(set) var transferError: BEN3ModelStore.ModelStoreError?

        init(
            sourceURL: URL,
            fileHandle: FileHandle,
            maxByteCount: Int64,
            progressHandler: ((BEN3ModelStore.DownloadProgress) -> Void)?
        ) {
            self.sourceURL = sourceURL
            self.fileHandle = fileHandle
            self.maxByteCount = maxByteCount
            self.progressHandler = progressHandler
        }

        func wait() {
            semaphore.wait()
        }

        private func setErrorIfUnset(_ error: BEN3ModelStore.ModelStoreError) {
            if transferError == nil {
                transferError = error
            }
        }

        private func closeFileHandle() {
            guard !fileClosed else { return }
            fileClosed = true
            try? fileHandle.synchronize()
            try? fileHandle.close()
        }

        func urlSession(
            _ session: URLSession,
            task: URLSessionTask,
            willPerformHTTPRedirection response: HTTPURLResponse,
            newRequest request: URLRequest,
            completionHandler: @escaping (URLRequest?) -> Void
        ) {
            guard let nextURL = request.url, StreamingHTTPDownloader.isValidHTTPSURL(nextURL) else {
                setErrorIfUnset(.invalidURL(request.url ?? sourceURL))
                completionHandler(nil)
                return
            }
            redirectCount += 1
            if redirectCount > 10 {
                setErrorIfUnset(.transferFailed("Too many HTTP redirects while downloading model."))
                completionHandler(nil)
                return
            }
            completionHandler(request)
        }

        func urlSession(
            _ session: URLSession,
            dataTask: URLSessionDataTask,
            didReceive response: URLResponse,
            completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
        ) {
            guard transferError == nil else {
                completionHandler(.cancel)
                return
            }
            guard let http = response as? HTTPURLResponse else {
                setErrorIfUnset(.transferFailed("Expected HTTP response while downloading model."))
                completionHandler(.cancel)
                return
            }
            guard http.statusCode == 200 else {
                setErrorIfUnset(.httpError(statusCode: http.statusCode, url: http.url ?? sourceURL))
                completionHandler(.cancel)
                return
            }
            let length = http.expectedContentLength
            if length > 0 {
                if length > maxByteCount {
                    setErrorIfUnset(.downloadTooLarge(received: length, limit: maxByteCount))
                    completionHandler(.cancel)
                    return
                }
                expectedContentLength = length
            }
            lastProgressEmitTime = CFAbsoluteTimeGetCurrent()
            progressHandler?(BEN3ModelStore.DownloadProgress(bytesReceived: 0, totalBytes: expectedContentLength))
            completionHandler(.allow)
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
            guard transferError == nil else { return }
            let nextTotal = bytesReceived + Int64(data.count)
            if nextTotal > maxByteCount {
                setErrorIfUnset(.downloadTooLarge(received: nextTotal, limit: maxByteCount))
                dataTask.cancel()
                return
            }
            do {
                try fileHandle.write(contentsOf: data)
            } catch {
                setErrorIfUnset(.transferFailed("Failed writing download chunk to disk: \(error.localizedDescription)"))
                dataTask.cancel()
                return
            }
            hasher.update(data: data)
            bytesReceived = nextTotal

            let now = CFAbsoluteTimeGetCurrent()
            if now - lastProgressEmitTime >= 0.12 {
                lastProgressEmitTime = now
                progressHandler?(BEN3ModelStore.DownloadProgress(bytesReceived: bytesReceived, totalBytes: expectedContentLength))
            }
        }

        func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
            closeFileHandle()
            if let error, transferError == nil {
                setErrorIfUnset(.transferFailed(error.localizedDescription))
            }
            if transferError == nil {
                actualSHA256 = StreamingHTTPDownloader.formatDigest(hasher.finalize())
                progressHandler?(BEN3ModelStore.DownloadProgress(bytesReceived: bytesReceived, totalBytes: expectedContentLength ?? bytesReceived))
            }
            semaphore.signal()
        }
    }
}
