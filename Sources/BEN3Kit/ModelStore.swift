import CryptoKit
import Darwin
import Foundation

/// Manages discovery, streaming download, repacking, and SHA-256 verification of BEN3 checkpoints and `.ben3` packs.
public enum BEN3ModelStore {
    /// Official public Hugging Face URL for the BEN3 PyTorch checkpoint.
    public static let defaultModelURL = URL(string: "https://huggingface.co/PramaLLC/BEN3/resolve/main/ben3.pth")!

    /// Expected SHA-256 digest of the official `ben3.pth` checkpoint.
    public static let expectedSHA256 = "9cdac727cb8df75158fc996af8c311b5f61590e638710b6b8af3c6eee4f90e97"

    /// Expected exact byte length of the official `ben3.pth` checkpoint.
    public static let expectedByteCount: Int64 = 464_534_494

    /// Default raw PyTorch checkpoint filename.
    public static let defaultPyTorchFilename = "ben3.pth"

    /// Default raw checkpoint filename (alias for `defaultPyTorchFilename`).
    public static let defaultFilename = defaultPyTorchFilename

    /// Default packed model format for automatic download and repacking.
    public static let defaultPackFormat: BEN3PackFormat = .fp16

    /// Environment variable override for the model file path (`.ben3` or `.pth`).
    public static let environmentVariable = "BEN3_MODEL_PATH"

    /// Safety ceiling on download size to prevent unbounded disk usage from unexpected responses.
    public static let maxDownloadByteCount: Int64 = 600 * 1024 * 1024

    /// Default per-user cache directory: `~/Library/Application Support/BEN3Native`.
    public static var defaultModelDirectory: URL {
        if let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first {
            return appSupport.appendingPathComponent("BEN3Native", isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/BEN3Native", isDirectory: true)
    }

    /// Default per-user path for a given model format (`ben3-fp16.ben3`, `ben3-int8.ben3`, or `ben3.pth`).
    public static func defaultModelFileURL(for format: BEN3ModelFormat) -> URL {
        defaultModelDirectory.appendingPathComponent(format.defaultFilename, isDirectory: false)
    }

    /// Default per-user packed FP16 model path: `~/Library/Application Support/BEN3Native/ben3-fp16.ben3`.
    public static var defaultPackedModelFileURL: URL {
        defaultModelFileURL(for: .fp16)
    }

    /// Default per-user raw PyTorch checkpoint path: `~/Library/Application Support/BEN3Native/ben3.pth`.
    public static var defaultModelFileURL: URL {
        defaultModelDirectory.appendingPathComponent(defaultFilename, isDirectory: false)
    }

    /// Progress update emitted during a streaming checkpoint download.
    public struct DownloadProgress: Sendable {
        public let bytesReceived: Int64
        public let totalBytes: Int64?

        public var fractionCompleted: Double? {
            guard let totalBytes, totalBytes > 0 else { return nil }
            return min(1.0, max(0.0, Double(bytesReceived) / Double(totalBytes)))
        }
    }

    /// Result returned by `downloadModel(...)` and `downloadPreparedModel(...)`.
    public struct DownloadResult: Sendable {
        public let fileURL: URL
        public let sha256: String
        public let byteCount: Int64
        /// `true` when the file was downloaded over the network; `false` when an existing verified file was reused.
        public let downloaded: Bool
        public let format: BEN3ModelFormat

        public init(
            fileURL: URL,
            sha256: String,
            byteCount: Int64,
            downloaded: Bool,
            format: BEN3ModelFormat = .pth
        ) {
            self.fileURL = fileURL
            self.sha256 = sha256
            self.byteCount = byteCount
            self.downloaded = downloaded
            self.format = format
        }
    }

    public enum ModelStoreError: Error, CustomStringConvertible {
        case invalidURL(URL)
        case explicitCheckpointMissing(String)
        case modelNotFound(searchedPaths: [String])
        case httpError(statusCode: Int, url: URL)
        case downloadTooLarge(received: Int64, limit: Int64)
        case checksumMismatch(expected: String, actual: String)
        case existingFileChecksumMismatch(path: String, expected: String, actual: String)
        case existingPackInvalid(path: String, reason: String)
        case invalidRepackSource(String)
        case invalidCheckpointArchive(String)
        case transferFailed(String)

        public var description: String {
            switch self {
            case .invalidURL(let url):
                return "Refusing non-HTTPS model URL: \(url.absoluteString)"
            case .explicitCheckpointMissing(let path):
                return "Model file not found at explicit path: \(path)"
            case .modelNotFound(let searchedPaths):
                let locations = searchedPaths.joined(separator: ", ")
                return "Could not find a BEN3 model in [\(locations)]. Run `ben3-native download-model`, pass `--model <path>`, or set \(BEN3ModelStore.environmentVariable)."
            case .httpError(let statusCode, let url):
                return "Model download failed with HTTP \(statusCode) from \(url.absoluteString)."
            case .downloadTooLarge(let received, let limit):
                return "Model download exceeded safety limit (\(received) > \(limit) bytes)."
            case .checksumMismatch(let expected, let actual):
                return "Downloaded checkpoint failed SHA-256 verification (expected \(expected), got \(actual))."
            case .existingFileChecksumMismatch(let path, let expected, let actual):
                return "Existing file at \(path) does not match expected SHA-256 (expected \(expected), got \(actual)). Re-run with --force to replace it."
            case .existingPackInvalid(let path, let reason):
                return "Existing packed model at \(path) is invalid (\(reason)). Re-run with --force to replace it."
            case .invalidRepackSource(let detail):
                return "Cannot repack source file: \(detail)"
            case .invalidCheckpointArchive(let detail):
                return "Downloaded file is not a valid BEN3 PyTorch checkpoint: \(detail)"
            case .transferFailed(let detail):
                return "Model download failed: \(detail)"
            }
        }
    }

    // MARK: - Discovery & Resolution

    /// Returns the first existing checkpoint file found across `BEN3_MODEL_PATH`, `./Models/ben3.pth`,
    /// and `~/Library/Application Support/BEN3Native/ben3.pth` without downloading.
    public static func findExistingCheckpointURL(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        currentDirectoryURL: URL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true),
        defaultCacheURL: URL = defaultModelFileURL
    ) -> URL? {
        if let envURL = resolvedEnvFileURL(environment: environment), isRegularFile(at: envURL) {
            return envURL
        }
        for candidate in defaultSearchLocations(currentDirectoryURL: currentDirectoryURL, defaultCacheURL: defaultCacheURL) {
            if isRegularFile(at: candidate) {
                return candidate
            }
        }
        return nil
    }

    /// Resolves a `.pth` checkpoint URL following precedence:
    /// explicit path -> `BEN3_MODEL_PATH` -> `./Models/ben3.pth` -> per-user cache -> optional auto-download.
    public static func resolveCheckpointURL(
        explicitPath: String? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        currentDirectoryURL: URL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true),
        defaultCacheURL: URL = defaultModelFileURL,
        autoDownload: Bool = true,
        downloadSourceURL: URL = defaultModelURL,
        expectedSHA256: String? = expectedSHA256,
        validateCheckpoint: Bool = true,
        sessionConfiguration: URLSessionConfiguration? = nil,
        progressHandler: ((DownloadProgress) -> Void)? = nil
    ) throws -> URL {
        if let overrideURL = try resolveOverrideURL(explicitPath: explicitPath, environment: environment) {
            return overrideURL
        }

        let candidates = defaultSearchLocations(
            currentDirectoryURL: currentDirectoryURL,
            defaultCacheURL: defaultCacheURL
        )
        for candidate in candidates where isRegularFile(at: candidate) {
            return candidate
        }

        guard autoDownload else {
            throw ModelStoreError.modelNotFound(searchedPaths: candidates.map(\.path))
        }

        let result = try downloadModel(
            from: downloadSourceURL,
            to: defaultCacheURL,
            expectedSHA256: expectedSHA256,
            validateCheckpoint: validateCheckpoint,
            force: false,
            sessionConfiguration: sessionConfiguration,
            progressHandler: progressHandler
        )
        return result.fileURL
    }

    /// Returns the first existing model file (`.ben3` or `.pth`) matching the requested precision
    /// across `$BEN3_MODEL_PATH`, `./Models/`, and `~/Library/Application Support/BEN3Native/` without downloading.
    public static func findExistingModelURL(
        precision: BEN3Precision = .fp16,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        currentDirectoryURL: URL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true),
        cacheDirectoryURL: URL = defaultModelDirectory
    ) -> URL? {
        if let envURL = resolvedEnvFileURL(environment: environment), isRegularFile(at: envURL) {
            return envURL
        }
        for candidate in modelSearchLocations(
            precision: precision,
            currentDirectoryURL: currentDirectoryURL,
            cacheDirectoryURL: cacheDirectoryURL
        ) {
            if isRegularFile(at: candidate) {
                return candidate
            }
        }
        return nil
    }

    /// Resolves a model URL (`.ben3` or `.pth`) following precedence:
    /// explicit path -> `BEN3_MODEL_PATH` -> `./Models/` -> per-user cache -> optional auto-download + repack.
    public static func resolveModelURL(
        explicitPath: String? = nil,
        precision: BEN3Precision = .fp16,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        currentDirectoryURL: URL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true),
        cacheDirectoryURL: URL = defaultModelDirectory,
        autoDownload: Bool = true,
        autoDownloadFormat: BEN3ModelFormat? = nil,
        downloadSourceURL: URL = defaultModelURL,
        expectedSourceSHA256: String? = expectedSHA256,
        sessionConfiguration: URLSessionConfiguration? = nil,
        progressHandler: ((DownloadProgress) -> Void)? = nil,
        statusHandler: ((String) -> Void)? = nil
    ) throws -> URL {
        if let overrideURL = try resolveOverrideURL(explicitPath: explicitPath, environment: environment) {
            return overrideURL
        }

        let candidates = modelSearchLocations(
            precision: precision,
            currentDirectoryURL: currentDirectoryURL,
            cacheDirectoryURL: cacheDirectoryURL
        )
        for candidate in candidates where isRegularFile(at: candidate) {
            return candidate
        }

        guard autoDownload else {
            throw ModelStoreError.modelNotFound(searchedPaths: candidates.map(\.path))
        }

        let targetFormat = autoDownloadFormat ?? (precision == .fp32 ? .pth : .fp16)
        let targetURL = cacheDirectoryURL.appendingPathComponent(targetFormat.defaultFilename, isDirectory: false)
        let result = try downloadPreparedModel(
            from: downloadSourceURL,
            to: targetURL,
            format: targetFormat,
            expectedSourceSHA256: expectedSourceSHA256,
            force: false,
            sessionConfiguration: sessionConfiguration,
            progressHandler: progressHandler,
            statusHandler: statusHandler
        )
        return result.fileURL
    }

    // MARK: - Repacking & Prepared Downloads

    /// Repacks a local PyTorch `ben3.pth` checkpoint into a compact `.ben3` pack file (`fp16` or `int8`).
    /// When `deleteSource` is `true`, removes `sourceURL` only after the packed output is verified and placed.
    public static func repackModel(
        from sourceURL: URL,
        to destinationURL: URL? = nil,
        format: BEN3PackFormat = .fp16,
        deleteSource: Bool = false,
        force: Bool = false
    ) throws -> BEN3RepackResult {
        let srcURL = sourceURL.standardizedFileURL
        guard isRegularFile(at: srcURL) else {
            throw ModelStoreError.explicitCheckpointMissing(srcURL.path)
        }
        guard !BEN3PackFile.isPackFile(url: srcURL) else {
            throw ModelStoreError.invalidRepackSource(
                "\(srcURL.path) is already a packed .ben3 file; repacking requires the FP32 ben3.pth checkpoint."
            )
        }

        let rawDest = destinationURL ?? srcURL.deletingLastPathComponent().appendingPathComponent(format.defaultFilename, isDirectory: false)
        let targetURL = resolveDestinationFileURL(rawDest, defaultFilename: format.defaultFilename)
        guard targetURL.resolvingSymlinksInPath().path != srcURL.resolvingSymlinksInPath().path else {
            throw ModelStoreError.invalidRepackSource("Output path must not overwrite the source checkpoint.")
        }

        let result = try BEN3PackExporter.pack(
            from: srcURL,
            to: targetURL,
            format: format,
            sourceSHA256Hex: nil,
            force: force
        )
        if deleteSource {
            try FileManager.default.removeItem(at: srcURL)
        }
        return result
    }

    /// Downloads `ben3.pth` and prepares the requested format (`fp16` or `int8` `.ben3` repack, or raw `.pth`).
    /// For `.fp16` and `.int8`, downloads `ben3.pth` to a temporary file, verifies its SHA-256,
    /// repacks it into the destination `.ben3` with force-aware atomic publication, and deletes the temporary `.pth`.
    public static func downloadPreparedModel(
        from sourceURL: URL = defaultModelURL,
        to destinationURL: URL? = nil,
        format: BEN3ModelFormat = .fp16,
        expectedSourceSHA256: String? = expectedSHA256,
        maxByteCount: Int64 = maxDownloadByteCount,
        force: Bool = false,
        sessionConfiguration: URLSessionConfiguration? = nil,
        progressHandler: ((DownloadProgress) -> Void)? = nil,
        statusHandler: ((String) -> Void)? = nil
    ) throws -> DownloadResult {
        let rawDest = destinationURL ?? defaultModelFileURL(for: format)
        let targetURL = resolveDestinationFileURL(rawDest, defaultFilename: format.defaultFilename)

        guard let packFormat = format.packFormat else {
            return try downloadModel(
                from: sourceURL,
                to: targetURL,
                expectedSHA256: expectedSourceSHA256,
                maxByteCount: maxByteCount,
                validateCheckpoint: true,
                force: force,
                sessionConfiguration: sessionConfiguration,
                progressHandler: progressHandler
            )
        }

        if !force && isRegularFile(at: targetURL) {
            return try verifyExistingPack(at: targetURL, expectedPackFormat: packFormat, format: format)
        }

        let parentDir = targetURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parentDir, withIntermediateDirectories: true)

        let tempSourcePTH = parentDir.appendingPathComponent(".ben3-src-\(UUID().uuidString).pth.tmp", isDirectory: false)
        defer {
            try? FileManager.default.removeItem(at: tempSourcePTH)
        }

        let downloadedPTH = try downloadModel(
            from: sourceURL,
            to: tempSourcePTH,
            expectedSHA256: expectedSourceSHA256,
            maxByteCount: maxByteCount,
            validateCheckpoint: true,
            force: false,
            sessionConfiguration: sessionConfiguration,
            progressHandler: progressHandler
        )

        statusHandler?("Repacking \(defaultPyTorchFilename) to \(packFormat.rawValue) (\(targetURL.lastPathComponent))...")
        do {
            let packed = try BEN3PackExporter.pack(
                from: tempSourcePTH,
                to: targetURL,
                format: packFormat,
                sourceSHA256Hex: downloadedPTH.sha256,
                force: force
            )
            try? FileManager.default.removeItem(at: tempSourcePTH)
            return DownloadResult(
                fileURL: packed.outputURL,
                sha256: packed.contentSHA256,
                byteCount: packed.packedByteCount,
                downloaded: true,
                format: format
            )
        } catch BEN3PackFile.PackError.destinationAlreadyExists where !force {
            try? FileManager.default.removeItem(at: tempSourcePTH)
            return try verifyExistingPack(at: targetURL, expectedPackFormat: packFormat, format: format)
        }
    }

    // MARK: - Streaming Download & SHA-256 Verification

    /// Computes lowercase hex SHA-256 of a file using streaming 1 MiB reads (`O(1)` memory).
    public static func sha256Hex(ofFileAt url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        let chunkSize = 1024 * 1024
        while true {
            let done: Bool = try autoreleasepool {
                guard let chunk = try handle.read(upToCount: chunkSize), !chunk.isEmpty else {
                    return true
                }
                hasher.update(data: chunk)
                return false
            }
            if done { break }
        }
        return StreamingHTTPDownloader.formatDigest(hasher.finalize())
    }

    /// Downloads the BEN3 checkpoint in a single streaming pass (`O(1)` memory), verifying
    /// HTTPS transport, HTTP 200 status, exact byte completeness, SHA-256 digest, and optional
    /// PyTorch ZIP archive structure before force-aware atomic publication.
    public static func downloadModel(
        from sourceURL: URL = defaultModelURL,
        to destinationURL: URL = defaultModelFileURL,
        expectedSHA256: String? = expectedSHA256,
        maxByteCount: Int64 = maxDownloadByteCount,
        validateCheckpoint: Bool = true,
        force: Bool = false,
        sessionConfiguration: URLSessionConfiguration? = nil,
        progressHandler: ((DownloadProgress) -> Void)? = nil
    ) throws -> DownloadResult {
        guard StreamingHTTPDownloader.isValidHTTPSURL(sourceURL) else {
            throw ModelStoreError.invalidURL(sourceURL)
        }

        let targetURL = resolveDestinationFileURL(destinationURL)
        let normalizedExpected = expectedSHA256?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()

        if !force && isRegularFile(at: targetURL) {
            return try verifyExistingCheckpoint(
                at: targetURL,
                normalizedExpectedSHA256: normalizedExpected,
                validateCheckpoint: validateCheckpoint
            )
        }

        let parentDir = targetURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parentDir, withIntermediateDirectories: true)

        let tempURL = parentDir.appendingPathComponent(".ben3-download-\(UUID().uuidString).tmp", isDirectory: false)
        let fd = open(tempURL.path, O_CREAT | O_EXCL | O_WRONLY, 0o644)
        guard fd >= 0 else {
            throw ModelStoreError.transferFailed(
                "Could not create temporary download file at \(tempURL.path): \(String(cString: strerror(errno)))"
            )
        }

        defer {
            _ = unlink(tempURL.path)
        }

        let fileHandle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        let transfer = try StreamingHTTPDownloader.download(
            from: sourceURL,
            into: fileHandle,
            maxByteCount: maxByteCount,
            sessionConfiguration: sessionConfiguration,
            progressHandler: progressHandler
        )

        if let expected = normalizedExpected, transfer.sha256Hex != expected {
            throw ModelStoreError.checksumMismatch(expected: expected, actual: transfer.sha256Hex)
        }
        if validateCheckpoint {
            try verifyCheckpointArchive(at: tempURL)
        }

        let publishResult: AtomicFilePublisher.PublishResult
        do {
            publishResult = try AtomicFilePublisher.publish(
                stagedURL: tempURL,
                to: targetURL,
                overwrite: force
            )
        } catch {
            throw ModelStoreError.transferFailed(
                "Could not move verified checkpoint into place at \(targetURL.path): \(error.localizedDescription)"
            )
        }

        if publishResult == .destinationAlreadyExists {
            return try verifyExistingCheckpoint(
                at: targetURL,
                normalizedExpectedSHA256: normalizedExpected,
                validateCheckpoint: validateCheckpoint
            )
        }

        return DownloadResult(
            fileURL: targetURL,
            sha256: transfer.sha256Hex,
            byteCount: transfer.bytesReceived,
            downloaded: true
        )
    }

    // MARK: - Private Helpers

    private static func verifyExistingCheckpoint(
        at targetURL: URL,
        normalizedExpectedSHA256: String?,
        validateCheckpoint: Bool
    ) throws -> DownloadResult {
        guard isRegularFile(at: targetURL) else {
            throw ModelStoreError.transferFailed("Destination already exists and is not a regular file: \(targetURL.path)")
        }
        let existingSize = try regularFileSize(at: targetURL)
        let existingHash = try sha256Hex(ofFileAt: targetURL)
        if let expected = normalizedExpectedSHA256 {
            guard existingHash == expected else {
                throw ModelStoreError.existingFileChecksumMismatch(
                    path: targetURL.path,
                    expected: expected,
                    actual: existingHash
                )
            }
        }
        if validateCheckpoint {
            try verifyCheckpointArchive(at: targetURL)
        }
        return DownloadResult(
            fileURL: targetURL,
            sha256: existingHash,
            byteCount: existingSize,
            downloaded: false
        )
    }

    private static func verifyExistingPack(
        at targetURL: URL,
        expectedPackFormat: BEN3PackFormat,
        format: BEN3ModelFormat
    ) throws -> DownloadResult {
        guard isRegularFile(at: targetURL) else {
            throw ModelStoreError.existingPackInvalid(path: targetURL.path, reason: "destination is not a regular file")
        }
        do {
            let pack = try BEN3PackFile(url: targetURL)
            guard pack.format == expectedPackFormat else {
                throw ModelStoreError.existingPackInvalid(
                    path: targetURL.path,
                    reason: "expected format '\(expectedPackFormat.rawValue)' but found '\(pack.format.rawValue)'"
                )
            }
            _ = try pack.verifyIntegrity()
            let existingSize = try regularFileSize(at: targetURL)
            return DownloadResult(
                fileURL: targetURL,
                sha256: pack.contentSHA256Hex,
                byteCount: existingSize,
                downloaded: false,
                format: format
            )
        } catch let error as ModelStoreError {
            throw error
        } catch {
            throw ModelStoreError.existingPackInvalid(path: targetURL.path, reason: "\(error)")
        }
    }

    private static func resolveOverrideURL(
        explicitPath: String?,
        environment: [String: String]
    ) throws -> URL? {
        if let rawExplicit = explicitPath?.trimmingCharacters(in: .whitespacesAndNewlines), !rawExplicit.isEmpty {
            let url = URL(fileURLWithPath: rawExplicit).standardizedFileURL
            guard isRegularFile(at: url) else {
                throw ModelStoreError.explicitCheckpointMissing(url.path)
            }
            return url
        }
        if let envURL = resolvedEnvFileURL(environment: environment) {
            guard isRegularFile(at: envURL) else {
                throw ModelStoreError.explicitCheckpointMissing(envURL.path)
            }
            return envURL
        }
        return nil
    }

    private static func resolvedEnvFileURL(environment: [String: String]) -> URL? {
        guard let rawEnv = environment[environmentVariable]?.trimmingCharacters(in: .whitespacesAndNewlines),
              !rawEnv.isEmpty else {
            return nil
        }
        return URL(fileURLWithPath: rawEnv).standardizedFileURL
    }

    private static func defaultSearchLocations(currentDirectoryURL: URL, defaultCacheURL: URL) -> [URL] {
        let local = currentDirectoryURL
            .appendingPathComponent("Models", isDirectory: true)
            .appendingPathComponent(defaultFilename, isDirectory: false)
            .standardizedFileURL
        let cache = defaultCacheURL.standardizedFileURL
        if local.path == cache.path {
            return [cache]
        }
        return [local, cache]
    }

    private static func modelSearchLocations(
        precision: BEN3Precision,
        currentDirectoryURL: URL,
        cacheDirectoryURL: URL
    ) -> [URL] {
        let filenames: [String] = (precision == .fp32)
            ? [defaultPyTorchFilename]
            : [BEN3PackFormat.fp16.defaultFilename, BEN3PackFormat.int8.defaultFilename, defaultPyTorchFilename]
        let localModelsDir = currentDirectoryURL.appendingPathComponent("Models", isDirectory: true).standardizedFileURL
        let cacheDir = cacheDirectoryURL.standardizedFileURL

        var out: [URL] = []
        var seen = Set<String>()
        for dir in [localModelsDir, cacheDir] {
            for name in filenames {
                let url = dir.appendingPathComponent(name, isDirectory: false).standardizedFileURL
                if seen.insert(url.path).inserted {
                    out.append(url)
                }
            }
        }
        return out
    }

    private static func resolveDestinationFileURL(_ url: URL, defaultFilename filename: String = defaultFilename) -> URL {
        let standardized = url.standardizedFileURL
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: standardized.path, isDirectory: &isDir), isDir.boolValue {
            return standardized.appendingPathComponent(filename, isDirectory: false)
        }
        if url.hasDirectoryPath || url.path.hasSuffix("/") {
            return standardized.appendingPathComponent(filename, isDirectory: false)
        }
        return standardized
    }

    private static func isRegularFile(at url: URL) -> Bool {
        var isDir: ObjCBool = false
        return FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) && !isDir.boolValue
    }

    private static func regularFileSize(at url: URL) throws -> Int64 {
        let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
        guard let size = (attrs[.size] as? NSNumber)?.int64Value else {
            throw ModelStoreError.transferFailed("Could not determine file size for \(url.path).")
        }
        return size
    }

    private static func verifyCheckpointArchive(at url: URL) throws {
        do {
            _ = try PyTorchCheckpoint.inspect(url: url)
        } catch {
            throw ModelStoreError.invalidCheckpointArchive("\(error)")
        }
    }
}
