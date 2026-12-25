import CryptoKit
import Darwin
import Foundation
import Metal

/// On-disk weight packing format for native `.ben3` model files.
public enum BEN3PackFormat: String, Sendable, CaseIterable {
    /// Pre-packed FP16 weights (~230 MB, ~50% smaller than ben3.pth, bit-identical to runtime FP16).
    case fp16
    /// Group-64 symmetric INT8 weights with FP16 sensitive heads (~124 MB, ~73% smaller than ben3.pth).
    case int8

    public var defaultFilename: String {
        switch self {
        case .fp16: return "ben3-fp16.ben3"
        case .int8: return "ben3-int8.ben3"
        }
    }

    var formatCode: UInt32 {
        switch self {
        case .fp16: return 1
        case .int8: return 2
        }
    }

    init?(formatCode: UInt32) {
        switch formatCode {
        case 1: self = .fp16
        case 2: self = .int8
        default: return nil
        }
    }
}

/// Download/storage format option for `download-model` and `BEN3ModelStore`.
public enum BEN3ModelFormat: String, Sendable, CaseIterable {
    /// Download `ben3.pth`, repack to `ben3-fp16.ben3` (~230 MB), and delete the temporary `.pth`.
    case fp16
    /// Download `ben3.pth`, repack to `ben3-int8.ben3` (~124 MB), and delete the temporary `.pth`.
    case int8
    /// Keep the original uncompressed FP32 PyTorch checkpoint `ben3.pth` (464.5 MB).
    case pth

    public var defaultFilename: String {
        switch self {
        case .fp16: return BEN3PackFormat.fp16.defaultFilename
        case .int8: return BEN3PackFormat.int8.defaultFilename
        case .pth: return BEN3ModelStore.defaultPyTorchFilename
        }
    }

    public var packFormat: BEN3PackFormat? {
        switch self {
        case .fp16: return .fp16
        case .int8: return .int8
        case .pth: return nil
        }
    }
}

/// Summary returned after repacking a PyTorch `.pth` checkpoint into a native `.ben3` pack file.
public struct BEN3RepackResult: Sendable {
    public let sourceURL: URL
    public let outputURL: URL
    public let format: BEN3PackFormat
    public let sourceByteCount: Int64
    public let packedByteCount: Int64
    public let tensorCount: Int
    public let contentSHA256: String
}

/// Zero-copy memory-mapped reader, TOC parser, and integrity verifier for native `.ben3` weight packs.
///
/// Binary layout (`BEN3PACK` v1, little-endian):
/// - `[0..<112]`: Fixed header (`magic[8]`, `version:u32`, `formatCode:u32`, `tensorCount:u32`,
///   `flags:u32`, `tocOffset:u64`, `tocByteLength:u64`, `contentSHA256[32]`, `sourceSHA256[32]`, `totalFileSize:u64`).
/// - `[112..<tocOffset]`: 64-byte aligned tensor payloads (and 64-byte aligned FP32 group-64 scales for INT8).
/// - `[tocOffset..<totalFileSize]`: Binary table of contents describing each tensor.
/// `contentSHA256` covers `[112..<totalFileSize]` (all tensor payloads + TOC).
final class BEN3PackFile {
    static let magicBytes: [UInt8] = Array("BEN3PACK".utf8)
    static let headerByteCount = 112
    static let formatVersion: UInt32 = 1
    static let tensorAlignment = 64
    /// Group size for block-wise symmetric INT8 quantization (1 FP32 scale per 64 weights).
    static let int8GroupSize = 64

    static func int8GroupsPerRow(innerCount: Int) -> Int {
        guard innerCount > 0 else { return 0 }
        return (innerCount - 1) / int8GroupSize + 1
    }

    private static let maxFileSize: Int64 = 2 * 1024 * 1024 * 1024
    private static let maxTensorCount = 4096
    private static let maxTOCBytes = 4 * 1024 * 1024

    enum TensorEncoding: UInt8, Sendable {
        case float32 = 0
        case float16 = 1
        case int8PerChannel = 2

        var label: String {
            switch self {
            case .float32: return "float32"
            case .float16: return "float16"
            case .int8PerChannel: return "int8"
            }
        }
    }

    enum TensorLayout: UInt8, Sendable {
        case native = 0
        case dptOHWI = 1
    }

    struct TensorEntry: Sendable {
        let name: String
        let encoding: TensorEncoding
        let layout: TensorLayout
        let shape: [Int]
        let elementCount: Int
        let dataOffset: Int
        let dataByteLength: Int
        let scaleOffset: Int
        let scaleByteLength: Int
    }

    enum PackError: Error, CustomStringConvertible {
        case fileMissing(String)
        case invalidHeader(String)
        case unsupportedVersion(UInt32)
        case unsupportedFormat(UInt32)
        case truncatedOrCorrupt(String)
        case integrityMismatch(expected: String, actual: String)
        case destinationAlreadyExists(String)
        case packFailed(String)

        var description: String {
            switch self {
            case .fileMissing(let path):
                return "Packed model file not found: \(path)"
            case .invalidHeader(let detail):
                return "Invalid .ben3 pack header: \(detail)"
            case .unsupportedVersion(let v):
                return "Unsupported .ben3 pack version \(v)."
            case .unsupportedFormat(let code):
                return "Unsupported .ben3 pack format code \(code)."
            case .truncatedOrCorrupt(let detail):
                return "Corrupt or truncated .ben3 pack file: \(detail)"
            case .integrityMismatch(let expected, let actual):
                return "Packed .ben3 file failed SHA-256 verification (expected \(expected), got \(actual))."
            case .destinationAlreadyExists(let path):
                return "Output file already exists at \(path). Pass --force to overwrite."
            case .packFailed(let detail):
                return "Failed to repack checkpoint: \(detail)"
            }
        }
    }

    let url: URL
    let format: BEN3PackFormat
    let contentSHA256Hex: String
    let sourceSHA256Hex: String?
    let entries: [TensorEntry]
    let entriesByName: [String: TensorEntry]

    private let mappedPtr: UnsafeRawPointer
    private let mappedLength: Int
    private let mappedPageAlignedLength: Int
    private let prefetchGroup = DispatchGroup()
    private let metalBufferLock = NSLock()
    private var cachedMetalBuffer: (registryID: UInt64, buffer: MTLBuffer)?

    static func isPackFile(url: URL) -> Bool {
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        var buf = [UInt8](repeating: 0, count: 8)
        let n = read(fd, &buf, 8)
        return n == 8 && buf == magicBytes
    }

    init(url: URL) throws {
        let standardized = url.standardizedFileURL
        let fd = open(standardized.path, O_RDONLY)
        guard fd >= 0 else {
            throw PackError.fileMissing(standardized.path)
        }
        defer { close(fd) }

        var st = stat()
        guard fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw PackError.fileMissing(standardized.path)
        }
        let fileSize = Int64(st.st_size)
        guard fileSize >= Int64(Self.headerByteCount), fileSize <= Self.maxFileSize else {
            throw PackError.invalidHeader("unexpected file size \(fileSize)")
        }

        let length = Int(fileSize)
        let pageSize = Int(getpagesize())
        let mappedPageAlignedLength = ((length + pageSize - 1) / pageSize) * pageSize
        // PROT_READ|PROT_WRITE + MAP_PRIVATE never modifies the file-backed pages
        // (so they stay clean & evictable), but lets Metal create a zero-copy
        // bytesNoCopy buffer over the mapping.
        let raw = mmap(nil, length, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0)
        guard raw != MAP_FAILED, let ptr = raw else {
            throw PackError.truncatedOrCorrupt("mmap failed: \(String(cString: strerror(errno)))")
        }

        var succeeded = false
        defer {
            if !succeeded {
                munmap(ptr, length)
            }
        }

        let bytes = UnsafeRawBufferPointer(start: ptr, count: length)
        for i in 0..<8 {
            guard bytes[i] == Self.magicBytes[i] else {
                throw PackError.invalidHeader("bad magic bytes")
            }
        }

        let version = Self.readLE32(bytes, at: 8)
        guard version == Self.formatVersion else {
            throw PackError.unsupportedVersion(version)
        }
        let formatCode = Self.readLE32(bytes, at: 12)
        guard let format = BEN3PackFormat(formatCode: formatCode) else {
            throw PackError.unsupportedFormat(formatCode)
        }
        let tensorCount = Int(Self.readLE32(bytes, at: 16))
        guard tensorCount > 0, tensorCount <= Self.maxTensorCount else {
            throw PackError.invalidHeader("invalid tensor count \(tensorCount)")
        }
        let tocOffset64 = Self.readLE64(bytes, at: 24)
        let tocLen64 = Self.readLE64(bytes, at: 32)
        let totalSize64 = Self.readLE64(bytes, at: 104)

        guard totalSize64 == UInt64(length) else {
            throw PackError.truncatedOrCorrupt("header file size \(totalSize64) != actual size \(length)")
        }
        guard tocOffset64 >= UInt64(Self.headerByteCount),
              tocLen64 <= UInt64(Self.maxTOCBytes),
              tocOffset64 <= UInt64(length),
              tocLen64 <= UInt64(length) - tocOffset64,
              tocOffset64 + tocLen64 == UInt64(length) else {
            throw PackError.truncatedOrCorrupt("TOC range out of bounds")
        }

        let contentDigestHex = (40..<72).map { String(format: "%02x", bytes[$0]) }.joined()
        let sourceDigestBytes = (72..<104).map { bytes[$0] }
        let sourceDigestHex: String? = sourceDigestBytes.allSatisfy({ $0 == 0 })
            ? nil
            : sourceDigestBytes.map { String(format: "%02x", $0) }.joined()

        let parsedEntries = try Self.parseTOC(
            bytes: bytes,
            tocOffset: Int(tocOffset64),
            tocLength: Int(tocLen64),
            expectedCount: tensorCount
        )
        var lookup: [String: TensorEntry] = [:]
        lookup.reserveCapacity(parsedEntries.count)
        for entry in parsedEntries {
            guard lookup[entry.name] == nil else {
                throw PackError.truncatedOrCorrupt("duplicate tensor entry \(entry.name)")
            }
            lookup[entry.name] = entry
        }

        self.url = standardized
        self.format = format
        self.contentSHA256Hex = contentDigestHex
        self.sourceSHA256Hex = sourceDigestHex
        self.entries = parsedEntries
        self.entriesByName = lookup
        self.mappedPtr = UnsafeRawPointer(ptr)
        self.mappedLength = length
        self.mappedPageAlignedLength = mappedPageAlignedLength
        succeeded = true
    }

    deinit {
        metalBufferLock.lock()
        cachedMetalBuffer = nil
        metalBufferLock.unlock()
        munmap(UnsafeMutableRawPointer(mutating: mappedPtr), mappedLength)
    }

    /// Zero-copy Metal view of the whole pack file. The buffer borrows the mmap
    /// lifetime (deallocator: nil), so callers must not retain it past the pack.
    /// Cached per device; returns nil if the device rejects bytesNoCopy.
    func metalBuffer(for device: MTLDevice) -> MTLBuffer? {
        metalBufferLock.lock()
        if let cached = cachedMetalBuffer, cached.registryID == device.registryID {
            metalBufferLock.unlock()
            return cached.buffer
        }
        metalBufferLock.unlock()
        guard let buffer = device.makeBuffer(
            bytesNoCopy: UnsafeMutableRawPointer(mutating: mappedPtr),
            length: mappedPageAlignedLength,
            options: .storageModeShared,
            deallocator: nil
        ) else { return nil }
        metalBufferLock.lock()
        cachedMetalBuffer = (device.registryID, buffer)
        metalBufferLock.unlock()
        return buffer
    }

    func beginPageCachePrefetch() {
        let ptr = mappedPtr
        let len = mappedLength
        let pageSize = Int(getpagesize())
        let chunkSize = 4 * 1024 * 1024
        var missingOffsets: [Int] = []
        var offset = 0
        var flag: CChar = 0
        while offset < len {
            if mincore(ptr.advanced(by: offset), pageSize, &flag) != 0 || (flag & 1) == 0 {
                missingOffsets.append(offset)
            }
            offset += chunkSize
        }
        guard !missingOffsets.isEmpty else { return }
        let path = url.path
        let group = prefetchGroup
        group.enter()
        DispatchQueue.global(qos: .userInitiated).async {
            defer { group.leave() }
            let fd = open(path, O_RDONLY)
            guard fd >= 0 else { return }
            defer { close(fd) }
            let buf = UnsafeMutableRawPointer.allocate(byteCount: chunkSize, alignment: 64)
            defer { buf.deallocate() }
            for chunkOffset in missingOffsets {
                let toRead = min(chunkSize, len - chunkOffset)
                _ = pread(fd, buf, toRead, off_t(chunkOffset))
            }
        }
    }

    func waitForPageCachePrefetch() {
        prefetchGroup.wait()
    }

    func rawSlice(offset: Int, length: Int) -> UnsafeRawBufferPointer {
        precondition(offset >= Self.headerByteCount && length >= 0 && offset <= mappedLength && length <= mappedLength - offset)
        return UnsafeRawBufferPointer(start: mappedPtr.advanced(by: offset), count: length)
    }

    func verifyIntegrity() throws -> (tensorCount: Int, totalPayloadBytes: Int64) {
        var hasher = SHA256()
        let chunkSize = 4 * 1024 * 1024
        var cursor = Self.headerByteCount
        while cursor < mappedLength {
            let count = min(chunkSize, mappedLength - cursor)
            hasher.update(bufferPointer: UnsafeRawBufferPointer(start: mappedPtr.advanced(by: cursor), count: count))
            cursor += count
        }
        let actualHex = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        guard actualHex == contentSHA256Hex else {
            throw PackError.integrityMismatch(expected: contentSHA256Hex, actual: actualHex)
        }
        var payloadTotal: Int64 = 0
        for entry in entries {
            let (entryBytes, entryOverflow) = Int64(entry.dataByteLength).addingReportingOverflow(Int64(entry.scaleByteLength))
            let (nextTotal, totalOverflow) = payloadTotal.addingReportingOverflow(entryBytes)
            guard !entryOverflow, !totalOverflow else {
                throw PackError.truncatedOrCorrupt("aggregate payload size overflow")
            }
            payloadTotal = nextTotal
        }
        return (entries.count, payloadTotal)
    }

    // MARK: - TOC Parsing & Binary Helpers

    private static func parseTOC(
        bytes: UnsafeRawBufferPointer,
        tocOffset: Int,
        tocLength: Int,
        expectedCount: Int
    ) throws -> [TensorEntry] {
        var cursor = tocOffset
        let end = tocOffset + tocLength
        var entries: [TensorEntry] = []
        entries.reserveCapacity(min(expectedCount, tocLength / 40))

        for _ in 0..<expectedCount {
            guard end - cursor >= 2 else {
                throw PackError.truncatedOrCorrupt("unexpected EOF in TOC name length")
            }
            let nameLen = Int(readLE16(bytes, at: cursor))
            cursor += 2
            guard nameLen > 0, end - cursor >= nameLen + 4 else {
                throw PackError.truncatedOrCorrupt("unexpected EOF in TOC entry header")
            }
            let nameData = Data(bytes[cursor..<(cursor + nameLen)])
            guard let name = String(data: nameData, encoding: .utf8) else {
                throw PackError.truncatedOrCorrupt("invalid UTF-8 tensor name")
            }
            cursor += nameLen

            guard let encoding = TensorEncoding(rawValue: bytes[cursor]),
                  let layout = TensorLayout(rawValue: bytes[cursor + 1]) else {
                throw PackError.truncatedOrCorrupt("unknown tensor encoding/layout for \(name)")
            }
            let rank = Int(bytes[cursor + 2])
            cursor += 4

            guard rank >= 1, rank <= 8, end - cursor >= rank * 4 + 32 else {
                throw PackError.truncatedOrCorrupt("invalid rank/bounds for \(name)")
            }
            var shape: [Int] = []
            shape.reserveCapacity(rank)
            for _ in 0..<rank {
                let d = Int(readLE32(bytes, at: cursor))
                guard d > 0 else {
                    throw PackError.truncatedOrCorrupt("non-positive shape dimension in \(name)")
                }
                shape.append(d)
                cursor += 4
            }

            let dataOffset64 = readLE64(bytes, at: cursor)
            let dataLen64 = readLE64(bytes, at: cursor + 8)
            let scaleOffset64 = readLE64(bytes, at: cursor + 16)
            let scaleLen64 = readLE64(bytes, at: cursor + 24)
            cursor += 32

            let elemCount = try MetalRuntime.validatedElementCount(shape: shape)
            let byteWidth: Int
            switch encoding {
            case .float32: byteWidth = MemoryLayout<Float>.size
            case .float16: byteWidth = BEN3Half.byteCount
            case .int8PerChannel: byteWidth = 1
            }
            let (expectedDataBytes, dataByteOverflow) = elemCount.multipliedReportingOverflow(by: byteWidth)
            guard !dataByteOverflow else {
                throw PackError.truncatedOrCorrupt("tensor byte size overflow for \(name)")
            }

            guard dataLen64 == UInt64(expectedDataBytes),
                  dataOffset64 >= UInt64(Self.headerByteCount),
                  dataOffset64 % UInt64(Self.tensorAlignment) == 0,
                  dataOffset64 <= UInt64(tocOffset),
                  dataLen64 <= UInt64(tocOffset) - dataOffset64 else {
                throw PackError.truncatedOrCorrupt("data payload bounds/alignment invalid for \(name)")
            }

            if encoding == .int8PerChannel {
                let inner = elemCount / shape[0]
                let groupsPerRow = int8GroupsPerRow(innerCount: inner)
                let (scaleCount, scaleCountOverflow) = shape[0].multipliedReportingOverflow(by: groupsPerRow)
                let (expectedScaleBytes, scaleByteOverflow) = scaleCount.multipliedReportingOverflow(by: MemoryLayout<Float>.size)
                guard !scaleCountOverflow, !scaleByteOverflow,
                      scaleLen64 == UInt64(expectedScaleBytes),
                      scaleOffset64 >= UInt64(Self.headerByteCount),
                      scaleOffset64 % 4 == 0,
                      scaleOffset64 <= UInt64(tocOffset),
                      scaleLen64 <= UInt64(tocOffset) - scaleOffset64 else {
                    throw PackError.truncatedOrCorrupt("INT8 scale bounds/alignment invalid for \(name)")
                }
            } else {
                guard scaleLen64 == 0 else {
                    throw PackError.truncatedOrCorrupt("unexpected scale data on non-INT8 tensor \(name)")
                }
            }

            entries.append(TensorEntry(
                name: name,
                encoding: encoding,
                layout: layout,
                shape: shape,
                elementCount: elemCount,
                dataOffset: Int(dataOffset64),
                dataByteLength: Int(dataLen64),
                scaleOffset: Int(scaleOffset64),
                scaleByteLength: Int(scaleLen64)
            ))
        }

        guard cursor == end else {
            throw PackError.truncatedOrCorrupt("trailing garbage after TOC")
        }
        return entries
    }

    static func appendLE16(_ value: UInt16, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    static func appendLE32(_ value: UInt32, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    static func appendLE64(_ value: UInt64, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private static func readLE16(_ bytes: UnsafeRawBufferPointer, at offset: Int) -> UInt16 {
        UInt16(bytes[offset]) | (UInt16(bytes[offset + 1]) << 8)
    }

    private static func readLE32(_ bytes: UnsafeRawBufferPointer, at offset: Int) -> UInt32 {
        UInt32(bytes[offset])
            | (UInt32(bytes[offset + 1]) << 8)
            | (UInt32(bytes[offset + 2]) << 16)
            | (UInt32(bytes[offset + 3]) << 24)
    }

    private static func readLE64(_ bytes: UnsafeRawBufferPointer, at offset: Int) -> UInt64 {
        UInt64(readLE32(bytes, at: offset)) | (UInt64(readLE32(bytes, at: offset + 4)) << 32)
    }
}
