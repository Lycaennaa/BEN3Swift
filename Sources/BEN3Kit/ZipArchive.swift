import Compression
import Darwin
import Foundation
import zlib

final class ZipArchive {
    struct Entry {
        let name: String
        let compressionMethod: UInt16
        let crc32: UInt32
        let dataOffset: Int
        let compressedSize: Int
        let uncompressedSize: Int

        var isStored: Bool {
            compressionMethod == 0
        }
    }

    enum ZipError: Error, CustomStringConvertible {
        case fileMissing
        case archiveTooLarge
        case openFailed(Int32)
        case mapFailed(Int32)
        case invalidArchive(String)
        case unsafeEntry(String)
        case unsupportedCompression(UInt16, String)
        case entryNotFound(String)
        case entryTooLarge(String, declaredBytes: Int64, limit: Int64)
        case decompressionFailed(String)
        case crcMismatch(entry: String, expected: UInt32, actual: UInt32)

        var description: String {
            switch self {
            case .fileMissing:
                return "Checkpoint file does not exist."
            case .archiveTooLarge:
                return "Checkpoint exceeds the 2 GiB inspection limit."
            case .openFailed(let code):
                return "Could not open checkpoint archive (errno \(code))."
            case .mapFailed(let code):
                return "Could not memory-map checkpoint archive (errno \(code))."
            case .invalidArchive(let detail):
                return "Malformed ZIP archive: \(detail)"
            case .unsafeEntry(let entry):
                return "Rejected unsafe archive entry: \(entry)"
            case .unsupportedCompression(let method, let name):
                return "Unsupported ZIP compression method \(method) for entry \(name)."
            case .entryNotFound(let name):
                return "Archive entry not found: \(name)"
            case .entryTooLarge(let name, let declaredBytes, let limit):
                return "Archive entry \(name) exceeds uncompressed size limit (\(declaredBytes) > \(limit) bytes)."
            case .decompressionFailed(let name):
                return "Failed to decompress archive entry: \(name)"
            case .crcMismatch(let entry, let expected, let actual):
                return String(
                    format: "CRC-32 mismatch for archive entry %@ (expected 0x%08x, got 0x%08x).",
                    entry, expected, actual
                )
            }
        }
    }

    static let maxArchiveBytes: Int64 = 2 * 1024 * 1024 * 1024
    static let maxArchiveUncompressedBytes: Int64 = 2 * 1024 * 1024 * 1024
    static let maxEntryUncompressedBytes: Int = 512 * 1024 * 1024
    static let maxEntryCount = 100_000

    let url: URL
    let byteCount: Int
    let mappedBaseAddress: UnsafeMutableRawPointer
    let mappedPageAlignedLength: Int
    let entries: [Entry]
    private let entriesByName: [String: Entry]
    private let prefetchGroup = DispatchGroup()

    init(url: URL) throws {
        let fileURL = url.standardizedFileURL
        guard fileURL.isFileURL else {
            throw ZipError.fileMissing
        }
        let fd = open(fileURL.path, O_RDONLY)
        guard fd >= 0 else {
            if errno == ENOENT {
                throw ZipError.fileMissing
            }
            throw ZipError.openFailed(errno)
        }
        defer { close(fd) }

        var st = stat()
        guard fstat(fd, &st) == 0 else {
            throw ZipError.openFailed(errno)
        }
        guard (st.st_mode & S_IFMT) == S_IFREG else {
            throw ZipError.fileMissing
        }
        let fileSize = st.st_size
        guard fileSize > 0, fileSize <= Self.maxArchiveBytes else {
            throw ZipError.archiveTooLarge
        }

        let size = Int(fileSize)
        let pageSize = Int(getpagesize())
        let alignedLength = ((size + pageSize - 1) / pageSize) * pageSize
        // MAP_PRIVATE + PROT_READ|PROT_WRITE never writes to disk and keeps pages
        // clean/file-backed unless modified, while remaining compatible with Metal bytesNoCopy.
        let mapped = mmap(nil, size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0)
        guard mapped != MAP_FAILED, let base = mapped else {
            throw ZipError.mapFailed(errno)
        }

        self.url = fileURL
        self.byteCount = size
        self.mappedBaseAddress = base
        self.mappedPageAlignedLength = alignedLength

        do {
            let buffer = UnsafeRawBufferPointer(start: base, count: size)
            let parsed = try Self.parseCentralDirectory(in: buffer)
            self.entries = parsed
            var lookup: [String: Entry] = [:]
            lookup.reserveCapacity(parsed.count)
            for entry in parsed {
                guard lookup[entry.name] == nil else {
                    throw ZipError.invalidArchive("duplicate archive entry \(entry.name)")
                }
                lookup[entry.name] = entry
            }
            self.entriesByName = lookup
        } catch {
            munmap(base, size)
            throw error
        }
    }

    deinit {
        prefetchGroup.wait()
        munmap(mappedBaseAddress, byteCount)
    }

    static func crc32(of buffer: UnsafeRawBufferPointer) -> UInt32 {
        guard !buffer.isEmpty, let base = buffer.baseAddress else { return 0 }
        let computed = zlib.crc32_z(0, base.assumingMemoryBound(to: Bytef.self), buffer.count)
        return UInt32(truncatingIfNeeded: computed)
    }

    static func crc32(of data: Data) -> UInt32 {
        data.withUnsafeBytes { crc32(of: $0) }
    }

    /// Warms non-resident file ranges into the OS unified buffer cache via sequential 4 MiB pread
    /// on a background thread so concurrent mmap weight loading avoids cold per-page fault contention.
    /// No-op (<0.1 ms, zero allocations) when pages are already resident in RAM.
    func beginPageCachePrefetch() {
        let pageSize = Int(getpagesize())
        let chunkSize = 4 * 1024 * 1024
        var missingOffsets: [Int] = []
        var offset = 0
        var flag: CChar = 0
        while offset < byteCount {
            if mincore(mappedBaseAddress.advanced(by: offset), pageSize, &flag) != 0 || (flag & 1) == 0 {
                missingOffsets.append(offset)
            }
            offset += chunkSize
        }
        guard !missingOffsets.isEmpty else { return }

        let path = url.path
        let totalBytes = byteCount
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
                let toRead = min(chunkSize, totalBytes - chunkOffset)
                _ = pread(fd, buf, toRead, off_t(chunkOffset))
            }
        }
    }

    func waitForPageCachePrefetch() {
        prefetchGroup.wait()
    }

    func entry(named name: String) -> Entry? {
        entriesByName[name]
    }

    /// Returns a zero-copy slice for a stored entry after verifying bounds and ZIP CRC-32.
    /// Returns `nil` for non-stored (e.g. deflated) entries.
    func rawBytes(for entry: Entry) throws -> UnsafeRawBufferPointer? {
        guard entry.isStored else {
            return nil
        }
        guard entry.compressedSize == entry.uncompressedSize,
              entry.dataOffset >= 0,
              entry.uncompressedSize >= 0,
              entry.dataOffset <= byteCount,
              entry.uncompressedSize <= byteCount - entry.dataOffset else {
            throw ZipError.invalidArchive("invalid stored bounds for \(entry.name)")
        }
        let slice = UnsafeRawBufferPointer(
            start: mappedBaseAddress.advanced(by: entry.dataOffset),
            count: entry.uncompressedSize
        )
        let actualCRC = Self.crc32(of: slice)
        guard actualCRC == entry.crc32 else {
            throw ZipError.crcMismatch(entry: entry.name, expected: entry.crc32, actual: actualCRC)
        }
        return slice
    }

    func readData(for entry: Entry, maxBytes: Int = ZipArchive.maxEntryUncompressedBytes) throws -> Data {
        let effectiveLimit = min(maxBytes, Self.maxEntryUncompressedBytes)
        guard effectiveLimit >= 0,
              entry.uncompressedSize >= 0,
              entry.uncompressedSize <= effectiveLimit else {
            throw ZipError.entryTooLarge(
                entry.name,
                declaredBytes: Int64(entry.uncompressedSize),
                limit: Int64(effectiveLimit)
            )
        }

        if entry.isStored {
            guard let slice = try rawBytes(for: entry) else {
                throw ZipError.invalidArchive("invalid stored bounds for \(entry.name)")
            }
            guard let base = slice.baseAddress, !slice.isEmpty else {
                return Data()
            }
            return Data(bytes: base, count: slice.count)
        }

        guard entry.compressionMethod == 8 else {
            throw ZipError.unsupportedCompression(entry.compressionMethod, entry.name)
        }
        guard entry.dataOffset >= 0,
              entry.compressedSize >= 0,
              entry.dataOffset <= byteCount,
              entry.compressedSize <= byteCount - entry.dataOffset else {
            throw ZipError.invalidArchive("invalid compressed bounds for \(entry.name)")
        }

        let chunkSize = entry.uncompressedSize > 64 * 1024 ? 256 * 1024 : 64 * 1024
        var scratch = [UInt8](repeating: 0, count: chunkSize)
        var output = Data()
        output.reserveCapacity(min(entry.uncompressedSize, max(4 * 1024 * 1024, chunkSize)))
        let srcPtr = mappedBaseAddress.advanced(by: entry.dataOffset).assumingMemoryBound(to: UInt8.self)

        let runningCRC: uLong = try scratch.withUnsafeMutableBufferPointer { buf in
            guard let dstBase = buf.baseAddress else {
                throw ZipError.decompressionFailed(entry.name)
            }
            var stream = compression_stream(
                dst_ptr: dstBase,
                dst_size: chunkSize,
                src_ptr: srcPtr,
                src_size: entry.compressedSize,
                state: nil
            )
            guard compression_stream_init(&stream, COMPRESSION_STREAM_DECODE, COMPRESSION_ZLIB) == COMPRESSION_STATUS_OK else {
                throw ZipError.decompressionFailed(entry.name)
            }
            defer { compression_stream_destroy(&stream) }
            stream.src_ptr = UnsafePointer(srcPtr)
            stream.src_size = entry.compressedSize

            var crcAcc: uLong = 0
            while true {
                stream.dst_ptr = dstBase
                stream.dst_size = chunkSize
                let status = compression_stream_process(&stream, Int32(COMPRESSION_STREAM_FINALIZE.rawValue))
                let produced = chunkSize - stream.dst_size

                if produced > 0 {
                    if produced > effectiveLimit - output.count {
                        throw ZipError.entryTooLarge(
                            entry.name,
                            declaredBytes: Int64(output.count) + Int64(produced),
                            limit: Int64(effectiveLimit)
                        )
                    }
                    if produced > entry.uncompressedSize - output.count {
                        throw ZipError.decompressionFailed(entry.name)
                    }
                    output.append(dstBase, count: produced)
                    crcAcc = zlib.crc32_z(crcAcc, dstBase, produced)
                }

                if status == COMPRESSION_STATUS_END {
                    break
                }
                if status != COMPRESSION_STATUS_OK {
                    throw ZipError.decompressionFailed(entry.name)
                }
                if produced == 0 && stream.src_size == 0 {
                    throw ZipError.decompressionFailed(entry.name)
                }
            }
            return crcAcc
        }

        guard output.count == entry.uncompressedSize else {
            throw ZipError.decompressionFailed(entry.name)
        }
        let actualCRC = UInt32(truncatingIfNeeded: runningCRC)
        guard actualCRC == entry.crc32 else {
            throw ZipError.crcMismatch(entry: entry.name, expected: entry.crc32, actual: actualCRC)
        }
        return output
    }

    private static func parseCentralDirectory(in buffer: UnsafeRawBufferPointer) throws -> [Entry] {
        let count = buffer.count
        guard count >= 22 else {
            throw ZipError.invalidArchive("file smaller than ZIP header")
        }

        let minEOCD = max(0, count - 65_557)
        var eocdOffset: Int?
        var pos = count - 22
        while pos >= minEOCD {
            if readUInt32LE(buffer, at: pos) == 0x06054b50 {
                let commentLength = Int(readUInt16LE(buffer, at: pos + 20))
                if count - pos - 22 == commentLength {
                    eocdOffset = pos
                    break
                }
            }
            pos -= 1
        }
        guard let eocd = eocdOffset else {
            throw ZipError.invalidArchive("missing end of central directory")
        }

        var entryCount = UInt64(readUInt16LE(buffer, at: eocd + 10))
        var cdSize = UInt64(readUInt32LE(buffer, at: eocd + 12))
        var cdOffset = UInt64(readUInt32LE(buffer, at: eocd + 16))

        // Check for Zip64 EOCD locator immediately before EOCD.
        if eocd >= 20, readUInt32LE(buffer, at: eocd - 20) == 0x07064b50 {
            let zip64EOCDOffset64 = readUInt64LE(buffer, at: eocd - 12)
            guard count >= 56,
                  zip64EOCDOffset64 <= UInt64(count - 56),
                  let zip64Offset = Int(exactly: zip64EOCDOffset64),
                  readUInt32LE(buffer, at: zip64Offset) == 0x06064b50 else {
                throw ZipError.invalidArchive("invalid Zip64 EOCD")
            }
            entryCount = readUInt64LE(buffer, at: zip64Offset + 32)
            cdSize = readUInt64LE(buffer, at: zip64Offset + 40)
            cdOffset = readUInt64LE(buffer, at: zip64Offset + 48)
        }

        guard entryCount <= UInt64(Self.maxEntryCount) else {
            throw ZipError.invalidArchive("too many archive entries")
        }
        guard let cdStart = Int(exactly: cdOffset),
              let cdLength = Int(exactly: cdSize),
              cdStart >= 0, cdLength >= 0,
              cdStart <= count, cdLength <= count - cdStart,
              entryCount <= UInt64(cdLength / 46) else {
            throw ZipError.invalidArchive("central directory out of bounds")
        }

        var entries: [Entry] = []
        entries.reserveCapacity(Int(entryCount))
        var cursor = cdStart
        let cdEnd = cdStart + cdLength
        var totalUncompressedBytes: Int64 = 0

        for _ in 0..<Int(entryCount) {
            guard cdEnd - cursor >= 46,
                  readUInt32LE(buffer, at: cursor) == 0x02014b50 else {
                throw ZipError.invalidArchive("corrupt central directory entry")
            }
            let compressionMethod = readUInt16LE(buffer, at: cursor + 10)
            let crc32 = readUInt32LE(buffer, at: cursor + 16)
            var compressedSize64 = UInt64(readUInt32LE(buffer, at: cursor + 20))
            var uncompressedSize64 = UInt64(readUInt32LE(buffer, at: cursor + 24))
            let nameLength = Int(readUInt16LE(buffer, at: cursor + 28))
            let extraLength = Int(readUInt16LE(buffer, at: cursor + 30))
            let commentLength = Int(readUInt16LE(buffer, at: cursor + 32))
            var localHeaderOffset64 = UInt64(readUInt32LE(buffer, at: cursor + 42))

            let recordSize = 46 + nameLength + extraLength + commentLength
            guard recordSize <= cdEnd - cursor else {
                throw ZipError.invalidArchive("central directory entry truncated")
            }
            let nameStart = cursor + 46
            let extraStart = nameStart + nameLength
            let nextCursor = cursor + recordSize

            let nameSlice = UnsafeRawBufferPointer(rebasing: buffer[nameStart..<(nameStart + nameLength)])
            guard let name = String(bytes: nameSlice, encoding: .utf8) else {
                throw ZipError.invalidArchive("invalid UTF-8 entry name")
            }
            let components = name.split(separator: "/", omittingEmptySubsequences: false)
            guard !name.hasPrefix("/"), !name.hasPrefix("-"), !components.contains("..") else {
                throw ZipError.unsafeEntry(name)
            }

            if compressedSize64 == 0xFFFF_FFFF || uncompressedSize64 == 0xFFFF_FFFF || localHeaderOffset64 == 0xFFFF_FFFF {
                try parseZip64Extra(
                    buffer: buffer,
                    extraStart: extraStart,
                    extraLength: extraLength,
                    uncompressedSize: &uncompressedSize64,
                    compressedSize: &compressedSize64,
                    localHeaderOffset: &localHeaderOffset64
                )
            }

            guard uncompressedSize64 <= UInt64(Self.maxEntryUncompressedBytes) else {
                let clamped = uncompressedSize64 > UInt64(Int64.max) ? Int64.max : Int64(uncompressedSize64)
                throw ZipError.entryTooLarge(name, declaredBytes: clamped, limit: Int64(Self.maxEntryUncompressedBytes))
            }
            guard count >= 30,
                  localHeaderOffset64 <= UInt64(count - 30),
                  compressedSize64 <= UInt64(count),
                  let localOffset = Int(exactly: localHeaderOffset64),
                  let compressedSize = Int(exactly: compressedSize64),
                  let uncompressedSize = Int(exactly: uncompressedSize64),
                  readUInt32LE(buffer, at: localOffset) == 0x04034b50 else {
                throw ZipError.invalidArchive("invalid local file header for \(name)")
            }

            let localNameLength = Int(readUInt16LE(buffer, at: localOffset + 26))
            let localExtraLength = Int(readUInt16LE(buffer, at: localOffset + 28))
            let localHeaderLength = 30 + localNameLength + localExtraLength
            guard localHeaderLength <= count - localOffset else {
                throw ZipError.invalidArchive("entry payload out of bounds for \(name)")
            }
            let dataOffset = localOffset + localHeaderLength
            guard compressedSize <= count - dataOffset else {
                throw ZipError.invalidArchive("entry payload out of bounds for \(name)")
            }
            if compressionMethod == 0 && compressedSize != uncompressedSize {
                throw ZipError.invalidArchive("stored entry size mismatch for \(name)")
            }

            let (nextTotal, totalOverflow) = totalUncompressedBytes.addingReportingOverflow(Int64(uncompressedSize))
            guard !totalOverflow, nextTotal <= Self.maxArchiveUncompressedBytes else {
                throw ZipError.entryTooLarge(
                    name,
                    declaredBytes: totalOverflow ? Int64.max : nextTotal,
                    limit: Self.maxArchiveUncompressedBytes
                )
            }
            totalUncompressedBytes = nextTotal

            entries.append(Entry(
                name: name,
                compressionMethod: compressionMethod,
                crc32: crc32,
                dataOffset: dataOffset,
                compressedSize: compressedSize,
                uncompressedSize: uncompressedSize
            ))
            cursor = nextCursor
        }
        return entries
    }

    private static func parseZip64Extra(
        buffer: UnsafeRawBufferPointer,
        extraStart: Int,
        extraLength: Int,
        uncompressedSize: inout UInt64,
        compressedSize: inout UInt64,
        localHeaderOffset: inout UInt64
    ) throws {
        var pos = extraStart
        let end = extraStart + extraLength
        while end - pos >= 4 {
            let headerID = readUInt16LE(buffer, at: pos)
            let dataSize = Int(readUInt16LE(buffer, at: pos + 2))
            pos += 4
            guard dataSize <= end - pos else {
                throw ZipError.invalidArchive("truncated extra field")
            }
            if headerID == 0x0001 {
                var fieldPos = pos
                let fieldEnd = pos + dataSize
                if uncompressedSize == 0xFFFF_FFFF {
                    guard fieldEnd - fieldPos >= 8 else { throw ZipError.invalidArchive("truncated Zip64 uncompressed size") }
                    uncompressedSize = readUInt64LE(buffer, at: fieldPos)
                    fieldPos += 8
                }
                if compressedSize == 0xFFFF_FFFF {
                    guard fieldEnd - fieldPos >= 8 else { throw ZipError.invalidArchive("truncated Zip64 compressed size") }
                    compressedSize = readUInt64LE(buffer, at: fieldPos)
                    fieldPos += 8
                }
                if localHeaderOffset == 0xFFFF_FFFF {
                    guard fieldEnd - fieldPos >= 8 else { throw ZipError.invalidArchive("truncated Zip64 local offset") }
                    localHeaderOffset = readUInt64LE(buffer, at: fieldPos)
                    fieldPos += 8
                }
                return
            }
            pos += dataSize
        }
        throw ZipError.invalidArchive("missing Zip64 extra field")
    }

    private static func readUInt16LE(_ buffer: UnsafeRawBufferPointer, at offset: Int) -> UInt16 {
        UInt16(buffer[offset]) | (UInt16(buffer[offset + 1]) << 8)
    }

    private static func readUInt32LE(_ buffer: UnsafeRawBufferPointer, at offset: Int) -> UInt32 {
        UInt32(buffer[offset])
            | (UInt32(buffer[offset + 1]) << 8)
            | (UInt32(buffer[offset + 2]) << 16)
            | (UInt32(buffer[offset + 3]) << 24)
    }

    private static func readUInt64LE(_ buffer: UnsafeRawBufferPointer, at offset: Int) -> UInt64 {
        let low = UInt64(readUInt32LE(buffer, at: offset))
        let high = UInt64(readUInt32LE(buffer, at: offset + 4))
        return low | (high << 32)
    }
}
