import Foundation

enum CheckpointPayloadError: Error, CustomStringConvertible {
    case archiveCommandFailed(String)
    case missingPickle
    case unsafeArchiveEntry(String)
    case invalidStorageKey(String)
    case unsupportedByteOrder(String)
    case nonContiguousTensor(String)
    case invalidTensorData(String)

    var description: String {
        switch self {
        case .archiveCommandFailed(let message):
            return "Could not read checkpoint payload: \(message)"
        case .missingPickle:
            return "Checkpoint archive has no data.pkl entry."
        case .unsafeArchiveEntry(let name):
            return "Rejected unsafe checkpoint entry: \(name)"
        case .invalidStorageKey(let name):
            return "Invalid PyTorch storage key: \(name)"
        case .unsupportedByteOrder(let value):
            return "Checkpoint byte order \(value) is not supported on this Mac."
        case .nonContiguousTensor(let name):
            return "Tensor \(name) is strided; this loader currently requires contiguous weights."
        case .invalidTensorData(let name):
            return "Tensor payload does not match its metadata: \(name)"
        }
    }
}

final class CheckpointPayloadLoader {
    let archive: ZipArchive
    private let storageDirectory: String

    convenience init(url: URL) throws {
        let archive = try ZipArchive(url: url)
        try self.init(archive: archive)
    }

    init(archive: ZipArchive) throws {
        guard let pickleEntry = archive.entries.first(where: { $0.name == "data.pkl" || $0.name.hasSuffix("/data.pkl") }) else {
            throw CheckpointPayloadError.missingPickle
        }
        let parent = pickleEntry.name.split(separator: "/").dropLast().joined(separator: "/")
        let byteOrderEntryName = parent.isEmpty ? "byteorder" : "\(parent)/byteorder"
        if let byteOrderEntry = archive.entry(named: byteOrderEntryName) {
            let valueData = try archive.readData(for: byteOrderEntry, maxBytes: 64)
            guard let byteOrder = String(data: valueData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines),
                  byteOrder == "little" else {
                throw CheckpointPayloadError.unsupportedByteOrder(
                    String(data: valueData, encoding: .utf8) ?? "unknown"
                )
            }
        }
        self.archive = archive
        self.storageDirectory = parent.isEmpty ? "data" : "\(parent)/data"
    }

    func validatedLocation(for tensor: CheckpointTensor) throws -> (entry: ZipArchive.Entry, startByte: Int, byteCount: Int) {
        guard !tensor.storageKey.isEmpty,
              tensor.storageKey.utf8.allSatisfy({ $0 >= 48 && $0 <= 57 }) else {
            throw CheckpointPayloadError.invalidStorageKey(tensor.storageKey)
        }
        guard tensor.isContiguous else {
            throw CheckpointPayloadError.nonContiguousTensor(tensor.name)
        }
        guard let elementCount = tensor.elementCount else {
            throw CheckpointPayloadError.invalidTensorData(tensor.name)
        }
        let (storageByteCount, storageOverflow) = tensor.storageElementCount.multipliedReportingOverflow(by: tensor.dtype.byteWidth)
        let (tensorByteCount, tensorOverflow) = elementCount.multipliedReportingOverflow(by: tensor.dtype.byteWidth)
        let (startByte, offsetOverflow) = tensor.storageOffset.multipliedReportingOverflow(by: tensor.dtype.byteWidth)
        let (endByte, endOverflow) = startByte.addingReportingOverflow(tensorByteCount)
        guard !storageOverflow, !tensorOverflow, !offsetOverflow, !endOverflow,
              startByte >= 0, endByte <= storageByteCount else {
            throw CheckpointPayloadError.invalidTensorData(tensor.name)
        }

        let entryName = "\(storageDirectory)/\(tensor.storageKey)"
        guard let entry = archive.entry(named: entryName),
              entry.uncompressedSize == storageByteCount else {
            throw CheckpointPayloadError.invalidTensorData(tensor.name)
        }
        return (entry, startByte, tensorByteCount)
    }

    func mappedByteRange(for tensor: CheckpointTensor) throws -> (offset: Int, byteCount: Int)? {
        let (entry, startByte, byteCount) = try validatedLocation(for: tensor)
        guard let raw = try archive.rawBytes(for: entry),
              startByte <= raw.count,
              byteCount <= raw.count - startByte else {
            return nil
        }
        return (entry.dataOffset + startByte, byteCount)
    }

    func withTensorBytes<R>(for tensor: CheckpointTensor, _ body: (UnsafeRawBufferPointer) throws -> R) throws -> R {
        let (entry, startByte, byteCount) = try validatedLocation(for: tensor)
        if let raw = try archive.rawBytes(for: entry) {
            guard startByte <= raw.count, byteCount <= raw.count - startByte else {
                throw CheckpointPayloadError.invalidTensorData(tensor.name)
            }
            let slice = UnsafeRawBufferPointer(rebasing: raw[startByte..<(startByte + byteCount)])
            return try body(slice)
        }
        let decompressed = try archive.readData(for: entry, maxBytes: ZipArchive.maxEntryUncompressedBytes)
        guard startByte <= decompressed.count, byteCount <= decompressed.count - startByte else {
            throw CheckpointPayloadError.invalidTensorData(tensor.name)
        }
        return try decompressed.withUnsafeBytes { raw in
            let slice = UnsafeRawBufferPointer(rebasing: raw[startByte..<(startByte + byteCount)])
            return try body(slice)
        }
    }

    func data(for tensor: CheckpointTensor) throws -> Data {
        try withTensorBytes(for: tensor) { slice in
            guard let base = slice.baseAddress, !slice.isEmpty else {
                return Data()
            }
            return Data(bytes: base, count: slice.count)
        }
    }

    func validatedByteCount(for tensor: CheckpointTensor) throws -> Int {
        try withTensorBytes(for: tensor) { slice in
            slice.count
        }
    }
}
