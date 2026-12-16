import Foundation

enum CheckpointError: Error, CustomStringConvertible {
    case fileMissing
    case checkpointTooLarge
    case unzipUnavailable
    case archiveCommandFailed(String)
    case archiveHasNoPickle
    case unsafeArchiveEntry(String)
    case pickleTooLarge
    case malformedPickle(String)
    case unsupportedPickleOpcode(UInt8, Int)
    case unsupportedStorage(String)
    case invalidTensor(String)

    var description: String {
        switch self {
        case .fileMissing:
            return "Checkpoint file does not exist."
        case .checkpointTooLarge:
            return "Checkpoint exceeds the 2 GiB inspection limit."
        case .unzipUnavailable:
            return "The macOS unzip utility is unavailable."
        case .archiveCommandFailed(let message):
            return "Could not inspect PyTorch archive: \(message)"
        case .archiveHasNoPickle:
            return "Archive contains no data.pkl state dictionary."
        case .unsafeArchiveEntry(let entry):
            return "Rejected unsafe archive entry: \(entry)"
        case .pickleTooLarge:
            return "Checkpoint metadata exceeds the 32 MiB inspection limit."
        case .malformedPickle(let message):
            return "Malformed PyTorch checkpoint metadata: \(message)"
        case .unsupportedPickleOpcode(let opcode, let offset):
            return String(format: "Unsupported pickle opcode 0x%02x at byte %d.", opcode, offset)
        case .unsupportedStorage(let name):
            return "Unsupported PyTorch tensor storage type: \(name)"
        case .invalidTensor(let name):
            return "Invalid tensor descriptor for \(name)."
        }
    }
}

enum TensorDType: String, Equatable, Sendable {
    case float64
    case float32
    case float16
    case bfloat16
    case int64
    case int32
    case int16
    case int8
    case uint8
    case bool

    var byteWidth: Int {
        switch self {
        case .float64, .int64: return 8
        case .float32, .int32: return 4
        case .float16, .bfloat16, .int16: return 2
        case .int8, .uint8, .bool: return 1
        }
    }

    init(storageName: String) throws {
        switch storageName {
        case "DoubleStorage": self = .float64
        case "FloatStorage": self = .float32
        case "HalfStorage": self = .float16
        case "BFloat16Storage": self = .bfloat16
        case "LongStorage": self = .int64
        case "IntStorage": self = .int32
        case "ShortStorage": self = .int16
        case "CharStorage": self = .int8
        case "ByteStorage": self = .uint8
        case "BoolStorage": self = .bool
        default: throw CheckpointError.unsupportedStorage(storageName)
        }
    }
}

struct CheckpointTensor: Equatable, Sendable {
    let name: String
    let storageKey: String
    let dtype: TensorDType
    let storageElementCount: Int
    let storageOffset: Int
    let shape: [Int]
    let strides: [Int]

    var elementCount: Int? {
        shape.reduce(1) { partial, dimension in
            let (next, overflow) = partial.multipliedReportingOverflow(by: dimension)
            return overflow ? 0 : next
        }.nonZero
    }

    var isContiguous: Bool {
        var expectedStride = 1
        for axis in shape.indices.reversed() {
            if strides[axis] != expectedStride { return false }
            let (next, overflow) = expectedStride.multipliedReportingOverflow(by: shape[axis])
            if overflow { return false }
            expectedStride = next
        }
        return true
    }
}

private extension Int {
    var nonZero: Int? { self == 0 ? nil : self }
}

struct PyTorchCheckpoint {
    let tensors: [CheckpointTensor]

    static func inspect(url: URL) throws -> PyTorchCheckpoint {
        let archive = try ZipArchive(url: url)
        return try inspect(archive: archive)
    }

    static func inspect(archive: ZipArchive) throws -> PyTorchCheckpoint {
        guard let pickleEntry = archive.entries.first(where: { $0.name == "data.pkl" || $0.name.hasSuffix("/data.pkl") }) else {
            throw CheckpointError.archiveHasNoPickle
        }
        let maxPickleBytes = 32 * 1024 * 1024
        guard pickleEntry.uncompressedSize <= maxPickleBytes else {
            throw CheckpointError.pickleTooLarge
        }
        let pickleData = try archive.readData(for: pickleEntry, maxBytes: maxPickleBytes)
        guard pickleData.count <= maxPickleBytes else {
            throw CheckpointError.pickleTooLarge
        }

        var reader = PickleStateDictionaryReader(data: pickleData)
        let state = try reader.decode()
        return try state.enumeratedTensors()
    }
}

private struct StorageReference {
    let key: String
    let dtype: TensorDType
    let elementCount: Int
}

private struct TensorReference {
    let storage: StorageReference
    let offset: Int
    let shape: [Int]
    let strides: [Int]
}

private indirect enum PickleValue {
    case mark
    case none
    case boolean(Bool)
    case integer(Int64)
    case string(String)
    case global(String, String)
    case tuple([PickleValue])
    case list([PickleValue])
    case dictionary([(PickleValue, PickleValue)])
    case storage(StorageReference)
    case tensor(TensorReference)
    case opaque(String, [PickleValue])
}

private struct PickleStateDictionaryReader {
    private let bytes: [UInt8]
    private var cursor = 0
    private var stack: [PickleValue] = []
    private var memo: [Int: PickleValue] = [:]
    private var nextMemoIndex = 0
    private var opcodeCount = 0

    init(data: Data) {
        bytes = Array(data)
    }

    mutating func decode() throws -> PickleValue {
        while cursor < bytes.count {
            opcodeCount += 1
            guard opcodeCount <= 10_000_000 else {
                throw CheckpointError.malformedPickle("opcode limit exceeded")
            }
            let opcodeOffset = cursor
            let opcode = try readByte()
            switch opcode {
            case 0x80: // PROTO
                _ = try readByte()
            case 0x95: // FRAME
                _ = try readUInt64LE()
            case 0x2e: // STOP
                guard let value = stack.last else {
                    throw CheckpointError.malformedPickle("STOP with empty stack")
                }
                return value
            case 0x28: // MARK
                stack.append(.mark)
            case 0x4e: // NONE
                stack.append(.none)
            case 0x88: // NEWTRUE
                stack.append(.boolean(true))
            case 0x89: // NEWFALSE
                stack.append(.boolean(false))
            case 0x7d: // EMPTY_DICT
                stack.append(.dictionary([]))
            case 0x5d: // EMPTY_LIST
                stack.append(.list([]))
            case 0x29: // EMPTY_TUPLE
                stack.append(.tuple([]))
            case 0x58: // BINUNICODE
                stack.append(.string(try readString(length: Int(try readUInt32LE()))))
            case 0x8c: // SHORT_BINUNICODE
                stack.append(.string(try readString(length: Int(try readByte()))))
            case 0x8d: // BINUNICODE8
                stack.append(.string(try readString(length: try readCount64())))
            case 0x55: // SHORT_BINSTRING
                stack.append(.string(try readString(length: Int(try readByte()))))
            case 0x54: // BINSTRING
                stack.append(.string(try readString(length: Int(try readUInt32LE()))))
            case 0x63: // GLOBAL
                let module = try readLine()
                let name = try readLine()
                stack.append(.global(module, name))
            case 0x93: // STACK_GLOBAL
                let name = try popString()
                let module = try popString()
                stack.append(.global(module, name))
            case 0x4b: // BININT1
                stack.append(.integer(Int64(try readByte())))
            case 0x4d: // BININT2
                stack.append(.integer(Int64(try readUInt16LE())))
            case 0x4a: // BININT
                stack.append(.integer(Int64(Int32(bitPattern: try readUInt32LE()))))
            case 0x8a: // LONG1
                stack.append(.integer(try readSmallSignedInteger()))
            case 0x74: // TUPLE
                stack.append(.tuple(try popMarkedValues()))
            case 0x85: // TUPLE1
                stack.append(.tuple([try popValue()]))
            case 0x86: // TUPLE2
                let second = try popValue()
                let first = try popValue()
                stack.append(.tuple([first, second]))
            case 0x87: // TUPLE3
                let third = try popValue()
                let second = try popValue()
                let first = try popValue()
                stack.append(.tuple([first, second, third]))
            case 0x71: // BINPUT
                try memoize(index: Int(try readByte()))
            case 0x72: // LONG_BINPUT
                try memoize(index: Int(try readUInt32LE()))
            case 0x94: // MEMOIZE
                try memoize(index: nextMemoIndex)
            case 0x68: // BINGET
                try pushMemoized(index: Int(try readByte()))
            case 0x6a: // LONG_BINGET
                try pushMemoized(index: Int(try readUInt32LE()))
            case 0x52: // REDUCE
                let arguments = try popTuple()
                let callable = try popValue()
                stack.append(try reduce(callable: callable, arguments: arguments))
            case 0x51: // BINPERSID
                stack.append(.storage(try makeStorage(from: popValue())))
            case 0x75: // SETITEMS
                try setMarkedDictionaryItems()
            case 0x73: // SETITEM
                let value = try popValue()
                let key = try popValue()
                try setDictionaryItem(key: key, value: value)
            case 0x61: // APPEND
                let value = try popValue()
                try appendListValue(value)
            case 0x65: // APPENDS
                let values = try popMarkedValues()
                try appendListValues(values)
            case 0x62: // BUILD
                _ = try popValue()
            case 0x30: // POP
                _ = try popValue()
            case 0x32: // DUP
                guard let value = stack.last else {
                    throw CheckpointError.malformedPickle("DUP with empty stack")
                }
                stack.append(value)
            default:
                throw CheckpointError.unsupportedPickleOpcode(opcode, opcodeOffset)
            }

            guard stack.count <= 2_000_000 else {
                throw CheckpointError.malformedPickle("stack limit exceeded")
            }
        }
        throw CheckpointError.malformedPickle("missing STOP")
    }

    private mutating func reduce(callable: PickleValue, arguments: [PickleValue]) throws -> PickleValue {
        guard case .global(let module, let name) = callable else {
            return .opaque("unknown callable", arguments)
        }
        if module == "collections" && name == "OrderedDict" {
            return .dictionary([])
        }
        if module == "torch._utils" && (name == "_rebuild_tensor_v2" || name == "_rebuild_tensor_v3") {
            return .tensor(try makeTensorReference(arguments))
        }
        if module == "torch._utils" && name == "_rebuild_parameter",
           let value = arguments.first {
            return value
        }
        return .opaque("\(module).\(name)", arguments)
    }

    private func makeTensorReference(_ arguments: [PickleValue]) throws -> TensorReference {
        guard arguments.count >= 4,
              case .storage(let storage) = arguments[0],
              case .integer(let rawOffset) = arguments[1],
              let shape = integerArray(arguments[2]),
              let strides = integerArray(arguments[3]),
              rawOffset >= 0,
              shape.count == strides.count,
              shape.allSatisfy({ $0 >= 0 }),
              strides.allSatisfy({ $0 >= 0 }) else {
            throw CheckpointError.malformedPickle("invalid tensor rebuild arguments")
        }
        let offset = Int(rawOffset)
        let (elementCount, countOverflow) = shape.reduce((1, false)) { state, dimension in
            let (next, overflow) = state.0.multipliedReportingOverflow(by: dimension)
            return (next, state.1 || overflow)
        }
        guard !countOverflow, elementCount > 0 else {
            throw CheckpointError.malformedPickle("invalid tensor dimensions")
        }
        var maxIndex = offset
        for axis in shape.indices {
            let (span, spanOverflow) = (shape[axis] - 1).multipliedReportingOverflow(by: strides[axis])
            let (next, sumOverflow) = maxIndex.addingReportingOverflow(span)
            guard !spanOverflow, !sumOverflow else {
                throw CheckpointError.malformedPickle("tensor storage index overflow")
            }
            maxIndex = next
        }
        guard maxIndex < storage.elementCount else {
            throw CheckpointError.malformedPickle("tensor extends beyond its storage")
        }
        return TensorReference(storage: storage, offset: offset, shape: shape, strides: strides)
    }

    private func makeStorage(from value: PickleValue) throws -> StorageReference {
        guard case .tuple(let parts) = value,
              parts.count >= 5,
              case .string(let storageTag) = parts[0],
              storageTag == "storage",
              case .global(_, let storageName) = parts[1],
              case .string(let key) = parts[2],
              case .integer(let rawCount) = parts[4],
              rawCount > 0 else {
            throw CheckpointError.malformedPickle("invalid persistent storage reference")
        }
        return StorageReference(
            key: key,
            dtype: try TensorDType(storageName: storageName),
            elementCount: Int(rawCount)
        )
    }

    private func integerArray(_ value: PickleValue) -> [Int]? {
        guard case .tuple(let values) = value else { return nil }
        let integers = values.compactMap { item -> Int? in
            guard case .integer(let value) = item,
                  value >= 0,
                  value <= Int64(Int.max) else { return nil }
            return Int(value)
        }
        return integers.count == values.count ? integers : nil
    }

    private mutating func setMarkedDictionaryItems() throws {
        let items = try popMarkedValues()
        guard items.count.isMultiple(of: 2) else {
            throw CheckpointError.malformedPickle("odd number of dictionary items")
        }
        guard case .dictionary(var pairs) = try popValue() else {
            throw CheckpointError.malformedPickle("SETITEMS target is not a dictionary")
        }
        for index in stride(from: 0, to: items.count, by: 2) {
            pairs.append((items[index], items[index + 1]))
        }
        stack.append(.dictionary(pairs))
    }

    private mutating func setDictionaryItem(key: PickleValue, value: PickleValue) throws {
        guard case .dictionary(var pairs) = try popValue() else {
            throw CheckpointError.malformedPickle("SETITEM target is not a dictionary")
        }
        pairs.append((key, value))
        stack.append(.dictionary(pairs))
    }

    private mutating func appendListValue(_ value: PickleValue) throws {
        guard case .list(var values) = try popValue() else {
            throw CheckpointError.malformedPickle("APPEND target is not a list")
        }
        values.append(value)
        stack.append(.list(values))
    }

    private mutating func appendListValues(_ appended: [PickleValue]) throws {
        guard case .list(var values) = try popValue() else {
            throw CheckpointError.malformedPickle("APPENDS target is not a list")
        }
        values.append(contentsOf: appended)
        stack.append(.list(values))
    }

    private mutating func popMarkedValues() throws -> [PickleValue] {
        guard let marker = stack.lastIndex(where: { if case .mark = $0 { return true }; return false }) else {
            throw CheckpointError.malformedPickle("missing MARK")
        }
        let values = Array(stack[(marker + 1)..<stack.count])
        stack.removeSubrange(marker..<stack.count)
        return values
    }

    private mutating func popTuple() throws -> [PickleValue] {
        guard case .tuple(let values) = try popValue() else {
            throw CheckpointError.malformedPickle("REDUCE arguments are not a tuple")
        }
        return values
    }

    private mutating func popString() throws -> String {
        guard case .string(let value) = try popValue() else {
            throw CheckpointError.malformedPickle("expected string")
        }
        return value
    }

    private mutating func popValue() throws -> PickleValue {
        guard let value = stack.popLast() else {
            throw CheckpointError.malformedPickle("stack underflow")
        }
        return value
    }

    private mutating func memoize(index: Int) throws {
        guard let value = stack.last else {
            throw CheckpointError.malformedPickle("memoizing empty stack")
        }
        memo[index] = value
        nextMemoIndex = max(nextMemoIndex, index + 1)
    }

    private mutating func pushMemoized(index: Int) throws {
        guard let value = memo[index] else {
            throw CheckpointError.malformedPickle("missing memo entry \(index)")
        }
        stack.append(value)
    }

    private mutating func readByte() throws -> UInt8 {
        guard cursor < bytes.count else {
            throw CheckpointError.malformedPickle("unexpected end of input")
        }
        defer { cursor += 1 }
        return bytes[cursor]
    }

    private mutating func readBytes(count: Int) throws -> ArraySlice<UInt8> {
        guard count >= 0, count <= bytes.count - cursor else {
            throw CheckpointError.malformedPickle("invalid byte range")
        }
        defer { cursor += count }
        return bytes[cursor..<(cursor + count)]
    }

    private mutating func readUInt16LE() throws -> UInt16 {
        let value = try readBytes(count: 2)
        return UInt16(value[value.startIndex]) | (UInt16(value[value.startIndex + 1]) << 8)
    }

    private mutating func readUInt32LE() throws -> UInt32 {
        let value = try readBytes(count: 4)
        return UInt32(value[value.startIndex])
            | (UInt32(value[value.startIndex + 1]) << 8)
            | (UInt32(value[value.startIndex + 2]) << 16)
            | (UInt32(value[value.startIndex + 3]) << 24)
    }

    private mutating func readUInt64LE() throws -> UInt64 {
        let value = try readBytes(count: 8)
        var result: UInt64 = 0
        for (shift, byte) in value.enumerated() {
            result |= UInt64(byte) << (shift * 8)
        }
        return result
    }

    private mutating func readCount64() throws -> Int {
        let count = try readUInt64LE()
        guard count <= UInt64(Int.max) else {
            throw CheckpointError.malformedPickle("string length overflow")
        }
        return Int(count)
    }

    private mutating func readString(length: Int) throws -> String {
        guard let value = String(bytes: try readBytes(count: length), encoding: .utf8) else {
            throw CheckpointError.malformedPickle("invalid UTF-8 string")
        }
        return value
    }

    private mutating func readLine() throws -> String {
        let start = cursor
        while cursor < bytes.count, bytes[cursor] != 0x0a { cursor += 1 }
        guard cursor < bytes.count else {
            throw CheckpointError.malformedPickle("unterminated global name")
        }
        defer { cursor += 1 }
        guard let value = String(bytes: bytes[start..<cursor], encoding: .utf8) else {
            throw CheckpointError.malformedPickle("invalid global name")
        }
        return value
    }

    private mutating func readSmallSignedInteger() throws -> Int64 {
        let count = Int(try readByte())
        guard count > 0, count <= 8 else {
            throw CheckpointError.malformedPickle("unsupported LONG1 length")
        }
        let bytes = try readBytes(count: count)
        var value: UInt64 = 0
        for (shift, byte) in bytes.enumerated() {
            value |= UInt64(byte) << (shift * 8)
        }
        if count < 8, (bytes.last ?? 0) & 0x80 != 0 {
            value |= UInt64.max << (count * 8)
        }
        return Int64(bitPattern: value)
    }
}

private extension PickleValue {
    func enumeratedTensors() throws -> PyTorchCheckpoint {
        guard case .dictionary(let pairs) = self else {
            throw CheckpointError.malformedPickle("top-level object is not a state dictionary")
        }
        var tensors: [CheckpointTensor] = []
        var seenNames = Set<String>()
        for (key, value) in pairs {
            guard case .string(let name) = key else { continue }
            guard case .tensor(let tensor) = value else { continue }
            guard seenNames.insert(name).inserted else {
                throw CheckpointError.invalidTensor("duplicate key \(name)")
            }
            tensors.append(CheckpointTensor(
                name: name,
                storageKey: tensor.storage.key,
                dtype: tensor.storage.dtype,
                storageElementCount: tensor.storage.elementCount,
                storageOffset: tensor.offset,
                shape: tensor.shape,
                strides: tensor.strides
            ))
        }
        guard !tensors.isEmpty else {
            throw CheckpointError.malformedPickle("no tensor entries found")
        }
        return PyTorchCheckpoint(tensors: tensors)
    }
}

