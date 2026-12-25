import Foundation
import Metal
import MetalPerformanceShaders

/// Unified runtime weight container supporting both raw PyTorch `.pth` ZIP checkpoints and packed `.ben3` files.
final class BEN3WeightStore {
    enum Backing {
        case pytorch(archive: ZipArchive, checkpoint: PyTorchCheckpoint, loader: CheckpointPayloadLoader, tensorsByName: [String: CheckpointTensor])
        case packed(BEN3PackFile)
    }

    let url: URL
    let backing: Backing

    var packFormat: BEN3PackFormat? {
        switch backing {
        case .pytorch: return nil
        case .packed(let pack): return pack.format
        }
    }

    init(url: URL) throws {
        let standardized = url.standardizedFileURL
        self.url = standardized
        if BEN3PackFile.isPackFile(url: standardized) {
            self.backing = .packed(try BEN3PackFile(url: standardized))
        } else {
            let archive = try ZipArchive(url: standardized)
            let checkpoint = try PyTorchCheckpoint.inspect(archive: archive)
            let loader = try CheckpointPayloadLoader(archive: archive)
            let byName = Dictionary(uniqueKeysWithValues: checkpoint.tensors.map { ($0.name, $0) })
            self.backing = .pytorch(archive: archive, checkpoint: checkpoint, loader: loader, tensorsByName: byName)
        }
    }

    func validatePrecision(_ precision: BEN3Precision) throws {
        if case .packed(let pack) = backing, precision == .fp32 {
            throw BEN3Engine.EngineError.precisionRequiresFullCheckpoint(precision, pack.format)
        }
    }

    func beginPageCachePrefetch() {
        switch backing {
        case .pytorch(let archive, _, _, _):
            archive.beginPageCachePrefetch()
        case .packed(let pack):
            pack.beginPageCachePrefetch()
        }
    }

    func waitForPageCachePrefetch() {
        switch backing {
        case .pytorch(let archive, _, _, _):
            archive.waitForPageCachePrefetch()
        case .packed(let pack):
            pack.waitForPageCachePrefetch()
        }
    }

    func hasTensor(named name: String) -> Bool {
        switch backing {
        case .pytorch(_, _, _, let byName):
            return byName[name] != nil
        case .packed(let pack):
            return pack.entriesByName[name] != nil
        }
    }

    func tensorShape(named name: String) -> [Int]? {
        switch backing {
        case .pytorch(_, _, _, let byName):
            return byName[name]?.shape
        case .packed(let pack):
            return pack.entriesByName[name]?.shape
        }
    }

    func requireNativeTensor(named name: String) throws {
        switch backing {
        case .pytorch(_, _, _, let byName):
            guard let desc = byName[name] else {
                throw DINOv3Encoder.EncoderError.missingTensor(name)
            }
            guard desc.dtype == .float32 else {
                throw DINOv3Encoder.EncoderError.invalidTensorType(name)
            }
        case .packed(let pack):
            guard let entry = pack.entriesByName[name] else {
                throw DINOv3Encoder.EncoderError.missingTensor(name)
            }
            guard entry.layout == .native else {
                throw DINOv3Encoder.EncoderError.invalidTensorType(name)
            }
        }
    }

    /// Zero-copy view of a packed tensor whose stored encoding already matches the
    /// requested activation type. Returns nil for `.pth`, int8, mismatched types,
    /// or when the pack's zero-copy Metal buffer could not be created.
    func zeroCopyBuffer(named name: String, targetType: MPSDataType, device: MTLDevice) -> (buffer: MTLBuffer, offset: Int)? {
        guard case .packed(let pack) = backing,
              let entry = pack.entriesByName[name],
              let packBuffer = pack.metalBuffer(for: device) else { return nil }
        let matches = (entry.encoding == .float16 && targetType == .float16)
            || (entry.encoding == .float32 && targetType == .float32)
        guard matches, entry.dataOffset % 16 == 0,
              entry.dataOffset >= 0, entry.dataByteLength >= 0,
              entry.dataOffset <= packBuffer.length, entry.dataByteLength <= packBuffer.length - entry.dataOffset else {
            return nil
        }
        return (packBuffer, entry.dataOffset)
    }

    /// Zero-copy descriptor for a group-64 per-channel INT8 tensor in a packed
    /// pack, for GPU-side dequantization into an FP16 scratch buffer.
    func zeroCopyInt8Descriptors(named name: String, device: MTLDevice) -> (buffer: MTLBuffer, dataOffset: Int, scaleOffset: Int, outer: Int, inner: Int)? {
        guard case .packed(let pack) = backing,
              let entry = pack.entriesByName[name],
              entry.encoding == .int8PerChannel,
              entry.shape.count >= 2,
              let packBuffer = pack.metalBuffer(for: device) else { return nil }
        let outer = entry.shape[0]
        guard outer > 0, entry.elementCount % outer == 0 else { return nil }
        let inner = entry.elementCount / outer
        guard entry.dataOffset >= 0, entry.scaleOffset >= 0,
              entry.dataOffset <= packBuffer.length, entry.scaleOffset <= packBuffer.length else { return nil }
        return (packBuffer, entry.dataOffset, entry.scaleOffset, outer, inner)
    }

    func copyTensor(
        named name: String,
        into buffer: MTLBuffer,
        byteOffset: Int = 0,
        targetType: MPSDataType
    ) throws {
        let elemBytes = (targetType == .float16) ? BEN3Half.byteCount : MemoryLayout<Float>.size

        switch backing {
        case .pytorch(_, _, let loader, let byName):
            guard let desc = byName[name] else {
                throw DINOv3Encoder.EncoderError.missingTensor(name)
            }
            let elementCount = try MetalRuntime.validatedElementCount(shape: desc.shape)
            let (targetBytes, targetOverflow) = elementCount.multipliedReportingOverflow(by: elemBytes)
            let (targetEnd, endOverflow) = byteOffset.addingReportingOverflow(targetBytes)
            let (srcExpectedBytes, srcOverflow) = elementCount.multipliedReportingOverflow(by: MemoryLayout<Float>.size)
            guard !targetOverflow, !endOverflow, !srcOverflow,
                  byteOffset >= 0, targetEnd <= buffer.length else {
                throw MetalRuntime.RuntimeError.invalidTensorData
            }
            try loader.withTensorBytes(for: desc) { slice in
                guard slice.count == srcExpectedBytes,
                      let srcBase = slice.baseAddress else {
                    throw MetalRuntime.RuntimeError.invalidTensorData
                }
                let dst = buffer.contents().advanced(by: byteOffset)
                if targetType == .float16 {
                    try MetalRuntime.convertFloat32ToFloat16(source: srcBase, destination: dst, count: elementCount)
                } else {
                    memcpy(dst, srcBase, slice.count)
                }
            }

        case .packed(let pack):
            guard let entry = pack.entriesByName[name] else {
                throw DINOv3Encoder.EncoderError.missingTensor(name)
            }
            let elementCount = entry.elementCount
            let (targetBytes, targetOverflow) = elementCount.multipliedReportingOverflow(by: elemBytes)
            let (targetEnd, endOverflow) = byteOffset.addingReportingOverflow(targetBytes)
            guard !targetOverflow, !endOverflow, byteOffset >= 0, targetEnd <= buffer.length else {
                throw MetalRuntime.RuntimeError.invalidTensorData
            }
            let raw = pack.rawSlice(offset: entry.dataOffset, length: entry.dataByteLength)
            guard let srcBase = raw.baseAddress else {
                throw MetalRuntime.RuntimeError.invalidTensorData
            }
            let dst = buffer.contents().advanced(by: byteOffset)

            switch (entry.encoding, targetType) {
            case (.float16, .float16):
                memcpy(dst, srcBase, entry.dataByteLength)
            case (.float32, .float32):
                memcpy(dst, srcBase, entry.dataByteLength)
            case (.float32, .float16):
                try MetalRuntime.convertFloat32ToFloat16(source: srcBase, destination: dst, count: elementCount)
            case (.float16, .float32):
                try BEN3PackFile.convertFloat16ToFloat32(source: srcBase, destination: dst, count: elementCount)
            case (.int8PerChannel, .float16):
                let scaleRaw = pack.rawSlice(offset: entry.scaleOffset, length: entry.scaleByteLength)
                guard let scaleBase = scaleRaw.baseAddress else {
                    throw MetalRuntime.RuntimeError.invalidTensorData
                }
                let outer = entry.shape[0]
                let inner = elementCount / outer
                BEN3PackFile.dequantizePerChannelInt8ToFloat16(
                    srcInt8: srcBase.assumingMemoryBound(to: Int8.self),
                    scales: scaleBase.assumingMemoryBound(to: Float.self),
                    outerCount: outer,
                    innerCount: inner,
                    dstFloat16: dst.assumingMemoryBound(to: BEN3Half.Storage.self)
                )
            case (.int8PerChannel, .float32):
                let scaleRaw = pack.rawSlice(offset: entry.scaleOffset, length: entry.scaleByteLength)
                guard let scaleBase = scaleRaw.baseAddress else {
                    throw MetalRuntime.RuntimeError.invalidTensorData
                }
                let outer = entry.shape[0]
                let inner = elementCount / outer
                BEN3PackFile.dequantizePerChannelInt8ToFloat32(
                    srcInt8: srcBase.assumingMemoryBound(to: Int8.self),
                    scales: scaleBase.assumingMemoryBound(to: Float.self),
                    outerCount: outer,
                    innerCount: inner,
                    dstFloat32: dst.assumingMemoryBound(to: Float.self)
                )
            default:
                throw MetalRuntime.RuntimeError.invalidTensorData
            }
        }
    }

    func readFloatVector(named name: String, expected: Int) throws -> [Float] {
        switch backing {
        case .pytorch(_, _, let loader, let byName):
            guard let desc = byName[name] else {
                throw DPTDecoder.DecoderError.missingTensor(name)
            }
            return try loader.withTensorBytes(for: desc) { raw in
                guard raw.count == expected * MemoryLayout<Float>.size, let base = raw.baseAddress else {
                    throw DPTDecoder.DecoderError.invalidTensorShape(name)
                }
                var out = [Float](repeating: 0, count: expected)
                memcpy(&out, base, raw.count)
                return out
            }

        case .packed(let pack):
            guard let entry = pack.entriesByName[name] else {
                throw DPTDecoder.DecoderError.missingTensor(name)
            }
            guard entry.encoding == .float32,
                  entry.dataByteLength == expected * MemoryLayout<Float>.size else {
                throw DPTDecoder.DecoderError.invalidTensorShape(name)
            }
            let raw = pack.rawSlice(offset: entry.dataOffset, length: entry.dataByteLength)
            guard let base = raw.baseAddress else {
                throw DPTDecoder.DecoderError.invalidTensorShape(name)
            }
            var out = [Float](repeating: 0, count: expected)
            memcpy(&out, base, raw.count)
            return out
        }
    }

    func withFloat32Tensor<R>(named name: String, _ body: (UnsafePointer<Float>, [Int]) throws -> R) throws -> R {
        switch backing {
        case .pytorch(_, _, let loader, let byName):
            guard let desc = byName[name] else {
                throw DPTDecoder.DecoderError.missingTensor(name)
            }
            return try loader.withTensorBytes(for: desc) { raw in
                guard let base = raw.baseAddress else {
                    throw DPTDecoder.DecoderError.invalidTensorShape(name)
                }
                return try body(base.assumingMemoryBound(to: Float.self), desc.shape)
            }

        case .packed(let pack):
            guard let entry = pack.entriesByName[name], entry.encoding == .float32 else {
                throw DPTDecoder.DecoderError.missingTensor(name)
            }
            let raw = pack.rawSlice(offset: entry.dataOffset, length: entry.dataByteLength)
            guard let base = raw.baseAddress else {
                throw DPTDecoder.DecoderError.invalidTensorShape(name)
            }
            return try body(base.assumingMemoryBound(to: Float.self), entry.shape)
        }
    }

    func inspectSummary() throws -> BEN3InspectionSummary {
        switch backing {
        case .pytorch(_, let checkpoint, _, _):
            var total = 0
            for tensor in checkpoint.tensors {
                guard let count = tensor.elementCount else {
                    throw CheckpointError.invalidTensor(tensor.name)
                }
                let (next, overflow) = total.addingReportingOverflow(count)
                guard !overflow else {
                    throw CheckpointError.invalidTensor("aggregate parameter count overflow at \(tensor.name)")
                }
                total = next
            }
            let items = checkpoint.tensors
                .sorted { $0.name < $1.name }
                .map {
                    BEN3InspectionSummary.TensorSummary(
                        name: $0.name,
                        shape: $0.shape,
                        dtype: $0.dtype.rawValue,
                        isContiguous: $0.isContiguous
                    )
                }
            return BEN3InspectionSummary(tensors: items, parameterCount: total)

        case .packed(let pack):
            var total = 0
            for entry in pack.entries {
                let (next, overflow) = total.addingReportingOverflow(entry.elementCount)
                guard !overflow else {
                    throw BEN3PackFile.PackError.truncatedOrCorrupt("aggregate parameter count overflow at \(entry.name)")
                }
                total = next
            }
            let items = pack.entries
                .sorted { $0.name < $1.name }
                .map { entry -> BEN3InspectionSummary.TensorSummary in
                    let dtypeLabel = entry.layout == .dptOHWI
                        ? "\(entry.encoding.label)(OHWI)"
                        : entry.encoding.label
                    return BEN3InspectionSummary.TensorSummary(
                        name: entry.name,
                        shape: entry.shape,
                        dtype: dtypeLabel,
                        isContiguous: true
                    )
                }
            return BEN3InspectionSummary(tensors: items, parameterCount: total)
        }
    }

    func verifyWeights() throws -> (tensorCount: Int, totalBytes: Int64) {
        switch backing {
        case .pytorch(_, let checkpoint, let loader, _):
            var totalBytes: Int64 = 0
            for tensor in checkpoint.tensors {
                let bytes = try loader.withTensorBytes(for: tensor) { $0.count }
                let (next, overflow) = totalBytes.addingReportingOverflow(Int64(bytes))
                guard !overflow else {
                    throw CheckpointError.invalidTensor("aggregate byte count overflow at \(tensor.name)")
                }
                totalBytes = next
            }
            return (checkpoint.tensors.count, totalBytes)

        case .packed(let pack):
            let verified = try pack.verifyIntegrity()
            return (verified.tensorCount, verified.totalPayloadBytes)
        }
    }
}
