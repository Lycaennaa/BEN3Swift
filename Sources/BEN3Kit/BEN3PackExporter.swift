import Darwin
import Foundation

/// Streams a PyTorch `.pth` checkpoint through `BEN3PackExportPlan` and `BEN3PackWriter`,
/// verifying the staged pack before force-aware atomic publication.
enum BEN3PackExporter {
    static func pack(
        from sourceURL: URL,
        to outputURL: URL,
        format: BEN3PackFormat = .fp16,
        sourceSHA256Hex: String? = nil,
        force: Bool = false
    ) throws -> BEN3RepackResult {
        let srcURL = sourceURL.standardizedFileURL
        let dstURL = outputURL.standardizedFileURL

        if !force && FileManager.default.fileExists(atPath: dstURL.path) {
            throw BEN3PackFile.PackError.destinationAlreadyExists(dstURL.path)
        }

        let srcAttrs = try FileManager.default.attributesOfItem(atPath: srcURL.path)
        let sourceByteCount = (srcAttrs[.size] as? NSNumber)?.int64Value ?? 0

        let archive = try ZipArchive(url: srcURL)
        let checkpoint = try PyTorchCheckpoint.inspect(archive: archive)
        let loader = try CheckpointPayloadLoader(archive: archive)
        let plan = try BEN3PackExportPlan.build(from: checkpoint.tensors, format: format)

        let parentDir = dstURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parentDir, withIntermediateDirectories: true)

        let tempURL = parentDir.appendingPathComponent(".ben3-pack-\(UUID().uuidString).tmp", isDirectory: false)
        let fd = open(tempURL.path, O_CREAT | O_EXCL | O_RDWR, 0o644)
        guard fd >= 0 else {
            throw BEN3PackFile.PackError.packFailed(
                "Could not create temp pack file \(tempURL.path): \(String(cString: strerror(errno)))"
            )
        }
        defer {
            _ = unlink(tempURL.path)
        }

        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        var writer = BEN3PackWriter(handle: handle)
        try writer.writeHeaderPlaceholder()

        // Bounded parallel producer pipeline: prepare up to 4 actions concurrently
        // on a background queue (ZIP CRC / quantization / transposes), while this
        // thread writes them to the writer in exact plan.actions order. Each
        // prepared payload is a self-contained owned copy; once written it is
        // released. Read-only loader + mmap make producer concurrency safe.
        let parallelWindow = 4
        var prepared: [PreparedActionResult?] = []
        prepared.reserveCapacity(plan.actions.count)
        let lock = NSLock()
        let readyGroup = DispatchGroup()
        var nextToPrepare = 0
        var nextToWrite = 0
        while nextToWrite < plan.actions.count {
            while nextToPrepare < plan.actions.count
                && nextToPrepare < nextToWrite + parallelWindow {
                readyGroup.enter()
                prepared.append(nil)
                let index = nextToPrepare
                let action = plan.actions[index]
                DispatchQueue.global(qos: .userInitiated).async {
                    let result = autoreleasepool { prepare(action: action, loader: loader) }
                    lock.lock()
                    prepared[index] = result
                    lock.unlock()
                    readyGroup.leave()
                }
                nextToPrepare += 1
            }
            // Wait only for the next action in order; readyGroup counts down per
            // completed producer, so use a per-slot semaphore-like wait: spin on
            // the locked slot with a short deadline instead of a global group wait
            // (which would block on later, still-running producers).
            let deadline = Date().addingTimeInterval(60)
            while true {
                lock.lock()
                let entry = prepared[nextToWrite] ?? nil
                lock.unlock()
                if entry != nil { break }
                if Date() > deadline {
                    throw BEN3PackFile.PackError.packFailed("Parallel preparation timed out for action \(nextToWrite)")
                }
                Thread.sleep(forTimeInterval: 0.001)
            }
            guard let entry = prepared[nextToWrite] else {
                throw BEN3PackFile.PackError.packFailed("Parallel preparation produced no result for action \(nextToWrite)")
            }
            if let error = entry.error {
                throw error
            }
            try entry.value.write(to: &writer)
            prepared[nextToWrite] = nil
            nextToWrite += 1
        }
        readyGroup.wait()

        let (totalBytes, contentSHA256Hex, tensorCount) = try writer.finalize(
            format: format,
            sourceSHA256Hex: sourceSHA256Hex
        )

        // Verify the staged pack header and TOC before atomically placing it.
        _ = try BEN3PackFile(url: tempURL)

        let publishResult: AtomicFilePublisher.PublishResult
        do {
            publishResult = try AtomicFilePublisher.publish(
                stagedURL: tempURL,
                to: dstURL,
                overwrite: force
            )
        } catch {
            throw BEN3PackFile.PackError.packFailed(
                "Could not move packed file into place at \(dstURL.path): \(error.localizedDescription)"
            )
        }
        guard publishResult == .published else {
            throw BEN3PackFile.PackError.destinationAlreadyExists(dstURL.path)
        }

        return BEN3RepackResult(
            sourceURL: srcURL,
            outputURL: dstURL,
            format: format,
            sourceByteCount: sourceByteCount,
            packedByteCount: totalBytes,
            tensorCount: tensorCount,
            contentSHA256: contentSHA256Hex
        )
    }

    // MARK: - Parallel Prepare / Ordered Write

    /// One self-contained, owned payload produced by a background producer.
    /// `write(to:)` streams it to the (single-threaded) writer; after the call
    /// the caller drops the value, releasing the payload before the next write.
    struct PreparedAction {
        /// Multiple tensors produced by one action (folded BatchNorm conv emits
        /// the weight then its folded bias, in that order).
        let parts: [TensorPart]

        struct TensorPart {
            let name: String
            let encoding: BEN3PackFile.TensorEncoding
            let layout: BEN3PackFile.TensorLayout
            let shape: [Int]
            let data: Data
            let scales: Data?
        }

        init(name: String, encoding: BEN3PackFile.TensorEncoding, layout: BEN3PackFile.TensorLayout,
             shape: [Int], data: Data, scales: Data?) {
            self.parts = [TensorPart(name: name, encoding: encoding, layout: layout,
                                     shape: shape, data: data, scales: scales)]
        }

        static func parts(_ parts: [TensorPart]) -> PreparedAction {
            PreparedAction(parts: parts)
        }

        private init(parts: [TensorPart]) { self.parts = parts }

        func write(to writer: inout BEN3PackWriter) throws {
            for part in parts {
                try part.data.withUnsafeBytes { dataRaw in
                    if let scales = part.scales {
                        try scales.withUnsafeBytes { scaleRaw in
                            try writer.writeTensor(name: part.name, encoding: part.encoding, layout: part.layout,
                                                   shape: part.shape, data: dataRaw, scales: scaleRaw)
                        }
                    } else {
                        try writer.writeTensor(name: part.name, encoding: part.encoding, layout: part.layout,
                                               shape: part.shape, data: dataRaw, scales: nil)
                    }
                }
            }
        }
    }

    struct PreparedActionResult {
        let value: PreparedAction
        let error: Error?

        init(value: PreparedAction) { self.value = value; self.error = nil }
        init(error: Error) {
            self.error = error
            // Dummy value; callers throw before writing on error.
            self.value = PreparedAction(name: "", encoding: .float32, layout: .native,
                                        shape: [], data: Data(), scales: nil)
        }
    }

    /// Prepares one action's payload without touching the writer. Safe to run
    /// concurrently: `CheckpointPayloadLoader` / `ZipArchive` are read-only
    /// (mmap + stateless crc32) and all scratch buffers are per-call.
    private static func prepare(
        action: BEN3PackExportPlan.Action,
        loader: CheckpointPayloadLoader
    ) -> PreparedActionResult {
        do {
            switch action {
            case .foldedBatchNormConv(let inputs, let encoding):
                let parts = try prepareFoldedConv(inputs: inputs, encoding: encoding, loader: loader)
                return .init(value: PreparedAction.parts(parts))
            case .remapPixelShuffleConv(let desc, let stride, let encoding):
                return .init(value: try prepareResizePixelShuffleConv(desc: desc, stride: stride, encoding: encoding, loader: loader))
            case .remapUpsample3x3Conv(let desc, let encoding):
                return .init(value: try prepareUpsample3x3Conv(desc: desc, encoding: encoding, loader: loader))
            case .directDPTConv(let desc, let encoding):
                return .init(value: try prepareDirectDPTConv(desc: desc, encoding: encoding, loader: loader))
            case .nativeFloat16(let desc):
                return .init(value: try prepareNativeFloat16(desc: desc, loader: loader))
            case .nativeInt8Group64(let desc):
                return .init(value: try prepareNativeInt8(desc: desc, loader: loader))
            case .nativeFloat32(let desc):
                return .init(value: try prepareNativeFloat32(desc: desc, loader: loader))
            }
        } catch {
            return .init(error: error)
        }
    }

    private static func prepareNativeFloat32(
        desc: CheckpointTensor,
        loader: CheckpointPayloadLoader
    ) throws -> PreparedAction {
        try loader.withTensorBytes(for: desc) { raw in
            guard let base = raw.baseAddress else {
                throw BEN3PackFile.PackError.packFailed("Invalid byte count for \(desc.name)")
            }
            return PreparedAction(name: desc.name, encoding: .float32, layout: .native,
                                  shape: desc.shape, data: Data(bytes: base, count: raw.count), scales: nil)
        }
    }

    private static func prepareNativeFloat16(
        desc: CheckpointTensor,
        loader: CheckpointPayloadLoader
    ) throws -> PreparedAction {
        let count = try MetalRuntime.validatedElementCount(shape: desc.shape)
        return try loader.withTensorBytes(for: desc) { raw in
            guard raw.count == count * MemoryLayout<Float>.size, let base = raw.baseAddress else {
                throw BEN3PackFile.PackError.packFailed("Invalid byte count for \(desc.name)")
            }
            return try MetalRuntime.withTransientPageBuffer(count: count) { (halfPtr: UnsafeMutablePointer<BEN3Half.Storage>) in
                try MetalRuntime.convertFloat32ToFloat16(source: base, destination: halfPtr, count: count)
                return PreparedAction(name: desc.name, encoding: .float16, layout: .native,
                                      shape: desc.shape,
                                      data: Data(bytes: halfPtr, count: count * BEN3Half.byteCount),
                                      scales: nil)
            }
        }
    }

    private static func prepareNativeInt8(
        desc: CheckpointTensor,
        loader: CheckpointPayloadLoader
    ) throws -> PreparedAction {
        guard desc.shape.count == 2 else {
            throw BEN3PackFile.PackError.packFailed("Expected 2D weight for INT8 pack: \(desc.name)")
        }
        let outer = desc.shape[0]
        let inner = desc.shape[1]
        let count = outer * inner
        return try loader.withTensorBytes(for: desc) { raw in
            guard raw.count == count * MemoryLayout<Float>.size, let base = raw.baseAddress else {
                throw BEN3PackFile.PackError.packFailed("Invalid byte count for \(desc.name)")
            }
            return try MetalRuntime.withTransientPageBuffer(count: count) { (qPtr: UnsafeMutablePointer<Int8>) in
                let groupsPerRow = BEN3PackFile.int8GroupsPerRow(innerCount: inner)
                var scales = [Float](repeating: 0, count: outer * groupsPerRow)
                try scales.withUnsafeMutableBufferPointer { sBuf in
                    guard let scaleBase = sBuf.baseAddress else {
                        throw BEN3PackFile.PackError.packFailed("Empty INT8 scale buffer for \(desc.name)")
                    }
                    BEN3PackFile.quantizePerChannelInt8(
                        source: base.assumingMemoryBound(to: Float.self),
                        outerCount: outer,
                        innerCount: inner,
                        dstInt8: qPtr,
                        dstScales: scaleBase
                    )
                }
                return PreparedAction(
                    name: desc.name, encoding: .int8PerChannel, layout: .native,
                    shape: desc.shape,
                    data: Data(bytes: qPtr, count: count),
                    scales: scales.withUnsafeBytes { Data($0) }
                )
            }
        }
    }

    private static func readFloatVector(
        desc: CheckpointTensor,
        expected: Int,
        loader: CheckpointPayloadLoader
    ) throws -> [Float] {
        try loader.withTensorBytes(for: desc) { raw in
            guard raw.count == expected * MemoryLayout<Float>.size, let base = raw.baseAddress else {
                throw BEN3PackFile.PackError.packFailed("Unexpected shape for \(desc.name)")
            }
            var out = [Float](repeating: 0, count: expected)
            memcpy(&out, base, raw.count)
            return out
        }
    }

    private static func packNativeFloat32(
        desc: CheckpointTensor,
        loader: CheckpointPayloadLoader,
        writer: inout BEN3PackWriter
    ) throws {
        try loader.withTensorBytes(for: desc) { raw in
            try writer.writeTensor(
                name: desc.name,
                encoding: .float32,
                layout: .native,
                shape: desc.shape,
                data: raw,
                scales: nil
            )
        }
    }

    private static func packNativeFloat16(
        desc: CheckpointTensor,
        loader: CheckpointPayloadLoader,
        writer: inout BEN3PackWriter
    ) throws {
        let count = try MetalRuntime.validatedElementCount(shape: desc.shape)
        try loader.withTensorBytes(for: desc) { raw in
            guard raw.count == count * MemoryLayout<Float>.size, let base = raw.baseAddress else {
                throw BEN3PackFile.PackError.packFailed("Invalid byte count for \(desc.name)")
            }
            try MetalRuntime.withTransientPageBuffer(count: count) { (halfPtr: UnsafeMutablePointer<BEN3Half.Storage>) in
                try MetalRuntime.convertFloat32ToFloat16(source: base, destination: halfPtr, count: count)
                let slice = UnsafeRawBufferPointer(start: halfPtr, count: count * BEN3Half.byteCount)
                try writer.writeTensor(
                    name: desc.name,
                    encoding: .float16,
                    layout: .native,
                    shape: desc.shape,
                    data: slice,
                    scales: nil
                )
            }
        }
    }

    private static func packNativeInt8(
        desc: CheckpointTensor,
        loader: CheckpointPayloadLoader,
        writer: inout BEN3PackWriter
    ) throws {
        guard desc.shape.count == 2 else {
            throw BEN3PackFile.PackError.packFailed("Expected 2D weight for INT8 pack: \(desc.name)")
        }
        let outer = desc.shape[0]
        let inner = desc.shape[1]
        let count = outer * inner
        try loader.withTensorBytes(for: desc) { raw in
            guard raw.count == count * MemoryLayout<Float>.size, let base = raw.baseAddress else {
                throw BEN3PackFile.PackError.packFailed("Invalid byte count for \(desc.name)")
            }
            try MetalRuntime.withTransientPageBuffer(count: count) { (qPtr: UnsafeMutablePointer<Int8>) in
                let groupsPerRow = BEN3PackFile.int8GroupsPerRow(innerCount: inner)
                var scales = [Float](repeating: 0, count: outer * groupsPerRow)
                try scales.withUnsafeMutableBufferPointer { sBuf in
                    guard let scaleBase = sBuf.baseAddress else {
                        throw BEN3PackFile.PackError.packFailed("Empty INT8 scale buffer for \(desc.name)")
                    }
                    BEN3PackFile.quantizePerChannelInt8(
                        source: base.assumingMemoryBound(to: Float.self),
                        outerCount: outer,
                        innerCount: inner,
                        dstInt8: qPtr,
                        dstScales: scaleBase
                    )
                }
                let dataSlice = UnsafeRawBufferPointer(start: qPtr, count: count)
                try scales.withUnsafeBytes { scaleSlice in
                    try writer.writeTensor(
                        name: desc.name,
                        encoding: .int8PerChannel,
                        layout: .native,
                        shape: desc.shape,
                        data: dataSlice,
                        scales: scaleSlice
                    )
                }
            }
        }
    }

    private static func prepareDPTOHWI(
        name: String,
        oihwFloat32: UnsafePointer<Float>,
        cout: Int,
        cin: Int,
        kernelSize k: Int,
        encoding: BEN3PackExportPlan.WeightEncoding
    ) throws -> PreparedAction {
        let count = cout * cin * k * k
        let shape = [cout, cin, k, k]
        switch encoding {
        case .float16:
            return try MetalRuntime.withTransientPageBuffer(count: count) { (ohwiHalf: UnsafeMutablePointer<BEN3Half.Storage>) in
                if k == 1 {
                    try MetalRuntime.convertFloat32ToFloat16(source: oihwFloat32, destination: ohwiHalf, count: count)
                } else {
                    DPTWeightPreparer.transposeOIHWToOHWIFloat16(
                        source: oihwFloat32,
                        destination: ohwiHalf,
                        cout: cout,
                        cin: cin,
                        kernelArea: k * k
                    )
                }
                return PreparedAction(name: name, encoding: .float16, layout: .dptOHWI, shape: shape,
                                      data: Data(bytes: ohwiHalf, count: count * BEN3Half.byteCount), scales: nil)
            }
        case .int8Group64:
            let inner = cin * k * k
            return try MetalRuntime.withTransientPageBuffer(count: count) { (qPtr: UnsafeMutablePointer<Int8>) in
                let groupsPerRow = BEN3PackFile.int8GroupsPerRow(innerCount: inner)
                var scales = [Float](repeating: 0, count: cout * groupsPerRow)
                try scales.withUnsafeMutableBufferPointer { sBuf in
                    guard let scaleBase = sBuf.baseAddress else {
                        throw BEN3PackFile.PackError.packFailed("Empty INT8 scale buffer for \(name)")
                    }
                    if k == 1 {
                        BEN3PackFile.quantizePerChannelInt8(
                            source: oihwFloat32,
                            outerCount: cout,
                            innerCount: inner,
                            dstInt8: qPtr,
                            dstScales: scaleBase
                        )
                    } else {
                        try MetalRuntime.withTransientPageBuffer(count: count) { (ohwiF32: UnsafeMutablePointer<Float>) in
                            BEN3PackFile.transposeOIHWToOHWIFloat32(
                                source: oihwFloat32,
                                destination: ohwiF32,
                                cout: cout,
                                cin: cin,
                                kernelArea: k * k
                            )
                            BEN3PackFile.quantizePerChannelInt8(
                                source: ohwiF32,
                                outerCount: cout,
                                innerCount: inner,
                                dstInt8: qPtr,
                                dstScales: scaleBase
                            )
                        }
                    }
                }
                return PreparedAction(name: name, encoding: .int8PerChannel, layout: .dptOHWI, shape: shape,
                                      data: Data(bytes: qPtr, count: count),
                                      scales: scales.withUnsafeBytes { Data($0) })
            }
        }
    }

    private static func prepareDirectDPTConv(
        desc: CheckpointTensor,
        encoding: BEN3PackExportPlan.WeightEncoding,
        loader: CheckpointPayloadLoader
    ) throws -> PreparedAction {
        let cout = desc.shape[0]
        let cin = desc.shape[1]
        let k = desc.shape[2]
        guard desc.shape[3] == k else {
            throw BEN3PackFile.PackError.packFailed("Non-square conv kernel in \(desc.name)")
        }
        return try loader.withTensorBytes(for: desc) { raw in
            guard raw.count == cout * cin * k * k * MemoryLayout<Float>.size, let base = raw.baseAddress else {
                throw BEN3PackFile.PackError.packFailed("Invalid byte count for \(desc.name)")
            }
            return try prepareDPTOHWI(
                name: desc.name,
                oihwFloat32: base.assumingMemoryBound(to: Float.self),
                cout: cout,
                cin: cin,
                kernelSize: k,
                encoding: encoding
            )
        }
    }

    private static func prepareFoldedConv(
        inputs: BEN3PackExportPlan.BatchNormFoldInputs,
        encoding: BEN3PackExportPlan.WeightEncoding,
        loader: CheckpointPayloadLoader
    ) throws -> [PreparedAction.TensorPart] {
        let weightDesc = inputs.weight
        let cout = weightDesc.shape[0]
        let cin = weightDesc.shape[1]
        let k = weightDesc.shape[2]
        let perChannel = cin * k * k

        let convBias = try readFloatVector(desc: inputs.convBias, expected: cout, loader: loader)
        let mean = try readFloatVector(desc: inputs.bnRunningMean, expected: cout, loader: loader)
        let variance = try readFloatVector(desc: inputs.bnRunningVar, expected: cout, loader: loader)
        let gamma = try readFloatVector(desc: inputs.bnGamma, expected: cout, loader: loader)
        let beta = try readFloatVector(desc: inputs.bnBeta, expected: cout, loader: loader)

        let (scales, foldedBias) = DPTWeightPreparer.foldBatchNormParameters(
            convBias: convBias, runningMean: mean, runningVar: variance, gamma: gamma, beta: beta
        )

        let main = try loader.withTensorBytes(for: weightDesc) { raw in
            guard raw.count == cout * perChannel * MemoryLayout<Float>.size, let base = raw.baseAddress else {
                throw BEN3PackFile.PackError.packFailed("Invalid byte count for \(weightDesc.name)")
            }
            return try MetalRuntime.withTransientPageBuffer(count: cout * perChannel) { (foldedPtr: UnsafeMutablePointer<Float>) in
                DPTWeightPreparer.scaleWeightChannels(
                    source: base.assumingMemoryBound(to: Float.self),
                    destination: foldedPtr,
                    scales: scales,
                    perChannelCount: perChannel
                )
                return try prepareDPTOHWI(
                    name: weightDesc.name,
                    oihwFloat32: foldedPtr,
                    cout: cout,
                    cin: cin,
                    kernelSize: k,
                    encoding: encoding
                )
            }
        }
        let bias = PreparedAction(name: inputs.outputBiasName, encoding: .float32, layout: .native,
                                  shape: [cout], data: foldedBias.withUnsafeBytes { Data($0) }, scales: nil)
        return [main.parts[0], bias.parts[0]]
    }

    private static func prepareResizePixelShuffleConv(
        desc: CheckpointTensor,
        stride s: Int,
        encoding: BEN3PackExportPlan.WeightEncoding,
        loader: CheckpointPayloadLoader
    ) throws -> PreparedAction {
        guard desc.shape.count == 4, desc.shape[2] == s, desc.shape[3] == s else {
            throw BEN3PackFile.PackError.packFailed("Invalid resize conv shape for \(desc.name)")
        }
        let cin = desc.shape[0]
        let cout = desc.shape[1]
        let out1x1 = cout * s * s
        let total = out1x1 * cin
        return try loader.withTensorBytes(for: desc) { raw in
            guard raw.count == total * MemoryLayout<Float>.size, let base = raw.baseAddress else {
                throw BEN3PackFile.PackError.packFailed("Invalid byte count for \(desc.name)")
            }
            return try MetalRuntime.withTransientPageBuffer(count: total) { (remapped: UnsafeMutablePointer<Float>) in
                DPTWeightPreparer.remapStrideKernelConvTranspose(
                    source: base.assumingMemoryBound(to: Float.self),
                    destination: remapped,
                    cin: cin,
                    cout: cout,
                    stride: s
                )
                return try prepareDPTOHWI(
                    name: desc.name,
                    oihwFloat32: remapped,
                    cout: out1x1,
                    cin: cin,
                    kernelSize: 1,
                    encoding: encoding
                )
            }
        }
    }

    private static func prepareUpsample3x3Conv(
        desc: CheckpointTensor,
        encoding: BEN3PackExportPlan.WeightEncoding,
        loader: CheckpointPayloadLoader
    ) throws -> PreparedAction {
        guard desc.shape == [128, 64, 4, 4] else {
            throw BEN3PackFile.PackError.packFailed("Invalid upsample_2x shape for \(desc.name)")
        }
        let cin = 128, cout = 64
        let total = cout * 4 * cin * 9
        return try loader.withTensorBytes(for: desc) { raw in
            guard raw.count == cin * cout * 16 * MemoryLayout<Float>.size, let base = raw.baseAddress else {
                throw BEN3PackFile.PackError.packFailed("Invalid byte count for \(desc.name)")
            }
            return try MetalRuntime.withTransientPageBuffer(count: total) { (remapped: UnsafeMutablePointer<Float>) in
                DPTWeightPreparer.remapConvTranspose4x4S2P1To3x3(
                    source: base.assumingMemoryBound(to: Float.self),
                    destination: remapped,
                    cin: cin,
                    cout: cout
                )
                return try prepareDPTOHWI(
                    name: desc.name,
                    oihwFloat32: remapped,
                    cout: cout * 4,
                    cin: cin,
                    kernelSize: 3,
                    encoding: encoding
                )
            }
        }
    }

}
