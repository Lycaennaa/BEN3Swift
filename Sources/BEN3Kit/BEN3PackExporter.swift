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

        for action in plan.actions {
            try autoreleasepool {
                try execute(action: action, loader: loader, writer: &writer)
            }
        }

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

    // MARK: - Action Execution

    private static func execute(
        action: BEN3PackExportPlan.Action,
        loader: CheckpointPayloadLoader,
        writer: inout BEN3PackWriter
    ) throws {
        switch action {
        case .foldedBatchNormConv(let inputs, let encoding):
            try packFoldedConv(inputs: inputs, encoding: encoding, loader: loader, writer: &writer)
        case .remapPixelShuffleConv(let desc, let stride, let encoding):
            try packResizePixelShuffleConv(desc: desc, stride: stride, encoding: encoding, loader: loader, writer: &writer)
        case .remapUpsample3x3Conv(let desc, let encoding):
            try packUpsample3x3Conv(desc: desc, encoding: encoding, loader: loader, writer: &writer)
        case .directDPTConv(let desc, let encoding):
            try packDirectDPTConv(desc: desc, encoding: encoding, loader: loader, writer: &writer)
        case .nativeFloat16(let desc):
            try packNativeFloat16(desc: desc, loader: loader, writer: &writer)
        case .nativeInt8Group64(let desc):
            try packNativeInt8(desc: desc, loader: loader, writer: &writer)
        case .nativeFloat32(let desc):
            try packNativeFloat32(desc: desc, loader: loader, writer: &writer)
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

    private static func writeDPTOHWI(
        name: String,
        oihwFloat32: UnsafePointer<Float>,
        cout: Int,
        cin: Int,
        kernelSize k: Int,
        encoding: BEN3PackExportPlan.WeightEncoding,
        writer: inout BEN3PackWriter
    ) throws {
        let count = cout * cin * k * k
        let shape = [cout, cin, k, k]

        switch encoding {
        case .float16:
            try MetalRuntime.withTransientPageBuffer(count: count) { (ohwiHalf: UnsafeMutablePointer<BEN3Half.Storage>) in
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
                let slice = UnsafeRawBufferPointer(start: ohwiHalf, count: count * BEN3Half.byteCount)
                try writer.writeTensor(
                    name: name,
                    encoding: .float16,
                    layout: .dptOHWI,
                    shape: shape,
                    data: slice,
                    scales: nil
                )
            }

        case .int8Group64:
            let inner = cin * k * k
            try MetalRuntime.withTransientPageBuffer(count: count) { (qPtr: UnsafeMutablePointer<Int8>) in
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
                let dataSlice = UnsafeRawBufferPointer(start: qPtr, count: count)
                try scales.withUnsafeBytes { scaleSlice in
                    try writer.writeTensor(
                        name: name,
                        encoding: .int8PerChannel,
                        layout: .dptOHWI,
                        shape: shape,
                        data: dataSlice,
                        scales: scaleSlice
                    )
                }
            }
        }
    }

    private static func packDirectDPTConv(
        desc: CheckpointTensor,
        encoding: BEN3PackExportPlan.WeightEncoding,
        loader: CheckpointPayloadLoader,
        writer: inout BEN3PackWriter
    ) throws {
        let cout = desc.shape[0]
        let cin = desc.shape[1]
        let k = desc.shape[2]
        guard desc.shape[3] == k else {
            throw BEN3PackFile.PackError.packFailed("Non-square conv kernel in \(desc.name)")
        }
        try loader.withTensorBytes(for: desc) { raw in
            guard raw.count == cout * cin * k * k * MemoryLayout<Float>.size, let base = raw.baseAddress else {
                throw BEN3PackFile.PackError.packFailed("Invalid byte count for \(desc.name)")
            }
            try writeDPTOHWI(
                name: desc.name,
                oihwFloat32: base.assumingMemoryBound(to: Float.self),
                cout: cout,
                cin: cin,
                kernelSize: k,
                encoding: encoding,
                writer: &writer
            )
        }
    }

    private static func packFoldedConv(
        inputs: BEN3PackExportPlan.BatchNormFoldInputs,
        encoding: BEN3PackExportPlan.WeightEncoding,
        loader: CheckpointPayloadLoader,
        writer: inout BEN3PackWriter
    ) throws {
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

        try loader.withTensorBytes(for: weightDesc) { raw in
            guard raw.count == cout * perChannel * MemoryLayout<Float>.size, let base = raw.baseAddress else {
                throw BEN3PackFile.PackError.packFailed("Invalid byte count for \(weightDesc.name)")
            }
            try MetalRuntime.withTransientPageBuffer(count: cout * perChannel) { (foldedPtr: UnsafeMutablePointer<Float>) in
                DPTWeightPreparer.scaleWeightChannels(
                    source: base.assumingMemoryBound(to: Float.self),
                    destination: foldedPtr,
                    scales: scales,
                    perChannelCount: perChannel
                )
                try writeDPTOHWI(
                    name: weightDesc.name,
                    oihwFloat32: foldedPtr,
                    cout: cout,
                    cin: cin,
                    kernelSize: k,
                    encoding: encoding,
                    writer: &writer
                )
            }
        }

        try foldedBias.withUnsafeBytes { biasRaw in
            try writer.writeTensor(
                name: inputs.outputBiasName,
                encoding: .float32,
                layout: .native,
                shape: [cout],
                data: biasRaw,
                scales: nil
            )
        }
    }

    private static func packResizePixelShuffleConv(
        desc: CheckpointTensor,
        stride s: Int,
        encoding: BEN3PackExportPlan.WeightEncoding,
        loader: CheckpointPayloadLoader,
        writer: inout BEN3PackWriter
    ) throws {
        guard desc.shape.count == 4, desc.shape[2] == s, desc.shape[3] == s else {
            throw BEN3PackFile.PackError.packFailed("Invalid resize conv shape for \(desc.name)")
        }
        let cin = desc.shape[0]
        let cout = desc.shape[1]
        let out1x1 = cout * s * s
        let total = out1x1 * cin
        try loader.withTensorBytes(for: desc) { raw in
            guard raw.count == total * MemoryLayout<Float>.size, let base = raw.baseAddress else {
                throw BEN3PackFile.PackError.packFailed("Invalid byte count for \(desc.name)")
            }
            try MetalRuntime.withTransientPageBuffer(count: total) { (remapped: UnsafeMutablePointer<Float>) in
                DPTWeightPreparer.remapStrideKernelConvTranspose(
                    source: base.assumingMemoryBound(to: Float.self),
                    destination: remapped,
                    cin: cin,
                    cout: cout,
                    stride: s
                )
                try writeDPTOHWI(
                    name: desc.name,
                    oihwFloat32: remapped,
                    cout: out1x1,
                    cin: cin,
                    kernelSize: 1,
                    encoding: encoding,
                    writer: &writer
                )
            }
        }
    }

    private static func packUpsample3x3Conv(
        desc: CheckpointTensor,
        encoding: BEN3PackExportPlan.WeightEncoding,
        loader: CheckpointPayloadLoader,
        writer: inout BEN3PackWriter
    ) throws {
        guard desc.shape == [128, 64, 4, 4] else {
            throw BEN3PackFile.PackError.packFailed("Invalid upsample_2x shape for \(desc.name)")
        }
        let cin = 128, cout = 64
        let total = cout * 4 * cin * 9
        try loader.withTensorBytes(for: desc) { raw in
            guard raw.count == cin * cout * 16 * MemoryLayout<Float>.size, let base = raw.baseAddress else {
                throw BEN3PackFile.PackError.packFailed("Invalid byte count for \(desc.name)")
            }
            try MetalRuntime.withTransientPageBuffer(count: total) { (remapped: UnsafeMutablePointer<Float>) in
                DPTWeightPreparer.remapConvTranspose4x4S2P1To3x3(
                    source: base.assumingMemoryBound(to: Float.self),
                    destination: remapped,
                    cin: cin,
                    cout: cout
                )
                try writeDPTOHWI(
                    name: desc.name,
                    oihwFloat32: remapped,
                    cout: cout * 4,
                    cin: cin,
                    kernelSize: 3,
                    encoding: encoding,
                    writer: &writer
                )
            }
        }
    }
}
