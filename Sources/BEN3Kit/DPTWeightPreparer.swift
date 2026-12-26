import Accelerate
import Foundation
import Metal
import MetalPerformanceShaders

/// Transforms DPT decoder checkpoint weights into execution-ready Conv2D kernels:
/// - Folds BatchNorm2D affine/statistics parameters into preceding Conv2D weights and biases.
/// - Remaps stride==kernelSize ConvTranspose2D weights to 1x1 Conv2D + PixelShuffle.
/// - Remaps 4x4 stride-2 pad-1 ConvTranspose2D weights to 3x3 Conv2D + PixelShuffle.
/// - Builds `MPSCNNConvolution` (FP16/mixed) or OIHW FP32 weight buffers without `MPSGraph`.
final class DPTWeightPreparer {
    struct PreparedConv {
        let cout: Int
        let cin: Int
        let kernelSize: Int
        let stride: Int
        let pad: Int
        let applyRelu: Bool
        /// Non-nil for FP16/mixed (`MPSCNNConvolution`).
        let mpsConv: MPSCNNConvolution?
        /// Non-nil for exact FP32 (`OIHW` `[cout, cin*k*k]` + optional FP32 bias).
        let fp32Weight: MTLBuffer?
        let fp32Bias: MTLBuffer?
        /// Non-nil for FP16/mixed: the persistent MTLBuffer holding the
        /// converted OHWI weights. The MPSCNNConvolution data source
        /// reads through this pointer at dispatch time, so the buffer
        /// must outlive the PreparedConv — retaining it here is what
        /// makes cached convs safe to reuse across frames.
        let fp16Weight: MTLBuffer?

        func purge() {
            if let w = fp32Weight { MetalRuntime.purgeBufferIfStandalone(w) }
            if let b = fp32Bias { MetalRuntime.purgeBufferIfStandalone(b) }
            if let w = fp16Weight { MetalRuntime.purgeBufferIfStandalone(w) }
        }
    }

    private final class HalfConvDataSource: NSObject, MPSCNNConvolutionDataSource {
        let desc: MPSCNNConvolutionDescriptor
        let weightsPtr: UnsafeMutablePointer<BEN3Half.Storage>
        let biasPtr: UnsafeMutablePointer<Float>?

        init(
            cin: Int,
            cout: Int,
            kernelSize: Int,
            stride: Int,
            applyRelu: Bool,
            weightsPtr: UnsafeMutablePointer<BEN3Half.Storage>,
            biasPtr: UnsafeMutablePointer<Float>?
        ) {
            let d = MPSCNNConvolutionDescriptor(
                kernelWidth: kernelSize,
                kernelHeight: kernelSize,
                inputFeatureChannels: cin,
                outputFeatureChannels: cout
            )
            d.strideInPixelsX = stride
            d.strideInPixelsY = stride
            if applyRelu {
                d.fusedNeuronDescriptor = MPSNNNeuronDescriptor.cnnNeuronDescriptor(with: .reLU, a: 0)
            }
            self.desc = d
            self.weightsPtr = weightsPtr
            self.biasPtr = biasPtr
            super.init()
        }

        func dataType() -> MPSDataType { .float16 }
        func descriptor() -> MPSCNNConvolutionDescriptor { desc }
        func weights() -> UnsafeMutableRawPointer { UnsafeMutableRawPointer(weightsPtr) }
        func biasTerms() -> UnsafeMutablePointer<Float>? { biasPtr }
        func load() -> Bool { true }
        func purge() {}
        func label() -> String? { "ben3_conv" }
        func copy(with zone: NSZone? = nil) -> Any { self }
    }

    private let runtime: MetalRuntime
    private let weights: BEN3WeightStore

    let cacheEnabled: Bool
    init(runtime: MetalRuntime, weights: BEN3WeightStore, cacheEnabled: Bool = true) {
        self.runtime = runtime
        self.weights = weights
        self.cacheEnabled = cacheEnabled
    }
    // MARK: - Prepared-conv cache (built once per engine, reused
    // across frames). The expensive work — checkpoint reads,
    // BatchNorm folding, and FP32->FP16 OIHW->OHWI transposes —
    // depends only on (function, arguments, weights), never on a
    // frame. Cached entries are immutable after construction; the
    // lock only guards insertion/lookup. `cacheEnabled == false`
    // builds fresh on every call (bounded memory, slower); the
    // opt-out is per preparer, never a global.
    private var convCache: [String: PreparedConv] = [:]
    private let cacheLock = NSLock()

    /// Drop every cached PreparedConv (releasing its retained
    /// weight buffers) and rebuild on next use. Numeric
    /// behavior is unchanged: cached entries are pure functions
    /// of (arguments, weights), never of a frame.
    func purgeCache() {
        cacheLock.lock(); defer { cacheLock.unlock() }
        for conv in convCache.values { conv.purge() }
        convCache.removeAll()
    }
    /// Lookup/insert for one prepared conv. Disabled caches
    /// rebuild on every call instead. The returned `owned`
    /// flag is true only when the caller got a fresh, uncached
    /// build: cached entries are shared across frames and their
    /// weight buffers must outlive every frame (the data source
    /// reads them at dispatch time), so per-frame callers must
    /// never purge them. `release(conv, owned:)` is the single
    /// place that rule is enforced: uncached builds are purged
    /// immediately, cached entries only by `purgeCache()`.
    private func cachedConv(_ key: String, build: () throws -> PreparedConv) throws -> (conv: PreparedConv, owned: Bool) {
        guard cacheEnabled else { return (try build(), true) }
        cacheLock.lock()
        if let hit = convCache[key] { cacheLock.unlock(); return (hit, false) }
        cacheLock.unlock()
        let built = try build()
        cacheLock.lock()
        if let existing = convCache[key] {
            cacheLock.unlock()
            // Lost the insert race: the duplicate is never used and
            // no caller owns it, so purge it here at the owner.
            built.purge()
            return (existing, false)
        }
        convCache[key] = built
        cacheLock.unlock()
        return (built, false)
    }

    func release(_ conv: PreparedConv, owned: Bool) {
        if owned { conv.purge() }
    }
    func makeConv(
        weightName: String,
        biasName: String?,
        outChannelRange: Range<Int>? = nil,
        stride: Int = 1,
        pad: Int? = nil,
        applyRelu: Bool = false
    ) throws -> (conv: PreparedConv, owned: Bool) {
        return try cachedConv("conv|\(weightName)|\(biasName ?? "")|\(outChannelRange?.lowerBound ?? -1)-\(outChannelRange?.upperBound ?? -1)|\(stride)|\(pad ?? -1)|\(applyRelu)") {
            return try buildConv(weightName: weightName, biasName: biasName, outChannelRange: outChannelRange, stride: stride, pad: pad, applyRelu: applyRelu)
        }
    }

    private func buildConv(
        weightName: String,
        biasName: String?,
        outChannelRange: Range<Int>? = nil,
        stride: Int = 1,
        pad: Int? = nil,
        applyRelu: Bool = false
    ) throws -> PreparedConv {
        switch weights.backing {
        case .packed(let pack):
            return try makePackedConv(
                weightName: weightName,
                biasName: biasName,
                outChannelRange: outChannelRange,
                stride: stride,
                pad: pad,
                applyRelu: applyRelu,
                pack: pack
            )

        case .pytorch(_, _, let payloadLoader, let tensorsByName):
            guard let wDesc = tensorsByName[weightName], wDesc.shape.count == 4 else {
                throw DPTDecoder.DecoderError.missingTensor(weightName)
            }
            let fullCout = wDesc.shape[0]
            let cin = wDesc.shape[1]
            let k = wDesc.shape[2]
            guard wDesc.shape[3] == k else { throw DPTDecoder.DecoderError.invalidTensorShape(weightName) }
            let range = outChannelRange ?? (0..<fullCout)
            let cout = range.count
            let actualPad = pad ?? (k == 3 ? 1 : 0)

            var biasFloats: [Float]? = nil
            if let biasName {
                let fullBias = try readFloatVector(name: biasName, expected: fullCout)
                biasFloats = Array(fullBias[range])
            }

            let perOutCount = cin * k * k
            return try payloadLoader.withTensorBytes(for: wDesc) { raw in
                guard raw.count == fullCout * perOutCount * MemoryLayout<Float>.size, let base = raw.baseAddress else {
                    throw DPTDecoder.DecoderError.invalidTensorShape(weightName)
                }
                let src = base.assumingMemoryBound(to: Float.self).advanced(by: range.lowerBound * perOutCount)
                return try buildPreparedConv(
                    oihwFloat32: src,
                    bias: biasFloats,
                    cout: cout,
                    cin: cin,
                    kernelSize: k,
                    stride: stride,
                    pad: actualPad,
                    applyRelu: applyRelu
                )
            }
        }
    }




    func makeFoldedConv(
        prefix: String,
        applyRelu: Bool = false
    ) throws -> (conv: PreparedConv, owned: Bool) {
        return try cachedConv("folded|\(prefix)|\(applyRelu)") {
            return try buildFoldedConv(prefix: prefix, applyRelu: applyRelu)
        }
    }

    private func buildFoldedConv(
        prefix: String,
        applyRelu: Bool = false
    ) throws -> PreparedConv {
        switch weights.backing {
        case .packed(let pack):
            return try makePackedConv(
                weightName: "\(prefix).weight",
                biasName: "\(prefix).bias",
                outChannelRange: nil,
                stride: 1,
                pad: nil,
                applyRelu: applyRelu,
                pack: pack
            )

        case .pytorch(_, _, let payloadLoader, let tensorsByName):
            let parts = prefix.split(separator: ".")
            guard let convToken = parts.last, convToken == "conv1" || convToken == "conv2" else {
                throw DPTDecoder.DecoderError.missingTensor(prefix)
            }
            let unitPrefix = parts.dropLast().joined(separator: ".")
            let bnPrefix = "\(unitPrefix).\(convToken == "conv1" ? "bn1" : "bn2")"

            guard let wDesc = tensorsByName["\(prefix).weight"], wDesc.shape.count == 4 else {
                throw DPTDecoder.DecoderError.missingTensor("\(prefix).weight")
            }
            let cout = wDesc.shape[0]
            let cin = wDesc.shape[1]
            let k = wDesc.shape[2]
            let perChannelCount = cin * k * k

            let convBias = try readFloatVector(name: "\(prefix).bias", expected: cout)
            let mean = try readFloatVector(name: "\(bnPrefix).running_mean", expected: cout)
            let variance = try readFloatVector(name: "\(bnPrefix).running_var", expected: cout)
            let gamma = try readFloatVector(name: "\(bnPrefix).weight", expected: cout)
            let beta = try readFloatVector(name: "\(bnPrefix).bias", expected: cout)

            let (scales, foldedBias) = Self.foldBatchNormParameters(
                convBias: convBias, runningMean: mean, runningVar: variance, gamma: gamma, beta: beta
            )

            return try payloadLoader.withTensorBytes(for: wDesc) { raw in
                guard raw.count == cout * perChannelCount * MemoryLayout<Float>.size, let base = raw.baseAddress else {
                    throw DPTDecoder.DecoderError.invalidTensorShape(wDesc.name)
                }
                return try MetalRuntime.withTransientPageBuffer(count: cout * perChannelCount) { (foldedPtr: UnsafeMutablePointer<Float>) in
                    Self.scaleWeightChannels(
                        source: base.assumingMemoryBound(to: Float.self),
                        destination: foldedPtr,
                        scales: scales,
                        perChannelCount: perChannelCount
                    )
                    return try buildPreparedConv(
                        oihwFloat32: foldedPtr,
                        bias: foldedBias,
                        cout: cout,
                        cin: cin,
                        kernelSize: k,
                        stride: 1,
                        pad: k == 3 ? 1 : 0,
                        applyRelu: applyRelu
                    )
                }
            }
        }
    }

    func makeResizePixelShuffleConv(
        weightName: String,
        stride s: Int
    ) throws -> (conv: PreparedConv, owned: Bool) {
        return try cachedConv("resize|\(weightName)|\(s)") {
            return try buildResizePixelShuffleConv(weightName: weightName, stride: s)
        }
    }

    private func buildResizePixelShuffleConv(
        weightName: String,
        stride s: Int
    ) throws -> PreparedConv {
        switch weights.backing {
        case .packed(let pack):
            return try makePackedConv(
                weightName: weightName,
                biasName: nil,
                outChannelRange: nil,
                stride: 1,
                pad: 0,
                applyRelu: false,
                pack: pack
            )

        case .pytorch(_, _, let payloadLoader, let tensorsByName):
            guard let desc = tensorsByName[weightName], desc.shape.count == 4,
                  desc.shape[2] == s, desc.shape[3] == s else {
                throw DPTDecoder.DecoderError.invalidTensorShape(weightName)
            }
            let cin = desc.shape[0]
            let cout = desc.shape[1]
            let outChannels1x1 = cout * s * s
            let total = outChannels1x1 * cin

            return try payloadLoader.withTensorBytes(for: desc) { raw in
                guard raw.count == total * MemoryLayout<Float>.size, let base = raw.baseAddress else {
                    throw DPTDecoder.DecoderError.invalidTensorShape(weightName)
                }
                return try MetalRuntime.withTransientPageBuffer(count: total) { (remappedPtr: UnsafeMutablePointer<Float>) in
                    Self.remapStrideKernelConvTranspose(
                        source: base.assumingMemoryBound(to: Float.self),
                        destination: remappedPtr,
                        cin: cin,
                        cout: cout,
                        stride: s
                    )
                    return try buildPreparedConv(
                        oihwFloat32: remappedPtr,
                        bias: nil,
                        cout: outChannels1x1,
                        cin: cin,
                        kernelSize: 1,
                        stride: 1,
                        pad: 0,
                        applyRelu: false
                    )
                }
            }
        }
    }

    func makeUpsample3x3Conv(weightName: String) throws -> (conv: PreparedConv, owned: Bool) {
        return try cachedConv("upsample|\(weightName)") {
            return try buildUpsample3x3Conv(weightName: weightName)
        }
    }

    private func buildUpsample3x3Conv(weightName: String) throws -> PreparedConv {
        switch weights.backing {
        case .packed(let pack):
            return try makePackedConv(
                weightName: weightName,
                biasName: nil,
                outChannelRange: nil,
                stride: 1,
                pad: 1,
                applyRelu: false,
                pack: pack
            )

        case .pytorch(_, _, let payloadLoader, let tensorsByName):
            guard let desc = tensorsByName[weightName], desc.shape == [128, 64, 4, 4] else {
                throw DPTDecoder.DecoderError.invalidTensorShape(weightName)
            }
            let cin = 128, cout = 64
            let total = cout * 4 * cin * 9
            return try payloadLoader.withTensorBytes(for: desc) { raw in
                guard raw.count == cin * cout * 16 * MemoryLayout<Float>.size, let base = raw.baseAddress else {
                    throw DPTDecoder.DecoderError.invalidTensorShape(weightName)
                }
                return try MetalRuntime.withTransientPageBuffer(count: total) { (remappedPtr: UnsafeMutablePointer<Float>) in
                    Self.remapConvTranspose4x4S2P1To3x3(
                        source: base.assumingMemoryBound(to: Float.self),
                        destination: remappedPtr,
                        cin: cin,
                        cout: cout
                    )
                    return try buildPreparedConv(
                        oihwFloat32: remappedPtr,
                        bias: nil,
                        cout: cout * 4,
                        cin: cin,
                        kernelSize: 3,
                        stride: 1,
                        pad: 1,
                        applyRelu: false
                    )
                }
            }
        }
    }




    func readFloatVector(name: String, expected: Int) throws -> [Float] {
        try weights.readFloatVector(named: name, expected: expected)
    }

    func makeFloatBuffer(name: String, expected: Int) throws -> MTLBuffer {
        let values = try readFloatVector(name: name, expected: expected)
        let buf = try runtime.makeSharedBuffer(byteLength: expected * MemoryLayout<Float>.size)
        values.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            memcpy(buf.contents(), base, raw.count)
        }
        return buf
    }

    // MARK: - Internal Builders

    /// Builds an `MPSCNNConvolution` directly from a pre-packed `.ben3` `dptOHWI` tensor.
    /// For FP16 packs, passes the memory-mapped pointer directly with zero CPU staging or conversion.
    private func makePackedConv(
        weightName: String,
        biasName: String?,
        outChannelRange: Range<Int>?,
        stride: Int,
        pad: Int?,
        applyRelu: Bool,
        pack: BEN3PackFile
    ) throws -> PreparedConv {
        guard let entry = pack.entriesByName[weightName],
              entry.layout == .dptOHWI,
              entry.shape.count == 4 else {
            throw DPTDecoder.DecoderError.missingTensor(weightName)
        }
        let fullCout = entry.shape[0]
        let cin = entry.shape[1]
        let k = entry.shape[2]
        guard entry.shape[3] == k else { throw DPTDecoder.DecoderError.invalidTensorShape(weightName) }
        let range = outChannelRange ?? (0..<fullCout)
        let cout = range.count
        let actualPad = pad ?? (k == 3 ? 1 : 0)

        var biasFloats: [Float]? = nil
        if let biasName {
            let fullBias = try readFloatVector(name: biasName, expected: fullCout)
            biasFloats = Array(fullBias[range])
        }

        let perOut = cin * k * k
        switch entry.encoding {
        case .float16:
            let byteStart = entry.dataOffset + range.lowerBound * perOut * BEN3Half.byteCount
            let byteCount = cout * perOut * BEN3Half.byteCount
            let raw = pack.rawSlice(offset: byteStart, length: byteCount)
            guard let base = raw.baseAddress else {
                throw DPTDecoder.DecoderError.invalidTensorShape(weightName)
            }
            let ohwiHalf = UnsafeMutableRawPointer(mutating: base).assumingMemoryBound(to: BEN3Half.Storage.self)
            return try buildMPSHalfConv(
                ohwiHalf: ohwiHalf,
                bias: biasFloats,
                cout: cout,
                cin: cin,
                kernelSize: k,
                stride: stride,
                pad: actualPad,
                applyRelu: applyRelu
            )

        case .int8PerChannel:
            let qByteStart = entry.dataOffset + range.lowerBound * perOut
            let qByteCount = cout * perOut
            let groupsPerRow = BEN3PackFile.int8GroupsPerRow(innerCount: perOut)
            let sByteStart = entry.scaleOffset + range.lowerBound * groupsPerRow * MemoryLayout<Float>.size
            let sByteCount = cout * groupsPerRow * MemoryLayout<Float>.size
            let qRaw = pack.rawSlice(offset: qByteStart, length: qByteCount)
            let sRaw = pack.rawSlice(offset: sByteStart, length: sByteCount)
            guard let qBase = qRaw.baseAddress, let sBase = sRaw.baseAddress else {
                throw DPTDecoder.DecoderError.invalidTensorShape(weightName)
            }
            return try MetalRuntime.withTransientPageBuffer(count: cout * perOut) { (ohwiHalf: UnsafeMutablePointer<BEN3Half.Storage>) in
                BEN3PackFile.dequantizePerChannelInt8ToFloat16(
                    srcInt8: qBase.assumingMemoryBound(to: Int8.self),
                    scales: sBase.assumingMemoryBound(to: Float.self),
                    outerCount: cout,
                    innerCount: perOut,
                    dstFloat16: ohwiHalf
                )
                return try buildMPSHalfConv(
                    ohwiHalf: ohwiHalf,
                    bias: biasFloats,
                    cout: cout,
                    cin: cin,
                    kernelSize: k,
                    stride: stride,
                    pad: actualPad,
                    applyRelu: applyRelu
                )
            }

        case .float32:
            throw DPTDecoder.DecoderError.invalidTensorType(weightName)
        }
    }

    private func buildPreparedConv(
        oihwFloat32: UnsafePointer<Float>,
        bias: [Float]?,
        cout: Int,
        cin: Int,
        kernelSize k: Int,
        stride: Int,
        pad: Int,
        applyRelu: Bool
    ) throws -> PreparedConv {
        let totalCount = cout * cin * k * k
        if runtime.precision == .fp32 {
            let wBuf = try runtime.makePersistentBuffer(byteLength: totalCount * MemoryLayout<Float>.size)
            memcpy(wBuf.contents(), oihwFloat32, totalCount * MemoryLayout<Float>.size)
            var bBuf: MTLBuffer? = nil
            if let bias {
                let buf = try runtime.makePersistentBuffer(byteLength: cout * MemoryLayout<Float>.size)
                bias.withUnsafeBytes { raw in
                    guard let base = raw.baseAddress else { return }
                    memcpy(buf.contents(), base, raw.count)
                }
                bBuf = buf
            }
            return PreparedConv(
                cout: cout, cin: cin, kernelSize: k, stride: stride, pad: pad, applyRelu: applyRelu,
                mpsConv: nil, fp32Weight: wBuf, fp32Bias: bBuf, fp16Weight: nil
            )
        }

        // FP16 and mixed modes use Apple MPSCNNConvolution (OHWI Float16 weights + Float32 bias).
        // Persistent device-owned buffer (never sharedHeap): cached PreparedConvs
        // are reused across frames, so the converted OHWI weights must outlive
        // this function (a transient page buffer would be unmapped on return,
        // leaving the data source dangling).
        let wBuf = try runtime.makePersistentBuffer(byteLength: totalCount * MemoryLayout<BEN3Half.Storage>.stride)
        let ohwiHalf = wBuf.contents().assumingMemoryBound(to: BEN3Half.Storage.self)
        if k == 1 {
                try MetalRuntime.convertFloat32ToFloat16(source: oihwFloat32, destination: ohwiHalf, count: totalCount)
            } else {
                Self.transposeOIHWToOHWIFloat16(
                    source: oihwFloat32,
                    destination: ohwiHalf,
                    cout: cout,
                    cin: cin,
                    kernelArea: k * k
                )
            }
        return try buildMPSHalfConv(
            ohwiHalf: wBuf.contents().assumingMemoryBound(to: BEN3Half.Storage.self),
            bias: bias,
            cout: cout,
            cin: cin,
            kernelSize: k,
            stride: stride,
            pad: pad,
            applyRelu: applyRelu,
            weightBuffer: wBuf)
    }

    private func buildMPSHalfConv(
        ohwiHalf: UnsafeMutablePointer<BEN3Half.Storage>,
        bias: [Float]?,
        cout: Int,
        cin: Int,
        kernelSize k: Int,
        stride: Int,
        pad: Int,
        applyRelu: Bool,
        weightBuffer: MTLBuffer? = nil
    ) throws -> PreparedConv {
        // Bias must live in a persistent MTLBuffer: the data source
        // reads biasPtr at dispatch time, and a Swift Array's buffer
        // is freed when the closure that captured it returns.
        var biasBuf: MTLBuffer?
        var biasPtr: UnsafeMutablePointer<Float>?
        if let bias, !bias.isEmpty {
            let buf = try runtime.makePersistentBuffer(byteLength: bias.count * MemoryLayout<Float>.size)
            bias.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                memcpy(buf.contents(), base, raw.count)
            }
            biasBuf = buf
            biasPtr = buf.contents().assumingMemoryBound(to: Float.self)
        }
        let ds = HalfConvDataSource(
            cin: cin, cout: cout, kernelSize: k, stride: stride, applyRelu: applyRelu,
            weightsPtr: ohwiHalf, biasPtr: biasPtr)
        let conv = MPSCNNConvolution(device: runtime.device, weights: ds)
        conv.edgeMode = .zero
        conv.offset = MPSOffset(x: 0, y: 0, z: 0)
        // FP16 accumulators are ~25-31% faster on M1 Pro; restrict to
        // high-resolution Tail convs (cin <= 256) where visual parity stays
        // within the 0.0025 / 98.5% gate.
        conv.accumulatorPrecisionOption = (runtime.precision.isFP16Activation && cin <= 256) ? .half : .float
        return PreparedConv(
            cout: cout, cin: cin, kernelSize: k, stride: stride, pad: pad, applyRelu: applyRelu,
            mpsConv: conv, fp32Weight: nil, fp32Bias: biasBuf, fp16Weight: weightBuffer)
    }

    // MARK: - Pure Mathematical Transforms (Unit-Testable)

    static func transposeOIHWToOHWIFloat16(
        source: UnsafePointer<Float>,
        destination: UnsafeMutablePointer<BEN3Half.Storage>,
        cout: Int,
        cin: Int,
        kernelArea k2: Int
    ) {
        let perOut = cin * k2
        DispatchQueue.concurrentPerform(iterations: cout) { co in
            let srcOut = source.advanced(by: co * perOut)
            let dstOut = destination.advanced(by: co * perOut)
            for p in 0..<k2 {
                let dstRow = dstOut.advanced(by: p * cin)
                for ci in 0..<cin {
                    dstRow[ci] = BEN3Half.encodedBits(of: srcOut[ci * k2 + p])
                }
            }
        }
    }

    static func foldBatchNormParameters(
        convBias: [Float],
        runningMean: [Float],
        runningVar: [Float],
        gamma: [Float],
        beta: [Float],
        epsilon: Double = 1e-5
    ) -> (scales: [Float], foldedBias: [Float]) {
        let count = convBias.count
        var scales = [Float](repeating: 0, count: count)
        var foldedBias = [Float](repeating: 0, count: count)
        for c in 0..<count {
            let scale = Double(gamma[c]) / sqrt(Double(runningVar[c]) + epsilon)
            scales[c] = Float(scale)
            foldedBias[c] = Float((Double(convBias[c]) - Double(runningMean[c])) * scale + Double(beta[c]))
        }
        return (scales, foldedBias)
    }

    static func scaleWeightChannels(
        source: UnsafePointer<Float>,
        destination: UnsafeMutablePointer<Float>,
        scales: [Float],
        perChannelCount: Int
    ) {
        for c in 0..<scales.count {
            var s = scales[c]
            let offset = c * perChannelCount
            vDSP_vsmul(source.advanced(by: offset), 1, &s, destination.advanced(by: offset), 1, vDSP_Length(perChannelCount))
        }
    }

    static func remapStrideKernelConvTranspose(
        source: UnsafePointer<Float>,
        destination: UnsafeMutablePointer<Float>,
        cin: Int,
        cout: Int,
        stride s: Int
    ) {
        for co in 0..<cout {
            for ky in 0..<s {
                for kx in 0..<s {
                    let oc = co * s * s + ky * s + kx
                    let dstRow = destination.advanced(by: oc * cin)
                    for ci in 0..<cin {
                        dstRow[ci] = source[((ci * cout + co) * s + ky) * s + kx]
                    }
                }
            }
        }
    }

    static func remapConvTranspose4x4S2P1To3x3(
        source: UnsafePointer<Float>,
        destination: UnsafeMutablePointer<Float>,
        cin: Int,
        cout: Int
    ) {
        memset(destination, 0, cout * 4 * cin * 9 * MemoryLayout<Float>.size)
        for co in 0..<cout {
            for dy in 0..<2 {
                for dx in 0..<2 {
                    let oc = co * 4 + dy * 2 + dx
                    for ci in 0..<cin {
                        let srcBase = ((ci * cout + co) * 4) * 4
                        let dstBase = (oc * cin + ci) * 9
                        for ry in 0..<3 {
                            let ky = dy + 1 - 2 * (ry - 1)
                            guard ky >= 0 && ky < 4 else { continue }
                            for rx in 0..<3 {
                                let kx = dx + 1 - 2 * (rx - 1)
                                guard kx >= 0 && kx < 4 else { continue }
                                destination[dstBase + ry * 3 + rx] = source[srcBase + ky * 4 + kx]
                            }
                        }
                    }
                }
            }
        }
    }
}
