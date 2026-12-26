import Foundation
import Metal
import MetalPerformanceShaders

/// Native Metal DINOv3 ViT-B/16 encoder (12 layers, 768 hidden, 12 heads, half-RoPE, LayerScale).
/// Streams one layer at a time with 512-token chunked Attention/MLP, 2-pass 2.25 MiB attention
/// weights, FlashAttention-2, and per-channel INT8 storage on intermediate FP16 features (~31 MiB GPU peak).
final class DINOv3Encoder {
    struct Feature {
        let buffer: MTLBuffer
        let patchByteOffset: Int
        /// Non-nil when stored as per-channel symmetric INT8 (`buffer` is 3 MiB int8, `channelScales` is 768 floats).
        let channelScales: MTLBuffer?
        let shape: [Int]

        var isQuantizedInt8: Bool { channelScales != nil }

        func purge() {
            MetalRuntime.purgeBufferIfStandalone(buffer)
            if let s = channelScales { MetalRuntime.purgeBufferIfStandalone(s) }
        }
    }

    private struct LayerDescriptors {
        let index: Int
        let norm1Weight: String
        let norm1Bias: String
        let qWeight: String
        let qBias: String
        let kWeight: String
        let vWeight: String
        let vBias: String
        let oWeight: String
        let oBias: String
        let layerScale1: String
        let norm2Weight: String
        let norm2Bias: String
        let upWeight: String
        let upBias: String
        let downWeight: String
        let downBias: String
        let layerScale2: String
    }

    private let runtime: MetalRuntime
    private let patchWeightName: String
    private let patchBiasName: String
    private let clsTokenName: String
    private let registerTokensName: String
    private let layers: [LayerDescriptors]
    private let cosHalfBuf: MTLBuffer
    private let sinHalfBuf: MTLBuffer

    enum EncoderError: Error, CustomStringConvertible {
        case missingTensor(String)
        case invalidTensorType(String)
        case missingResult

        var description: String {
            switch self {
            case .missingTensor(let name):
                return "Checkpoint is missing encoder tensor \(name)."
            case .invalidTensorType(let name):
                return "Encoder tensor \(name) is not float32."
            case .missingResult:
                return "Metal encoder did not produce all selected feature maps."
            }
        }
    }

    /// Resolves the weight source once; every downstream decision
    /// (chunking, workspace, vector staging, GEMM operands) is a method
    /// on this value, not a re-test of the predicate.
    struct WeightSource {
        let isZeroCopy: Bool
        let chunkSize: Int

        init(isZeroCopy: Bool) {
            self.isZeroCopy = isZeroCopy
            self.chunkSize = isZeroCopy ? 2048 : 512
        }

        /// Pack-mmap binding for a weight, or nil when this source
        /// stages weights instead.
        func zeroCopyBuffer(named name: String, in weights: BEN3WeightStore, targetType: MPSDataType, device: MTLDevice) -> (buffer: MTLBuffer, offset: Int)? {
            guard isZeroCopy else { return nil }
            return weights.zeroCopyBuffer(named: name, targetType: targetType, device: device)
        }

        /// Group-64 INT8 descriptor for a weight, or nil when this
        /// source stages weights instead.
        func int8Descriptors(named name: String, in weights: BEN3WeightStore, device: MTLDevice) -> (buffer: MTLBuffer, dataOffset: Int, scaleOffset: Int, outer: Int, inner: Int)? {
            guard isZeroCopy else { return nil }
            return weights.zeroCopyInt8Descriptors(named: name, device: device)
        }
    }

    init(runtime: MetalRuntime, weights: BEN3WeightStore) throws {
        self.runtime = runtime

        func requireTensor(_ name: String) throws -> String {
            try weights.requireNativeTensor(named: name)
            return name
        }

        patchWeightName = try requireTensor("encoder.embeddings.patch_embeddings.weight")
        patchBiasName = try requireTensor("encoder.embeddings.patch_embeddings.bias")
        clsTokenName = try requireTensor("encoder.embeddings.cls_token")
        registerTokensName = try requireTensor("encoder.embeddings.register_tokens")

        layers = try (0..<BEN3ModelSpec.layerCount).map { layer in
            let prefix = "encoder.layer.\(layer)"
            return LayerDescriptors(
                index: layer,
                norm1Weight: try requireTensor("\(prefix).norm1.weight"),
                norm1Bias: try requireTensor("\(prefix).norm1.bias"),
                qWeight: try requireTensor("\(prefix).attention.q_proj.weight"),
                qBias: try requireTensor("\(prefix).attention.q_proj.bias"),
                kWeight: try requireTensor("\(prefix).attention.k_proj.weight"),
                vWeight: try requireTensor("\(prefix).attention.v_proj.weight"),
                vBias: try requireTensor("\(prefix).attention.v_proj.bias"),
                oWeight: try requireTensor("\(prefix).attention.o_proj.weight"),
                oBias: try requireTensor("\(prefix).attention.o_proj.bias"),
                layerScale1: try requireTensor("\(prefix).layer_scale1.lambda1"),
                norm2Weight: try requireTensor("\(prefix).norm2.weight"),
                norm2Bias: try requireTensor("\(prefix).norm2.bias"),
                upWeight: try requireTensor("\(prefix).mlp.up_proj.weight"),
                upBias: try requireTensor("\(prefix).mlp.up_proj.bias"),
                downWeight: try requireTensor("\(prefix).mlp.down_proj.weight"),
                downBias: try requireTensor("\(prefix).mlp.down_proj.bias"),
                layerScale2: try requireTensor("\(prefix).layer_scale2.lambda1")
            )
        }

        let (cosBuf, sinBuf) = try Self.makeHalfRotaryBuffers(device: runtime.device)
        self.cosHalfBuf = cosBuf
        self.sinHalfBuf = sinBuf
    }

    func run(image: PreparedRGBA8Image, weights: BEN3WeightStore) throws -> [Feature] {
        var owned: PreparedRGBA8Image? = image
        return try run(consumingImage: &owned, weights: weights)
    }

    /// Runs the 12-layer DINOv3 encoder and releases the 4 MiB CPU RGBA8 image immediately after
    /// uploading it to GPU before transformer layers execute.
    func run(consumingImage image: inout PreparedRGBA8Image?, weights: BEN3WeightStore) throws -> [Feature] {
        guard let inputImage = image else {
            throw MetalRuntime.RuntimeError.invalidTensorData
        }
        weights.waitForPageCachePrefetch()

        let seqLen = BEN3ModelSpec.sequenceTokenCount
        let patchCount = BEN3ModelSpec.imageTokenCount
        let prefixCount = BEN3ModelSpec.registerTokenCount + 1
        let hidden = BEN3ModelSpec.hiddenSize
        let mlpDim = hidden * 4
        let actType = runtime.precision.mpsDataType
        let elemBytes = runtime.precision.elementByteSize
        let isFP16 = runtime.precision.isFP16Activation
        let k = runtime.kernels
        // Zero-copy fast path: packed FP16 weights read directly from the mmap
        // (or group-64 INT8 dequantized on GPU). Falls back to the staging path
        // for .pth / .fp32 / .mixed and when the pack buffer is unavailable.
        let weightSource = WeightSource(isZeroCopy: isFP16 && (weights.zeroCopyBuffer(named: layers[0].qWeight, targetType: actType, device: runtime.device) != nil
            || weights.zeroCopyInt8Descriptors(named: layers[0].qWeight, device: runtime.device) != nil))
        let chunkSize = weightSource.chunkSize

        // Single in-place hidden state buffer xBuf (becomes feature 3 at layer 11).
        let xBuf = try runtime.makeSharedBuffer(byteLength: seqLen * hidden * elemBytes)

        // Stage 0: Patch embedding directly from 4 MiB RGBA8 (normalizes RGB on GPU).
        try autoreleasepool {
            let rgbaBytes = inputImage.size * inputImage.size * 4
            guard inputImage.rgba8.count == rgbaBytes else {
                throw MetalRuntime.RuntimeError.invalidTensorData
            }
            let imgBuf = try runtime.makeSharedBuffer(byteLength: rgbaBytes)
            let packedBuf = try runtime.makeSharedBuffer(byteLength: patchCount * hidden * elemBytes)
            let patchWBuf = try runtime.makeSharedBuffer(byteLength: hidden * hidden * elemBytes)
            let patchBBuf = try runtime.makeSharedBuffer(byteLength: hidden * MemoryLayout<Float>.size)
            defer {
                MetalRuntime.purgeBufferIfStandalone(imgBuf)
                MetalRuntime.purgeBufferIfStandalone(packedBuf)
                MetalRuntime.purgeBufferIfStandalone(patchWBuf)
                MetalRuntime.purgeBufferIfStandalone(patchBBuf)
            }

            inputImage.rgba8.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                memcpy(imgBuf.contents(), base, rgbaBytes)
            }
            image = nil
            if weightSource.isZeroCopy {
                // Zero-copy Stage 0: prefix tokens + patch projection weight stay in the
                // pack mmap; only the small patch bias is staged (it is read via kernel).
                try weights.copyTensor(named: patchBiasName, into: patchBBuf, targetType: .float32)
                if let clsZc = weightSource.zeroCopyBuffer(named: clsTokenName, in: weights, targetType: actType, device: runtime.device) {
                    memcpy(xBuf.contents(), clsZc.buffer.contents().advanced(by: clsZc.offset), hidden * elemBytes)
                } else {
                    try weights.copyTensor(named: clsTokenName, into: xBuf, byteOffset: 0, targetType: actType)
                }
                if let regZc = weightSource.zeroCopyBuffer(named: registerTokensName, in: weights, targetType: actType, device: runtime.device) {
                    memcpy(xBuf.contents().advanced(by: hidden * elemBytes),
                           regZc.buffer.contents().advanced(by: regZc.offset),
                           BEN3ModelSpec.registerTokenCount * hidden * elemBytes)
                } else {
                    try weights.copyTensor(named: registerTokensName, into: xBuf, byteOffset: hidden * elemBytes, targetType: actType)
                }
            } else {
                try weights.copyTensor(named: patchWeightName, into: patchWBuf, targetType: actType)
                try weights.copyTensor(named: patchBiasName, into: patchBBuf, targetType: .float32)
                try weights.copyTensor(named: clsTokenName, into: xBuf, byteOffset: 0, targetType: actType)
                try weights.copyTensor(named: registerTokensName, into: xBuf, byteOffset: hidden * elemBytes, targetType: actType)
            }
            let cb = try runtime.makeCommandBuffer()
            let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "patch pack")
            enc.setComputePipelineState(k.patchPackRGBA8)
            enc.setBuffer(imgBuf, offset: 0, index: 0)
            enc.setBuffer(packedBuf, offset: 0, index: 1)
            var imgSizeU = UInt32(BEN3ModelSpec.inputSize)
            var gridSizeU = UInt32(BEN3ModelSpec.patchGridSize)
            var meanVec = SIMD3<Float>(BEN3ModelSpec.imageMean[0], BEN3ModelSpec.imageMean[1], BEN3ModelSpec.imageMean[2])
            var invStdVec = SIMD3<Float>(
                1.0 / BEN3ModelSpec.imageStandardDeviation[0],
                1.0 / BEN3ModelSpec.imageStandardDeviation[1],
                1.0 / BEN3ModelSpec.imageStandardDeviation[2]
            )
            enc.setBytes(&imgSizeU, length: 4, index: 2)
            enc.setBytes(&gridSizeU, length: 4, index: 3)
            enc.setBytes(&meanVec, length: MemoryLayout<SIMD3<Float>>.stride, index: 4)
            enc.setBytes(&invStdVec, length: MemoryLayout<SIMD3<Float>>.stride, index: 5)
            enc.dispatchThreads(MTLSize(width: BEN3ModelSpec.inputSize, height: BEN3ModelSpec.inputSize, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            enc.endEncoding()

            let mmPatch = runtime.matrixMultiplication(
                transposeLeft: false, transposeRight: true,
                resultRows: patchCount, resultColumns: hidden, interiorColumns: hidden
            )
            let packedMat = MPSMatrix(buffer: packedBuf, descriptor: MPSMatrixDescriptor(rows: patchCount, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
            let weightMat: MPSMatrix
            if let zc = weightSource.zeroCopyBuffer(named: patchWeightName, in: weights, targetType: actType, device: runtime.device) {
                weightMat = MPSMatrix(buffer: zc.buffer, offset: zc.offset, descriptor: MPSMatrixDescriptor(rows: hidden, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
            } else {
                weightMat = MPSMatrix(buffer: patchWBuf, descriptor: MPSMatrixDescriptor(rows: hidden, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
            }
            let dstMat = MPSMatrix(buffer: xBuf, offset: prefixCount * hidden * elemBytes, descriptor: MPSMatrixDescriptor(rows: patchCount, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
            mmPatch.encode(commandBuffer: cb, leftMatrix: packedMat, rightMatrix: weightMat, resultMatrix: dstMat)

            let bEnc = try MetalRuntime.makeComputeEncoder(on: cb, label: "patch bias")
            bEnc.setComputePipelineState(k.addBias)
            bEnc.setBuffer(xBuf, offset: prefixCount * hidden * elemBytes, index: 0)
            bEnc.setBuffer(patchBBuf, offset: 0, index: 1)
            var rU = UInt32(patchCount); var cU = UInt32(hidden)
            bEnc.setBytes(&rU, length: 4, index: 2)
            bEnc.setBytes(&cU, length: 4, index: 3)
            bEnc.dispatchThreads(MTLSize(width: hidden / 4, height: patchCount, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            bEnc.endEncoding()

            cb.commit()
            cb.waitUntilCompleted()
            if let error = cb.error {
                throw MetalRuntime.RuntimeError.gpuExecutionFailed(error.localizedDescription)
            }
        }

        // Pre-allocate intermediate feature buffers (f0, f1, f2) right after xBuf at the bottom of
        // sharedHeap so freeing the upper encoder workspace leaves one contiguous free block for DPT.
        enum SavedFeatureSlot {
            case quantizedInt8(buffer: MTLBuffer, scales: MTLBuffer)
            case dense(buffer: MTLBuffer)
        }
        let savedSlotCount = max(0, BEN3ModelSpec.selectedFeatureLayers.count - 1)
        var savedFeatureSlots: [SavedFeatureSlot] = []
        savedFeatureSlots.reserveCapacity(savedSlotCount)
        for _ in 0..<savedSlotCount {
            if isFP16 {
                let buf = try runtime.makeSharedBuffer(byteLength: patchCount * hidden)
                let scales = try runtime.makeSharedBuffer(byteLength: hidden * MemoryLayout<Float>.size)
                savedFeatureSlots.append(.quantizedInt8(buffer: buf, scales: scales))
            } else {
                let buf = try runtime.makeSharedBuffer(byteLength: patchCount * hidden * elemBytes)
                savedFeatureSlots.append(.dense(buffer: buf))
            }
        }
        var nextSavedSlot = 0

        // Zero-copy workspace (FP16): bufNorm [seqLen, 768] (one LayerNorm per block),
        // slotKV [2*seqLen, 768] (K|V, later up projections), chunkB [chunkSize, 768],
        // plus a 4.5 MiB FP16 scratch for GPU INT8 dequantization. Staging path
        // keeps slotK/slotV/upOrAttnW/chunkA/chunkB as before.
        let projBytes = hidden * hidden * elemBytes
        let mlpWBytes = mlpDim * hidden * elemBytes
        let upChunkBytes = chunkSize * mlpDim * elemBytes
        let bufNorm: MTLBuffer?
        let slotKV: MTLBuffer?
        let int8Scratch: MTLBuffer?
        let slotK: MTLBuffer?
        let slotV: MTLBuffer?
        let upOrAttnW: MTLBuffer?
        let chunkA: MTLBuffer?
        let chunkB: MTLBuffer
        let bufQ: MTLBuffer?
        if weightSource.isZeroCopy {
            let kvPad = (seqLen + 31) & ~31
            bufNorm = try runtime.makeSharedBuffer(byteLength: max(seqLen * hidden, 12 * kvPad * 64) * elemBytes)
            slotKV = try runtime.makeSharedBuffer(byteLength: max(2 * 12 * kvPad * 64, chunkSize * mlpDim) * elemBytes)
            chunkB = try runtime.makeSharedBuffer(byteLength: seqLen * hidden * elemBytes)
            bufQ = try runtime.makeSharedBuffer(byteLength: seqLen * hidden * elemBytes)
            int8Scratch = try runtime.makeSharedBuffer(byteLength: mlpWBytes)
            slotK = nil
            slotV = nil
            upOrAttnW = nil
            chunkA = nil
        } else {
            bufNorm = nil
            slotKV = nil
            int8Scratch = nil
            bufQ = nil
            slotK = try runtime.makeSharedBuffer(byteLength: max(seqLen * hidden * elemBytes, mlpWBytes))
            slotV = try runtime.makeSharedBuffer(byteLength: max(seqLen * hidden * elemBytes, mlpWBytes))
            upOrAttnW = try runtime.makeSharedBuffer(byteLength: max(2 * projBytes, upChunkBytes))
            chunkA = try runtime.makeSharedBuffer(byteLength: chunkSize * hidden * elemBytes)
            chunkB = try runtime.makeSharedBuffer(byteLength: chunkSize * hidden * elemBytes)
        }
        // Zero-copy mode reads 1D vector weights straight from the pack
        // mmap (see `zeroCopyVector`); only the staging path stages vecBufs.
        let vecBufCount = weightSource.isZeroCopy ? 0 : 1
        var vecBufs: [MTLBuffer] = []
        vecBufs.reserveCapacity(vecBufCount)
        for _ in 0..<vecBufCount {
            vecBufs.append(try runtime.makeSharedBuffer(byteLength: (10 * hidden + mlpDim) * MemoryLayout<Float>.size))
        }
        defer {
            if let b = bufNorm { MetalRuntime.purgeBufferIfStandalone(b) }
            if let b = slotKV { MetalRuntime.purgeBufferIfStandalone(b) }
            if let b = bufQ { MetalRuntime.purgeBufferIfStandalone(b) }
            if let b = int8Scratch { MetalRuntime.purgeBufferIfStandalone(b) }
            if let b = slotK { MetalRuntime.purgeBufferIfStandalone(b) }
            if let b = slotV { MetalRuntime.purgeBufferIfStandalone(b) }
            if let b = upOrAttnW { MetalRuntime.purgeBufferIfStandalone(b) }
            if let b = chunkA { MetalRuntime.purgeBufferIfStandalone(b) }
            MetalRuntime.purgeBufferIfStandalone(chunkB)
            for b in vecBufs { MetalRuntime.purgeBufferIfStandalone(b) }
        }

        let f32 = MemoryLayout<Float>.size
        let offNorm1W = 0
        let offNorm1B = hidden * f32
        let offQBias = 2 * hidden * f32
        let offVBias = 3 * hidden * f32
        let offOBias = 4 * hidden * f32
        let offLS1 = 5 * hidden * f32
        let offNorm2W = 6 * hidden * f32
        let offNorm2B = 7 * hidden * f32
        let offUpBias = 8 * hidden * f32
        let offDownBias = (8 * hidden + mlpDim) * f32
        let offLS2 = (9 * hidden + mlpDim) * f32

        let scaleLog2 = Float((1.0 / sqrt(Double(BEN3ModelSpec.headSize))) * 1.4426950408889634)

        var selectedFeatures: [Feature] = []
        selectedFeatures.reserveCapacity(BEN3ModelSpec.selectedFeatureLayers.count)
        let selectedSet = Set(BEN3ModelSpec.selectedFeatureLayers)
        let lastSelectedLayer = BEN3ModelSpec.selectedFeatureLayers.last ?? (BEN3ModelSpec.layerCount - 1)

        // Helper: resolve a GEMM right operand for a weight name — zero-copy pack
        // buffer, GPU-dequantized int8 scratch (encoded into `cb` first), or the
        // staged upOrAttnW/slotK/slotV buffer. Returns nil only when `cb` is nil
        // and the weight must be staged by the caller.
        func weightMatrix(
            _ name: String,
            cb: MTLCommandBuffer?,
            rows: Int,
            cols: Int,
            rowBytes: Int,
            stagedBuffer: MTLBuffer?,
            stagedOffset: Int
        ) throws -> MPSMatrix {
            if let zc = weightSource.zeroCopyBuffer(named: name, in: weights, targetType: actType, device: runtime.device) {
                return MPSMatrix(buffer: zc.buffer, offset: zc.offset,
                                 descriptor: MPSMatrixDescriptor(rows: rows, columns: cols, rowBytes: rowBytes, dataType: actType))
            }
            if let d = weightSource.int8Descriptors(named: name, in: weights, device: runtime.device), let scratch = int8Scratch {
                    // Dequantize this one weight on GPU into the scratch; the GEMM reads
                    // scratch (rows=d.outer, cols=d.inner, rowBytes=d.inner*elemBytes).
                    // NOTE: caller must not interleave another dequant of the same
                    // scratch before this GEMM reads it.
                    if let cb {
                        try encodeDequantizeGroup64I8(cb: cb, desc: d, dst: scratch)
                    }
                    return MPSMatrix(buffer: scratch, offset: 0,
                                     descriptor: MPSMatrixDescriptor(rows: d.outer, columns: d.inner, rowBytes: d.inner * elemBytes, dataType: actType))
                }
            guard let stagedBuffer else {
                throw MetalRuntime.RuntimeError.invalidTensorData
            }
            return MPSMatrix(buffer: stagedBuffer, offset: stagedOffset,
                             descriptor: MPSMatrixDescriptor(rows: rows, columns: cols, rowBytes: rowBytes, dataType: actType))
        }

        var vecBufIndex = 0
        func stageVectorWeights(_ layer: LayerDescriptors) throws {
            let vecBuf = vecBufs[vecBufIndex % vecBufs.count]
            try loadParallel([
                {
                    try weights.copyTensor(named: layer.norm1Weight, into: vecBuf, byteOffset: offNorm1W, targetType: .float32)
                    try weights.copyTensor(named: layer.norm1Bias, into: vecBuf, byteOffset: offNorm1B, targetType: .float32)
                    try weights.copyTensor(named: layer.qBias, into: vecBuf, byteOffset: offQBias, targetType: .float32)
                    try weights.copyTensor(named: layer.vBias, into: vecBuf, byteOffset: offVBias, targetType: .float32)
                    try weights.copyTensor(named: layer.oBias, into: vecBuf, byteOffset: offOBias, targetType: .float32)
                    try weights.copyTensor(named: layer.layerScale1, into: vecBuf, byteOffset: offLS1, targetType: .float32)
                    try weights.copyTensor(named: layer.norm2Weight, into: vecBuf, byteOffset: offNorm2W, targetType: .float32)
                    try weights.copyTensor(named: layer.norm2Bias, into: vecBuf, byteOffset: offNorm2B, targetType: .float32)
                    try weights.copyTensor(named: layer.upBias, into: vecBuf, byteOffset: offUpBias, targetType: .float32)
                    try weights.copyTensor(named: layer.downBias, into: vecBuf, byteOffset: offDownBias, targetType: .float32)
                    try weights.copyTensor(named: layer.layerScale2, into: vecBuf, byteOffset: offLS2, targetType: .float32)
                }
            ])
            vecBufIndex += 1
        }
        // Zero-copy mode: 1D vector weights stay in the pack mmap and the
        // encoders bind them directly, so there is no vecBuf to stage and
        // no CPU-GPU wait between layers. Non-batch (4) CBs commit async;
        // the final one waits and checks every committed CB's error.
        var committedCBs: [MTLCommandBuffer] = []
        var pendingLayerCB: MTLCommandBuffer?
        func commitPendingLayerCB(final: Bool = false) throws {
            if let cb = pendingLayerCB {
                cb.commit()
                committedCBs.append(cb)
                pendingLayerCB = nil
            }
            if final {
                committedCBs.last?.waitUntilCompleted()
                for committed in committedCBs {
                    if let error = committed.error {
                        throw MetalRuntime.RuntimeError.gpuExecutionFailed(error.localizedDescription)
                    }
                }
                committedCBs.removeAll(keepingCapacity: true)
            }
        }
        func zeroCopyVector(_ name: String) throws -> (buffer: MTLBuffer, offset: Int) {
            guard let zc = weightSource.zeroCopyBuffer(named: name, in: weights, targetType: .float32, device: runtime.device) else {
                throw MetalRuntime.RuntimeError.invalidTensorData
            }
            return zc
        }

        for layer in layers {
            // Staging path: stage this layer's 1D vector weights once per
            // layer, then read the staged vecBuf for the whole layer.
            // Zero-copy path: vectors bind straight from the pack mmap.
            let vecBuf: MTLBuffer?
            if weightSource.isZeroCopy {
                vecBuf = nil
            } else {
                try stageVectorWeights(layer)
                vecBuf = vecBufs[(vecBufIndex - 1) % vecBufs.count]
            }
            if weightSource.isZeroCopy, let bufNorm, let slotKV, let bufQ {
                var cb: MTLCommandBuffer
                if let existing = pendingLayerCB {
                    cb = existing
                } else {
                    cb = try runtime.makeCommandBuffer()
                    pendingLayerCB = cb
                }
                let kvPad = (seqLen + 31) & ~31
                let kvHeadBytes = 12 * kvPad * 64 * elemBytes
                let norm1W = try zeroCopyVector(layer.norm1Weight)
                let norm1B = try zeroCopyVector(layer.norm1Bias)
                try encodeLayerNorm(cb: cb, src: xBuf, srcOffset: 0, dst: bufNorm, gamma: norm1W, beta: norm1B, rows: seqLen)
                let normFull = MPSMatrix(buffer: bufNorm, descriptor: MPSMatrixDescriptor(rows: seqLen, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                let mmKV = runtime.matrixMultiplication(transposeLeft: false, transposeRight: true, resultRows: seqLen, resultColumns: hidden, interiorColumns: hidden)
                let wk = try weightMatrix(layer.kWeight, cb: cb, rows: hidden, cols: hidden, rowBytes: hidden * elemBytes, stagedBuffer: nil, stagedOffset: 0)
                let kOut = MPSMatrix(buffer: bufQ, descriptor: MPSMatrixDescriptor(rows: seqLen, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                mmKV.encode(commandBuffer: cb, leftMatrix: normFull, rightMatrix: wk, resultMatrix: kOut)
                let qBiasZc = try zeroCopyVector(layer.qBias)
                try encodeBiasRoPEToHeads(cb: cb, src: bufQ, dst: slotKV, bias: qBiasZc, rows: seqLen, hasBias: false, scale: 1.0)
                let wv = try weightMatrix(layer.vWeight, cb: cb, rows: hidden, cols: hidden, rowBytes: hidden * elemBytes, stagedBuffer: nil, stagedOffset: 0)
                mmKV.encode(commandBuffer: cb, leftMatrix: normFull, rightMatrix: wv, resultMatrix: kOut)
                let vBiasZc = try zeroCopyVector(layer.vBias)
                try encodeAddBiasToHeads(cb: cb, src: bufQ, dst: slotKV, dstOffset: kvHeadBytes, bias: vBiasZc, rows: seqLen)

                let wq = try weightMatrix(layer.qWeight, cb: cb, rows: hidden, cols: hidden, rowBytes: hidden * elemBytes, stagedBuffer: nil, stagedOffset: 0)
                mmKV.encode(commandBuffer: cb, leftMatrix: normFull, rightMatrix: wq, resultMatrix: kOut)
                try encodeBiasRoPEToHeads(cb: cb, src: bufQ, dst: bufNorm, bias: qBiasZc, rows: seqLen, hasBias: true, scale: 1.0)
                let faEnc = try MetalRuntime.makeComputeEncoder(on: cb, label: "FlashAttentionHeads")
                faEnc.setComputePipelineState(k.flashAttnHeads)
                faEnc.setBuffer(bufNorm, offset: 0, index: 0)
                faEnc.setBuffer(slotKV, offset: 0, index: 1)
                faEnc.setBuffer(slotKV, offset: kvHeadBytes, index: 2)
                faEnc.setBuffer(bufQ, offset: 0, index: 3)
                var qLenU = UInt32(seqLen)
                var kvStrideU = UInt32(kvPad)
                faEnc.setBytes(&qLenU, length: 4, index: 4)
                faEnc.setBytes(&kvStrideU, length: 4, index: 5)
                var kvLenU = UInt32(seqLen)
                faEnc.setBytes(&kvLenU, length: 4, index: 6)
                var sc7 = scaleLog2
                faEnc.setBytes(&sc7, length: 4, index: 7)
                faEnc.dispatchThreadgroups(
                    MTLSize(width: (seqLen + 63) / 64, height: BEN3ModelSpec.headCount, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                faEnc.endEncoding()
                let oMat = MPSMatrix(buffer: bufQ, descriptor: MPSMatrixDescriptor(rows: seqLen, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                let projMat = MPSMatrix(buffer: bufNorm, descriptor: MPSMatrixDescriptor(rows: seqLen, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                let wo = try weightMatrix(layer.oWeight, cb: cb, rows: hidden, cols: hidden, rowBytes: hidden * elemBytes, stagedBuffer: nil, stagedOffset: 0)
                mmKV.encode(commandBuffer: cb, leftMatrix: oMat, rightMatrix: wo, resultMatrix: projMat)
                let oBiasZc = try zeroCopyVector(layer.oBias)
                let layerScale1Zc = try zeroCopyVector(layer.layerScale1)
                try encodeResidual(cb: cb, dst: xBuf, dstOffset: 0, proj: bufNorm, bias: oBiasZc, layerScale: layerScale1Zc, rows: seqLen, cols: hidden)

                // MLP: norm2 once (full 4101), then 2 chunks writing up into
                // slotKV (K/V are dead) and down into chunkB.
                let norm2W = try zeroCopyVector(layer.norm2Weight)
                let norm2B = try zeroCopyVector(layer.norm2Bias)
                try encodeLayerNorm(cb: cb, src: xBuf, srcOffset: 0, dst: bufNorm, gamma: norm2W, beta: norm2B, rows: seqLen)
                var rowStart = 0
                while rowStart < seqLen {
                    let rows = min(chunkSize, seqLen - rowStart)
                    let rowByteOff = rowStart * hidden * elemBytes
                    // slotKV holds ONE chunk's up projection at offset 0
                    // (K/V are dead by the MLP phase); the down GEMM consumes
                    // it before the next chunk overwrites it.
                    let mmUp = runtime.matrixMultiplication(transposeLeft: false, transposeRight: true, resultRows: rows, resultColumns: mlpDim, interiorColumns: hidden)
                    let normChunk = MPSMatrix(buffer: bufNorm, offset: rowByteOff, descriptor: MPSMatrixDescriptor(rows: rows, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                    let upMat = MPSMatrix(buffer: slotKV, offset: 0, descriptor: MPSMatrixDescriptor(rows: rows, columns: mlpDim, rowBytes: mlpDim * elemBytes, dataType: actType))
                    let wUp = try weightMatrix(layer.upWeight, cb: cb, rows: mlpDim, cols: hidden, rowBytes: hidden * elemBytes, stagedBuffer: nil, stagedOffset: 0)
                    mmUp.encode(commandBuffer: cb, leftMatrix: normChunk, rightMatrix: wUp, resultMatrix: upMat)
                    let gEnc = try MetalRuntime.makeComputeEncoder(on: cb, label: "GELU")
                    gEnc.setComputePipelineState(k.biasGelu)
                    gEnc.setBuffer(slotKV, offset: 0, index: 0)
                    let upBiasZc = try zeroCopyVector(layer.upBias)
                    gEnc.setBuffer(upBiasZc.buffer, offset: upBiasZc.offset, index: 1)
                    var rU = UInt32(rows); var cU = UInt32(mlpDim)
                    gEnc.setBytes(&rU, length: 4, index: 2)
                    gEnc.setBytes(&cU, length: 4, index: 3)
                    gEnc.dispatchThreads(MTLSize(width: mlpDim / 4, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                    gEnc.endEncoding()
                    let mmDown = runtime.matrixMultiplication(transposeLeft: false, transposeRight: true, resultRows: rows, resultColumns: hidden, interiorColumns: mlpDim)
                    let downMat = MPSMatrix(buffer: chunkB, descriptor: MPSMatrixDescriptor(rows: rows, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                    let wDown = try weightMatrix(layer.downWeight, cb: cb, rows: hidden, cols: mlpDim, rowBytes: mlpDim * elemBytes, stagedBuffer: nil, stagedOffset: 0)
                    mmDown.encode(commandBuffer: cb, leftMatrix: upMat, rightMatrix: wDown, resultMatrix: downMat)
                    let downBiasZc = try zeroCopyVector(layer.downBias)
                    let layerScale2Zc = try zeroCopyVector(layer.layerScale2)
                    try encodeResidual(cb: cb, dst: xBuf, dstOffset: rowByteOff, proj: chunkB, bias: downBiasZc, layerScale: layerScale2Zc, rows: rows, cols: hidden)
                    rowStart += rows
                }

                if selectedSet.contains(layer.index) {
                    if layer.index == lastSelectedLayer {
                        selectedFeatures.append(Feature(buffer: xBuf, patchByteOffset: prefixCount * hidden * elemBytes, channelScales: nil, shape: [1, patchCount, hidden]))
                    } else {
                        let slot = savedFeatureSlots[nextSavedSlot]
                        nextSavedSlot += 1
                        if case .quantizedInt8(let featI8Buf, let scalesBuf) = slot {
                            let qEnc = try MetalRuntime.makeComputeEncoder(on: cb, label: "feature quantize")
                            qEnc.setComputePipelineState(k.quantizeFeaturesChI8PSO)
                            qEnc.setBuffer(xBuf, offset: prefixCount * hidden * elemBytes, index: 0)
                            qEnc.setBuffer(featI8Buf, offset: 0, index: 1)
                            qEnc.setBuffer(scalesBuf, offset: 0, index: 2)
                            var tokCountU = UInt32(patchCount)
                            qEnc.setBytes(&tokCountU, length: 4, index: 3)
                            qEnc.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
                            qEnc.endEncoding()
                            selectedFeatures.append(Feature(buffer: featI8Buf, patchByteOffset: 0, channelScales: scalesBuf, shape: [1, patchCount, hidden]))
                        }
                    }
                }
                if (layer.index + 1) % 4 == 0 {
                    try commitPendingLayerCB()
                }
                continue
            }

            // Staging fallback (.pth / .fp32 / .mixed / zero-copy unavailable).
            // `vecBuf` is non-nil exactly on this path (see loop head).
            guard let slotK, let slotV, let upOrAttnW, let chunkA, let vecBuf else {
                throw MetalRuntime.RuntimeError.invalidTensorData
            }
            try loadParallel([
                { try weights.copyTensor(named: layer.kWeight, into: upOrAttnW, byteOffset: 0, targetType: actType) },
                { try weights.copyTensor(named: layer.vWeight, into: upOrAttnW, byteOffset: projBytes, targetType: actType) }
            ])
            try autoreleasepool {
                let cb = try runtime.makeCommandBuffer()
                let wkMat = MPSMatrix(buffer: upOrAttnW, offset: 0, descriptor: MPSMatrixDescriptor(rows: hidden, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                let wvMat = MPSMatrix(buffer: upOrAttnW, offset: projBytes, descriptor: MPSMatrixDescriptor(rows: hidden, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                var rowStart = 0
                while rowStart < seqLen {
                    let rows = min(chunkSize, seqLen - rowStart)
                    let rowByteOff = rowStart * hidden * elemBytes
                    try encodeLayerNorm(cb: cb, src: xBuf, srcOffset: rowByteOff, dst: chunkA, gammaOffset: offNorm1W, betaOffset: offNorm1B, vecBuf: vecBuf, rows: rows)
                    let mm = runtime.matrixMultiplication(transposeLeft: false, transposeRight: true, resultRows: rows, resultColumns: hidden, interiorColumns: hidden)
                    let normMat = MPSMatrix(buffer: chunkA, descriptor: MPSMatrixDescriptor(rows: rows, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                    let kMat = MPSMatrix(buffer: slotK, offset: rowByteOff, descriptor: MPSMatrixDescriptor(rows: rows, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                    let vMat = MPSMatrix(buffer: slotV, offset: rowByteOff, descriptor: MPSMatrixDescriptor(rows: rows, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                    mm.encode(commandBuffer: cb, leftMatrix: normMat, rightMatrix: wkMat, resultMatrix: kMat)
                    try encodeBiasRoPE(cb: cb, data: slotK, dataOffset: rowByteOff, biasBuf: vecBuf, biasOffset: offQBias, rows: rows, tokenOffset: rowStart, hasBias: false)
                    mm.encode(commandBuffer: cb, leftMatrix: normMat, rightMatrix: wvMat, resultMatrix: vMat)
                    try encodeAddBias(cb: cb, data: slotV, dataOffset: rowByteOff, biasBuf: vecBuf, biasOffset: offVBias, rows: rows, cols: hidden)
                    rowStart += rows
                }
                cb.commit(); cb.waitUntilCompleted()
                if let error = cb.error { throw MetalRuntime.RuntimeError.gpuExecutionFailed(error.localizedDescription) }
            }
            try loadParallel([
                { try weights.copyTensor(named: layer.qWeight, into: upOrAttnW, byteOffset: 0, targetType: actType) },
                { try weights.copyTensor(named: layer.oWeight, into: upOrAttnW, byteOffset: projBytes, targetType: actType) }
            ])
            try autoreleasepool {
                let cb = try runtime.makeCommandBuffer()
                let wqMat = MPSMatrix(buffer: upOrAttnW, offset: 0, descriptor: MPSMatrixDescriptor(rows: hidden, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                let woMat = MPSMatrix(buffer: upOrAttnW, offset: projBytes, descriptor: MPSMatrixDescriptor(rows: hidden, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                var rowStart = 0
                while rowStart < seqLen {
                    let rows = min(chunkSize, seqLen - rowStart)
                    let rowByteOff = rowStart * hidden * elemBytes
                    try encodeLayerNorm(cb: cb, src: xBuf, srcOffset: rowByteOff, dst: chunkA, gammaOffset: offNorm1W, betaOffset: offNorm1B, vecBuf: vecBuf, rows: rows)
                    let mm = runtime.matrixMultiplication(transposeLeft: false, transposeRight: true, resultRows: rows, resultColumns: hidden, interiorColumns: hidden)
                    let normMat = MPSMatrix(buffer: chunkA, descriptor: MPSMatrixDescriptor(rows: rows, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                    let qMat = MPSMatrix(buffer: chunkB, descriptor: MPSMatrixDescriptor(rows: rows, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                    mm.encode(commandBuffer: cb, leftMatrix: normMat, rightMatrix: wqMat, resultMatrix: qMat)
                    try encodeBiasRoPE(cb: cb, data: chunkB, dataOffset: 0, biasBuf: vecBuf, biasOffset: offQBias, rows: rows, tokenOffset: rowStart, hasBias: true)
                    let faEnc = try MetalRuntime.makeComputeEncoder(on: cb, label: "FlashAttention")
                    faEnc.setComputePipelineState(k.flashAttn)
                    faEnc.setBuffer(chunkB, offset: 0, index: 0)
                    faEnc.setBuffer(slotK, offset: 0, index: 1)
                    faEnc.setBuffer(slotV, offset: 0, index: 2)
                    faEnc.setBuffer(chunkA, offset: 0, index: 3)
                    var qLenU = UInt32(rows); var kvLenU = UInt32(seqLen); var sc = scaleLog2
                    faEnc.setBytes(&qLenU, length: 4, index: 4)
                    faEnc.setBytes(&kvLenU, length: 4, index: 5)
                    faEnc.setBytes(&sc, length: 4, index: 6)
                    faEnc.dispatchThreadgroups(
                        MTLSize(width: (rows + 31) / 32, height: BEN3ModelSpec.headCount, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )
                    faEnc.endEncoding()
                    let oMat = MPSMatrix(buffer: chunkA, descriptor: MPSMatrixDescriptor(rows: rows, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                    let projMat = MPSMatrix(buffer: chunkB, descriptor: MPSMatrixDescriptor(rows: rows, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                    mm.encode(commandBuffer: cb, leftMatrix: oMat, rightMatrix: woMat, resultMatrix: projMat)
                    try encodeResidual(cb: cb, dst: xBuf, dstOffset: rowByteOff, proj: chunkB, biasBuf: vecBuf, biasOffset: offOBias, lsOffset: offLS1, rows: rows, cols: hidden)
                    rowStart += rows
                }
                cb.commit(); cb.waitUntilCompleted()
                if let error = cb.error { throw MetalRuntime.RuntimeError.gpuExecutionFailed(error.localizedDescription) }
            }
            try loadParallel([
                { try weights.copyTensor(named: layer.upWeight, into: slotK, byteOffset: 0, targetType: actType) },
                { try weights.copyTensor(named: layer.downWeight, into: slotV, byteOffset: 0, targetType: actType) }
            ])
            try autoreleasepool {
                let cb = try runtime.makeCommandBuffer()
                let wUpMat = MPSMatrix(buffer: slotK, descriptor: MPSMatrixDescriptor(rows: mlpDim, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                let wDownMat = MPSMatrix(buffer: slotV, descriptor: MPSMatrixDescriptor(rows: hidden, columns: mlpDim, rowBytes: mlpDim * elemBytes, dataType: actType))
                var rowStart = 0
                while rowStart < seqLen {
                    let rows = min(chunkSize, seqLen - rowStart)
                    let rowByteOff = rowStart * hidden * elemBytes
                    try encodeLayerNorm(cb: cb, src: xBuf, srcOffset: rowByteOff, dst: chunkA, gammaOffset: offNorm2W, betaOffset: offNorm2B, vecBuf: vecBuf, rows: rows)
                    let mmUp = runtime.matrixMultiplication(transposeLeft: false, transposeRight: true, resultRows: rows, resultColumns: mlpDim, interiorColumns: hidden)
                    let normMat = MPSMatrix(buffer: chunkA, descriptor: MPSMatrixDescriptor(rows: rows, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                    let upMat = MPSMatrix(buffer: upOrAttnW, descriptor: MPSMatrixDescriptor(rows: rows, columns: mlpDim, rowBytes: mlpDim * elemBytes, dataType: actType))
                    mmUp.encode(commandBuffer: cb, leftMatrix: normMat, rightMatrix: wUpMat, resultMatrix: upMat)
                    let gEnc = try MetalRuntime.makeComputeEncoder(on: cb, label: "GELU")
                    gEnc.setComputePipelineState(k.biasGelu)
                    gEnc.setBuffer(upOrAttnW, offset: 0, index: 0)
                    gEnc.setBuffer(vecBuf, offset: offUpBias, index: 1)
                    var rU = UInt32(rows); var cU = UInt32(mlpDim)
                    gEnc.setBytes(&rU, length: 4, index: 2)
                    gEnc.setBytes(&cU, length: 4, index: 3)
                    gEnc.dispatchThreads(MTLSize(width: mlpDim / 4, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                    gEnc.endEncoding()
                    let mmDown = runtime.matrixMultiplication(transposeLeft: false, transposeRight: true, resultRows: rows, resultColumns: hidden, interiorColumns: mlpDim)
                    let downMat = MPSMatrix(buffer: chunkB, descriptor: MPSMatrixDescriptor(rows: rows, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                    mmDown.encode(commandBuffer: cb, leftMatrix: upMat, rightMatrix: wDownMat, resultMatrix: downMat)
                    try encodeResidual(cb: cb, dst: xBuf, dstOffset: rowByteOff, proj: chunkB, biasBuf: vecBuf, biasOffset: offDownBias, lsOffset: offLS2, rows: rows, cols: hidden)
                    rowStart += rows
                }
                if selectedSet.contains(layer.index) {
                    if layer.index == lastSelectedLayer {
                        selectedFeatures.append(Feature(buffer: xBuf, patchByteOffset: prefixCount * hidden * elemBytes, channelScales: nil, shape: [1, patchCount, hidden]))
                    } else {
                        let slot = savedFeatureSlots[nextSavedSlot]
                        nextSavedSlot += 1
                        switch slot {
                        case .quantizedInt8(let featI8Buf, let scalesBuf):
                            let qEnc = try MetalRuntime.makeComputeEncoder(on: cb, label: "feature quantize")
                            qEnc.setComputePipelineState(k.quantizeFeaturesChI8PSO)
                            qEnc.setBuffer(xBuf, offset: prefixCount * hidden * elemBytes, index: 0)
                            qEnc.setBuffer(featI8Buf, offset: 0, index: 1)
                            qEnc.setBuffer(scalesBuf, offset: 0, index: 2)
                            var tokCountU = UInt32(patchCount)
                            qEnc.setBytes(&tokCountU, length: 4, index: 3)
                            qEnc.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
                            qEnc.endEncoding()
                            selectedFeatures.append(Feature(buffer: featI8Buf, patchByteOffset: 0, channelScales: scalesBuf, shape: [1, patchCount, hidden]))
                        case .dense(let featBuf):
                            let featBytes = patchCount * hidden * elemBytes
                            let blit = try MetalRuntime.makeBlitEncoder(on: cb, label: "feature copy blit")
                            blit.copy(from: xBuf, sourceOffset: prefixCount * hidden * elemBytes, to: featBuf, destinationOffset: 0, size: featBytes)
                            blit.endEncoding()
                            selectedFeatures.append(Feature(buffer: featBuf, patchByteOffset: 0, channelScales: nil, shape: [1, patchCount, hidden]))
                        }
                    }
                }
                cb.commit(); cb.waitUntilCompleted()
                if let error = cb.error { throw MetalRuntime.RuntimeError.gpuExecutionFailed(error.localizedDescription) }
            }
        }

        try commitPendingLayerCB(final: true)

        guard selectedFeatures.count == BEN3ModelSpec.selectedFeatureLayers.count else {
            throw EncoderError.missingResult
        }
        return selectedFeatures
    }

    // MARK: - Compute Encoder Helpers

    private func encodeLayerNorm(
        cb: MTLCommandBuffer,
        src: MTLBuffer,
        srcOffset: Int,
        dst: MTLBuffer,
        gamma: (buffer: MTLBuffer, offset: Int),
        beta: (buffer: MTLBuffer, offset: Int),
        rows: Int
    ) throws {
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "LayerNorm")
        let k = runtime.kernels
        enc.setComputePipelineState(k.layerNorm)
        enc.setBuffer(src, offset: srcOffset, index: 0)
        enc.setBuffer(dst, offset: 0, index: 1)
        enc.setBuffer(gamma.buffer, offset: gamma.offset, index: 2)
        enc.setBuffer(beta.buffer, offset: beta.offset, index: 3)
        var rU = UInt32(rows)
        enc.setBytes(&rU, length: 4, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 192, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// GPU-side group-64 INT8 dequantization of one packed weight into an FP16
    /// scratch buffer, encoded inline in the caller's command buffer.
    private func encodeDequantizeGroup64I8(
        cb: MTLCommandBuffer,
        desc: (buffer: MTLBuffer, dataOffset: Int, scaleOffset: Int, outer: Int, inner: Int),
        dst: MTLBuffer
    ) throws {
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "dequantizeGroup64")
        enc.setComputePipelineState(runtime.kernels.dequantizeGroup64I8)
        enc.setBuffer(desc.buffer, offset: desc.dataOffset, index: 0)
        enc.setBuffer(desc.buffer, offset: desc.scaleOffset, index: 1)
        enc.setBuffer(dst, offset: 0, index: 2)
        var outerU = UInt32(desc.outer)
        var innerU = UInt32(desc.inner)
        enc.setBytes(&outerU, length: 4, index: 3)
        enc.setBytes(&innerU, length: 4, index: 4)
        enc.dispatchThreads(
            MTLSize(width: (desc.inner + 3) / 4, height: desc.outer, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    private func encodeBiasRoPE(
        cb: MTLCommandBuffer,
        data: MTLBuffer,
        dataOffset: Int,
        bias: (buffer: MTLBuffer, offset: Int),
        rows: Int,
        tokenOffset: Int,
        hasBias: Bool
    ) throws {
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "BiasRoPE")
        let k = runtime.kernels
        enc.setComputePipelineState(k.biasRoPE)
        enc.setBuffer(data, offset: dataOffset, index: 0)
        enc.setBuffer(bias.buffer, offset: bias.offset, index: 1)
        enc.setBuffer(cosHalfBuf, offset: 0, index: 2)
        enc.setBuffer(sinHalfBuf, offset: 0, index: 3)
        var rU = UInt32(rows)
        var tokOffU = UInt32(tokenOffset)
        var hasBiasU: UInt32 = hasBias ? 1 : 0
        enc.setBytes(&rU, length: 4, index: 4)
        enc.setBytes(&tokOffU, length: 4, index: 5)
        enc.setBytes(&hasBiasU, length: 4, index: 6)
        enc.dispatchThreads(MTLSize(width: 384, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
    }

    private func encodeAddBias(
        cb: MTLCommandBuffer,
        data: MTLBuffer,
        dataOffset: Int,
        bias: (buffer: MTLBuffer, offset: Int),
        rows: Int,
        cols: Int
    ) throws {
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "AddBias")
        let k = runtime.kernels
        enc.setComputePipelineState(k.addBias)
        enc.setBuffer(data, offset: dataOffset, index: 0)
        enc.setBuffer(bias.buffer, offset: bias.offset, index: 1)
        var rU = UInt32(rows); var cU = UInt32(cols)
        enc.setBytes(&rU, length: 4, index: 2)
        enc.setBytes(&cU, length: 4, index: 3)
        enc.dispatchThreads(MTLSize(width: cols / 4, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
    }

    /// FP16-only: [rows, 768] row-major src -> head-contiguous dst
    /// [12, paddedRows, 64], with optional bias, exact half-RoPE, and
    /// optional pre-scale (scaleLog2 for Q, 1.0 for K). Padding rows are
    /// zero-filled by the kernel.
    private func encodeBiasRoPEToHeads(
        cb: MTLCommandBuffer,
        src: MTLBuffer,
        dst: MTLBuffer,
        bias: (buffer: MTLBuffer, offset: Int),
        rows: Int,
        hasBias: Bool,
        scale: Float
    ) throws {
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "BiasRoPEToHeads")
        let k = runtime.kernels
        enc.setComputePipelineState(k.biasRoPEToHeads)
        enc.setBuffer(src, offset: 0, index: 0)
        enc.setBuffer(dst, offset: 0, index: 1)
        enc.setBuffer(bias.buffer, offset: bias.offset, index: 2)
        enc.setBuffer(cosHalfBuf, offset: 0, index: 3)
        enc.setBuffer(sinHalfBuf, offset: 0, index: 4)
        var rU = UInt32(rows)
        var pU = UInt32((rows + 31) & ~31)
        var hasBiasU: UInt32 = hasBias ? 1 : 0
        var scaleV = scale
        enc.setBytes(&rU, length: 4, index: 5)
        enc.setBytes(&pU, length: 4, index: 6)
        enc.setBytes(&hasBiasU, length: 4, index: 7)
        enc.setBytes(&scaleV, length: 4, index: 8)
        enc.dispatchThreads(MTLSize(width: 32, height: (rows + 31) & ~31, depth: 12), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
    }

    /// FP16-only: [rows, 768] row-major src + bias[768] -> head-contiguous
    /// dst [12, paddedRows, 64] (padding rows zero-filled by the kernel).
    private func encodeAddBiasToHeads(
        cb: MTLCommandBuffer,
        src: MTLBuffer,
        dst: MTLBuffer,
        dstOffset: Int,
        bias: (buffer: MTLBuffer, offset: Int),
        rows: Int
    ) throws {
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "AddBiasToHeads")
        let k = runtime.kernels
        enc.setComputePipelineState(k.addBiasToHeads)
        enc.setBuffer(src, offset: 0, index: 0)
        enc.setBuffer(dst, offset: dstOffset, index: 1)
        enc.setBuffer(bias.buffer, offset: bias.offset, index: 2)
        var rU = UInt32(rows)
        var pU = UInt32((rows + 31) & ~31)
        enc.setBytes(&rU, length: 4, index: 3)
        enc.setBytes(&pU, length: 4, index: 4)
        enc.dispatchThreads(MTLSize(width: 16, height: (rows + 31) & ~31, depth: 12), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
    }

    private func encodeResidual(
        cb: MTLCommandBuffer,
        dst: MTLBuffer,
        dstOffset: Int,
        proj: MTLBuffer,
        bias: (buffer: MTLBuffer, offset: Int),
        layerScale: (buffer: MTLBuffer, offset: Int),
        rows: Int,
        cols: Int
    ) throws {
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "Residual")
        let k = runtime.kernels
        enc.setComputePipelineState(k.biasLayerScaleResidual)
        enc.setBuffer(dst, offset: dstOffset, index: 0)
        enc.setBuffer(proj, offset: 0, index: 1)
        enc.setBuffer(bias.buffer, offset: bias.offset, index: 2)
        enc.setBuffer(layerScale.buffer, offset: layerScale.offset, index: 3)
        var rU = UInt32(rows); var cU = UInt32(cols)
        enc.setBytes(&rU, length: 4, index: 4)
        enc.setBytes(&cU, length: 4, index: 5)
        enc.dispatchThreads(MTLSize(width: cols / 4, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
    }

    // Staging-path call sites bind the staged vecBuf at a byte offset;
    // zero-copy sites bind pack-mmap vectors directly. Both spell the
    // same `(buffer, offset)` pair, so the canonical encoders above take
    // the pair and these four shorthands only translate an offset into
    // one. (The tuple encoders are the single implementation.)
    private func encodeLayerNorm(
        cb: MTLCommandBuffer,
        src: MTLBuffer,
        srcOffset: Int,
        dst: MTLBuffer,
        gammaOffset: Int,
        betaOffset: Int,
        vecBuf: MTLBuffer,
        rows: Int
    ) throws {
        try encodeLayerNorm(cb: cb, src: src, srcOffset: srcOffset, dst: dst,
                            gamma: (buffer: vecBuf, offset: gammaOffset),
                            beta: (buffer: vecBuf, offset: betaOffset), rows: rows)
    }

    private func encodeBiasRoPE(
        cb: MTLCommandBuffer,
        data: MTLBuffer,
        dataOffset: Int,
        biasBuf: MTLBuffer,
        biasOffset: Int,
        rows: Int,
        tokenOffset: Int,
        hasBias: Bool
    ) throws {
        try encodeBiasRoPE(cb: cb, data: data, dataOffset: dataOffset,
                           bias: (buffer: biasBuf, offset: biasOffset),
                           rows: rows, tokenOffset: tokenOffset, hasBias: hasBias)
    }

    private func encodeAddBias(
        cb: MTLCommandBuffer,
        data: MTLBuffer,
        dataOffset: Int,
        biasBuf: MTLBuffer,
        biasOffset: Int,
        rows: Int,
        cols: Int
    ) throws {
        try encodeAddBias(cb: cb, data: data, dataOffset: dataOffset,
                          bias: (buffer: biasBuf, offset: biasOffset),
                          rows: rows, cols: cols)
    }

    private func encodeResidual(
        cb: MTLCommandBuffer,
        dst: MTLBuffer,
        dstOffset: Int,
        proj: MTLBuffer,
        biasBuf: MTLBuffer,
        biasOffset: Int,
        lsOffset: Int,
        rows: Int,
        cols: Int
    ) throws {
        try encodeResidual(cb: cb, dst: dst, dstOffset: dstOffset, proj: proj,
                           bias: (buffer: biasBuf, offset: biasOffset),
                           layerScale: (buffer: biasBuf, offset: lsOffset),
                           rows: rows, cols: cols)
    }

    private func loadParallel(_ tasks: [() throws -> Void]) throws {
        var firstError: Error?
        let lock = NSLock()
        DispatchQueue.concurrentPerform(iterations: tasks.count) { idx in
            do {
                try tasks[idx]()
            } catch {
                lock.lock()
                if firstError == nil { firstError = error }
                lock.unlock()
            }
        }
        if let err = firstError { throw err }
    }

    private static func makeHalfRotaryBuffers(device: MTLDevice) throws -> (MTLBuffer, MTLBuffer) {
        let sequenceSize = BEN3ModelSpec.sequenceTokenCount
        let patchCount = BEN3ModelSpec.imageTokenCount
        let halfSize = BEN3ModelSpec.headSize / 2
        let count = sequenceSize * halfSize
        let byteLength = count * MemoryLayout<Float>.size

        guard let cosBuf = device.makeBuffer(length: byteLength, options: .storageModeShared),
              let sinBuf = device.makeBuffer(length: byteLength, options: .storageModeShared) else {
            throw MetalRuntime.RuntimeError.invalidTensorData
        }
        let cosPtr = cosBuf.contents().assumingMemoryBound(to: Float.self)
        let sinPtr = sinBuf.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<count {
            cosPtr[i] = 1.0
            sinPtr[i] = 0.0
        }

        let patchGridSize = BEN3ModelSpec.patchGridSize
        for row in 0..<patchGridSize {
            let y = 2.0 * ((Float(row) + 0.5) / Float(patchGridSize)) - 1.0
            for column in 0..<patchGridSize {
                let x = 2.0 * ((Float(column) + 0.5) / Float(patchGridSize)) - 1.0
                let patchIndex = row * patchGridSize + column
                let sequenceIndex = sequenceSize - patchCount + patchIndex
                for pairDimension in 0..<halfSize {
                    let frequencyIndex = pairDimension % (halfSize / 2)
                    let coordinate = pairDimension < (halfSize / 2) ? y : x
                    let inverseFrequency = 1.0 / pow(100.0, Double(frequencyIndex) / Double(halfSize / 2))
                    let angle = 2.0 * Double.pi * Double(coordinate) * inverseFrequency
                    let offset = sequenceIndex * halfSize + pairDimension
                    cosPtr[offset] = Float(cos(angle))
                    sinPtr[offset] = Float(sin(angle))
                }
            }
        }
        return (cosBuf, sinBuf)
    }
}
