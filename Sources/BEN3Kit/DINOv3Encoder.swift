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
        let chunkSize = 512
        let actType = runtime.precision.mpsDataType
        let elemBytes = runtime.precision.elementByteSize
        let isFP16 = runtime.precision.isFP16Activation
        let k = runtime.kernels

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

            try weights.copyTensor(named: patchWeightName, into: patchWBuf, targetType: actType)
            try weights.copyTensor(named: patchBiasName, into: patchBBuf, targetType: .float32)
            try weights.copyTensor(named: clsTokenName, into: xBuf, byteOffset: 0, targetType: actType)
            try weights.copyTensor(named: registerTokensName, into: xBuf, byteOffset: hidden * elemBytes, targetType: actType)

            let cb = try runtime.makeCommandBuffer()
            let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "patch pack")
            enc.setComputePipelineState(isFP16 ? k.patchPackRGBA8F16 : k.patchPackRGBA8F32)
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
            enc.dispatchThreads(MTLSize(width: hidden, height: patchCount, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            enc.endEncoding()

            let mmPatch = runtime.matrixMultiplication(
                transposeLeft: false, transposeRight: true,
                resultRows: patchCount, resultColumns: hidden, interiorColumns: hidden
            )
            let packedMat = MPSMatrix(buffer: packedBuf, descriptor: MPSMatrixDescriptor(rows: patchCount, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
            let weightMat = MPSMatrix(buffer: patchWBuf, descriptor: MPSMatrixDescriptor(rows: hidden, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
            let dstMat = MPSMatrix(buffer: xBuf, offset: prefixCount * hidden * elemBytes, descriptor: MPSMatrixDescriptor(rows: patchCount, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
            mmPatch.encode(commandBuffer: cb, leftMatrix: packedMat, rightMatrix: weightMat, resultMatrix: dstMat)

            let bEnc = try MetalRuntime.makeComputeEncoder(on: cb, label: "patch bias")
            bEnc.setComputePipelineState(isFP16 ? k.addBiasF16 : k.addBiasF32)
            bEnc.setBuffer(xBuf, offset: prefixCount * hidden * elemBytes, index: 0)
            bEnc.setBuffer(patchBBuf, offset: 0, index: 1)
            var rU = UInt32(patchCount); var cU = UInt32(hidden)
            bEnc.setBytes(&rU, length: 4, index: 2)
            bEnc.setBytes(&cU, length: 4, index: 3)
            bEnc.dispatchThreads(MTLSize(width: hidden, height: patchCount, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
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

        // Compact workspace (~16.5 MiB FP16 / ~33 MiB FP32) above the saved features:
        // - slotK (6.0 MiB FP16): K [4101, 768] in Attention, Wup [3072, 768] (4.5 MiB) in MLP.
        // - slotV (6.0 MiB FP16): V [4101, 768] in Attention, Wdown [768, 3072] (4.5 MiB) in MLP.
        // - upOrAttnW (3.0 MiB FP16): Wk+Wv or Wq+Wo (2.25 MiB) in Attention, upChunk [512, 3072] in MLP.
        let projBytes = hidden * hidden * elemBytes
        let mlpWBytes = mlpDim * hidden * elemBytes
        let upChunkBytes = chunkSize * mlpDim * elemBytes
        let slotK = try runtime.makeSharedBuffer(byteLength: max(seqLen * hidden * elemBytes, mlpWBytes))
        let slotV = try runtime.makeSharedBuffer(byteLength: max(seqLen * hidden * elemBytes, mlpWBytes))
        let upOrAttnW = try runtime.makeSharedBuffer(byteLength: max(2 * projBytes, upChunkBytes))
        let chunkA = try runtime.makeSharedBuffer(byteLength: chunkSize * hidden * elemBytes)
        let chunkB = try runtime.makeSharedBuffer(byteLength: chunkSize * hidden * elemBytes)
        let vecBuf = try runtime.makeSharedBuffer(byteLength: (10 * hidden + mlpDim) * MemoryLayout<Float>.size)
        defer {
            MetalRuntime.purgeBufferIfStandalone(slotK)
            MetalRuntime.purgeBufferIfStandalone(slotV)
            MetalRuntime.purgeBufferIfStandalone(upOrAttnW)
            MetalRuntime.purgeBufferIfStandalone(chunkA)
            MetalRuntime.purgeBufferIfStandalone(chunkB)
            MetalRuntime.purgeBufferIfStandalone(vecBuf)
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

        for layer in layers {
            // 1. Attention Pass 1: load Wk, Wv (2.25 MiB FP16) + 1D vectors -> build full K & V.
            try loadParallel([
                { try weights.copyTensor(named: layer.kWeight, into: upOrAttnW, byteOffset: 0, targetType: actType) },
                { try weights.copyTensor(named: layer.vWeight, into: upOrAttnW, byteOffset: projBytes, targetType: actType) },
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
                cb.commit()
                cb.waitUntilCompleted()
                if let error = cb.error {
                    throw MetalRuntime.RuntimeError.gpuExecutionFailed(error.localizedDescription)
                }
            }

            // 2. Attention Pass 2: load Wq, Wo (2.25 MiB FP16) -> chunked Q -> FlashAttn -> O -> in-place residual.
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
                    faEnc.setComputePipelineState(isFP16 ? k.flashAttnF16 : k.flashAttnF32)
                    faEnc.setBuffer(chunkB, offset: 0, index: 0)
                    faEnc.setBuffer(slotK, offset: 0, index: 1)
                    faEnc.setBuffer(slotV, offset: 0, index: 2)
                    faEnc.setBuffer(chunkA, offset: 0, index: 3)
                    var qLenU = UInt32(rows); var kvLenU = UInt32(seqLen); var sc = scaleLog2
                    faEnc.setBytes(&qLenU, length: 4, index: 4)
                    faEnc.setBytes(&kvLenU, length: 4, index: 5)
                    faEnc.setBytes(&sc, length: 4, index: 6)
                    let qTile = isFP16 ? 64 : 32
                    let tgWidth = isFP16 ? 256 : 128
                    faEnc.dispatchThreadgroups(
                        MTLSize(width: (rows + qTile - 1) / qTile, height: BEN3ModelSpec.headCount, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1)
                    )
                    faEnc.endEncoding()

                    let oMat = MPSMatrix(buffer: chunkA, descriptor: MPSMatrixDescriptor(rows: rows, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                    let projMat = MPSMatrix(buffer: chunkB, descriptor: MPSMatrixDescriptor(rows: rows, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                    mm.encode(commandBuffer: cb, leftMatrix: oMat, rightMatrix: woMat, resultMatrix: projMat)
                    try encodeResidual(cb: cb, dst: xBuf, dstOffset: rowByteOff, proj: chunkB, biasBuf: vecBuf, biasOffset: offOBias, lsOffset: offLS1, rows: rows, cols: hidden)
                    rowStart += rows
                }

                cb.commit()
                cb.waitUntilCompleted()
                if let error = cb.error {
                    throw MetalRuntime.RuntimeError.gpuExecutionFailed(error.localizedDescription)
                }
            }

            // 3. MLP: load Wup into slotK and Wdown into slotV (K/V are dead; upOrAttnW holds 3 MiB upChunk).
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
                    gEnc.setComputePipelineState(isFP16 ? k.biasGeluF16 : k.biasGeluF32)
                    gEnc.setBuffer(upOrAttnW, offset: 0, index: 0)
                    gEnc.setBuffer(vecBuf, offset: offUpBias, index: 1)
                    var rU = UInt32(rows); var cU = UInt32(mlpDim)
                    gEnc.setBytes(&rU, length: 4, index: 2)
                    gEnc.setBytes(&cU, length: 4, index: 3)
                    gEnc.dispatchThreads(MTLSize(width: mlpDim, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                    gEnc.endEncoding()

                    let mmDown = runtime.matrixMultiplication(transposeLeft: false, transposeRight: true, resultRows: rows, resultColumns: hidden, interiorColumns: mlpDim)
                    let downMat = MPSMatrix(buffer: chunkB, descriptor: MPSMatrixDescriptor(rows: rows, columns: hidden, rowBytes: hidden * elemBytes, dataType: actType))
                    mmDown.encode(commandBuffer: cb, leftMatrix: upMat, rightMatrix: wDownMat, resultMatrix: downMat)
                    try encodeResidual(cb: cb, dst: xBuf, dstOffset: rowByteOff, proj: chunkB, biasBuf: vecBuf, biasOffset: offDownBias, lsOffset: offLS2, rows: rows, cols: hidden)
                    rowStart += rows
                }

                // Snapshot selected intermediate features (layers 2, 5, 8).
                // In FP16 mode, compress intermediate features to per-channel symmetric INT8 (3 MiB each vs 6 MiB,
                // empirically verified RMSE delta +0.00018 — visually indistinguishable on 4K displays).
                if selectedSet.contains(layer.index) {
                    if layer.index == lastSelectedLayer {
                        selectedFeatures.append(Feature(
                            buffer: xBuf,
                            patchByteOffset: prefixCount * hidden * elemBytes,
                            channelScales: nil,
                            shape: [1, patchCount, hidden]
                        ))
                    } else {
                        let slot = savedFeatureSlots[nextSavedSlot]
                        nextSavedSlot += 1
                        switch slot {
                        case .quantizedInt8(let featI8Buf, let scalesBuf):
                            let qEnc = try MetalRuntime.makeComputeEncoder(on: cb, label: "feature quantize")
                            qEnc.setComputePipelineState(k.quantizeFeaturesChI8)
                            qEnc.setBuffer(xBuf, offset: prefixCount * hidden * elemBytes, index: 0)
                            qEnc.setBuffer(featI8Buf, offset: 0, index: 1)
                            qEnc.setBuffer(scalesBuf, offset: 0, index: 2)
                            var tokCountU = UInt32(patchCount)
                            qEnc.setBytes(&tokCountU, length: 4, index: 3)
                            qEnc.dispatchThreadgroups(MTLSize(width: hidden, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                            qEnc.endEncoding()
                            selectedFeatures.append(Feature(
                                buffer: featI8Buf,
                                patchByteOffset: 0,
                                channelScales: scalesBuf,
                                shape: [1, patchCount, hidden]
                            ))
                        case .dense(let featBuf):
                            let featBytes = patchCount * hidden * elemBytes
                            let blit = try MetalRuntime.makeBlitEncoder(on: cb, label: "feature copy blit")
                            blit.copy(
                                from: xBuf,
                                sourceOffset: prefixCount * hidden * elemBytes,
                                to: featBuf,
                                destinationOffset: 0,
                                size: featBytes
                            )
                            blit.endEncoding()
                            selectedFeatures.append(Feature(
                                buffer: featBuf,
                                patchByteOffset: 0,
                                channelScales: nil,
                                shape: [1, patchCount, hidden]
                            ))
                        }
                    }
                }

                cb.commit()
                cb.waitUntilCompleted()
                if let error = cb.error {
                    throw MetalRuntime.RuntimeError.gpuExecutionFailed(error.localizedDescription)
                }
            }
        }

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
        gammaOffset: Int,
        betaOffset: Int,
        vecBuf: MTLBuffer,
        rows: Int
    ) throws {
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "LayerNorm")
        let k = runtime.kernels
        enc.setComputePipelineState(runtime.precision.isFP16Activation ? k.layerNormF16 : k.layerNormF32)
        enc.setBuffer(src, offset: srcOffset, index: 0)
        enc.setBuffer(dst, offset: 0, index: 1)
        enc.setBuffer(vecBuf, offset: gammaOffset, index: 2)
        enc.setBuffer(vecBuf, offset: betaOffset, index: 3)
        var rU = UInt32(rows)
        enc.setBytes(&rU, length: 4, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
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
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "BiasRoPE")
        let k = runtime.kernels
        enc.setComputePipelineState(runtime.precision.isFP16Activation ? k.biasRoPEF16 : k.biasRoPEF32)
        enc.setBuffer(data, offset: dataOffset, index: 0)
        enc.setBuffer(biasBuf, offset: biasOffset, index: 1)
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
        biasBuf: MTLBuffer,
        biasOffset: Int,
        rows: Int,
        cols: Int
    ) throws {
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "AddBias")
        let k = runtime.kernels
        enc.setComputePipelineState(runtime.precision.isFP16Activation ? k.addBiasF16 : k.addBiasF32)
        enc.setBuffer(data, offset: dataOffset, index: 0)
        enc.setBuffer(biasBuf, offset: biasOffset, index: 1)
        var rU = UInt32(rows); var cU = UInt32(cols)
        enc.setBytes(&rU, length: 4, index: 2)
        enc.setBytes(&cU, length: 4, index: 3)
        enc.dispatchThreads(MTLSize(width: cols, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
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
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "Residual")
        let k = runtime.kernels
        enc.setComputePipelineState(runtime.precision.isFP16Activation ? k.biasLayerScaleResidualF16 : k.biasLayerScaleResidualF32)
        enc.setBuffer(dst, offset: dstOffset, index: 0)
        enc.setBuffer(proj, offset: 0, index: 1)
        enc.setBuffer(biasBuf, offset: biasOffset, index: 2)
        enc.setBuffer(biasBuf, offset: lsOffset, index: 3)
        var rU = UInt32(rows); var cU = UInt32(cols)
        enc.setBytes(&rU, length: 4, index: 4)
        enc.setBytes(&cU, length: 4, index: 5)
        enc.dispatchThreads(MTLSize(width: cols, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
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
