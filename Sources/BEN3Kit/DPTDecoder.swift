import Foundation
import Metal
import MetalPerformanceShaders

/// Pure direct-Metal DPT mask decoder (no MPSGraph).
/// Runs Scale 4 -> Scale 3 -> Scale 2 -> Fused 16-strip Fine + 4x sub-strip Tail (producing all 3
/// compact 1 MiB candidate masks on the fly so the 32/64 MiB path1 buffer never needs to exist).
final class DPTDecoder {
    struct StripPlan {
        let inputStartRow: Int
        let validOutputStartRow: Int
        let validOutputHeight: Int
    }

    struct Scale2StripPlan {
        let inputStartRow64: Int
        let validOutputStartRow128: Int
        let validOutputHeight128: Int
        let globalOutputStartRow128: Int
    }

    struct FineStripPlan {
        let inputStartRow64: Int
        let validOutputStartRow256: Int
        let validOutputHeight256: Int
        let globalOutputStartRow256: Int
    }

    struct TailSubStripPlan {
        let localInputStartRow256: Int
        let validOutputStartRow1024: Int
        let validOutputHeight1024: Int
        let globalOutputStartRow1024: Int
    }

    private let runtime: MetalRuntime
    private let weights: BEN3WeightStore
    private let preparer: DPTWeightPreparer
    private var fp32ColBuf: MTLBuffer?
    private var fp32OutBuf: MTLBuffer?

    enum DecoderError: Error, CustomStringConvertible {
        case missingTensor(String)
        case invalidTensorType(String)
        case invalidTensorShape(String)
        case invalidFeatureCount
        case missingOutput
        case invalidHeadOverride(Int)

        var description: String {
            switch self {
            case .missingTensor(let name):
                return "Checkpoint is missing decoder tensor \(name)."
            case .invalidTensorType(let name):
                return "Decoder tensor \(name) is not float32."
            case .invalidTensorShape(let name):
                return "Decoder tensor shape does not match the model architecture: \(name)."
            case .invalidFeatureCount:
                return "DPT decoder expected four DINOv3 feature tensors."
            case .missingOutput:
                return "Metal decoder did not produce the DPT masks and scores."
            case .invalidHeadOverride(let index):
                return "Invalid candidate mask head \(index); expected 0..<\(BEN3ModelSpec.candidateMaskCount)."
            }
        }
    }

    init(runtime: MetalRuntime, weights: BEN3WeightStore, convCacheEnabled: Bool = true) throws {
        self.runtime = runtime
        self.weights = weights
        self.preparer = DPTWeightPreparer(runtime: runtime, weights: weights, cacheEnabled: convCacheEnabled)
        try validateCandidateHeads()
    }

    /// Release the cached prepared convs (weight buffers) so the
    /// process can return memory on mobile. The next inference
    /// rebuilds them; outputs are identical.
    func purgePreparedConvCache() {
        preparer.purgeCache()
    }

    // MARK: - Entry points. One scale chain; the single-mask and
    // all-heads variants differ only in which tail result is
    // returned, so both delegate to `decode`. The preparer (and
    // its conv cache) is owned by this decoder and reused
    // across frames.

    func runMaskBytes(features: inout [DINOv3Encoder.Feature], headOverride: Int? = nil) throws -> Data {
        let result = try decode(features: &features, headOverride: headOverride, singleMaskOnly: true)
        return result.candidates[result.selected]
    }

    func runAllMaskBytes(features: inout [DINOv3Encoder.Feature], headOverride: Int? = nil) throws -> (candidates: [Data], selected: Int) {
        try decode(features: &features, headOverride: headOverride, singleMaskOnly: false)
    }

    private func decode(features: inout [DINOv3Encoder.Feature], headOverride: Int? = nil, singleMaskOnly: Bool) throws -> (candidates: [Data], selected: Int) {
        guard features.count == 4 else { throw DecoderError.invalidFeatureCount }
        defer {
            // Keep fp32ColBuf/fp32OutBuf allocated across frames:
            // encodeConv reuses them, and purging a heap buffer
            // (makeAliasable) can recycle its pages under the live
            // buffer object. purgeScratchHeaps is still safe.
            runtime.purgeScratchHeaps()
        }
        let path4At64 = try autoreleasepool { () throws -> MPSImage in
            let out = try runScale4(f3: features[3])
            features[3].purge()
            features.removeLast()
            runtime.purgeScratchHeaps()
            return out
        }
        let path3At64 = try autoreleasepool { () throws -> MPSImage in
            let out = try runScale3(f2: features[2], path4At64: path4At64)
            features[2].purge()
            features.removeLast()
            MetalRuntime.purgeTextureIfStandalone(path4At64.texture)
            runtime.purgeScratchHeaps()
            return out
        }
        let path2At128 = try autoreleasepool { () throws -> MPSImage in
            let out = try runScale2(f1: features[1], path3At64: path3At64)
            features[1].purge()
            features.removeLast()
            MetalRuntime.purgeTextureIfStandalone(path3At64.texture)
            runtime.purgeScratchHeaps()
            return out
        }
        return try autoreleasepool {
            let result = try runFusedFineAndTailImpl(
                feature0: features[0], path2At128: path2At128, headOverride: headOverride, singleMaskOnly: singleMaskOnly)
            features[0].purge()
            features.removeAll(keepingCapacity: false)
            MetalRuntime.purgeTextureIfStandalone(path2At128.texture)
            runtime.purgeScratchHeaps()
            return result
        }
    }

    // MARK: - Strip Tiling Geometry (Unit-Tested)

    static func makeFineStripPlans(stripCount: Int) -> (uniformHeight64: Int, plans: [FineStripPlan]) {
        if stripCount == 1 {
            return (64, [FineStripPlan(
                inputStartRow64: 0,
                validOutputStartRow256: 0,
                validOutputHeight256: 256,
                globalOutputStartRow256: 0
            )])
        }
        let halo64 = 2
        let baseH64 = 64 / stripCount
        let uniformH64 = baseH64 + 2 * halo64
        var plans: [FineStripPlan] = []
        plans.reserveCapacity(stripCount)
        for s in 0..<stripCount {
            let coreStart64 = s * baseH64
            let inStart64 = min(max(0, coreStart64 - halo64), 64 - uniformH64)
            plans.append(FineStripPlan(
                inputStartRow64: inStart64,
                validOutputStartRow256: (coreStart64 - inStart64) * 4,
                validOutputHeight256: baseH64 * 4,
                globalOutputStartRow256: coreStart64 * 4
            ))
        }
        return (uniformH64, plans)
    }

    static func makeStripPlans(stripCount: Int) -> (uniformHeight: Int, plans: [StripPlan]) {
        if stripCount == 1 {
            return (256, [StripPlan(inputStartRow: 0, validOutputStartRow: 0, validOutputHeight: 1024)])
        }
        let halo256 = 3
        let baseHeight256 = 256 / stripCount
        let uniformHeight = baseHeight256 + 2 * halo256
        var plans: [StripPlan] = []
        plans.reserveCapacity(stripCount)
        for s in 0..<stripCount {
            let coreStart = s * baseHeight256
            let inStart = min(max(0, coreStart - halo256), 256 - uniformHeight)
            plans.append(StripPlan(
                inputStartRow: inStart,
                validOutputStartRow: (coreStart - inStart) * 4,
                validOutputHeight: baseHeight256 * 4
            ))
        }
        return (uniformHeight, plans)
    }

    static func makeTailSubStripPlans(
        finePlan: FineStripPlan,
        fineHeight256: Int,
        subCount: Int = 4
    ) -> (uniformSubHeight256: Int, plans: [TailSubStripPlan]) {
        let halo256 = 3
        let validPerSub256 = finePlan.validOutputHeight256 / subCount
        let subH256 = validPerSub256 + 2 * halo256
        var plans: [TailSubStripPlan] = []
        plans.reserveCapacity(subCount)
        for sub in 0..<subCount {
            let localValidStart256 = finePlan.validOutputStartRow256 + sub * validPerSub256
            let localInStart256 = min(max(0, localValidStart256 - halo256), fineHeight256 - subH256)
            plans.append(TailSubStripPlan(
                localInputStartRow256: localInStart256,
                validOutputStartRow1024: (localValidStart256 - localInStart256) * 4,
                validOutputHeight1024: validPerSub256 * 4,
                globalOutputStartRow1024: (finePlan.globalOutputStartRow256 + sub * validPerSub256) * 4
            ))
        }
        return (subH256, plans)
    }

    static func makeScale2StripPlans(stripCount: Int = 8) -> (uniformHeight64: Int, plans: [Scale2StripPlan]) {
        if stripCount == 1 {
            return (64, [Scale2StripPlan(
                inputStartRow64: 0,
                validOutputStartRow128: 0,
                validOutputHeight128: 128,
                globalOutputStartRow128: 0
            )])
        }
        let halo64 = 4
        let baseH64 = 64 / stripCount
        let uniformH64 = baseH64 + 2 * halo64
        var plans: [Scale2StripPlan] = []
        plans.reserveCapacity(stripCount)
        for s in 0..<stripCount {
            let coreStart64 = s * baseH64
            let inStart64 = min(max(0, coreStart64 - halo64), 64 - uniformH64)
            plans.append(Scale2StripPlan(
                inputStartRow64: inStart64,
                validOutputStartRow128: (coreStart64 - inStart64) * 2,
                validOutputHeight128: baseH64 * 2,
                globalOutputStartRow128: coreStart64 * 2
            ))
        }
        return (uniformH64, plans)
    }

    // MARK: - Stages 1A, 1B, 1C (Pyramid Scales 4, 3, 2)


    private func runScale4(
        f3: DINOv3Encoder.Feature
    ) throws -> MPSImage {
        // Single command buffer for all of Scale 4. The 1024->1024 resize
        // conv runs as one full conv when the pack is FP16 (packed OHWI
        // weights are mmap-backed, no staging), else in 4 x 256 quarters.
        let useFullResize = (weights.packFormat == .fp16) && runtime.precision != .fp32
        let tF3 = try runtime.makeTextureImage(width: 64, height: 64, channels: 768)
        let tS4 = try runtime.makeTextureImage(width: 64, height: 64, channels: 1024)
        let tS4Down = try runtime.makeTextureImage(width: 32, height: 32, channels: 1024)
        let tL4 = try runtime.makeTextureImage(width: 32, height: 32, channels: 256)
        let tRcu2 = try runtime.makeTextureImage(width: 32, height: 32, channels: 256)
        let tOut32 = try runtime.makeTextureImage(width: 32, height: 32, channels: 256)
        let tScr32 = try runtime.makeTextureImage(width: 32, height: 32, channels: 256)
        let path4At64 = try runtime.makeTextureImage(width: 64, height: 64, channels: 256)
        let (proj3, proj3Owned) = try preparer.makeConv(weightName: "seg_head.projects.3.weight", biasName: "seg_head.projects.3.bias")
        let (l4Conv, l4ConvOwned) = try preparer.makeConv(weightName: "seg_head.scratch.layer4_rn.weight", biasName: nil)
        let (rcu2C1, rcu2C1Owned) = try preparer.makeFoldedConv(prefix: "seg_head.scratch.refinenet4.resConfUnit2.conv1", applyRelu: true)
        let (rcu2C2, rcu2C2Owned) = try preparer.makeFoldedConv(prefix: "seg_head.scratch.refinenet4.resConfUnit2.conv2", applyRelu: false)
        let (outConv, outConvOwned) = try preparer.makeConv(weightName: "seg_head.scratch.refinenet4.out_conv.weight", biasName: "seg_head.scratch.refinenet4.out_conv.bias")
        var quarterConvs: [(DPTWeightPreparer.PreparedConv, Bool)] = []
        if !useFullResize {
            for q in 0..<4 {
                let range = (q * 256)..<((q + 1) * 256)
                quarterConvs.append(try preparer.makeConv(
                    weightName: "seg_head.resize_layers.3.weight",
                    biasName: "seg_head.resize_layers.3.bias",
                    outChannelRange: range, stride: 2, pad: 1))
            }
        }
        defer {
            preparer.release(proj3, owned: proj3Owned)
            preparer.release(l4Conv, owned: l4ConvOwned)
            preparer.release(rcu2C1, owned: rcu2C1Owned)
            preparer.release(rcu2C2, owned: rcu2C2Owned)
            preparer.release(outConv, owned: outConvOwned)
            for (c, o) in quarterConvs { preparer.release(c, owned: o) }
            MetalRuntime.purgeTextureIfStandalone(tF3.texture)
            MetalRuntime.purgeTextureIfStandalone(tS4.texture)
            MetalRuntime.purgeTextureIfStandalone(tS4Down.texture)
            MetalRuntime.purgeTextureIfStandalone(tL4.texture)
            MetalRuntime.purgeTextureIfStandalone(tRcu2.texture)
            MetalRuntime.purgeTextureIfStandalone(tOut32.texture)
            MetalRuntime.purgeTextureIfStandalone(tScr32.texture)
        }
        try executeSync { cb in
            try self.encodeTokensToTex(cb: cb, feature: f3, startRow64: 0, dst: tF3, height: 64)
            try self.encodeConv(cb: cb, conv: proj3, src: tF3, dst: tS4)
            if useFullResize {
                let (fullResize, fullOwned) = try self.preparer.makeConv(
                    weightName: "seg_head.resize_layers.3.weight",
                    biasName: "seg_head.resize_layers.3.bias", stride: 2, pad: 1)
                defer { self.preparer.release(fullResize, owned: fullOwned) }
                try self.encodeConv(cb: cb, conv: fullResize, src: tS4, dst: tS4Down)
            } else {
                for (q, (conv, _)) in quarterConvs.enumerated() {
                    try self.encodeConv(cb: cb, conv: conv, src: tS4, dst: tS4Down, dstChannelOffset: q * 256)
                }
            }
            try self.encodeConv(cb: cb, conv: l4Conv, src: tS4Down, dst: tL4)
            // resConfUnit2: relu -> conv1 -> conv2 -> residual add
            try self.encodeTexRelu(cb: cb, src: tL4, dst: tScr32)
            try self.encodeConv(cb: cb, conv: rcu2C1, src: tScr32, dst: tRcu2)
            try self.encodeConv(cb: cb, conv: rcu2C2, src: tRcu2, dst: tScr32)
            try self.encodeTexAdd(cb: cb, a: tL4, b: tScr32, dst: tRcu2)
            try self.encodeConv(cb: cb, conv: outConv, src: tRcu2, dst: tOut32)
            try self.encodeBilinear2x(cb: cb, src: tOut32, dst: path4At64)
        }
        return path4At64
    }

    private func runScale3(
        f2: DINOv3Encoder.Feature,
        path4At64: MPSImage
    ) throws -> MPSImage {
        // Single command buffer for all of Scale 3.
        let tF2 = try runtime.makeTextureImage(width: 64, height: 64, channels: 768)
        let tS3 = try runtime.makeTextureImage(width: 64, height: 64, channels: 1024)
        let tL3 = try runtime.makeTextureImage(width: 64, height: 64, channels: 256)
        let tRcu1 = try runtime.makeTextureImage(width: 64, height: 64, channels: 256)
        let tSkip = try runtime.makeTextureImage(width: 64, height: 64, channels: 256)
        let tRcu2 = try runtime.makeTextureImage(width: 64, height: 64, channels: 256)
        let path3At64 = try runtime.makeTextureImage(width: 64, height: 64, channels: 256)
        let (proj2, proj2Owned) = try preparer.makeConv(weightName: "seg_head.projects.2.weight", biasName: "seg_head.projects.2.bias")
        let (l3Conv, l3ConvOwned) = try preparer.makeConv(weightName: "seg_head.scratch.layer3_rn.weight", biasName: nil)
        let (rcu1C1, rcu1C1Owned) = try preparer.makeFoldedConv(prefix: "seg_head.scratch.refinenet3.resConfUnit1.conv1", applyRelu: true)
        let (rcu1C2, rcu1C2Owned) = try preparer.makeFoldedConv(prefix: "seg_head.scratch.refinenet3.resConfUnit1.conv2", applyRelu: false)
        let (rcu2C1, rcu2C1Owned) = try preparer.makeFoldedConv(prefix: "seg_head.scratch.refinenet3.resConfUnit2.conv1", applyRelu: true)
        let (rcu2C2, rcu2C2Owned) = try preparer.makeFoldedConv(prefix: "seg_head.scratch.refinenet3.resConfUnit2.conv2", applyRelu: false)
        let (outConv, outConvOwned) = try preparer.makeConv(weightName: "seg_head.scratch.refinenet3.out_conv.weight", biasName: "seg_head.scratch.refinenet3.out_conv.bias")
        defer {
            preparer.release(proj2, owned: proj2Owned)
            preparer.release(l3Conv, owned: l3ConvOwned)
            preparer.release(rcu1C1, owned: rcu1C1Owned)
            preparer.release(rcu1C2, owned: rcu1C2Owned)
            preparer.release(rcu2C1, owned: rcu2C1Owned)
            preparer.release(rcu2C2, owned: rcu2C2Owned)
            preparer.release(outConv, owned: outConvOwned)
            MetalRuntime.purgeTextureIfStandalone(tF2.texture)
            MetalRuntime.purgeTextureIfStandalone(tS3.texture)
            MetalRuntime.purgeTextureIfStandalone(tL3.texture)
            MetalRuntime.purgeTextureIfStandalone(tRcu1.texture)
            MetalRuntime.purgeTextureIfStandalone(tSkip.texture)
            MetalRuntime.purgeTextureIfStandalone(tRcu2.texture)
        }
        try executeSync { cb in
            try self.encodeTokensToTex(cb: cb, feature: f2, startRow64: 0, dst: tF2, height: 64)
            try self.encodeConv(cb: cb, conv: proj2, src: tF2, dst: tS3)
            try self.encodeConv(cb: cb, conv: l3Conv, src: tS3, dst: tL3)
            // resConfUnit1: relu -> conv1 -> conv2 -> residual add (into tRcu1)
            try self.encodeTexRelu(cb: cb, src: tL3, dst: tSkip)
            try self.encodeConv(cb: cb, conv: rcu1C1, src: tSkip, dst: tRcu1)
            try self.encodeConv(cb: cb, conv: rcu1C2, src: tRcu1, dst: tSkip)
            // Fused: tRcu1 = tL3 + tSkip + path4At64 (resConfUnit1 residual
            // plus the path4 skip), then resConfUnit2's relu reads tRcu1.
            try self.encodeTexAdd3(cb: cb, a: tL3, b: tSkip, c: path4At64, dst: tRcu1)
            try self.encodeTexRelu(cb: cb, src: tRcu1, dst: tL3)
            try self.encodeConv(cb: cb, conv: rcu2C1, src: tL3, dst: tRcu2)
            try self.encodeConv(cb: cb, conv: rcu2C2, src: tRcu2, dst: tL3)
            try self.encodeTexAdd(cb: cb, a: tRcu1, b: tL3, dst: tRcu2)
            try self.encodeConv(cb: cb, conv: outConv, src: tRcu2, dst: path3At64)
        }
        return path3At64
    }

    private func runScale2(
        f1: DINOv3Encoder.Feature,
        path3At64: MPSImage
    ) throws -> MPSImage {
        // Strip-tiled Scale 2 in ONE command buffer: stripCount 2 for FP16
        // Strip-tiled Scale 2 in ONE command buffer: stripCount 1 for FP16
        // (h64=64, zero halo) or 4 for FP32/mixed. All strip working
        let stripCount = runtime.precision.isFP16Activation ? 1 : 4
        let (h64, scale2Plans) = Self.makeScale2StripPlans(stripCount: stripCount)
        let h128 = h64 * 2

        let (proj1, proj1Owned) = try preparer.makeConv(weightName: "seg_head.projects.1.weight", biasName: "seg_head.projects.1.bias")
        let (r1Conv, r1ConvOwned) = try preparer.makeResizePixelShuffleConv(weightName: "seg_head.resize_layers.1.weight", stride: 2)
        let r1Bias = try preparer.makeFloatBuffer(name: "seg_head.resize_layers.1.bias", expected: 512)
        let (l2Conv, l2ConvOwned) = try preparer.makeConv(weightName: "seg_head.scratch.layer2_rn.weight", biasName: nil)
        let (rcu1C1, rcu1C1Owned) = try preparer.makeFoldedConv(prefix: "seg_head.scratch.refinenet2.resConfUnit1.conv1", applyRelu: true)
        let (rcu1C2, rcu1C2Owned) = try preparer.makeFoldedConv(prefix: "seg_head.scratch.refinenet2.resConfUnit1.conv2", applyRelu: false)
        let (rcu2C1, rcu2C1Owned) = try preparer.makeFoldedConv(prefix: "seg_head.scratch.refinenet2.resConfUnit2.conv1", applyRelu: true)
        let (rcu2C2, rcu2C2Owned) = try preparer.makeFoldedConv(prefix: "seg_head.scratch.refinenet2.resConfUnit2.conv2", applyRelu: false)
        let (outConv2, outConv2Owned) = try preparer.makeConv(weightName: "seg_head.scratch.refinenet2.out_conv.weight", biasName: "seg_head.scratch.refinenet2.out_conv.bias")
        defer {
            preparer.release(proj1, owned: proj1Owned); preparer.release(r1Conv, owned: r1ConvOwned); MetalRuntime.purgeBufferIfStandalone(r1Bias)
            preparer.release(l2Conv, owned: l2ConvOwned); preparer.release(rcu1C1, owned: rcu1C1Owned); preparer.release(rcu1C2, owned: rcu1C2Owned); preparer.release(rcu2C1, owned: rcu2C1Owned); preparer.release(rcu2C2, owned: rcu2C2Owned); preparer.release(outConv2, owned: outConv2Owned)
        }

        let path2At128 = try runtime.makeTextureImage(width: 128, height: 128, channels: 256)
        let tF1 = try runtime.makeTextureImage(width: 64, height: h64, channels: 768)
        let tS2_64 = try runtime.makeTextureImage(width: 64, height: h64, channels: 512)
        let tPsIn = try runtime.makeTextureImage(width: 64, height: h64, channels: 2048)
        let tS2_128 = try runtime.makeTextureImage(width: 128, height: h128, channels: 512)
        let tB = try runtime.makeTextureImage(width: 128, height: h128, channels: 256)
        let tA = try runtime.makeTextureImage(width: 128, height: h128, channels: 256)
        let tC = try runtime.makeTextureImage(width: 128, height: h128, channels: 256)
        defer {
            MetalRuntime.purgeTextureIfStandalone(tF1.texture)
            MetalRuntime.purgeTextureIfStandalone(tS2_64.texture)
            MetalRuntime.purgeTextureIfStandalone(tPsIn.texture)
            MetalRuntime.purgeTextureIfStandalone(tS2_128.texture)
            MetalRuntime.purgeTextureIfStandalone(tB.texture)
            MetalRuntime.purgeTextureIfStandalone(tA.texture)
            MetalRuntime.purgeTextureIfStandalone(tC.texture)
        }

        try executeSync { cb in
            for plan in scale2Plans {
                try self.encodeTokensToTex(cb: cb, feature: f1, startRow64: plan.inputStartRow64, dst: tF1, height: h64)
                try self.encodeConv(cb: cb, conv: proj1, src: tF1, dst: tS2_64)
                try self.encodeConv(cb: cb, conv: r1Conv, src: tS2_64, dst: tPsIn)
                try self.encodePixelShuffleBias(cb: cb, src: tPsIn, dst: tS2_128, biasBuf: r1Bias, scale: 2, applyRelu: false)
                try self.encodeConv(cb: cb, conv: l2Conv, src: tS2_128, dst: tB)
                // resConfUnit1: relu -> conv1 -> conv2 -> residual add into tC
                try self.encodeTexRelu(cb: cb, src: tB, dst: tA)
                try self.encodeConv(cb: cb, conv: rcu1C1, src: tA, dst: tC)
                try self.encodeConv(cb: cb, conv: rcu1C2, src: tC, dst: tA)
                // Fused skip: tC = (tB + tA) + bilinear2x(path3At64, offset) ; tA = relu(tC)
                try self.encodeRCUSkipBilinearRelu(
                    cb: cb, a: tB, b: tA, coarse: path3At64,
                    coarseRowOffset: plan.inputStartRow64,
                    dstSkip: tC, dstRelu: tA)
                // resConfUnit2: relu -> conv1 -> conv2 -> residual add into tC
                try self.encodeConv(cb: cb, conv: rcu2C1, src: tA, dst: tB)
                try self.encodeConv(cb: cb, conv: rcu2C2, src: tB, dst: tA)
                try self.encodeTexAdd(cb: cb, a: tC, b: tA, dst: tC)
                try self.encodeConv(cb: cb, conv: outConv2, src: tC, dst: tA)
                try self.encodeTexCopyRows(
                    cb: cb, src: tA, dst: path2At128,
                    srcStartRow: plan.validOutputStartRow128,
                    dstStartRow: plan.globalOutputStartRow128,
                    rowCount: plan.validOutputHeight128
                )
            }
        }
        return path2At128
    }

    private func runFusedFineAndTailImpl(
        feature0: DINOv3Encoder.Feature,
        path2At128: MPSImage,
        headOverride: Int? = nil,
        singleMaskOnly: Bool = true
    ) throws -> ([Data], Int) {
        let isFP16 = runtime.precision.isFP16Activation
        // Single-head hot path: 8 Fine strips (h64=12, h256=48, 1.50x halo)
        // and 2 Tail sub-strips (subH256=22, 1.375x halo). All-heads path:
        // same tiling, all 3 heads written into one 3 MiB output buffer.
        let fineStripCount = isFP16 ? 4 : 8
        let tailStripCount = isFP16 ? 16 : 8
        let (h64, finePlans) = Self.makeFineStripPlans(stripCount: fineStripCount)
        let h256 = h64 * 4
        let maskSize = BEN3ModelSpec.inputSize * BEN3ModelSpec.inputSize

        // Determine the heads to compute up front when the override is known.
        let knownHeads: [Int]?
        if let headOverride {
            guard (0..<BEN3ModelSpec.candidateMaskCount).contains(headOverride) else {
                throw DecoderError.invalidHeadOverride(headOverride)
            }
            knownHeads = [headOverride]
        } else {
            knownHeads = nil
        }
        // Unknown head (single-mask, no override): only the selected head is
        // produced, into slot 0 of the output buffer; the Tail runs after the
        // classifier decides.
        let outputHeads = knownHeads ?? (singleMaskOnly ? [0] : Array(0..<BEN3ModelSpec.candidateMaskCount))
        let outBuf = try runtime.makeSharedBuffer(byteLength: outputHeads.count * maskSize)
        defer { MetalRuntime.purgeBufferIfStandalone(outBuf) }
        let sumBuf = try runtime.makeSharedBuffer(byteLength: finePlans.count * 256 * MemoryLayout<Float>.size)
        defer { MetalRuntime.purgeBufferIfStandalone(sumBuf) }

        let path1 = try runtime.makePrivateTextureImage(width: 256, height: 256, channels: 256)
        defer { MetalRuntime.purgeTextureIfStandalone(path1.texture) }
        // ---- Fine: strips into a full path1, in batches of 2 command buffers
        // so MPS's temporary heap retires per batch instead of accumulating
        // across all 8 strips. Both the strip textures and Fine convs live
        // inside this pool, so uncached Fine convs and strip textures are
        // released before the Tail allocates its own convs and textures.
        // Masked channel sums are encoded in-loop (right after outConv1,
        // while tA still holds the strip) and skipped entirely when the
        // head is already known.
        try autoreleasepool {
            let (proj0, proj0Owned) = try preparer.makeConv(weightName: "seg_head.projects.0.weight", biasName: "seg_head.projects.0.bias")
            let (resize0, resize0Owned) = try preparer.makeResizePixelShuffleConv(weightName: "seg_head.resize_layers.0.weight", stride: 4)
            let resize0Bias = try preparer.makeFloatBuffer(name: "seg_head.resize_layers.0.bias", expected: 256)
            let (layer1Rn, layer1RnOwned) = try preparer.makeConv(weightName: "seg_head.scratch.layer1_rn.weight", biasName: nil)
            let (rcu1C1, rcu1C1Owned) = try preparer.makeFoldedConv(prefix: "seg_head.scratch.refinenet1.resConfUnit1.conv1", applyRelu: true)
            let (rcu1C2, rcu1C2Owned) = try preparer.makeFoldedConv(prefix: "seg_head.scratch.refinenet1.resConfUnit1.conv2", applyRelu: false)
            let (rcu2C1, rcu2C1Owned) = try preparer.makeFoldedConv(prefix: "seg_head.scratch.refinenet1.resConfUnit2.conv1", applyRelu: true)
            let (rcu2C2, rcu2C2Owned) = try preparer.makeFoldedConv(prefix: "seg_head.scratch.refinenet1.resConfUnit2.conv2", applyRelu: false)
            let (outConv1, outConv1Owned) = try preparer.makeConv(weightName: "seg_head.scratch.refinenet1.out_conv.weight", biasName: "seg_head.scratch.refinenet1.out_conv.bias")
            let tF0 = try runtime.makeTextureImage(width: 64, height: h64, channels: 768)
            let tP0 = try runtime.makeTextureImage(width: 64, height: h64, channels: 256)
            let tPsIn = try runtime.makeTextureImage(width: 64, height: h64, channels: 4096)
            let tA = try runtime.makeTextureImage(width: 256, height: h256, channels: 256)
            let tB = try runtime.makeTextureImage(width: 256, height: h256, channels: 256)
            let tC = try runtime.makeTextureImage(width: 256, height: h256, channels: 256)
            defer {
                preparer.release(proj0, owned: proj0Owned)
                preparer.release(resize0, owned: resize0Owned)
                MetalRuntime.purgeBufferIfStandalone(resize0Bias)
                preparer.release(layer1Rn, owned: layer1RnOwned)
                preparer.release(rcu1C1, owned: rcu1C1Owned)
                preparer.release(rcu1C2, owned: rcu1C2Owned)
                preparer.release(rcu2C1, owned: rcu2C1Owned)
                preparer.release(rcu2C2, owned: rcu2C2Owned)
                preparer.release(outConv1, owned: outConv1Owned)
                MetalRuntime.purgeTextureIfStandalone(tF0.texture)
                MetalRuntime.purgeTextureIfStandalone(tP0.texture)
                MetalRuntime.purgeTextureIfStandalone(tPsIn.texture)
                MetalRuntime.purgeTextureIfStandalone(tA.texture)
                MetalRuntime.purgeTextureIfStandalone(tB.texture)
                MetalRuntime.purgeTextureIfStandalone(tC.texture)
            }
            var stripIdx = 0
            while stripIdx < finePlans.count {
                let batchEnd = min(stripIdx + 2, finePlans.count)
                let cb = runtime.makeMPSCommandBuffer()
                for plan in finePlans[stripIdx..<batchEnd] {
                    try self.encodeTokensToTex(cb: cb, feature: feature0, startRow64: plan.inputStartRow64, dst: tF0, height: h64)
                    try self.encodeConv(cb: cb, conv: proj0, src: tF0, dst: tP0)
                    try self.encodeConv(cb: cb, conv: resize0, src: tP0, dst: tPsIn)
                    try self.encodePixelShuffleBias(cb: cb, src: tPsIn, dst: tA, biasBuf: resize0Bias, scale: 4, applyRelu: false)
                    try self.encodeConv(cb: cb, conv: layer1Rn, src: tA, dst: tB)
                    try self.encodeTexRelu(cb: cb, src: tB, dst: tA)
                    try self.encodeConv(cb: cb, conv: rcu1C1, src: tA, dst: tC)
                    try self.encodeConv(cb: cb, conv: rcu1C2, src: tC, dst: tA)
                    // Fused skip: tC = (tB + tA) + bilinear2x(path2At128, offset);
                    // tA = relu(tC). path2At128 rows are inputStartRow64*2..+h64*2.
                    try self.encodeRCUSkipBilinearRelu(
                        cb: cb, a: tB, b: tA, coarse: path2At128,
                        coarseRowOffset: plan.inputStartRow64 * 2,
                        dstSkip: tC, dstRelu: tA)
                    try self.encodeConv(cb: cb, conv: rcu2C1, src: tA, dst: tB)
                    try self.encodeConv(cb: cb, conv: rcu2C2, src: tB, dst: tA)
                    try self.encodeTexAdd(cb: cb, a: tC, b: tA, dst: tC)
                    try self.encodeConv(cb: cb, conv: outConv1, src: tC, dst: tA)
                    if knownHeads == nil {
                        try self.encodeMaskedChannelSum(
                            cb: cb, src: tA, outSum: sumBuf,
                            validStart: plan.validOutputStartRow256,
                            validEnd: plan.validOutputStartRow256 + plan.validOutputHeight256,
                            outOffset: stripIdx * 256)
                    }
                    try self.encodeTexCopyRows(
                        cb: cb, src: tA, dst: path1,
                        srcStartRow: plan.validOutputStartRow256, dstStartRow: plan.globalOutputStartRow256,
                        rowCount: plan.validOutputHeight256)
                    stripIdx += 1
                }
                cb.commit()
                if batchEnd == finePlans.count {
                    cb.waitUntilCompleted()
                    if let error = cb.error {
                        throw MetalRuntime.RuntimeError.gpuExecutionFailed(error.localizedDescription)
                    }
                }
            }
        }
        let selectedHeadIndex: Int
        if let knownHeads { selectedHeadIndex = knownHeads[0] }
        else {
            // Only reached when the classifier must decide: the Fine loop
            // encoded every strip's channel sums into sumBuf.
            let sumPtr = sumBuf.contents().assumingMemoryBound(to: Float.self)
            var accumSum = [Double](repeating: 0, count: 256)
            for stripIdx in 0..<finePlans.count {
                for c in 0..<256 { accumSum[c] += Double(sumPtr[stripIdx * 256 + c]) }
            }
            let invArea = 1.0 / Double(256 * 256)
            let pooled = accumSum.map { Float($0 * invArea) }
            selectedHeadIndex = try runClassifierHeadCPU(pooled: pooled)
        }
        let tailHeads = knownHeads ?? (singleMaskOnly ? [selectedHeadIndex] : Array(0..<BEN3ModelSpec.candidateMaskCount))
        // When the classifier decided, the output buffer was allocated for a
        // single head at index 0; map head -> output slot via tailHeads order.
        // Build only the Tail convs for the heads actually computed, and
        // release Fine convs first when they are not cached.
        let (tailConv1, tailConv1Owned) = try preparer.makeConv(weightName: "seg_head.mask_head.output_conv1.weight", biasName: "seg_head.mask_head.output_conv1.bias")
        let (tailUp0, tailUp0Owned) = try preparer.makeUpsample3x3Conv(weightName: "seg_head.mask_head.upsample_2x.0.weight")
        let tailUp0Bias = try preparer.makeFloatBuffer(name: "seg_head.mask_head.upsample_2x.0.bias", expected: 64)
        let (tailUp2, tailUp2Owned) = try preparer.makeConv(weightName: "seg_head.mask_head.upsample_2x.2.weight", biasName: "seg_head.mask_head.upsample_2x.2.bias", applyRelu: true)
        defer {
            preparer.release(tailConv1, owned: tailConv1Owned)
            preparer.release(tailUp0, owned: tailUp0Owned)
            MetalRuntime.purgeBufferIfStandalone(tailUp0Bias)
            preparer.release(tailUp2, owned: tailUp2Owned)
        }
        var head0Convs: [(conv: DPTWeightPreparer.PreparedConv, owned: Bool)] = []
        var head2Weights: [[Float]] = []
        var head2Biases: [Float] = []
        for head in tailHeads {
            head0Convs.append(try preparer.makeConv(
                weightName: "seg_head.mask_head.mask_heads.\(head).0.weight",
                biasName: "seg_head.mask_head.mask_heads.\(head).0.bias",
                applyRelu: true
            ))
            head2Weights.append(try preparer.readFloatVector(name: "seg_head.mask_head.mask_heads.\(head).2.weight", expected: 32))
            head2Biases.append(try preparer.readFloatVector(name: "seg_head.mask_head.mask_heads.\(head).2.bias", expected: 1)[0])
        }
        defer {
            for hc in head0Convs { preparer.release(hc.conv, owned: hc.owned) }
        }

        // ---- Tail: fine strips x 2 sub-strips, batched 2 sub-strips per
        // command buffer (see Fine above). head0Convs / head2Weights /
        // head2Biases are indexed by slot into tailHeads.
        let subCount = max(1, tailStripCount / fineStripCount)
        let (subH256, _) = Self.makeTailSubStripPlans(finePlan: finePlans[0], fineHeight256: h256, subCount: subCount)
        let subH512 = subH256 * 2
        let subH1024 = subH256 * 4
        let t512A = try runtime.makeTextureImage(width: 512, height: subH512, channels: 256)
        let tC1 = try runtime.makeTextureImage(width: 512, height: subH512, channels: 128)
        let tPs = try runtime.makeTextureImage(width: 1024, height: subH1024, channels: 64)
        let tU2 = try runtime.makeTextureImage(width: 1024, height: subH1024, channels: 64)
        let tH0 = try runtime.makeTextureImage(width: 1024, height: subH1024, channels: 32)
        defer {
            MetalRuntime.purgeTextureIfStandalone(t512A.texture)
            MetalRuntime.purgeTextureIfStandalone(tC1.texture)
            MetalRuntime.purgeTextureIfStandalone(tPs.texture)
            MetalRuntime.purgeTextureIfStandalone(tU2.texture)
            MetalRuntime.purgeTextureIfStandalone(tH0.texture)
        }
        var unitIdx = 0
        let totalUnits = finePlans.count * subCount
        while unitIdx < totalUnits {
            let batchEnd = min(unitIdx + 2, totalUnits)
            let cb = runtime.makeMPSCommandBuffer()
            for unit in unitIdx..<batchEnd {
                let finePlan = finePlans[unit / subCount]
                let (_, subPlans) = Self.makeTailSubStripPlans(finePlan: finePlan, fineHeight256: h256, subCount: subCount)
                let subPlan = subPlans[unit % subCount]
                try self.encodeBilinear2x(cb: cb, src: path1, dst: t512A, srcRowOffset: finePlan.inputStartRow64 * 4 + subPlan.localInputStartRow256, srcHeight: subH256)
                try self.encodeConv(cb: cb, conv: tailConv1, src: t512A, dst: tC1)
                try self.encodeConv(cb: cb, conv: tailUp0, src: tC1, dst: t512A)
                try self.encodePixelShuffleBias(cb: cb, src: t512A, dst: tPs, biasBuf: tailUp0Bias, scale: 2, applyRelu: true)
                try self.encodeConv(cb: cb, conv: tailUp2, src: tPs, dst: tU2)
                for slot in tailHeads.indices {
                    try self.encodeConv(cb: cb, conv: head0Convs[slot].conv, src: tU2, dst: tH0)
                    try self.encodeHead1x1SigmoidU8(
                        cb: cb, src: tH0, dst: outBuf,
                        dstOffset: slot * maskSize + subPlan.globalOutputStartRow1024 * BEN3ModelSpec.inputSize,
                        weights32: head2Weights[slot], bias: head2Biases[slot],
                        validStart: subPlan.validOutputStartRow1024,
                        validHeight: subPlan.validOutputHeight1024)
                }
                unitIdx += 1
            }
            cb.commit()
            if batchEnd == totalUnits {
                cb.waitUntilCompleted()
                if let error = cb.error {
                    throw MetalRuntime.RuntimeError.gpuExecutionFailed(error.localizedDescription)
                }
            }
        }
        var candidateMasks: [Data] = []
        candidateMasks.reserveCapacity(BEN3ModelSpec.candidateMaskCount)
        for head in 0..<BEN3ModelSpec.candidateMaskCount {
            candidateMasks.append(tailHeads.contains(head) ? Data(count: maskSize) : Data())
        }
        let outPtr = outBuf.contents()
        UnsafeRawBufferPointer(start: outPtr, count: outBuf.length).withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            for (slot, head) in tailHeads.enumerated() {
                candidateMasks[head].withUnsafeMutableBytes { dstRaw in
                    guard let dstBase = dstRaw.baseAddress else { return }
                    memcpy(dstBase, base.advanced(by: slot * maskSize), maskSize)
                }
            }
        }
        MetalRuntime.purgeTextureIfStandalone(path1.texture)
        return (candidateMasks, selectedHeadIndex)
    }


    // MARK: - Residual Conv Unit & Classifier Head

    private func runResidualConvUnit(
        input: MPSImage,
        prefix: String
    ) throws -> MPSImage {
        let out = try runtime.makeTextureImage(width: input.width, height: input.height, channels: input.featureChannels)
        try autoreleasepool {
            let tA = try runtime.makeTextureImage(width: input.width, height: input.height, channels: input.featureChannels)
            let (c1, c1Owned) = try preparer.makeFoldedConv(prefix: "\(prefix).conv1", applyRelu: true)
            let (c2, c2Owned) = try preparer.makeFoldedConv(prefix: "\(prefix).conv2", applyRelu: false)
            defer {
                MetalRuntime.purgeTextureIfStandalone(tA.texture)
                preparer.release(c1, owned: c1Owned)
                preparer.release(c2, owned: c2Owned)
            }
            try executeSync { cb in
                try self.encodeTexRelu(cb: cb, src: input, dst: tA)
                try self.encodeConv(cb: cb, conv: c1, src: tA, dst: out)
                try self.encodeConv(cb: cb, conv: c2, src: out, dst: tA)
                try self.encodeTexAdd(cb: cb, a: input, b: tA, dst: out)
            }
        }
        return out
    }

    private func runClassifierHeadCPU(pooled: [Float]) throws -> Int {
        func linearLayer(input: [Float], weightName: String, biasName: String, applyReLU: Bool) throws -> [Float] {
            return try weights.withFloat32Tensor(named: weightName) { wPtr, wShape in
                try weights.withFloat32Tensor(named: biasName) { bPtr, bShape in
                    guard wShape.count == 2,
                          wShape[1] == input.count,
                          bShape == [wShape[0]] else {
                        throw DecoderError.invalidTensorShape(weightName)
                    }
                    let outDim = wShape[0]
                    let inDim = wShape[1]
                    var out = [Float](repeating: 0, count: outDim)
                    for o in 0..<outDim {
                        var acc = Double(bPtr[o])
                        let row = wPtr.advanced(by: o * inDim)
                        for i in 0..<inDim {
                            acc += Double(row[i]) * Double(input[i])
                        }
                        let val = Float(acc)
                        out[o] = (applyReLU && val < 0) ? 0 : val
                    }
                    return out
                }
            }
        }

        let hidden = try linearLayer(
            input: pooled,
            weightName: "seg_head.classifier_head.2.weight",
            biasName: "seg_head.classifier_head.2.bias",
            applyReLU: true
        )
        let scores = try linearLayer(
            input: hidden,
            weightName: "seg_head.classifier_head.4.weight",
            biasName: "seg_head.classifier_head.4.bias",
            applyReLU: false
        )
        guard scores.count == BEN3ModelSpec.candidateMaskCount else {
            throw DecoderError.missingOutput
        }
        var bestIndex = 0
        var bestScore = scores[0]
        for i in 1..<scores.count where scores[i] > bestScore {
            bestScore = scores[i]
            bestIndex = i
        }
        return bestIndex
    }

    // MARK: - Unified Conv2D & Texture Compute Encoders

    private func executeSync(_ encode: (MPSCommandBuffer) throws -> Void) throws {
        try autoreleasepool {
            let cb = runtime.makeMPSCommandBuffer()
            try encode(cb)
            cb.commit()
            cb.waitUntilCompleted()
            if let error = cb.error {
                throw MetalRuntime.RuntimeError.gpuExecutionFailed(error.localizedDescription)
            }
        }
    }

    private func encodeConv(
        cb: MTLCommandBuffer,
        conv: DPTWeightPreparer.PreparedConv,
        src: MPSImage,
        dst: MPSImage,
        dstChannelOffset: Int = 0
    ) throws {
        if let mpsConv = conv.mpsConv {
            mpsConv.destinationFeatureChannelOffset = dstChannelOffset
            mpsConv.encode(commandBuffer: cb, sourceImage: src, destinationImage: dst)
            return
        }

        guard let wBuf = conv.fp32Weight else {
            throw MetalRuntime.RuntimeError.invalidTensorData
        }
        let outH = dst.height
        let outW = dst.width
        let kDim = conv.cin * conv.kernelSize * conv.kernelSize
        let maxColBytes = 12 * 1024 * 1024
        let tileOutH = min(outH, max(1, maxColBytes / (kDim * outW * MemoryLayout<Float>.size)))

        let colBytes = kDim * tileOutH * outW * MemoryLayout<Float>.size
        let outBytes = conv.cout * tileOutH * outW * MemoryLayout<Float>.size
        let colBuf: MTLBuffer
        if let existing = fp32ColBuf, existing.length >= colBytes {
            colBuf = existing
        } else {
            if let old = fp32ColBuf { MetalRuntime.purgeBufferIfStandalone(old) }
            let created = try runtime.makeSharedBuffer(byteLength: max(colBytes, maxColBytes))
            fp32ColBuf = created
            colBuf = created
        }
        let outBuf: MTLBuffer
        if let existing = fp32OutBuf, existing.length >= outBytes {
            outBuf = existing
        } else {
            if let old = fp32OutBuf { MetalRuntime.purgeBufferIfStandalone(old) }
            let created = try runtime.makeSharedBuffer(byteLength: outBytes)
            fp32OutBuf = created
            outBuf = created
        }

        let dummyBias = conv.fp32Bias ?? wBuf
        let wMat = MPSMatrix(buffer: wBuf, descriptor: MPSMatrixDescriptor(rows: conv.cout, columns: kDim, rowBytes: kDim * 4, dataType: .float32))
        let kernels = runtime.kernels

        var row = 0
        while row < outH {
            let curH = min(tileOutH, outH - row)
            let curHW = curH * outW

            let imEnc = try MetalRuntime.makeComputeEncoder(on: cb, label: "im2col")
            imEnc.setComputePipelineState(kernels.texIm2Col)
            imEnc.setTexture(src.texture, index: 0)
            imEnc.setBuffer(colBuf, offset: 0, index: 0)
            var cinU = UInt32(conv.cin); var rowU = UInt32(row); var curHU = UInt32(curH)
            var outWU = UInt32(outW); var kU = UInt32(conv.kernelSize)
            var strU = UInt32(conv.stride); var padU = UInt32(conv.pad)
            imEnc.setBytes(&cinU, length: 4, index: 1)
            imEnc.setBytes(&rowU, length: 4, index: 2)
            imEnc.setBytes(&curHU, length: 4, index: 3)
            imEnc.setBytes(&outWU, length: 4, index: 4)
            imEnc.setBytes(&kU, length: 4, index: 5)
            imEnc.setBytes(&strU, length: 4, index: 6)
            imEnc.setBytes(&padU, length: 4, index: 7)
            imEnc.dispatchThreads(
                MTLSize(width: outW, height: curH, depth: (conv.cin + 3) / 4),
                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
            )
            imEnc.endEncoding()

            let mm = runtime.matrixMultiplication(
                transposeLeft: false, transposeRight: false,
                resultRows: conv.cout, resultColumns: curHW, interiorColumns: kDim
            )
            let colMat = MPSMatrix(buffer: colBuf, descriptor: MPSMatrixDescriptor(rows: kDim, columns: curHW, rowBytes: curHW * 4, dataType: .float32))
            let outMat = MPSMatrix(buffer: outBuf, descriptor: MPSMatrixDescriptor(rows: conv.cout, columns: curHW, rowBytes: curHW * 4, dataType: .float32))
            mm.encode(commandBuffer: cb, leftMatrix: wMat, rightMatrix: colMat, resultMatrix: outMat)

            let wrEnc = try MetalRuntime.makeComputeEncoder(on: cb, label: "nchwBiasReluToTex")
            wrEnc.setComputePipelineState(kernels.nchwBiasReluToTex)
            wrEnc.setBuffer(outBuf, offset: 0, index: 0)
            wrEnc.setBuffer(dummyBias, offset: 0, index: 1)
            wrEnc.setTexture(dst.texture, index: 0)
            var coutU = UInt32(conv.cout); var sliceOffU = UInt32(dstChannelOffset / 4)
            var hasBiasU: UInt32 = (conv.fp32Bias != nil) ? 1 : 0
            var reluU: UInt32 = conv.applyRelu ? 1 : 0
            wrEnc.setBytes(&coutU, length: 4, index: 2)
            wrEnc.setBytes(&sliceOffU, length: 4, index: 3)
            wrEnc.setBytes(&rowU, length: 4, index: 4)
            wrEnc.setBytes(&curHU, length: 4, index: 5)
            wrEnc.setBytes(&outWU, length: 4, index: 6)
            wrEnc.setBytes(&hasBiasU, length: 4, index: 7)
            wrEnc.setBytes(&reluU, length: 4, index: 8)
            wrEnc.dispatchThreads(
                MTLSize(width: outW, height: curH, depth: (conv.cout + 3) / 4),
                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
            )
            wrEnc.endEncoding()

            row += curH
        }
    }

    private func encodeTokensToTex(
        cb: MTLCommandBuffer,
        feature: DINOv3Encoder.Feature,
        startRow64: Int,
        dst: MPSImage,
        height: Int
    ) throws {
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "tokensToTex")
        let k = runtime.kernels
        if let scalesBuf = feature.channelScales {
            let byteOffset = feature.patchByteOffset + startRow64 * 64 * BEN3ModelSpec.hiddenSize
            enc.setComputePipelineState(k.tokensI8ToTex)
            enc.setBuffer(feature.buffer, offset: byteOffset, index: 0)
            enc.setBuffer(scalesBuf, offset: 0, index: 1)
            enc.setTexture(dst.texture, index: 0)
            var hU = UInt32(height)
            enc.setBytes(&hU, length: 4, index: 2)
        } else {
            let elemBytes = runtime.precision.elementByteSize
            let byteOffset = feature.patchByteOffset + startRow64 * 64 * BEN3ModelSpec.hiddenSize * elemBytes
            enc.setComputePipelineState(k.tokensToTex)
            enc.setBuffer(feature.buffer, offset: byteOffset, index: 0)
            enc.setTexture(dst.texture, index: 0)
            var hU = UInt32(height)
            enc.setBytes(&hU, length: 4, index: 1)
        }
        enc.dispatchThreads(MTLSize(width: 64, height: height, depth: 192), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 4))
        enc.endEncoding()
    }

    private func encodeTexRelu(cb: MTLCommandBuffer, src: MPSImage, dst: MPSImage) throws {
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "texRelu")
        let k = runtime.kernels
        enc.setComputePipelineState(k.texRelu)
        enc.setTexture(src.texture, index: 0)
        enc.setTexture(dst.texture, index: 1)
        enc.dispatchThreads(MTLSize(width: dst.width, height: dst.height, depth: dst.texture.arrayLength), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 4))
        enc.endEncoding()
    }

    private func encodeTexAdd3(cb: MTLCommandBuffer, a: MPSImage, b: MPSImage, c: MPSImage, dst: MPSImage) throws {
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "texAdd3")
        enc.setComputePipelineState(runtime.kernels.texAdd3)
        enc.setTexture(a.texture, index: 0)
        enc.setTexture(b.texture, index: 1)
        enc.setTexture(c.texture, index: 2)
        enc.setTexture(dst.texture, index: 3)
        enc.dispatchThreads(MTLSize(width: dst.width, height: dst.height, depth: dst.texture.arrayLength), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 4))
        enc.endEncoding()
    }

    private func encodeTexAdd(cb: MTLCommandBuffer, a: MPSImage, b: MPSImage, dst: MPSImage) throws {
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "texAdd")
        let k = runtime.kernels
        enc.setComputePipelineState(k.texAdd)
        enc.setTexture(a.texture, index: 0)
        enc.setTexture(b.texture, index: 1)
        enc.setTexture(dst.texture, index: 2)
        enc.dispatchThreads(MTLSize(width: dst.width, height: dst.height, depth: dst.texture.arrayLength), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 4))
        enc.endEncoding()
    }

    /// Fused RCU skip: dstSkip = a + b + bilinear2x(coarse, coarseRowOffset);
    /// dstRelu = max(dstSkip, 0). One kernel pass instead of five.
    private func encodeRCUSkipBilinearRelu(
        cb: MTLCommandBuffer,
        a: MPSImage,
        b: MPSImage,
        coarse: MPSImage,
        coarseRowOffset: Int,
        dstSkip: MPSImage,
        dstRelu: MPSImage
    ) throws {
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "rcuSkipBilinearRelu")
        let k = runtime.kernels
        enc.setComputePipelineState(k.texRCUSkipBilinearRelu)
        enc.setTexture(a.texture, index: 0)
        enc.setTexture(b.texture, index: 1)
        enc.setTexture(coarse.texture, index: 2)
        enc.setTexture(dstSkip.texture, index: 3)
        enc.setTexture(dstRelu.texture, index: 4)
        var offU = UInt32(coarseRowOffset)
        enc.setBytes(&offU, length: 4, index: 0)
        var hU = UInt32(dstSkip.height / 2)
        enc.setBytes(&hU, length: 4, index: 1)
        enc.dispatchThreads(MTLSize(width: dstSkip.width, height: dstSkip.height, depth: dstSkip.texture.arrayLength), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 4))
        enc.endEncoding()
    }

    private func encodeBilinear2x(cb: MTLCommandBuffer, src: MPSImage, dst: MPSImage, srcRowOffset: Int = 0, srcHeight: Int? = nil) throws {
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "bilinear2x")
        let k = runtime.kernels
        enc.setComputePipelineState(k.texBilinear2x)
        enc.setTexture(src.texture, index: 0)
        enc.setTexture(dst.texture, index: 1)
        var offU = UInt32(srcRowOffset)
        enc.setBytes(&offU, length: 4, index: 0)
        var hU = UInt32(srcHeight ?? src.height)
        enc.setBytes(&hU, length: 4, index: 1)
        enc.dispatchThreads(MTLSize(width: dst.width, height: dst.height, depth: dst.texture.arrayLength), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 4))
        enc.endEncoding()
    }

    private func encodePixelShuffleBias(
        cb: MTLCommandBuffer,
        src: MPSImage,
        dst: MPSImage,
        biasBuf: MTLBuffer,
        scale: Int,
        applyRelu: Bool,
        dstRowOffset: Int = 0
    ) throws {
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "pixelShuffleBias")
        let k = runtime.kernels
        enc.setComputePipelineState(k.texPixelShuffleBias)
        enc.setTexture(src.texture, index: 0)
        enc.setTexture(dst.texture, index: 1)
        enc.setBuffer(biasBuf, offset: 0, index: 0)
        var sU = UInt32(scale); var rU: UInt32 = applyRelu ? 1 : 0; var offU = UInt32(dstRowOffset)
        enc.setBytes(&sU, length: 4, index: 1)
        enc.setBytes(&rU, length: 4, index: 2)
        enc.setBytes(&offU, length: 4, index: 3)
        enc.dispatchThreads(
            MTLSize(width: src.width * scale, height: src.height * scale, depth: dst.texture.arrayLength),
            threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 4)
        )
        enc.endEncoding()
    }

    private func encodeTexCopyRows(
        cb: MTLCommandBuffer,
        src: MPSImage,
        dst: MPSImage,
        srcStartRow: Int,
        dstStartRow: Int = 0,
        rowCount: Int? = nil
    ) throws {
        let rows = rowCount ?? dst.height
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "texCopyRows")
        let k = runtime.kernels
        enc.setComputePipelineState(k.texCopyRows)
        enc.setTexture(src.texture, index: 0)
        enc.setTexture(dst.texture, index: 1)
        var srU = UInt32(srcStartRow)
        var drU = UInt32(dstStartRow)
        var rcU = UInt32(rows)
        enc.setBytes(&srU, length: 4, index: 0)
        enc.setBytes(&drU, length: 4, index: 1)
        enc.setBytes(&rcU, length: 4, index: 2)
        enc.dispatchThreads(MTLSize(width: dst.width, height: rows, depth: dst.texture.arrayLength), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 4))
        enc.endEncoding()
    }

    private func encodeMaskedChannelSum(cb: MTLCommandBuffer, src: MPSImage, outSum: MTLBuffer, validStart: Int, validEnd: Int, outOffset: Int = 0) throws {
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "maskedChannelSum")
        let k = runtime.kernels
        enc.setComputePipelineState(k.texMaskedChannelSum)
        enc.setTexture(src.texture, index: 0)
        enc.setBuffer(outSum, offset: 0, index: 0)
        var sU = UInt32(validStart); var eU = UInt32(validEnd); var oU = UInt32(outOffset)
        enc.setBytes(&sU, length: 4, index: 1)
        enc.setBytes(&eU, length: 4, index: 2)
        enc.setBytes(&oU, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: src.texture.arrayLength, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }

    private func encodeHead1x1SigmoidU8(
        cb: MTLCommandBuffer,
        src: MPSImage,
        dst: MTLBuffer,
        dstOffset: Int,
        weights32: [Float],
        bias: Float,
        validStart: Int,
        validHeight: Int
    ) throws {
        guard weights32.count == 32 else {
            throw DecoderError.invalidTensorShape("mask_head.2.weight")
        }
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "head1x1SigmoidU8")
        let k = runtime.kernels
        enc.setComputePipelineState(k.texHead1x1SigmoidU8)
        enc.setTexture(src.texture, index: 0)
        enc.setBuffer(dst, offset: dstOffset, index: 0)
        try weights32.withUnsafeBytes { wRaw in
            guard let base = wRaw.baseAddress else {
                throw DecoderError.invalidTensorShape("mask_head.2.weight")
            }
            enc.setBytes(base, length: 32 * MemoryLayout<Float>.size, index: 1)
        }
        var bVal = bias
        var vStart = UInt32(validStart)
        var vHeight = UInt32(validHeight)
        var wU = UInt32(BEN3ModelSpec.inputSize)
        enc.setBytes(&bVal, length: 4, index: 2)
        enc.setBytes(&vStart, length: 4, index: 3)
        enc.setBytes(&vHeight, length: 4, index: 4)
        enc.setBytes(&wU, length: 4, index: 5)
        enc.dispatchThreads(MTLSize(width: BEN3ModelSpec.inputSize, height: validHeight, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
    }

    private func validateCandidateHeads() throws {
        for idx in 0..<BEN3ModelSpec.candidateMaskCount {
            let w0 = "seg_head.mask_head.mask_heads.\(idx).0.weight"
            let w2 = "seg_head.mask_head.mask_heads.\(idx).2.weight"
            guard weights.tensorShape(named: w0) == [32, 64, 3, 3] else { throw DecoderError.invalidTensorShape(w0) }
            guard weights.tensorShape(named: w2) == [1, 32, 1, 1] else { throw DecoderError.invalidTensorShape(w2) }
        }
    }
}
