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
        let result = try decode(features: &features, headOverride: headOverride)
        return result.candidates[result.selected]
    }

    func runAllMaskBytes(features: inout [DINOv3Encoder.Feature], headOverride: Int? = nil) throws -> (candidates: [Data], selected: Int) {
        try decode(features: &features, headOverride: headOverride)
    }

    private func decode(features: inout [DINOv3Encoder.Feature], headOverride: Int? = nil) throws -> (candidates: [Data], selected: Int) {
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
                feature0: features[0], path2At128: path2At128, headOverride: headOverride)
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
        let tS4 = try autoreleasepool { () throws -> MPSImage in
            let tF3 = try runtime.makeTextureImage(width: 64, height: 64, channels: 768)
            let out = try runtime.makeTextureImage(width: 64, height: 64, channels: 1024)
            defer { MetalRuntime.purgeTextureIfStandalone(tF3.texture) }
            let (proj3, proj3Owned) = try preparer.makeConv(weightName: "seg_head.projects.3.weight", biasName: "seg_head.projects.3.bias")
            defer { preparer.release(proj3, owned: proj3Owned) }
            try executeSync { cb in
                try self.encodeTokensToTex(cb: cb, feature: f3, startRow64: 0, dst: tF3, height: 64)
                try self.encodeConv(cb: cb, conv: proj3, src: tF3, dst: out)
            }
            return out
        }

        // Split resize_layers.3 (1024->1024, 3x3 s=2) into four 256-channel quarters (4.5 MiB FP16 each).
        let tS4Down = try runtime.makeTextureImage(width: 32, height: 32, channels: 1024)
        for q in 0..<4 {
            try autoreleasepool {
                let range = (q * 256)..<((q + 1) * 256)
                let (conv, convOwned) = try preparer.makeConv(
                    weightName: "seg_head.resize_layers.3.weight",
                    biasName: "seg_head.resize_layers.3.bias",
                    outChannelRange: range,
                    stride: 2,
                    pad: 1
                )
                defer { preparer.release(conv, owned: convOwned) }
                try executeSync { cb in
                    try self.encodeConv(cb: cb, conv: conv, src: tS4, dst: tS4Down, dstChannelOffset: q * 256)
                }
            }
        }
        MetalRuntime.purgeTextureIfStandalone(tS4.texture)

        let tL4 = try autoreleasepool { () throws -> MPSImage in
            let out = try runtime.makeTextureImage(width: 32, height: 32, channels: 256)
            let (l4Conv, l4ConvOwned) = try preparer.makeConv(weightName: "seg_head.scratch.layer4_rn.weight", biasName: nil)
            defer { preparer.release(l4Conv, owned: l4ConvOwned) }
            try executeSync { cb in
                try self.encodeConv(cb: cb, conv: l4Conv, src: tS4Down, dst: out)
            }
            return out
        }
        MetalRuntime.purgeTextureIfStandalone(tS4Down.texture)

        let tRcu2 = try runResidualConvUnit(input: tL4, prefix: "seg_head.scratch.refinenet4.resConfUnit2")
        MetalRuntime.purgeTextureIfStandalone(tL4.texture)

        let path4At64 = try runtime.makeTextureImage(width: 64, height: 64, channels: 256)
        try autoreleasepool {
            let tOut32 = try runtime.makeTextureImage(width: 32, height: 32, channels: 256)
            defer { MetalRuntime.purgeTextureIfStandalone(tOut32.texture) }
            let (outConv, outConvOwned) = try preparer.makeConv(weightName: "seg_head.scratch.refinenet4.out_conv.weight", biasName: "seg_head.scratch.refinenet4.out_conv.bias")
            defer { preparer.release(outConv, owned: outConvOwned) }
            try executeSync { cb in
                try self.encodeConv(cb: cb, conv: outConv, src: tRcu2, dst: tOut32)
                try self.encodeBilinear2x(cb: cb, src: tOut32, dst: path4At64)
            }
        }
        MetalRuntime.purgeTextureIfStandalone(tRcu2.texture)
        return path4At64
    }

    private func runScale3(
        f2: DINOv3Encoder.Feature,
        path4At64: MPSImage
    ) throws -> MPSImage {
        let tS3 = try autoreleasepool { () throws -> MPSImage in
            let tF2 = try runtime.makeTextureImage(width: 64, height: 64, channels: 768)
            let out = try runtime.makeTextureImage(width: 64, height: 64, channels: 1024)
            defer { MetalRuntime.purgeTextureIfStandalone(tF2.texture) }
            let (proj2, proj2Owned) = try preparer.makeConv(weightName: "seg_head.projects.2.weight", biasName: "seg_head.projects.2.bias")
            defer { preparer.release(proj2, owned: proj2Owned) }
            try executeSync { cb in
                try self.encodeTokensToTex(cb: cb, feature: f2, startRow64: 0, dst: tF2, height: 64)
                try self.encodeConv(cb: cb, conv: proj2, src: tF2, dst: out)
            }
            return out
        }

        let tL3 = try autoreleasepool { () throws -> MPSImage in
            let out = try runtime.makeTextureImage(width: 64, height: 64, channels: 256)
            let (l3Conv, l3ConvOwned) = try preparer.makeConv(weightName: "seg_head.scratch.layer3_rn.weight", biasName: nil)
            defer { preparer.release(l3Conv, owned: l3ConvOwned) }
            try executeSync { cb in
                try self.encodeConv(cb: cb, conv: l3Conv, src: tS3, dst: out)
            }
            return out
        }
        MetalRuntime.purgeTextureIfStandalone(tS3.texture)

        let tRcu1 = try runResidualConvUnit(input: tL3, prefix: "seg_head.scratch.refinenet3.resConfUnit1")
        MetalRuntime.purgeTextureIfStandalone(tL3.texture)

        let tSkip = try runtime.makeTextureImage(width: 64, height: 64, channels: 256)
        try executeSync { cb in
            try self.encodeTexAdd(cb: cb, a: path4At64, b: tRcu1, dst: tSkip)
        }
        MetalRuntime.purgeTextureIfStandalone(tRcu1.texture)

        let tRcu2 = try runResidualConvUnit(input: tSkip, prefix: "seg_head.scratch.refinenet3.resConfUnit2")
        MetalRuntime.purgeTextureIfStandalone(tSkip.texture)

        let path3At64 = try runtime.makeTextureImage(width: 64, height: 64, channels: 256)
        try autoreleasepool {
            let (outConv, outConvOwned) = try preparer.makeConv(weightName: "seg_head.scratch.refinenet3.out_conv.weight", biasName: "seg_head.scratch.refinenet3.out_conv.bias")
            defer { preparer.release(outConv, owned: outConvOwned) }
            try executeSync { cb in
                try self.encodeConv(cb: cb, conv: outConv, src: tRcu2, dst: path3At64)
            }
        }
        MetalRuntime.purgeTextureIfStandalone(tRcu2.texture)
        return path3At64
    }

    private func runScale2(
        f1: DINOv3Encoder.Feature,
        path3At64: MPSImage
    ) throws -> MPSImage {
        // 8-strip power-of-2 tiling (16@64 -> 32@128, halo=4@64=8@128 >= 5 receptive field).
        // Eliminates the 16 MiB tS2_128 and 32 MiB full-128 RCU spikes while staying bit-exact.
        let (h64, scale2Plans) = Self.makeScale2StripPlans(stripCount: 8)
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
        for plan in scale2Plans {
            try autoreleasepool {
                let tB = try runtime.makeTextureImage(width: 128, height: h128, channels: 256)
                defer { MetalRuntime.purgeTextureIfStandalone(tB.texture) }

                try autoreleasepool {
                    let tF1 = try runtime.makeTextureImage(width: 64, height: h64, channels: 768)
                    let tS2_64 = try runtime.makeTextureImage(width: 64, height: h64, channels: 512)
                    let tPsIn = try runtime.makeTextureImage(width: 64, height: h64, channels: 2048)
                    let tS2_128 = try runtime.makeTextureImage(width: 128, height: h128, channels: 512)
                    defer {
                        MetalRuntime.purgeTextureIfStandalone(tF1.texture)
                        MetalRuntime.purgeTextureIfStandalone(tS2_64.texture)
                        MetalRuntime.purgeTextureIfStandalone(tPsIn.texture)
                        MetalRuntime.purgeTextureIfStandalone(tS2_128.texture)
                    }
                    try executeSync { cb in
                        try self.encodeTokensToTex(cb: cb, feature: f1, startRow64: plan.inputStartRow64, dst: tF1, height: h64)
                        try self.encodeConv(cb: cb, conv: proj1, src: tF1, dst: tS2_64)
                        try self.encodeConv(cb: cb, conv: r1Conv, src: tS2_64, dst: tPsIn)
                        try self.encodePixelShuffleBias(cb: cb, src: tPsIn, dst: tS2_128, biasBuf: r1Bias, scale: 2, applyRelu: false)
                        try self.encodeConv(cb: cb, conv: l2Conv, src: tS2_128, dst: tB)
                    }
                }

                let tA = try runtime.makeTextureImage(width: 128, height: h128, channels: 256)
                let tC = try runtime.makeTextureImage(width: 128, height: h128, channels: 256)
                let tP3Strip = try runtime.makeTextureImage(width: 64, height: h64, channels: 256)
                defer {
                    MetalRuntime.purgeTextureIfStandalone(tA.texture)
                    MetalRuntime.purgeTextureIfStandalone(tC.texture)
                    MetalRuntime.purgeTextureIfStandalone(tP3Strip.texture)
                }
                try executeSync { cb in
                    try self.encodeTexRelu(cb: cb, src: tB, dst: tA)
                    try self.encodeConv(cb: cb, conv: rcu1C1, src: tA, dst: tC)
                    try self.encodeConv(cb: cb, conv: rcu1C2, src: tC, dst: tA)
                    try self.encodeTexAdd(cb: cb, a: tB, b: tA, dst: tC)
                    try self.encodeTexCopyRows(cb: cb, src: path3At64, dst: tP3Strip, srcStartRow: plan.inputStartRow64)
                    try self.encodeBilinear2x(cb: cb, src: tP3Strip, dst: tA)
                    try self.encodeTexAdd(cb: cb, a: tA, b: tC, dst: tB)
                    try self.encodeTexRelu(cb: cb, src: tB, dst: tA)
                    try self.encodeConv(cb: cb, conv: rcu2C1, src: tA, dst: tC)
                    try self.encodeConv(cb: cb, conv: rcu2C2, src: tC, dst: tA)
                    try self.encodeTexAdd(cb: cb, a: tB, b: tA, dst: tC)
                    try self.encodeConv(cb: cb, conv: outConv2, src: tC, dst: tA)
                    try self.encodeTexCopyRows(
                        cb: cb,
                        src: tA,
                        dst: path2At128,
                        srcStartRow: plan.validOutputStartRow128,
                        dstStartRow: plan.globalOutputStartRow128,
                        rowCount: plan.validOutputHeight128
                    )
                }
            }
        }
        return path2At128
    }

    // MARK: - Stage 2+3 Fused: 16-Strip Fine + 4x Sub-Strip Tail (Zero path1Buf, <= 33 MiB heap!)

    /// The fused tail computes all three candidate heads; the
    /// single-mask entry point picks `candidates[selected]`.
    /// Single-mask entry points keep `runMaskBytes`.

    private func runFusedFineAndTailImpl(
        feature0: DINOv3Encoder.Feature,
        path2At128: MPSImage,
        headOverride: Int? = nil
    ) throws -> ([Data], Int) {
        let (h64, finePlans) = Self.makeFineStripPlans(stripCount: 16)
        let h128 = h64 * 2
        let h256 = h64 * 4
        let subCount = 8

        let (proj0, proj0Owned) = try preparer.makeConv(weightName: "seg_head.projects.0.weight", biasName: "seg_head.projects.0.bias")
        let (resize0, resize0Owned) = try preparer.makeResizePixelShuffleConv(weightName: "seg_head.resize_layers.0.weight", stride: 4)
        let resize0Bias = try preparer.makeFloatBuffer(name: "seg_head.resize_layers.0.bias", expected: 256)
        let (layer1Rn, layer1RnOwned) = try preparer.makeConv(weightName: "seg_head.scratch.layer1_rn.weight", biasName: nil)
        let (rcu1C1, rcu1C1Owned) = try preparer.makeFoldedConv(prefix: "seg_head.scratch.refinenet1.resConfUnit1.conv1", applyRelu: true)
        let (rcu1C2, rcu1C2Owned) = try preparer.makeFoldedConv(prefix: "seg_head.scratch.refinenet1.resConfUnit1.conv2", applyRelu: false)
        let (rcu2C1, rcu2C1Owned) = try preparer.makeFoldedConv(prefix: "seg_head.scratch.refinenet1.resConfUnit2.conv1", applyRelu: true)
        let (rcu2C2, rcu2C2Owned) = try preparer.makeFoldedConv(prefix: "seg_head.scratch.refinenet1.resConfUnit2.conv2", applyRelu: false)
        let (outConv1, outConv1Owned) = try preparer.makeConv(weightName: "seg_head.scratch.refinenet1.out_conv.weight", biasName: "seg_head.scratch.refinenet1.out_conv.bias")

        let (tailConv1, tailConv1Owned) = try preparer.makeConv(weightName: "seg_head.mask_head.output_conv1.weight", biasName: "seg_head.mask_head.output_conv1.bias")
        let (tailUp0, tailUp0Owned) = try preparer.makeUpsample3x3Conv(weightName: "seg_head.mask_head.upsample_2x.0.weight")
        let tailUp0Bias = try preparer.makeFloatBuffer(name: "seg_head.mask_head.upsample_2x.0.bias", expected: 64)
        let (tailUp2, tailUp2Owned) = try preparer.makeConv(weightName: "seg_head.mask_head.upsample_2x.2.weight", biasName: "seg_head.mask_head.upsample_2x.2.bias", applyRelu: true)

        var head0Convs: [(conv: DPTWeightPreparer.PreparedConv, owned: Bool)] = []
        var head2Weights: [[Float]] = []
        var head2Biases: [Float] = []
        for h in 0..<BEN3ModelSpec.candidateMaskCount {
            head0Convs.append(try preparer.makeConv(
                weightName: "seg_head.mask_head.mask_heads.\(h).0.weight",
                biasName: "seg_head.mask_head.mask_heads.\(h).0.bias",
                applyRelu: true
            ))
            head2Weights.append(try preparer.readFloatVector(name: "seg_head.mask_head.mask_heads.\(h).2.weight", expected: 32))
            head2Biases.append(try preparer.readFloatVector(name: "seg_head.mask_head.mask_heads.\(h).2.bias", expected: 1)[0])
        }

        defer {
            preparer.release(proj0, owned: proj0Owned); preparer.release(resize0, owned: resize0Owned); MetalRuntime.purgeBufferIfStandalone(resize0Bias)
            preparer.release(layer1Rn, owned: layer1RnOwned); preparer.release(rcu1C1, owned: rcu1C1Owned); preparer.release(rcu1C2, owned: rcu1C2Owned); preparer.release(rcu2C1, owned: rcu2C1Owned); preparer.release(rcu2C2, owned: rcu2C2Owned); preparer.release(outConv1, owned: outConv1Owned)
            preparer.release(tailConv1, owned: tailConv1Owned); preparer.release(tailUp0, owned: tailUp0Owned); MetalRuntime.purgeBufferIfStandalone(tailUp0Bias); preparer.release(tailUp2, owned: tailUp2Owned)
            for hc in head0Convs { preparer.release(hc.conv, owned: hc.owned) }
        }

        let sumBuf = try runtime.makeSharedBuffer(byteLength: 256 * MemoryLayout<Float>.size)
        let u8Buf = try runtime.makeSharedBuffer(byteLength: BEN3ModelSpec.candidateMaskCount * 8 * BEN3ModelSpec.inputSize)
        defer {
            MetalRuntime.purgeBufferIfStandalone(sumBuf)
            MetalRuntime.purgeBufferIfStandalone(u8Buf)
        }

        let maskSize = BEN3ModelSpec.inputSize * BEN3ModelSpec.inputSize
        var candidateMasks = (0..<BEN3ModelSpec.candidateMaskCount).map { _ in Data(count: maskSize) }
        var accumSum = [Double](repeating: 0, count: 256)

        for plan in finePlans {
            try autoreleasepool {
            let tPath1Strip = try runtime.makeTextureImage(width: 256, height: h256, channels: 256)
            defer { MetalRuntime.purgeTextureIfStandalone(tPath1Strip.texture) }

            try autoreleasepool {
                let tA = try runtime.makeTextureImage(width: 256, height: h256, channels: 256)
                defer { MetalRuntime.purgeTextureIfStandalone(tA.texture) }

                try autoreleasepool {
                    let tF0 = try runtime.makeTextureImage(width: 64, height: h64, channels: 768)
                    let tP0 = try runtime.makeTextureImage(width: 64, height: h64, channels: 256)
                    let tPsIn = try runtime.makeTextureImage(width: 64, height: h64, channels: 4096)
                    defer {
                        MetalRuntime.purgeTextureIfStandalone(tF0.texture)
                        MetalRuntime.purgeTextureIfStandalone(tP0.texture)
                        MetalRuntime.purgeTextureIfStandalone(tPsIn.texture)
                    }
                    try executeSync { cb in
                        try self.encodeTokensToTex(cb: cb, feature: feature0, startRow64: plan.inputStartRow64, dst: tF0, height: h64)
                        try self.encodeConv(cb: cb, conv: proj0, src: tF0, dst: tP0)
                        try self.encodeConv(cb: cb, conv: resize0, src: tP0, dst: tPsIn)
                        try self.encodePixelShuffleBias(cb: cb, src: tPsIn, dst: tA, biasBuf: resize0Bias, scale: 4, applyRelu: false)
                    }
                }

                let tB = try runtime.makeTextureImage(width: 256, height: h256, channels: 256)
                let tC = try runtime.makeTextureImage(width: 256, height: h256, channels: 256)
                let tP2Strip = try runtime.makeTextureImage(width: 128, height: h128, channels: 256)
                defer {
                    MetalRuntime.purgeTextureIfStandalone(tB.texture)
                    MetalRuntime.purgeTextureIfStandalone(tC.texture)
                    MetalRuntime.purgeTextureIfStandalone(tP2Strip.texture)
                }
                try executeSync { cb in
                    try self.encodeConv(cb: cb, conv: layer1Rn, src: tA, dst: tB)
                    try self.encodeTexRelu(cb: cb, src: tB, dst: tA)
                    try self.encodeConv(cb: cb, conv: rcu1C1, src: tA, dst: tC)
                    try self.encodeConv(cb: cb, conv: rcu1C2, src: tC, dst: tA)
                    try self.encodeTexAdd(cb: cb, a: tB, b: tA, dst: tC)
                    try self.encodeTexCopyRows(cb: cb, src: path2At128, dst: tP2Strip, srcStartRow: plan.inputStartRow64 * 2)
                    try self.encodeBilinear2x(cb: cb, src: tP2Strip, dst: tA)
                    try self.encodeTexAdd(cb: cb, a: tA, b: tC, dst: tB)
                    try self.encodeTexRelu(cb: cb, src: tB, dst: tA)
                    try self.encodeConv(cb: cb, conv: rcu2C1, src: tA, dst: tC)
                    try self.encodeConv(cb: cb, conv: rcu2C2, src: tC, dst: tA)
                    try self.encodeTexAdd(cb: cb, a: tB, b: tA, dst: tC)
                    try self.encodeConv(cb: cb, conv: outConv1, src: tC, dst: tPath1Strip)
                    try self.encodeMaskedChannelSum(
                        cb: cb,
                        src: tPath1Strip,
                        outSum: sumBuf,
                        validStart: plan.validOutputStartRow256,
                        validEnd: plan.validOutputStartRow256 + plan.validOutputHeight256
                    )
                }

                let sumPtr = sumBuf.contents().assumingMemoryBound(to: Float.self)
                for c in 0..<256 {
                    accumSum[c] += Double(sumPtr[c])
                }
            }

            // Power-of-2 GPU-tile-aligned Tail sub-strips (8@256 -> 16@512 -> 32@1024, 1.00x tile alignment!).
            let (subH256, subPlans) = Self.makeTailSubStripPlans(finePlan: plan, fineHeight256: h256, subCount: subCount)
            let subH512 = subH256 * 2
            let subH1024 = subH256 * 4

            for subPlan in subPlans {
                try autoreleasepool {
                    let stripBytes = subPlan.validOutputHeight1024 * BEN3ModelSpec.inputSize
                    let tPs = try runtime.makeTextureImage(width: 1024, height: subH1024, channels: 64)
                    defer { MetalRuntime.purgeTextureIfStandalone(tPs.texture) }

                    try autoreleasepool {
                        let tSub = try runtime.makeTextureImage(width: 256, height: subH256, channels: 256)
                        let t512A = try runtime.makeTextureImage(width: 512, height: subH512, channels: 256)
                        let tC1 = try runtime.makeTextureImage(width: 512, height: subH512, channels: 128)
                        defer {
                            MetalRuntime.purgeTextureIfStandalone(tSub.texture)
                            MetalRuntime.purgeTextureIfStandalone(t512A.texture)
                            MetalRuntime.purgeTextureIfStandalone(tC1.texture)
                        }
                        try executeSync { cb in
                            try self.encodeTexCopyRows(cb: cb, src: tPath1Strip, dst: tSub, srcStartRow: subPlan.localInputStartRow256)
                            try self.encodeBilinear2x(cb: cb, src: tSub, dst: t512A)
                            try self.encodeConv(cb: cb, conv: tailConv1, src: t512A, dst: tC1)
                            try self.encodeConv(cb: cb, conv: tailUp0, src: tC1, dst: t512A)
                            try self.encodePixelShuffleBias(cb: cb, src: t512A, dst: tPs, biasBuf: tailUp0Bias, scale: 2, applyRelu: true)
                        }
                    }

                    let tU2 = try runtime.makeTextureImage(width: 1024, height: subH1024, channels: 64)
                    let tH0 = try runtime.makeTextureImage(width: 1024, height: subH1024, channels: 32)
                    defer {
                        MetalRuntime.purgeTextureIfStandalone(tU2.texture)
                        MetalRuntime.purgeTextureIfStandalone(tH0.texture)
                    }
                    try executeSync { cb in
                        try self.encodeConv(cb: cb, conv: tailUp2, src: tPs, dst: tU2)
                        for h in 0..<BEN3ModelSpec.candidateMaskCount {
                            try self.encodeConv(cb: cb, conv: head0Convs[h].conv, src: tU2, dst: tH0)
                            try self.encodeHead1x1SigmoidU8(
                                cb: cb,
                                src: tH0,
                                dst: u8Buf,
                                dstOffset: h * stripBytes,
                                weights32: head2Weights[h],
                                bias: head2Biases[h],
                                validStart: subPlan.validOutputStartRow1024,
                                validHeight: subPlan.validOutputHeight1024
                            )
                        }
                    }

                    let dstRowOffset = subPlan.globalOutputStartRow1024 * BEN3ModelSpec.inputSize
                    for h in 0..<BEN3ModelSpec.candidateMaskCount {
                        candidateMasks[h].withUnsafeMutableBytes { dstRaw in
                            guard let dstBase = dstRaw.baseAddress else { return }
                            memcpy(
                                dstBase.advanced(by: dstRowOffset),
                                u8Buf.contents().advanced(by: h * stripBytes),
                                stripBytes
                            )
                        }
                    }
                }
            }
            }
        }

        let invArea = 1.0 / Double(256 * 256)
        let pooled = accumSum.map { Float($0 * invArea) }
        // A fixed head override skips the classifier entirely; validate it
        // here too so an out-of-range index fails cleanly instead of trapping.
        let selectedHeadIndex: Int
        if let headOverride {
            guard (0..<BEN3ModelSpec.candidateMaskCount).contains(headOverride) else {
                throw DecoderError.invalidHeadOverride(headOverride)
            }
            selectedHeadIndex = headOverride
        } else {
            selectedHeadIndex = try runClassifierHeadCPU(pooled: pooled)
        }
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
            imEnc.setComputePipelineState(kernels.texIm2ColF32)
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
            wrEnc.setComputePipelineState(kernels.nchwBiasReluToTexF32)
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
            enc.setComputePipelineState(k.tokensI8ToTexF16)
            enc.setBuffer(feature.buffer, offset: byteOffset, index: 0)
            enc.setBuffer(scalesBuf, offset: 0, index: 1)
            enc.setTexture(dst.texture, index: 0)
            var hU = UInt32(height)
            enc.setBytes(&hU, length: 4, index: 2)
        } else {
            let elemBytes = runtime.precision.elementByteSize
            let byteOffset = feature.patchByteOffset + startRow64 * 64 * BEN3ModelSpec.hiddenSize * elemBytes
            enc.setComputePipelineState(runtime.precision.isFP16Activation ? k.tokensToTexF16 : k.tokensToTexF32)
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
        enc.setComputePipelineState(runtime.precision.isFP16Activation ? k.texReluF16 : k.texReluF32)
        enc.setTexture(src.texture, index: 0)
        enc.setTexture(dst.texture, index: 1)
        enc.dispatchThreads(MTLSize(width: dst.width, height: dst.height, depth: dst.texture.arrayLength), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 4))
        enc.endEncoding()
    }

    private func encodeTexAdd(cb: MTLCommandBuffer, a: MPSImage, b: MPSImage, dst: MPSImage) throws {
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "texAdd")
        let k = runtime.kernels
        enc.setComputePipelineState(runtime.precision.isFP16Activation ? k.texAddF16 : k.texAddF32)
        enc.setTexture(a.texture, index: 0)
        enc.setTexture(b.texture, index: 1)
        enc.setTexture(dst.texture, index: 2)
        enc.dispatchThreads(MTLSize(width: dst.width, height: dst.height, depth: dst.texture.arrayLength), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 4))
        enc.endEncoding()
    }

    private func encodeBilinear2x(cb: MTLCommandBuffer, src: MPSImage, dst: MPSImage) throws {
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "bilinear2x")
        let k = runtime.kernels
        enc.setComputePipelineState(runtime.precision.isFP16Activation ? k.texBilinear2xF16 : k.texBilinear2xF32)
        enc.setTexture(src.texture, index: 0)
        enc.setTexture(dst.texture, index: 1)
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
        enc.setComputePipelineState(runtime.precision.isFP16Activation ? k.texPixelShuffleBiasF16 : k.texPixelShuffleBiasF32)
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
        enc.setComputePipelineState(runtime.precision.isFP16Activation ? k.texCopyRowsF16 : k.texCopyRowsF32)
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

    private func encodeMaskedChannelSum(cb: MTLCommandBuffer, src: MPSImage, outSum: MTLBuffer, validStart: Int, validEnd: Int) throws {
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "maskedChannelSum")
        let k = runtime.kernels
        enc.setComputePipelineState(runtime.precision.isFP16Activation ? k.texMaskedChannelSumF16 : k.texMaskedChannelSumF32)
        enc.setTexture(src.texture, index: 0)
        enc.setBuffer(outSum, offset: 0, index: 0)
        var sU = UInt32(validStart); var eU = UInt32(validEnd)
        enc.setBytes(&sU, length: 4, index: 1)
        enc.setBytes(&eU, length: 4, index: 2)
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
        enc.setComputePipelineState(runtime.precision.isFP16Activation ? k.texHead1x1SigmoidU8F16 : k.texHead1x1SigmoidU8F32)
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
