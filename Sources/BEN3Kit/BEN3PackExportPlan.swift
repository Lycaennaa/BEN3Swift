import Foundation

/// Typed, deterministic export plan mapping PyTorch checkpoint descriptors to `.ben3` pack actions.
/// Resolves dropped tensors, BatchNorm-folded conv pairs, DPT ConvTranspose remaps, and per-tensor
/// weight encodings once up front before streaming payload bytes to disk.
struct BEN3PackExportPlan: Equatable, Sendable {
    enum WeightEncoding: Equatable, Sendable {
        case float16
        case int8Group64
    }

    struct BatchNormFoldInputs: Equatable, Sendable {
        let weight: CheckpointTensor
        let convBias: CheckpointTensor
        let bnRunningMean: CheckpointTensor
        let bnRunningVar: CheckpointTensor
        let bnGamma: CheckpointTensor
        let bnBeta: CheckpointTensor
        let outputBiasName: String
    }

    enum Action: Equatable, Sendable {
        case foldedBatchNormConv(BatchNormFoldInputs, encoding: WeightEncoding)
        case remapPixelShuffleConv(CheckpointTensor, stride: Int, encoding: WeightEncoding)
        case remapUpsample3x3Conv(CheckpointTensor, encoding: WeightEncoding)
        case directDPTConv(CheckpointTensor, encoding: WeightEncoding)
        case nativeFloat16(CheckpointTensor)
        case nativeInt8Group64(CheckpointTensor)
        case nativeFloat32(CheckpointTensor)
    }

    let actions: [Action]
    let droppedTensorNames: [String]

    private static let deadTensorNames: Set<String> = [
        "encoder.embeddings.mask_token",
        "encoder.norm.weight",
        "encoder.norm.bias"
    ]
    private static let deadTensorPrefix = "seg_head.scratch.refinenet4.resConfUnit1."

    static func build(
        from tensors: [CheckpointTensor],
        format: BEN3PackFormat
    ) throws -> BEN3PackExportPlan {
        var byName: [String: CheckpointTensor] = [:]
        byName.reserveCapacity(tensors.count)
        for tensor in tensors {
            guard byName[tensor.name] == nil else {
                throw BEN3PackFile.PackError.packFailed("Duplicate tensor descriptor: \(tensor.name)")
            }
            byName[tensor.name] = tensor
        }

        let (foldsByWeightName, foldCompanionNames) = try resolveBatchNormFolds(
            tensors: tensors,
            byName: byName
        )

        var actions: [Action] = []
        var dropped: [String] = []
        actions.reserveCapacity(tensors.count)

        for tensor in tensors.sorted(by: { $0.name < $1.name }) {
            if isDeadTensor(tensor.name) || foldCompanionNames.contains(tensor.name) || tensor.dtype != .float32 {
                dropped.append(tensor.name)
                continue
            }
            actions.append(classifyActiveTensor(
                tensor,
                foldInputs: foldsByWeightName[tensor.name],
                format: format
            ))
        }

        return BEN3PackExportPlan(actions: actions, droppedTensorNames: dropped)
    }

    private static func isDeadTensor(_ name: String) -> Bool {
        deadTensorNames.contains(name) || name.hasPrefix(deadTensorPrefix)
    }

    private static func isFinalMaskReadoutWeight(_ name: String) -> Bool {
        name.hasPrefix("seg_head.mask_head.mask_heads.") && name.hasSuffix(".2.weight")
    }

    private static func resolveBatchNormFolds(
        tensors: [CheckpointTensor],
        byName: [String: CheckpointTensor]
    ) throws -> (foldsByWeightName: [String: BatchNormFoldInputs], companionNames: Set<String>) {
        var folds: [String: BatchNormFoldInputs] = [:]
        var companions: Set<String> = []

        func requireCompanion(_ name: String) throws -> CheckpointTensor {
            guard let tensor = byName[name], tensor.dtype == .float32 else {
                throw BEN3PackFile.PackError.packFailed("Missing float32 BatchNorm companion tensor \(name)")
            }
            return tensor
        }

        for tensor in tensors where !isDeadTensor(tensor.name) {
            let convAndBN: (convSuffix: String, bnToken: String)?
            if tensor.name.hasSuffix(".conv1.weight") {
                convAndBN = (".conv1.weight", "bn1")
            } else if tensor.name.hasSuffix(".conv2.weight") {
                convAndBN = (".conv2.weight", "bn2")
            } else {
                convAndBN = nil
            }
            guard let (convSuffix, bnToken) = convAndBN else { continue }

            let unitPrefix = String(tensor.name.dropLast(convSuffix.count))
            let bnPrefix = "\(unitPrefix).\(bnToken)"
            guard byName["\(bnPrefix).running_mean"] != nil else { continue }
            guard tensor.shape.count == 4 else {
                throw BEN3PackFile.PackError.packFailed("Expected 4D conv weight for BatchNorm fold: \(tensor.name)")
            }

            let convPrefix = String(tensor.name.dropLast(".weight".count))
            let convBiasName = "\(convPrefix).bias"
            let inputs = BatchNormFoldInputs(
                weight: tensor,
                convBias: try requireCompanion(convBiasName),
                bnRunningMean: try requireCompanion("\(bnPrefix).running_mean"),
                bnRunningVar: try requireCompanion("\(bnPrefix).running_var"),
                bnGamma: try requireCompanion("\(bnPrefix).weight"),
                bnBeta: try requireCompanion("\(bnPrefix).bias"),
                outputBiasName: convBiasName
            )
            folds[tensor.name] = inputs
            companions.insert(convBiasName)
            for suffix in ["weight", "bias", "running_mean", "running_var", "num_batches_tracked"] {
                companions.insert("\(bnPrefix).\(suffix)")
            }
        }

        return (folds, companions)
    }

    private static func classifyActiveTensor(
        _ tensor: CheckpointTensor,
        foldInputs: BatchNormFoldInputs?,
        format: BEN3PackFormat
    ) -> Action {
        let pyramidEncoding: WeightEncoding = (format == .int8) ? .int8Group64 : .float16

        if let foldInputs {
            return .foldedBatchNormConv(foldInputs, encoding: pyramidEncoding)
        }
        switch tensor.name {
        case "seg_head.resize_layers.0.weight":
            return .remapPixelShuffleConv(tensor, stride: 4, encoding: pyramidEncoding)
        case "seg_head.resize_layers.1.weight":
            return .remapPixelShuffleConv(tensor, stride: 2, encoding: pyramidEncoding)
        case "seg_head.mask_head.upsample_2x.0.weight":
            return .remapUpsample3x3Conv(tensor, encoding: .float16)
        case "encoder.embeddings.patch_embeddings.weight":
            return .nativeFloat16(tensor)
        default:
            break
        }

        if tensor.name.hasPrefix("seg_head."),
           tensor.shape.count == 4,
           !isFinalMaskReadoutWeight(tensor.name) {
            let encoding: WeightEncoding = tensor.name.hasPrefix("seg_head.mask_head.")
                ? .float16
                : pyramidEncoding
            return .directDPTConv(tensor, encoding: encoding)
        }

        if tensor.name.hasPrefix("encoder.layer."), tensor.shape.count == 2 {
            return (format == .int8) ? .nativeInt8Group64(tensor) : .nativeFloat16(tensor)
        }

        return .nativeFloat32(tensor)
    }
}
