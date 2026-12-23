import Foundation
import XCTest
@testable import BEN3Kit

final class PackFileTests: BEN3TestCase {
    func testPackExportPlanClassifiesDropsFoldsRemapsAndEncodings() throws {
        func makeTensor(_ name: String, _ shape: [Int], dtype: TensorDType = .float32) -> CheckpointTensor {
            let count = shape.reduce(1, *)
            var strides = [Int](repeating: 1, count: shape.count)
            if shape.count > 1 {
                for d in stride(from: shape.count - 2, through: 0, by: -1) {
                    strides[d] = strides[d + 1] * shape[d + 1]
                }
            }
            return CheckpointTensor(
                name: name, storageKey: "0", dtype: dtype,
                storageElementCount: count, storageOffset: 0, shape: shape, strides: strides
            )
        }

        let tensors: [CheckpointTensor] = [
            makeTensor("encoder.embeddings.patch_embeddings.weight", [8, 3, 2, 2]),
            makeTensor("encoder.embeddings.mask_token", [1, 1, 8]),
            makeTensor("encoder.norm.weight", [8]),
            makeTensor("encoder.layer.0.attention.q_proj.weight", [16, 128]),
            makeTensor("seg_head.projects.0.weight", [8, 16, 1, 1]),
            makeTensor("seg_head.resize_layers.0.weight", [4, 4, 4, 4]),
            makeTensor("seg_head.resize_layers.1.weight", [4, 4, 2, 2]),
            makeTensor("seg_head.mask_head.upsample_2x.0.weight", [128, 64, 4, 4]),
            makeTensor("seg_head.mask_head.mask_heads.0.0.weight", [32, 64, 3, 3]),
            makeTensor("seg_head.mask_head.mask_heads.0.2.weight", [1, 32, 1, 1]),
            makeTensor("seg_head.scratch.refinenet1.resConfUnit1.conv1.weight", [4, 4, 3, 3]),
            makeTensor("seg_head.scratch.refinenet1.resConfUnit1.conv1.bias", [4]),
            makeTensor("seg_head.scratch.refinenet1.resConfUnit1.bn1.running_mean", [4]),
            makeTensor("seg_head.scratch.refinenet1.resConfUnit1.bn1.running_var", [4]),
            makeTensor("seg_head.scratch.refinenet1.resConfUnit1.bn1.weight", [4]),
            makeTensor("seg_head.scratch.refinenet1.resConfUnit1.bn1.bias", [4]),
            makeTensor("seg_head.scratch.refinenet1.resConfUnit1.bn1.num_batches_tracked", [1], dtype: .int64),
            makeTensor("seg_head.scratch.refinenet4.resConfUnit1.conv1.weight", [4, 4, 3, 3])
        ]

        let int8Plan = try BEN3PackExportPlan.build(from: tensors, format: .int8)
        XCTAssertTrue(int8Plan.droppedTensorNames.contains("encoder.embeddings.mask_token"))
        XCTAssertTrue(int8Plan.droppedTensorNames.contains("encoder.norm.weight"))
        XCTAssertTrue(int8Plan.droppedTensorNames.contains("seg_head.scratch.refinenet4.resConfUnit1.conv1.weight"))
        XCTAssertTrue(int8Plan.droppedTensorNames.contains("seg_head.scratch.refinenet1.resConfUnit1.bn1.running_mean"))
        XCTAssertTrue(int8Plan.droppedTensorNames.contains("seg_head.scratch.refinenet1.resConfUnit1.conv1.bias"))
        XCTAssertTrue(int8Plan.droppedTensorNames.contains("seg_head.scratch.refinenet1.resConfUnit1.bn1.num_batches_tracked"))

        XCTAssertEqual(int8Plan.actions.count, 9)
        XCTAssertTrue(int8Plan.actions.contains {
            if case .nativeFloat16(let t) = $0 { return t.name == "encoder.embeddings.patch_embeddings.weight" }
            return false
        })
        XCTAssertTrue(int8Plan.actions.contains {
            if case .nativeInt8Group64(let t) = $0 { return t.name == "encoder.layer.0.attention.q_proj.weight" }
            return false
        })
        XCTAssertTrue(int8Plan.actions.contains {
            if case .directDPTConv(let t, .int8Group64) = $0 { return t.name == "seg_head.projects.0.weight" }
            return false
        })
        XCTAssertTrue(int8Plan.actions.contains {
            if case .directDPTConv(let t, .float16) = $0 { return t.name == "seg_head.mask_head.mask_heads.0.0.weight" }
            return false
        })
        XCTAssertTrue(int8Plan.actions.contains {
            if case .nativeFloat32(let t) = $0 { return t.name == "seg_head.mask_head.mask_heads.0.2.weight" }
            return false
        })
        XCTAssertTrue(int8Plan.actions.contains {
            if case .remapPixelShuffleConv(let t, stride: 4, encoding: .int8Group64) = $0 { return t.name == "seg_head.resize_layers.0.weight" }
            return false
        })
        XCTAssertTrue(int8Plan.actions.contains {
            if case .remapUpsample3x3Conv(let t, encoding: .float16) = $0 { return t.name == "seg_head.mask_head.upsample_2x.0.weight" }
            return false
        })
        XCTAssertTrue(int8Plan.actions.contains {
            if case .foldedBatchNormConv(let inputs, encoding: .int8Group64) = $0 {
                return inputs.weight.name == "seg_head.scratch.refinenet1.resConfUnit1.conv1.weight"
                    && inputs.outputBiasName == "seg_head.scratch.refinenet1.resConfUnit1.conv1.bias"
            }
            return false
        })

        // Missing BatchNorm companion fails planning immediately instead of failing mid-write.
        let incompleteBN = tensors.filter { $0.name != "seg_head.scratch.refinenet1.resConfUnit1.bn1.running_var" }
        XCTAssertThrowsError(try BEN3PackExportPlan.build(from: incompleteBN, format: .fp16))
    }

    func testBEN3PackFileRoundTripsFP16Int8DPTTransformsAndRejectsCorruption() throws {
        let outer = 4
        let inner = 70
        var src = [Float](repeating: 0, count: outer * inner)
        for o in 0..<outer {
            for i in 0..<inner {
                src[o * inner + i] = (i == 0) ? 50.0 : Float((i % 13) - 6) * 0.01 * Float(o + 1)
            }
        }
        let groupsPerRow = BEN3PackFile.int8GroupsPerRow(innerCount: inner)
        XCTAssertEqual(groupsPerRow, 2)
        var q = [Int8](repeating: 0, count: outer * inner)
        var scales = [Float](repeating: 0, count: outer * groupsPerRow)
        src.withUnsafeBufferPointer { sBuf in
            q.withUnsafeMutableBufferPointer { qBuf in
                scales.withUnsafeMutableBufferPointer { scBuf in
                    BEN3PackFile.quantizePerChannelInt8(
                        source: sBuf.baseAddress!,
                        outerCount: outer,
                        innerCount: inner,
                        dstInt8: qBuf.baseAddress!,
                        dstScales: scBuf.baseAddress!
                    )
                }
            }
        }
        var deqF32 = [Float](repeating: 0, count: outer * inner)
        var deqF16 = [BEN3Half.Storage](repeating: 0, count: outer * inner)
        q.withUnsafeBufferPointer { qBuf in
            scales.withUnsafeBufferPointer { scBuf in
                deqF32.withUnsafeMutableBufferPointer { d32 in
                    BEN3PackFile.dequantizePerChannelInt8ToFloat32(
                        srcInt8: qBuf.baseAddress!,
                        scales: scBuf.baseAddress!,
                        outerCount: outer,
                        innerCount: inner,
                        dstFloat32: d32.baseAddress!
                    )
                }
                deqF16.withUnsafeMutableBufferPointer { d16 in
                    BEN3PackFile.dequantizePerChannelInt8ToFloat16(
                        srcInt8: qBuf.baseAddress!,
                        scales: scBuf.baseAddress!,
                        outerCount: outer,
                        innerCount: inner,
                        dstFloat16: d16.baseAddress!
                    )
                }
            }
        }
        for o in 0..<outer {
            XCTAssertEqual(deqF32[o * inner + 0], 50.0, accuracy: 0.5)
            for i in 64..<inner {
                XCTAssertEqual(deqF32[o * inner + i], src[o * inner + i], accuracy: 0.002)
                XCTAssertEqual(deqF16[o * inner + i], BEN3Half.encodedBits(of: deqF32[o * inner + i]))
            }
        }

        let srcPTH = tempDir.appendingPathComponent("synthetic-ben3.pth")
        try TestArchiveFixtures.buildRichSyntheticCheckpointData(in: tempDir).write(to: srcPTH)

        let fp16URL = tempDir.appendingPathComponent("out-fp16.ben3")
        let fp16Res = try BEN3ModelStore.repackModel(from: srcPTH, to: fp16URL, format: .fp16, deleteSource: false, force: false)
        XCTAssertTrue(BEN3PackFile.isPackFile(url: fp16URL))
        XCTAssertEqual(fp16Res.format, .fp16)

        // Repacking again without force fails closed with destinationAlreadyExists.
        XCTAssertThrowsError(try BEN3ModelStore.repackModel(from: srcPTH, to: fp16URL, format: .fp16, deleteSource: false, force: false)) { err in
            guard case BEN3PackFile.PackError.destinationAlreadyExists = err else {
                XCTFail("Expected destinationAlreadyExists, got \(err)")
                return
            }
        }

        let fp16Pack = try BEN3PackFile(url: fp16URL)
        XCTAssertEqual(fp16Pack.format, .fp16)
        let verifiedFP16 = try fp16Pack.verifyIntegrity()
        XCTAssertEqual(verifiedFP16.tensorCount, fp16Res.tensorCount)
        XCTAssertNil(fp16Pack.entriesByName["encoder.embeddings.mask_token"])
        XCTAssertNil(fp16Pack.entriesByName["seg_head.scratch.refinenet4.resConfUnit1.conv1.weight"])
        XCTAssertNil(fp16Pack.entriesByName["seg_head.scratch.refinenet1.resConfUnit1.bn1.running_mean"])
        let r1 = try XCTUnwrap(fp16Pack.entriesByName["seg_head.resize_layers.1.weight"])
        XCTAssertEqual(r1.shape, [16, 4, 1, 1])
        XCTAssertEqual(r1.layout, .dptOHWI)
        XCTAssertEqual(r1.encoding, .float16)

        let fp16Store = try BEN3WeightStore(url: fp16URL)
        let foldedBias = try fp16Store.readFloatVector(named: "seg_head.scratch.refinenet1.resConfUnit1.conv1.bias", expected: 4)
        let (_, expectedFoldedBias) = DPTWeightPreparer.foldBatchNormParameters(
            convBias: [0.1, 0.2, 0.3, 0.4],
            runningMean: [0.05, -0.05, 0.1, -0.1],
            runningVar: [1.0, 4.0, 0.25, 0.04],
            gamma: [2.0, 1.5, 0.5, 1.0],
            beta: [0.25, -0.25, 0.5, -0.5]
        )
        for c in 0..<4 {
            XCTAssertEqual(foldedBias[c], expectedFoldedBias[c], accuracy: 1e-5)
        }
        XCTAssertThrowsError(try fp16Store.validatePrecision(.fp32)) { err in
            guard case BEN3Engine.EngineError.precisionRequiresFullCheckpoint(.fp32, .fp16) = err else {
                XCTFail("Expected precisionRequiresFullCheckpoint, got \(err)")
                return
            }
        }
        XCTAssertNoThrow(try fp16Store.validatePrecision(.fp16))

        let int8URL = tempDir.appendingPathComponent("out-int8.ben3")
        let int8Res = try BEN3ModelStore.repackModel(from: srcPTH, to: int8URL, format: .int8, deleteSource: false, force: false)
        XCTAssertEqual(int8Res.format, .int8)
        XCTAssertLessThan(int8Res.packedByteCount, fp16Res.packedByteCount)
        let int8Pack = try BEN3PackFile(url: int8URL)
        XCTAssertEqual(int8Pack.entriesByName["encoder.layer.0.attention.q_proj.weight"]?.encoding, .int8PerChannel)
        XCTAssertEqual(int8Pack.entriesByName["seg_head.projects.0.weight"]?.encoding, .int8PerChannel)
        XCTAssertEqual(int8Pack.entriesByName["encoder.embeddings.patch_embeddings.weight"]?.encoding, .float16)
        XCTAssertEqual(int8Pack.entriesByName["seg_head.mask_head.mask_heads.0.0.weight"]?.encoding, .float16)
        XCTAssertEqual(int8Pack.entriesByName["seg_head.mask_head.mask_heads.0.2.weight"]?.encoding, .float32)
        _ = try int8Pack.verifyIntegrity()

        var corrupted = try Data(contentsOf: int8URL)
        corrupted[BEN3PackFile.headerByteCount + 8] ^= 0xFF
        let corruptURL = tempDir.appendingPathComponent("corrupt.ben3")
        try corrupted.write(to: corruptURL)
        let corruptPack = try BEN3PackFile(url: corruptURL)
        XCTAssertThrowsError(try corruptPack.verifyIntegrity()) { err in
            guard case BEN3PackFile.PackError.integrityMismatch = err else {
                XCTFail("Expected integrityMismatch, got \(err)")
                return
            }
        }
        let truncatedURL = tempDir.appendingPathComponent("truncated.ben3")
        try corrupted.prefix(corrupted.count - 32).write(to: truncatedURL)
        XCTAssertThrowsError(try BEN3PackFile(url: truncatedURL)) { err in
            guard case BEN3PackFile.PackError.truncatedOrCorrupt = err else {
                XCTFail("Expected truncatedOrCorrupt, got \(err)")
                return
            }
        }

        XCTAssertThrowsError(try BEN3ModelStore.repackModel(from: fp16URL, to: tempDir.appendingPathComponent("re.ben3"), format: .int8)) { err in
            guard case BEN3ModelStore.ModelStoreError.invalidRepackSource = err else {
                XCTFail("Expected invalidRepackSource, got \(err)")
                return
            }
        }
        let deleteOut = tempDir.appendingPathComponent("deleted-src-out.ben3")
        _ = try BEN3ModelStore.repackModel(from: srcPTH, to: deleteOut, format: .fp16, deleteSource: true, force: false)
        XCTAssertFalse(FileManager.default.fileExists(atPath: srcPTH.path))
        XCTAssertTrue(BEN3PackFile.isPackFile(url: deleteOut))
    }
    func testParallelInt8ToFloat16DequantizationWritesEveryRow() {
        let outerCount = 8
        let innerCount = 8_192
        let groupsPerRow = innerCount / 64
        var quantized = [Int8](repeating: 0, count: outerCount * innerCount)
        for row in 0..<outerCount {
            quantized.replaceSubrange(
                (row * innerCount)..<((row + 1) * innerCount),
                with: repeatElement(Int8(row + 1), count: innerCount)
            )
        }
        let scales = [Float](repeating: 0.125, count: outerCount * groupsPerRow)
        var dequantized = [BEN3Half.Storage](repeating: 0, count: outerCount * innerCount)

        quantized.withUnsafeBufferPointer { source in
            scales.withUnsafeBufferPointer { scale in
                dequantized.withUnsafeMutableBufferPointer { destination in
                    guard let sourceBase = source.baseAddress,
                          let scaleBase = scale.baseAddress,
                          let destinationBase = destination.baseAddress else {
                        XCTFail("Nonempty buffers should provide base addresses")
                        return
                    }
                    BEN3PackFile.dequantizePerChannelInt8ToFloat16(
                        srcInt8: sourceBase,
                        scales: scaleBase,
                        outerCount: outerCount,
                        innerCount: innerCount,
                        dstFloat16: destinationBase
                    )
                }
            }
        }

        let expectedRows: [UInt16] = [0x3000, 0x3400, 0x3600, 0x3800, 0x3900, 0x3a00, 0x3b00, 0x3c00]
        for row in 0..<outerCount {
            let start = row * innerCount
            XCTAssertTrue(
                dequantized[start..<(start + innerCount)].allSatisfy { $0 == expectedRows[row] },
                "row \(row) should contain its own dequantized values"
            )
        }
    }

    func testBEN3PackFileRejectsTensorByteAndScaleOverflowWithoutTrapping() throws {
        func writeCraftedPack(
            filename: String,
            encoding: BEN3PackFile.TensorEncoding,
            shape: [UInt32]
        ) throws -> URL {
            var toc = Data()
            let nameUTF8 = Data("w".utf8)
            BEN3PackFile.appendLE16(UInt16(nameUTF8.count), to: &toc)
            toc.append(nameUTF8)
            toc.append(encoding.rawValue)
            toc.append(BEN3PackFile.TensorLayout.native.rawValue)
            toc.append(UInt8(shape.count))
            toc.append(0)
            for dim in shape {
                BEN3PackFile.appendLE32(dim, to: &toc)
            }
            BEN3PackFile.appendLE64(UInt64(BEN3PackFile.tensorAlignment * 2), to: &toc) // dataOffset
            BEN3PackFile.appendLE64(0, to: &toc) // dataLen
            BEN3PackFile.appendLE64(0, to: &toc) // scaleOffset
            BEN3PackFile.appendLE64(0, to: &toc) // scaleLen

            let tocOffset = UInt64(BEN3PackFile.headerByteCount)
            let totalSize = tocOffset + UInt64(toc.count)
            var header = Data()
            header.append(contentsOf: BEN3PackFile.magicBytes)
            BEN3PackFile.appendLE32(BEN3PackFile.formatVersion, to: &header)
            BEN3PackFile.appendLE32(BEN3PackFormat.fp16.formatCode, to: &header)
            BEN3PackFile.appendLE32(1, to: &header)
            BEN3PackFile.appendLE32(0, to: &header)
            BEN3PackFile.appendLE64(tocOffset, to: &header)
            BEN3PackFile.appendLE64(UInt64(toc.count), to: &header)
            header.append(Data(count: 64))
            BEN3PackFile.appendLE64(totalSize, to: &header)

            var file = header
            file.append(toc)
            let url = tempDir.appendingPathComponent(filename)
            try file.write(to: url)
            return url
        }

        // FP32 shape [1_000_000_000, 1_000_000_000, 3]: element count fits in Int, elemCount * 4 overflows Int.
        let fp32OverflowURL = try writeCraftedPack(
            filename: "fp32-overflow.ben3",
            encoding: .float32,
            shape: [1_000_000_000, 1_000_000_000, 3]
        )
        XCTAssertThrowsError(try BEN3PackFile(url: fp32OverflowURL)) { err in
            guard case BEN3PackFile.PackError.truncatedOrCorrupt = err else {
                XCTFail("Expected PackError.truncatedOrCorrupt, got \(err)")
                return
            }
        }

        // FP16 shape [3_000_000_000, 2_000_000_000]: element count fits in Int, elemCount * 2 overflows Int.
        let fp16OverflowURL = try writeCraftedPack(
            filename: "fp16-overflow.ben3",
            encoding: .float16,
            shape: [3_000_000_000, 2_000_000_000]
        )
        XCTAssertThrowsError(try BEN3PackFile(url: fp16OverflowURL)) { err in
            guard case BEN3PackFile.PackError.truncatedOrCorrupt = err else {
                XCTFail("Expected PackError.truncatedOrCorrupt, got \(err)")
                return
            }
        }

        XCTAssertEqual(BEN3PackFile.int8GroupsPerRow(innerCount: 0), 0)
        XCTAssertEqual(BEN3PackFile.int8GroupsPerRow(innerCount: Int.max), (Int.max - 1) / BEN3PackFile.int8GroupSize + 1)
    }
}
