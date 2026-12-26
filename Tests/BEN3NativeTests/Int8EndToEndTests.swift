import XCTest
@testable import BEN3Kit

/// End-to-end coverage for the real group-64 INT8 pack and the raw
/// `ben3.pth` fallback paths, using the shipped `Samples/` corpus.
///
/// Every test `XCTSkip`s when its model file is absent so CI without
/// local weights stays green; on a machine with the models in place
/// all four run. Thresholds are pinned just above values measured on
/// this machine (M1 Pro, release build, 2026-12-26) against the
/// shipped packs — INT8 vs FP16 normalized RMSE was 0.0061 (cat),
/// 0.0154 (flying-bird), 0.0211 / 0.0414 (two-frame frames 0 / 1),
/// with foreground agreement 98.83–99.96%; the `.pth` in `.mixed`
/// precision vs FP16 was 0.00058. The 0.05 / 98% bounds therefore
/// catch a broken INT8 dequantization path while tolerating the
/// genuine quantization error, and the 0.005 `.pth` bound proves the
/// non-zero-copy staging fallback stays numerically FP16-class.
final class Int8EndToEndTests: BEN3TestCase {

    // MARK: - Model discovery

    private var int8URL: URL {
        if let env = ProcessInfo.processInfo.environment["BEN3_INT8_MODEL_PATH"], !env.isEmpty {
            return URL(fileURLWithPath: env).standardizedFileURL
        }
        let workspace = URL(fileURLWithPath: "./Models/ben3-int8.ben3")
        if FileManager.default.fileExists(atPath: workspace.path) { return workspace }
        return BEN3ModelStore.defaultModelFileURL(for: .int8)
    }

    private var fp16URL: URL {
        if let env = ProcessInfo.processInfo.environment["BEN3_FP16_MODEL_PATH"], !env.isEmpty {
            return URL(fileURLWithPath: env).standardizedFileURL
        }
        let cache = BEN3ModelStore.defaultModelFileURL(for: .fp16)
        if FileManager.default.fileExists(atPath: cache.path) { return cache }
        return URL(fileURLWithPath: "./Models/ben3-fp16.ben3")
    }

    private var pthURL: URL {
        if let env = ProcessInfo.processInfo.environment["BEN3_PTH_MODEL_PATH"], !env.isEmpty {
            return URL(fileURLWithPath: env).standardizedFileURL
        }
        let workspace = URL(fileURLWithPath: "./Models/ben3.pth")
        if FileManager.default.fileExists(atPath: workspace.path) { return workspace }
        return BEN3ModelStore.defaultModelFileURL(for: .pth)
    }

    private func requireModel(_ url: URL, label: String) throws -> URL {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw XCTSkip("\(label) not present at \(url.path)")
        }
        return url
    }

    private func requireSample(_ name: String) throws -> URL {
        let url = VisualFixtures.sampleURL(name)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw XCTSkip("sample \(name) not present")
        }
        return url
    }

    // MARK: - Mask comparison helpers

    private struct MaskComparison: Sendable {
        /// Root-mean-square difference normalized to [0, 1].
        let rmse: Double
        /// Percentage of pixels within ±2 gray levels.
        let withinTwoPercent: Double
        /// Percentage of pixels on the same side of the 127 threshold.
        let foregroundAgreementPercent: Double
    }

    private func compare(_ lhs: Data, _ rhs: Data) -> MaskComparison {
        precondition(lhs.count == rhs.count)
        var sumSquared = 0.0
        var withinTwo = 0
        var agreeing = 0
        for (a, b) in zip(lhs, rhs) {
            let diff = Int(a) - Int(b)
            sumSquared += Double(diff * diff)
            if abs(diff) <= 2 { withinTwo += 1 }
            if (a > 127) == (b > 127) { agreeing += 1 }
        }
        let count = Double(lhs.count)
        return MaskComparison(
            rmse: sqrt(sumSquared / count) / 255.0,
            withinTwoPercent: 100.0 * Double(withinTwo) / count,
            foregroundAgreementPercent: 100.0 * Double(agreeing) / count
        )
    }

    /// Real-photo sanity shared by the INT8 and `.pth` masks: non-degenerate
    /// foreground, background-like corners, and a mask that is not mostly
    /// foreground. Mirrors the bounds `VisualInputRegressionTests` uses.
    private func assertMaskSane(_ mask: Data, context: String) {
        XCTAssertEqual(mask.count, BEN3ModelSpec.inputSize * BEN3ModelSpec.inputSize, context)
        let fraction = VisualFixtures.foregroundFraction(mask)
        XCTAssertGreaterThan(fraction, 0.005, "\(context): degenerate empty mask")
        XCTAssertLessThan(fraction, 0.98, "\(context): mask covers nearly everything")
        let corners = VisualFixtures.cornerMeanAlphas(
            mask, width: BEN3ModelSpec.inputSize, height: BEN3ModelSpec.inputSize)
        XCTAssertGreaterThanOrEqual(corners.filter { $0 < 64 }.count, 2,
                                     "\(context): fewer than two corners are background-like: \(corners)")
        let sorted = corners.sorted()
        XCTAssertLessThan(sorted[sorted.count / 2], 128,
                          "\(context): median corner alpha suggests background is foregrounded")
        XCTAssertLessThan(VisualFixtures.meanAlpha(mask), 200, "\(context): mask is mostly foreground")
    }

    // MARK: - INT8 pack verification and encoding

    func testInt8PackVerifyAndEncode() throws {
        let int8 = try requireModel(int8URL, label: "ben3-int8.ben3")
        let cat = try requireSample("cat-domestic.jpg")

        let verified = try BEN3Engine.verifyCheckpointWeights(url: int8)
        XCTAssertGreaterThan(verified.tensorCount, 200, "INT8 pack should hold the full 284-tensor checkpoint")
        XCTAssertGreaterThan(verified.totalBytes, 100_000_000, "INT8 payload should exceed 100 MB")
        let summary = try BEN3Engine.inspectCheckpoint(url: int8)
        XCTAssertEqual(summary.tensors.count, verified.tensorCount)
        XCTAssertGreaterThan(summary.parameterCount, 0)

        let engine = try BEN3Engine(checkpointURL: int8, precision: .fp16)
        XCTAssertEqual(engine.packFormat, .int8)
        XCTAssertEqual(engine.modelFormatDescription, "ben3-int8")

        // FP32 requires the full checkpoint; a packed INT8 file must reject it.
        XCTAssertThrowsError(try BEN3Engine(checkpointURL: int8, precision: .fp32)) { error in
            guard case BEN3Engine.EngineError.precisionRequiresFullCheckpoint(.fp32, .int8) = error else {
                return XCTFail("expected precisionRequiresFullCheckpoint, got \(error)")
            }
        }

        let shapes = try BEN3Engine.encodeFeatureShapes(
            checkpointURL: int8, imagePath: cat.path, precision: .fp16)
        XCTAssertEqual(shapes.count, 4, "DINOv3 must expose four selected feature maps")
        for shape in shapes {
            XCTAssertEqual(shape, [1, BEN3ModelSpec.imageTokenCount, BEN3ModelSpec.hiddenSize],
                           "expected [1, 4096, 768] feature shapes")
        }
    }

    // MARK: - INT8 vs FP16 parity

    func testInt8InferParityVsFP16() throws {
        let int8 = try requireModel(int8URL, label: "ben3-int8.ben3")
        let fp16 = try requireModel(fp16URL, label: "ben3-fp16.ben3")
        let int8Engine = try BEN3Engine(checkpointURL: int8, precision: .fp16)
        let fp16Engine = try BEN3Engine(checkpointURL: fp16, precision: .fp16)

        for name in ["cat-domestic.jpg", "flying-bird.jpg", "two-frame.gif"] {
            let sample = try requireSample(name)
            let frameCount = try ImagePreprocessor.ImageSourceSession(path: sample.path).frameDelays.count
            for frameIndex in 0..<frameCount {
                let int8Mask = try int8Engine.predictMask(imagePath: sample.path, frameIndex: frameIndex)
                let fp16Mask = try fp16Engine.predictMask(imagePath: sample.path, frameIndex: frameIndex)
                assertMaskSane(int8Mask, context: "\(name)[\(frameIndex)] int8")
                let result = compare(int8Mask, fp16Mask)
                print("INT8 vs FP16 \(name)[\(frameIndex)]: RMSE=\(result.rmse) "
                    + "within±2=\(result.withinTwoPercent)% fgAgreement=\(result.foregroundAgreementPercent)%")
                XCTAssertLessThan(result.rmse, 0.05,
                                  "\(name)[\(frameIndex)]: INT8 RMSE \(result.rmse) >= 0.05")
                XCTAssertGreaterThanOrEqual(result.foregroundAgreementPercent, 98.0,
                                            "\(name)[\(frameIndex)]: fg agreement \(result.foregroundAgreementPercent)% < 98%")
                XCTAssertGreaterThanOrEqual(result.withinTwoPercent, 85.0,
                                            "\(name)[\(frameIndex)]: within±2 \(result.withinTwoPercent)% < 85%")
            }
        }
    }

    // MARK: - Cutout and animated output

    func testInt8RemoveBgAndAnimatedOutput() throws {
        let int8 = try requireModel(int8URL, label: "ben3-int8.ben3")
        let engine = try BEN3Engine(checkpointURL: int8, precision: .fp16)

        // Still cutout: full-resolution transparent PNG with real alpha.
        let cat = try requireSample("cat-domestic.jpg")
        let cutoutURL = tempDir.appendingPathComponent("int8-cat-cutout.png")
        let cutout = try engine.process(
            inputPath: cat.path, outputPath: cutoutURL.path,
            mode: .cutout(background: nil, decontaminate: true))
        XCTAssertEqual(cutout.frameCount, 1)
        XCTAssertEqual(cutout.width, 1280)
        XCTAssertEqual(cutout.height, 960)
        let decoded = try ImagePreprocessor.ImageSourceSession(path: cutoutURL.path)
            .decodeFullResolutionRGBA8(frameIndex: 0)
        XCTAssertEqual(decoded.width, 1280)
        XCTAssertEqual(decoded.height, 960)
        let alphas = decoded.rgba8.enumerated().compactMap { $0.offset % 4 == 3 ? $0.element : nil }
        let foreground = Double(alphas.filter { $0 > 127 }.count) / Double(alphas.count)
        XCTAssertGreaterThan(foreground, 0.005, "cutout must keep a visible subject")
        XCTAssertLessThan(foreground, 0.98, "cutout must remove background")
        XCTAssertTrue(alphas.contains { $0 == 0 }, "cutout must contain fully transparent background")

        // Animated cutout: two-frame GIF in, two-frame APNG out.
        let gif = try requireSample("two-frame.gif")
        let animatedURL = tempDir.appendingPathComponent("int8-two-cutout.apng")
        let animated = try engine.process(
            inputPath: gif.path, outputPath: animatedURL.path,
            mode: .cutout(background: nil, decontaminate: true))
        XCTAssertEqual(animated.frameCount, 2)
        XCTAssertEqual(animated.width, 256)
        XCTAssertEqual(animated.height, 256)
        let outputSession = try ImagePreprocessor.ImageSourceSession(path: animatedURL.path)
        XCTAssertEqual(outputSession.frameDelays.count, 2, "APNG must carry both frames")
        let firstFrame = try outputSession.decodeFullResolutionRGBA8(frameIndex: 0)
        XCTAssertEqual(firstFrame.width, 256)
        XCTAssertEqual(firstFrame.height, 256)
    }

    // MARK: - `.pth` staging fallback

    func testPthMixedAndFP32StagingFallback() throws {
        let pth = try requireModel(pthURL, label: "ben3.pth")
        let fp16 = try requireModel(fp16URL, label: "ben3-fp16.ben3")
        let cat = try requireSample("cat-domestic.jpg")

        let mixed = try BEN3Engine(checkpointURL: pth, precision: .mixed)
        let fp32 = try BEN3Engine(checkpointURL: pth, precision: .fp32)
        let fp16Engine = try BEN3Engine(checkpointURL: fp16, precision: .fp16)

        let mixedMask = try mixed.predictMask(imagePath: cat.path)
        let fp32Mask = try fp32.predictMask(imagePath: cat.path)
        let fp16Mask = try fp16Engine.predictMask(imagePath: cat.path)
        assertMaskSane(mixedMask, context: "pth mixed cat")
        assertMaskSane(fp32Mask, context: "pth fp32 cat")

        // The non-zero-copy staging path must stay FP16-class: measured
        // RMSE was 0.00058 (mixed) and 0.00060 (fp32) vs the FP16 pack.
        let mixedVsFP16 = compare(mixedMask, fp16Mask)
        print("pth mixed vs fp16 cat: RMSE=\(mixedVsFP16.rmse) within±2=\(mixedVsFP16.withinTwoPercent)%")
        XCTAssertLessThan(mixedVsFP16.rmse, 0.005, "mixed staging fallback RMSE \(mixedVsFP16.rmse) >= 0.005")
        XCTAssertGreaterThanOrEqual(mixedVsFP16.foregroundAgreementPercent, 99.9)

        let fp32VsFP16 = compare(fp32Mask, fp16Mask)
        print("pth fp32 vs fp16 cat: RMSE=\(fp32VsFP16.rmse) within±2=\(fp32VsFP16.withinTwoPercent)%")
        XCTAssertLessThan(fp32VsFP16.rmse, 0.005, "fp32 staging fallback RMSE \(fp32VsFP16.rmse) >= 0.005")

        let mixedVsFP32 = compare(mixedMask, fp32Mask)
        XCTAssertLessThan(mixedVsFP32.rmse, 0.005,
                          "mixed vs fp32 RMSE \(mixedVsFP32.rmse) >= 0.005")
    }
}
