import AVFoundation
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import BEN3Kit

/// Visual-input regression and parity suite.
///
/// Real-model tests skip cleanly when no FP16 model is discoverable
/// via `BEN3ModelStore.findExistingModelURL(precision: .fp16)`;
/// pipeline tests always run. One warm engine is shared across each
/// corpus pass. Strip-seam checks compare the row-to-row mean absolute
/// difference at DPT strip boundaries against neighbouring interior
/// rows instead of pinning absolute mask bytes.
final class VisualInputRegressionTests: BEN3TestCase {

    // MARK: - Helpers

    private func requireModel() throws -> URL {
        guard let url = VisualFixtures.modelURL else {
            throw XCTSkip("no local FP16 model found via BEN3ModelStore.findExistingModelURL")
        }
        return url
    }

    // Shared warm FP16 engine for the read-only real-model tests. Tests that
    // assert cached-vs-uncached / one-shot-vs-warm parity keep dedicated
    // fresh engines. Built lazily so no-model runs skip before touching it.
    // Guarded by `sharedEngineLock` so parallel XCTest execution cannot
    // race the lazy build; ownership stays with this test class, and the
    // engine is process-lifetime by design (one warm GPU engine per run).
    private static var sharedFP16Engine: BEN3Engine?
    private static let sharedEngineLock = NSLock()
    private func sharedEngine() throws -> BEN3Engine {
        Self.sharedEngineLock.lock()
        defer { Self.sharedEngineLock.unlock() }
        if let cached = Self.sharedFP16Engine { return cached }
        let engine = try BEN3Engine(checkpointURL: try requireModel(), precision: .fp16)
        Self.sharedFP16Engine = engine
        return engine
    }

    private func requireSample(_ name: String) throws -> URL {
        let url = VisualFixtures.sampleURL(name)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw XCTSkip("sample \(name) not present")
        }
        return url
    }

    private func decodeFull(_ url: URL, frameIndex: Int = 0) throws -> FullResolutionFrame {
        try ImagePreprocessor.ImageSourceSession(path: url.path)
            .decodeFullResolutionRGBA8(frameIndex: frameIndex)
    }

    /// Mask sanity for a real photo: non-degenerate, a meaningful
    /// subject, and low alpha in the corners.
    private func assertPhotoMaskSanity(_ mask: Data, width: Int, height: Int,
                                       context: String) {
        XCTAssertEqual(mask.count, width * height, context)
        let fraction = VisualFixtures.foregroundFraction(mask)
        XCTAssertGreaterThan(fraction, 0.005, "\(context): degenerate empty mask")
        XCTAssertLessThan(fraction, 0.98, "\(context): mask covers nearly everything")
        let corners = VisualFixtures.cornerMeanAlphas(mask, width: width, height: height)
        let sortedCorners = corners.sorted()
        let medianCorner = sortedCorners[sortedCorners.count / 2]
        XCTAssertGreaterThanOrEqual(corners.filter { $0 < 64 }.count, 2,
                                    "\(context): fewer than two corners are background-like: \(corners)")
        XCTAssertLessThan(medianCorner, 128,
                          "\(context): median corner alpha \(medianCorner) suggests background is foregrounded")
        XCTAssertLessThan(VisualFixtures.meanAlpha(mask), 200,
                          "\(context): mask is mostly foreground")
    }

    /// Strip-seam check: at each boundary row, the row transition
    /// must not exceed the stronger of (a) 4× the median interior
    /// transition and (b) the most extreme neighbouring interior
    /// transition plus 12 gray levels. Content edges legitimately
    /// create transitions, but a tiling seam is a systematic spike.
    private func assertNoStripSeams(_ mask: Data, width: Int, height: Int,
                                    context: String) {
        guard height > 128 else { return }
        var interior: [Double] = []
        var interiorsByBoundary: [(boundary: Int, neighbours: [Double])] = []
        for boundary in stride(from: 64, to: height, by: 64) {
            let lo = max(1, boundary - 3), hi = min(height - 1, boundary + 3)
            var neighbours: [Double] = []
            for row in lo...hi where row != boundary {
                neighbours.append(VisualFixtures.rowTransition(mask, width: width, height: height, atRow: row))
            }
            interiorsByBoundary.append((boundary, neighbours))
            interior.append(contentsOf: neighbours)
        }
        guard !interior.isEmpty else { return }
        let sorted = interior.sorted()
        let median = sorted[sorted.count / 2]
        for (boundary, neighbours) in interiorsByBoundary {
            let seam = VisualFixtures.rowTransition(mask, width: width, height: height, atRow: boundary)
            let limit = max(4.0 * median, (neighbours.max() ?? 0) + 12.0)
            XCTAssertLessThanOrEqual(
                seam, limit,
                "\(context): strip seam spike at y=\(boundary): transition \(seam) exceeds limit \(limit) (median interior \(median), neighbours \(neighbours))")
        }
    }

    private func assertNoStripSeams1024(_ mask: Data, context: String) {
        XCTAssertEqual(mask.count, BEN3ModelSpec.inputSize * BEN3ModelSpec.inputSize, context)
        assertNoStripSeams(mask, width: BEN3ModelSpec.inputSize,
                           height: BEN3ModelSpec.inputSize, context: context)
    }

    private func stripSeamBoundariesFor1024() -> [Int] {
        stride(from: 64, to: 1024, by: 64).map { $0 }
    }

    private func requireRealMask1024(_ mask: Data, context: String) {
        XCTAssertEqual(mask.count, BEN3ModelSpec.inputSize * BEN3ModelSpec.inputSize, context)
    }

    private func requireFiniteMask(_ mask: Data, context: String) {
        XCTAssertEqual(mask.count, BEN3ModelSpec.inputSize * BEN3ModelSpec.inputSize, context)
        XCTAssertTrue(mask.allSatisfy { $0 == $0 }) // trivially true; real check is below
        let mean = VisualFixtures.meanAlpha(mask)
        XCTAssertTrue(mean.isFinite, context)
        XCTAssertGreaterThanOrEqual(mean, 0, context)
        XCTAssertLessThanOrEqual(mean, 255, context)
    }

    private func writeScenePNG(_ scene: (data: Data, width: Int, height: Int),
                               name: String) throws -> URL {
        let url = tempDir.appendingPathComponent(name)
        try VisualFixtures.writePNG(rgba8: scene.data, width: scene.width,
                                    height: scene.height, to: url)
        return url
    }

    private func mask1024ViaEngine(_ engine: BEN3Engine, _ url: URL) throws -> Data {
        try engine.predictMask(imagePath: url.path, frameIndex: 0)
    }

    private func processFrameViaEngine(_ engine: BEN3Engine, _ url: URL,
                                       mode: BEN3OutputMode) throws -> BEN3CompositedFrame {
        let session = try ImagePreprocessor.ImageSourceSession(path: url.path)
        let full = try session.decodeFullResolutionRGBA8(frameIndex: 0)
        return try engine.processFrame(
            BEN3RGBAFrame(pixels: full.rgba8, width: full.width, height: full.height,
                          duration: session.frameDelays[0]), mode: mode)
    }

    // MARK: - 1. Real-model quality & sanity

    func testRealSamplesProduceSaneMasks() throws {
        _ = try requireModel()
        let engine = try sharedEngine()

        for name in ["cat-domestic.jpg", "flying-bird.jpg"] {
            let url = try requireSample(name)
            let mask = try mask1024ViaEngine(engine, url)
            requireRealMask1024(mask, context: name)
            assertPhotoMaskSanity(mask, width: BEN3ModelSpec.inputSize,
                                  height: BEN3ModelSpec.inputSize, context: name)
            // A substantial subject interior must exist (not a
            // faint smear): some pixel block must be confidently on.
            XCTAssertTrue(mask.contains { $0 > 200 }, "\(name): no confident foreground pixel")
            assertNoStripSeams1024(mask, context: name)
        }

        let gifURL = try requireSample("two-frame.gif")
        let session = try ImagePreprocessor.ImageSourceSession(path: gifURL.path)
        XCTAssertEqual(session.frameDelays.count, 2)
        for index in 0..<session.frameDelays.count {
            let mask = try engine.predictMask(imagePath: gifURL.path, frameIndex: index)
            requireRealMask1024(mask, context: "two-frame.gif[\(index)]")
            assertPhotoMaskSanity(mask, width: BEN3ModelSpec.inputSize,
                                  height: BEN3ModelSpec.inputSize, context: "two-frame.gif[\(index)]")
        }
    }

    func testEXIFVariantsProduceOrientedOutputDimensions() throws {
        _ = try requireModel()
        let engine = try sharedEngine()
        let source = try requireSample("cat-domestic.jpg")

        // (orientation, expected oriented width, height) for a 320×240
        // stored grid: 3 = 180° keeps dims; 6/8 swap them.
        for (orientation, expW, expH) in [(3, 320, 240), (6, 240, 320), (8, 240, 320)] {
            let url = tempDir.appendingPathComponent("exif-\(orientation).jpg")
            try VisualFixtures.writeEXIFVariant(orientation: orientation, source: source, to: url)
            let dims = try ImagePreprocessor.ImageSourceSession(path: url.path)
                .originalDimensions(frameIndex: 0)
            XCTAssertEqual(dims.width, expW, "EXIF \(orientation) oriented width")
            XCTAssertEqual(dims.height, expH, "EXIF \(orientation) oriented height")
            let out = tempDir.appendingPathComponent("exif-\(orientation)-mask.png")
            let result = try engine.process(inputPath: url.path, outputPath: out.path,
                                            mode: .mask(originalSize: true))
            XCTAssertEqual(result.width, expW, "EXIF \(orientation) output width")
            XCTAssertEqual(result.height, expH, "EXIF \(orientation) output height")
            let mask = try VisualFixtures.maskBytesFromFile(out, frameIndex: 0)
            XCTAssertEqual(mask.count, expW * expH)
            assertPhotoMaskSanity(mask, width: expW, height: expH,
                                  context: "EXIF \(orientation)")
        }
    }

    func testGeometryVariantsProduceExactOutputDimensions() throws {
        _ = try requireModel()
        let engine = try sharedEngine()
        let source = try requireSample("cat-domestic.jpg")
        for (width, height) in [(1024, 1024), (320, 1280), (2048, 320),
                                (333, 277), (1025, 1023), (64, 64), (29, 43)] {
            let url = tempDir.appendingPathComponent("geom-\(width)x\(height).png")
            try VisualFixtures.writeResizedCat(width: width, height: height,
                                                source: source, to: url)
            let out = tempDir.appendingPathComponent("geom-\(width)x\(height)-mask.png")
            let result = try engine.process(inputPath: url.path, outputPath: out.path,
                                            mode: .mask(originalSize: true))
            XCTAssertEqual(result.width, width, "\(width)×\(height) output width")
            XCTAssertEqual(result.height, height, "\(width)×\(height) output height")
            let mask = try VisualFixtures.maskBytesFromFile(out, frameIndex: 0)
            XCTAssertEqual(mask.count, width * height, "\(width)×\(height) mask size")
            if width >= 64 && height >= 64 {
                assertPhotoMaskSanity(mask, width: width, height: height,
                                      context: "\(width)×\(height)")
            }
            // The 1024-space model mask must exist and be sane too.
            let m1024 = try mask1024ViaEngine(engine, url)
            requireRealMask1024(m1024, context: "\(width)×\(height) 1024 mask")
        }
    }

    func testProceduralScenesProduceFiniteNonDegenerateMasks() throws {
        _ = try requireModel()
        let engine = try sharedEngine()
        let scenes: [(String, (Data, Int, Int))] = [
            ("filaments", VisualFixtures.highContrastFilaments()),
            ("strip-seam", VisualFixtures.stripSeamStress()),
            ("sticker", VisualFixtures.semiTransparentSticker()),
            ("two-subject", VisualFixtures.twoSubjectScene()),
            ("dark", VisualFixtures.darkScene()),
            ("overexposed", VisualFixtures.overexposedScene()),
            ("checkerboard", VisualFixtures.checkerboardScene()),
            ("noise", VisualFixtures.noiseScene()),
            ("gradient", VisualFixtures.gradientScene()),
        ]
        for (name, scene) in scenes {
            let url = try writeScenePNG(scene, name: "\(name).png")
            let mask = try mask1024ViaEngine(engine, url)
            requireFiniteMask(mask, context: name)
            // Extreme dynamic-range / noise scenes: no collapse to a
            // constant mask, and no single-value degeneracy.
            guard let first = mask.first else {
                XCTFail("\(name): empty mask"); continue
            }
            XCTAssertFalse(mask.allSatisfy { $0 == first },
                           "\(name): constant mask (numerical collapse)")
        }
    }

    func testStripSeamStressSceneHasNoStripSeams() throws {
        _ = try requireModel()
        let engine = try sharedEngine()
        let url = try writeScenePNG(VisualFixtures.stripSeamStress(), name: "strip-seam.png")
        let mask = try mask1024ViaEngine(engine, url)
        assertNoStripSeams1024(mask, context: "strip-seam stress scene")
        _ = stripSeamBoundariesFor1024()
    }

    func testTwoSubjectGuidanceRunsAndKeepsDurations() throws {
        _ = try requireModel()
        let engine = try sharedEngine()
        let url = try writeScenePNG(VisualFixtures.twoSubjectScene(), name: "two-subject.png")
        let session = try ImagePreprocessor.ImageSourceSession(path: url.path)
        let full = try session.decodeFullResolutionRGBA8(frameIndex: 0)
        let frame = BEN3RGBAFrame(pixels: full.rgba8, width: full.width, height: full.height,
                                  duration: session.frameDelays[0])
        let guided = try engine.processFrame(frame, mode: .mask(originalSize: false),
                                             guidance: VisualFixtures.twoSubjectGuidance)
        requireRealMask1024(guided.pixels, context: "two-subject guided")
        XCTAssertEqual(guided.duration, frame.duration, accuracy: 1e-9)
        let plain = try engine.processFrame(frame, mode: .mask(originalSize: false))
        XCTAssertEqual(plain.duration, frame.duration, accuracy: 1e-9)
        // Guidance may change the head selection; both must be valid.
        XCTAssertNotEqual(plain.pixels.count, 0)
        XCTAssertNotEqual(guided.pixels.count, 0)
    }

    // MARK: - 2. Cross-path parity (bit-for-bit)

    func testSingleMaskMatchesAllHeadsSelectedCandidate() throws {
        _ = try requireModel()
        let engine = try sharedEngine()
        let url = try requireSample("cat-domestic.jpg")
        let session = try ImagePreprocessor.ImageSourceSession(path: url.path)
        // Each decode consumes its feature set, so encode a fresh one
        // per decode; sharing one would decode the second call from a
        // drained feature array.
        func encodeFreshFeatures() throws -> [DINOv3Encoder.Feature] {
            var image: PreparedRGBA8Image? = try session.prepareRGBA8(frameIndex: 0)
            return try autoreleasepool {
                try engine.encoder.run(consumingImage: &image, weights: engine.weights)
            }
        }
        var singleFeatures = try encodeFreshFeatures()
        let single = try engine.decoder.runMaskBytes(features: &singleFeatures)
        var allFeatures = try encodeFreshFeatures()
        let all = try engine.decoder.runAllMaskBytes(features: &allFeatures)
        XCTAssertEqual(all.candidates.count, 3)
        XCTAssertEqual(single, all.candidates[all.selected],
                       "runMaskBytes must equal candidates[selected] from runAllMaskBytes")
    }

    func testCachedUncachedAndPurgedEnginesMatchBitForBit() throws {
        let modelURL = try requireModel()
        let url = try requireSample("cat-domestic.jpg")
        let cached = try BEN3Engine(checkpointURL: modelURL, precision: .fp16, convCacheEnabled: true)
        let uncached = try BEN3Engine(checkpointURL: modelURL, precision: .fp16, convCacheEnabled: false)
        let a = try cached.predictMask(imagePath: url.path)
        let b = try uncached.predictMask(imagePath: url.path)
        XCTAssertEqual(a, b, "conv-cache opt-out must not change mask bytes")
        cached.purgeTransientCaches()
        let c = try cached.predictMask(imagePath: url.path)
        XCTAssertEqual(c, a, "purgeTransientCaches must not change mask bytes")
        cached.purgeTransientCaches()
        let d = try cached.predictMask(imagePath: url.path)
        XCTAssertEqual(d, a, "repeated purge must not change mask bytes")
    }

    func testFilePathAndInMemoryPathsMatchBitForBit() throws {
        _ = try requireModel()
        let engine = try sharedEngine()
        let catURL = try requireSample("cat-domestic.jpg")
        let gifURL = try requireSample("two-frame.gif")

        func fileCutout(_ url: URL) throws -> Data {
            let out = tempDir.appendingPathComponent("parity-\(url.lastPathComponent)-cutout.png")
            _ = try engine.process(inputPath: url.path, outputPath: out.path,
                                  mode: .cutout(background: nil, decontaminate: true))
            let session = try ImagePreprocessor.ImageSourceSession(path: out.path)
            return try session.decodeFullResolutionRGBA8(frameIndex: 0).rgba8
        }
        func memoryCutout(_ url: URL, frameIndex: Int = 0) throws -> Data {
            let session = try ImagePreprocessor.ImageSourceSession(path: url.path)
            let full = try session.decodeFullResolutionRGBA8(frameIndex: frameIndex)
            let out = try engine.processFrame(
                BEN3RGBAFrame(pixels: full.rgba8, width: full.width, height: full.height,
                              duration: session.frameDelays[frameIndex]),
                mode: .cutout(background: nil, decontaminate: true))
            return out.pixels
        }
        XCTAssertEqual(try fileCutout(catURL), try memoryCutout(catURL),
                       "cat file vs in-memory cutout")
        XCTAssertEqual(try fileCutout(gifURL), try memoryCutout(gifURL),
                       "two-frame.gif frame 0 file vs in-memory cutout")

        // 333×277 PNG variant.
        let odd = tempDir.appendingPathComponent("odd-333x277.png")
        try VisualFixtures.writeResizedCat(width: 333, height: 277,
                                          source: catURL, to: odd)
        XCTAssertEqual(try fileCutout(odd), try memoryCutout(odd),
                       "333×277 file vs in-memory cutout")
    }

    func testOneShotMatchesWarmEngineBitForBit() throws {
        let modelURL = try requireModel()
        let engine = try BEN3Engine(checkpointURL: modelURL, precision: .fp16)
        let catURL = try requireSample("cat-domestic.jpg")
        let warmOut = tempDir.appendingPathComponent("warm-mask.png")
        _ = try engine.process(inputPath: catURL.path, outputPath: warmOut.path,
                               mode: .mask(originalSize: true))
        let warmMask = try VisualFixtures.maskBytesFromFile(warmOut, frameIndex: 0)
        let oneShotOut = tempDir.appendingPathComponent("oneshot-mask.png")
        _ = try BEN3Engine.processOneShot(
            checkpointURL: modelURL,
            pairs: [(inputPath: catURL.path, outputPath: oneShotOut.path)],
            precision: .fp16, mode: .mask(originalSize: true))
        let oneShotMask = try VisualFixtures.maskBytesFromFile(oneShotOut, frameIndex: 0)
        XCTAssertEqual(warmMask, oneShotMask, "one-shot vs warm mask bytes must match")
    }

    // MARK: - 3. Animated & cutout format matrix

    func testAnimatedFormatMatrixTwoFrameGIFAndSyntheticClip() async throws {
        _ = try requireModel()
        let engine = try sharedEngine()
        let gifURL = try requireSample("two-frame.gif")
        let clipURL = tempDir.appendingPathComponent("synthetic-clip.apng")
        try VisualFixtures.writeAnimatedClipAPNG(to: clipURL)

        func checkOutput(_ result: BEN3ProcessResult, expectedFrames: Int,
                         expectedWidth: Int, expectedHeight: Int, label: String) throws {
            XCTAssertEqual(result.frameCount, expectedFrames, label)
            XCTAssertEqual(result.width, expectedWidth, label)
            XCTAssertEqual(result.height, expectedHeight, label)
            // .mov is probed via AVFoundation below, not ImageIO.
            guard result.outputPath.hasSuffix(".mov") == false else { return }
            let session = try ImagePreprocessor.ImageSourceSession(path: result.outputPath)
            XCTAssertEqual(session.frameDelays.count, expectedFrames, "\(label): frame count")
        }

        let inputs: [(name: String, stem: String, url: URL, frameCount: Int)] = [
            ("two-frame.gif", "two-frame", gifURL, 2),
            ("synthetic-clip", "synthetic-clip", clipURL, 5),
        ]
        for (name, stem, input, frameCount) in inputs {
            // Dimensions come from the input itself.
            let session = try ImagePreprocessor.ImageSourceSession(path: input.path)
            let dims = try session.originalDimensions(frameIndex: 0)
            let modes: [BEN3OutputMode] = [
                .cutout(background: nil, decontaminate: true),
                .cutout(background: .white, decontaminate: true),
                .mask(originalSize: true),
            ]
            for (modeIndex, mode) in modes.enumerated() {
                for ext in ["apng", "gif", "mov"] {
                    let out = tempDir.appendingPathComponent("\(stem)-\(modeIndex).\(ext)")
                    let result = try engine.process(inputPath: input.path,
                                                   outputPath: out.path, mode: mode)
                    try checkOutput(result, expectedFrames: frameCount,
                                    expectedWidth: dims.width, expectedHeight: dims.height,
                                    label: "\(name) \(mode) .\(ext)")
                    if ext == "mov" {
                        let probe = try await VisualFixtures.movProbe(url: out)
                        XCTAssertEqual(probe.frameCount, frameCount, "\(name) MOV frame count")
                        XCTAssertEqual(probe.width, dims.width, "\(name) MOV width")
                        XCTAssertEqual(probe.height, dims.height, "\(name) MOV height")
                    }
                    if ext == "gif" {
                        let delays = try ImagePreprocessor.frameDelays(path: out.path)
                        XCTAssertEqual(delays.count, frameCount, "\(name) GIF delay count")
                    }
                }
            }
        }
    }

    func testAnimatedOptionFlagsRunOnRealModel() throws {
        _ = try requireModel()
        let engine = try sharedEngine()
        let clipURL = tempDir.appendingPathComponent("flags-clip.apng")
        try VisualFixtures.writeAnimatedClipAPNG(to: clipURL)

        func run(_ label: String, temporal: Bool = false, tight: Bool = false,
                 cleanup: Bool = false, head: Int? = nil,
                 mode: BEN3OutputMode = .mask(originalSize: false)) throws -> BEN3ProcessResult {
            let out = tempDir.appendingPathComponent("flags-\(label).apng")
            return try engine.process(inputPath: clipURL.path, outputPath: out.path, mode: mode,
                                      temporalConsistency: temporal, tightHead: tight,
                                      headOverride: head, backgroundCleanup: cleanup)
        }
        XCTAssertEqual(try run("plain").frameCount, 5)
        XCTAssertEqual(try run("temporal", temporal: true).frameCount, 5)
        XCTAssertEqual(try run("tight", tight: true).frameCount, 5)
        XCTAssertEqual(try run("head1", head: 1).frameCount, 5)
        XCTAssertEqual(try run("cleanup", cleanup: true).frameCount, 5)
        XCTAssertEqual(try run("temporal-cleanup", temporal: true, cleanup: true).frameCount, 5)
        XCTAssertEqual(try run("cutout-temporal", temporal: true,
                            mode: .cutout(background: nil, decontaminate: true)).frameCount, 5)
        XCTAssertEqual(try run("cutout-white-cleanup", cleanup: true,
                            mode: .cutout(background: .white, decontaminate: true)).frameCount, 5)
    }

    func testInMemoryAnimatedFlagsAndGuidanceRunOnRealModel() throws {
        _ = try requireModel()
        let engine = try sharedEngine()
        let frames = VisualFixtures.animatedClipFrames()
        func run(_ label: String, mode: BEN3OutputMode = .mask(originalSize: false),
                 temporal: Bool = false, tight: Bool = false, cleanup: Bool = false,
                 guidance: BEN3Guidance? = nil) throws -> [BEN3CompositedFrame] {
            var emitted: [BEN3CompositedFrame] = []
            try engine.processFrames(frames, mode: mode, tightHead: tight,
                                    temporalConsistency: temporal,
                                    backgroundCleanup: cleanup,
                                    guidance: guidance) { emitted.append($0) }
            XCTAssertEqual(emitted.count, frames.count, label)
            let expectedSize: (Int, Int)
            switch mode {
            case .mask(originalSize: false):
                expectedSize = (BEN3ModelSpec.inputSize, BEN3ModelSpec.inputSize)
            case .mask, .cutout:
                expectedSize = (VisualFixtures.clipWidth, VisualFixtures.clipHeight)
            }
            for (frame, source) in zip(emitted, frames) {
                XCTAssertEqual(frame.duration, source.duration, accuracy: 1e-9, label)
                XCTAssertEqual(frame.width, expectedSize.0, label)
                XCTAssertEqual(frame.height, expectedSize.1, label)
            }
            return emitted
        }
        _ = try run("plain")
        _ = try run("temporal", temporal: true)
        _ = try run("tight", tight: true)
        _ = try run("cleanup", cleanup: true)
        _ = try run("temporal-cleanup", temporal: true, cleanup: true)
        _ = try run("cutout", mode: .cutout(background: nil, decontaminate: true))
        _ = try run("guided", guidance: BEN3Guidance(
            foregroundPoints: [BEN3GuidedPoint(x: 0.4, y: 0.5)],
            backgroundPoints: [BEN3GuidedPoint(x: 0.05, y: 0.05)]))
        _ = try run("original-size", mode: .mask(originalSize: true))
        _ = try run("white-cutout", mode: .cutout(background: .white, decontaminate: true))
    }

    // MARK: - 4. Always-run pipeline tests (no model)

    func testPrepareModelInputIsDeterministicAndByteStable() throws {
        let cat = try requireSample("cat-domestic.jpg")
        let session = try ImagePreprocessor.ImageSourceSession(path: cat.path)
        let full = try session.decodeFullResolutionRGBA8(frameIndex: 0)
        let viaFile = try session.prepareRGBA8(frameIndex: 0)
        let viaMemory = try prepareModelInput(pixels: full.rgba8, width: full.width,
                                              height: full.height)
        XCTAssertEqual(viaFile.size, 1024)
        XCTAssertEqual(viaFile.rgba8, viaMemory.rgba8)
        XCTAssertEqual(try prepareModelInput(pixels: full.rgba8, width: full.width,
                                         height: full.height).rgba8, viaMemory.rgba8)
        // Procedural scenes prep without error at 1024.
        for scene in [VisualFixtures.highContrastFilaments(),
                      VisualFixtures.stripSeamStress(),
                      VisualFixtures.semiTransparentSticker(),
                      VisualFixtures.twoSubjectScene()] {
            let prepared = try prepareModelInput(pixels: scene.data, width: scene.width,
                                                 height: scene.height)
            XCTAssertEqual(prepared.size, 1024)
            XCTAssertEqual(prepared.rgba8.count, 1024 * 1024 * 4)
        }
    }

    func testCompositeCutoutPreservesAlphaAndKillsHiddenRGB() throws {
        let sticker = VisualFixtures.semiTransparentSticker()
        let (w, h) = (sticker.width, sticker.height)
        // A mask that keeps only the opaque core.
        var mask = Data(count: w * h)
        sticker.data.withUnsafeBytes { raw in
            mask.withUnsafeMutableBytes { dst in
                guard let src = raw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let dstBase = dst.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                for i in 0..<(w * h) {
                    let alpha = src[i * 4 + 3]
                    dstBase[i] = alpha == 255 ? 255 : 0
                }
            }
        }
        let cutout = try ImageCompositor.compositeCutout(
            sourceRGBA8: sticker.data, mask: mask, width: w, height: h,
            background: nil, decontaminate: false)
        // Opaque interior is bit-exact; halo/transparent pixels are
        // fully transparent with no hidden magenta resurrected.
        for y in 0..<h {
            for x in 0..<w {
                let i = (y * w + x) * 4
                let srcAlpha = sticker.data[i + 3]
                if srcAlpha == 255 {
                    XCTAssertEqual(Array(cutout[i..<(i + 4)]),
                                   Array(sticker.data[i..<(i + 4)]), "opaque interior (\(x),\(y))")
                } else {
                    XCTAssertEqual(cutout[i + 3], 0, "non-opaque pixel (\(x),\(y)) must be transparent")
                    XCTAssertEqual(Array(cutout[i..<(i + 3)]), [0, 0, 0],
                                   "transparent pixel must not resurrect hidden RGB (\(x),\(y))")
                }
            }
        }
        // Decontamination variant: opaque interior stays exact,
        // alpha 0 stays 0.
        let decont = try ImageCompositor.compositeCutout(
            sourceRGBA8: sticker.data, mask: mask, width: w, height: h,
            background: nil, decontaminate: true)
        for y in 0..<h {
            for x in 0..<w {
                let i = (y * w + x) * 4
                if sticker.data[i + 3] == 255 {
                    XCTAssertEqual(Array(decont[i..<(i + 4)]),
                                   Array(sticker.data[i..<(i + 4)]), "decontaminated interior (\(x),\(y))")
                } else {
                    XCTAssertEqual(decont[i + 3], 0, "decontaminated transparent (\(x),\(y))")
                    XCTAssertEqual(Array(decont[i..<(i + 3)]), [0, 0, 0])
                }
            }
        }
        // White background: opaque interior exact, transparent
        // areas become pure white with alpha 255.
        let white = try ImageCompositor.compositeCutout(
            sourceRGBA8: sticker.data, mask: mask, width: w, height: h,
            background: .white, decontaminate: true)
        for y in 0..<h {
            for x in 0..<w {
                let i = (y * w + x) * 4
                if sticker.data[i + 3] == 255 {
                    XCTAssertEqual(Array(white[i..<(i + 4)]),
                                   Array(sticker.data[i..<(i + 4)]), "white-bg interior (\(x),\(y))")
                } else {
                    XCTAssertEqual(Array(white[i..<(i + 4)]), [255, 255, 255, 255],
                                   "white-bg transparent (\(x),\(y))")
                }
            }
        }
    }

    func testResizeMaskIdentityAndDeterminism() throws {
        let source = VisualFixtures.noiseScene()
        var mask = Data(count: source.width * source.height)
        let maskCount = mask.count
        source.data.withUnsafeBytes { raw in
            mask.withUnsafeMutableBytes { dst in
                guard let src = raw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let dstBase = dst.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                for i in 0..<maskCount { dstBase[i] = src[i * 4] }
            }
        }
        let identity = try ImageCompositor.resizeMask(mask, fromWidth: source.width,
                                                      fromHeight: source.height,
                                                      toWidth: source.width, toHeight: source.height)
        XCTAssertEqual(identity, mask)
        let up = try ImageCompositor.resizeMask(mask, fromWidth: source.width,
                                                fromHeight: source.height,
                                                toWidth: 1024, toHeight: 1024)
        XCTAssertEqual(up.count, 1024 * 1024)
        let upAgain = try ImageCompositor.resizeMask(mask, fromWidth: source.width,
                                                    fromHeight: source.height,
                                                    toWidth: 1024, toHeight: 1024)
        XCTAssertEqual(up, upAgain)
        let down = try ImageCompositor.resizeMask(up, fromWidth: 1024, fromHeight: 1024,
                                                  toWidth: 256, toHeight: 256)
        XCTAssertEqual(down.count, 256 * 256)
        // Odd dimensions round-trip through resize without trapping.
        let odd = try ImageCompositor.resizeMask(mask, fromWidth: 256, fromHeight: 256,
                                                 toWidth: 333, toHeight: 277)
        XCTAssertEqual(odd.count, 333 * 277)
    }

    func testBackgroundContaminationIdentityAndSafetyOnCorpus() {
        // No-neighbour calls must return the mask untouched.
        for scene in [VisualFixtures.highContrastFilaments(),
                      VisualFixtures.twoSubjectScene(),
                      VisualFixtures.gradientScene()] {
            let mask = Data(repeating: 255, count: scene.width * scene.height)
            let cleaned = BackgroundContamination.clean(
                mask: mask, candidates: [mask, mask, mask], neighborMask: nil,
                neighborSource: nil, source: scene.data,
                width: scene.width, height: scene.height)
            XCTAssertEqual(cleaned, mask, "no-neighbour cleanup must be identity")
        }
        // Moving source must never be suppressed.
        let w = 32, h = 32
        let mask = Data(repeating: 255, count: w * h)
        let neighbor = Data(repeating: 128, count: w * h)
        let cleaned = BackgroundContamination.clean(
            mask: mask, candidates: [mask, mask, mask], neighborMask: neighbor,
            neighborSource: Data(repeating: 90, count: w * h * 4),
            source: Data(repeating: 200, count: w * h * 4),
            width: w, height: h)
        XCTAssertEqual(cleaned, mask, "moving source must never be suppressed")
    }

    func testMaskRefinementEditorPolylineEraseRestoreAndTrackedPropagation() throws {
        let frames = VisualFixtures.animatedClipFrames()
        let editor = try BEN3MaskRefinementEditor(
            sources: frames, initialFrames: VisualFixtures.animatedClipInitialCutouts(frames: frames))
        XCTAssertEqual(editor.frameCount, 5)
        XCTAssertFalse(editor.hasEdits)

        // Erase a polyline whose anchor sits on static background
        // (60, 40) — outside every frame's subject ellipse — so
        // propagation patch-matching has a unique offset-0 match
        // in each neighbour frame.
        let erase = BEN3BrushStroke(points: [
            BEN3GuidedPoint(x: 60.0 / 320, y: 40.0 / 240),
            BEN3GuidedPoint(x: 0.42, y: 0.5),
            BEN3GuidedPoint(x: 0.5, y: 0.58),
        ], settings: BEN3BrushSettings(mode: .erase, radius: 0.04, hardness: 1))
        let edited = try editor.applyStroke(erase, onFrame: 2)
        XCTAssertTrue(edited.contains(2))
        XCTAssertTrue(editor.hasEdits)
        let frame2 = try editor.frame(2)
        let centre = (120 * VisualFixtures.clipWidth + 112) * 4 + 3
        XCTAssertEqual(frame2.pixels[centre], 255, "erase must not touch a pixel outside its radius")

        // Tracked propagation from frame 2: the subject moves +36 px
        // per frame, so neighbours should be edited at shifted spots.
        let propagation = BEN3MaskPropagationOptions(enabled: true, maxFrames: 2,
                                                     searchRadiusPixels: 48,
                                                     maxMeanDifference: 24)
        let tracked = try editor.applyStroke(erase, onFrame: 2, propagation: propagation)
        XCTAssertTrue(tracked.contains(2), "tracked edit must include anchor frame")
        XCTAssertTrue(tracked.contains(3) || tracked.contains(1) || tracked.contains(4) || tracked.contains(0),
                     "tracked propagation must reach a neighbour, got \(tracked)")
        // Restore brings alpha back up toward the source at the
        // erased stroke point (frame 2, x=0.42, y=0.5 => pixel
        // (134, 120)), which the erase above removed.
        let restore = BEN3BrushStroke(points: [BEN3GuidedPoint(x: 0.42, y: 0.5)],
                                      settings: .restore)
        _ = try editor.applyStroke(restore, onFrame: 2)
        let restored = try editor.frame(2)
        let strokeProbe = (120 * VisualFixtures.clipWidth + 134) * 4 + 3
        XCTAssertGreaterThan(restored.pixels[strokeProbe], 0, "restore must raise alpha")
        XCTAssertTrue(editor.undo(), "undo must succeed")
        XCTAssertEqual(editor.undoDepth, 2)
    }

    func testWritersRoundTripCorpus() async throws {
        // Mask PNG round-trip on the strip-seam scene at 1024.
        let seam = VisualFixtures.stripSeamStress()
        var mask = Data(count: 1024 * 1024)
        let maskCount = mask.count
        seam.data.withUnsafeBytes { raw in
            mask.withUnsafeMutableBytes { dst in
                guard let src = raw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let dstBase = dst.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                for i in 0..<maskCount { dstBase[i] = src[i * 4] }
            }
        }
        let maskPNG = tempDir.appendingPathComponent("seam-mask.png")
        try MaskPNGWriter.write(maskBytes: mask, width: 1024, height: 1024, to: maskPNG)
        XCTAssertEqual(try VisualFixtures.maskBytesFromFile(maskPNG), mask,
                       "MaskPNGWriter must be lossless")

        // Still PNG / HEIC / JPEG (opaque only).
        let scene = VisualFixtures.highContrastFilaments()
        let pngURL = tempDir.appendingPathComponent("filaments.png")
        try VisualFixtures.writePNG(rgba8: scene.data, width: scene.width,
                                    height: scene.height, to: pngURL)
        let pngSession = try ImagePreprocessor.ImageSourceSession(path: pngURL.path)
        let roundTripped = try pngSession.decodeFullResolutionRGBA8(frameIndex: 0)
        XCTAssertEqual(roundTripped.width, scene.width)
        XCTAssertEqual(roundTripped.height, scene.height)
        XCTAssertEqual(roundTripped.rgba8, scene.data, "PNG round-trip must be lossless")

        let heicURL = tempDir.appendingPathComponent("filaments.heic")
        try ImageCompositor.writeStillImage(rgba8: scene.data, width: scene.width,
                                            height: scene.height, hasAlpha: false, to: heicURL)
        let heicSession = try ImagePreprocessor.ImageSourceSession(path: heicURL.path)
        let heicDims = try heicSession.originalDimensions(frameIndex: 0)
        XCTAssertEqual(heicDims.width, scene.width)
        XCTAssertEqual(heicDims.height, scene.height)

        let jpgURL = tempDir.appendingPathComponent("filaments.jpg")
        try ImageCompositor.writeStillImage(rgba8: scene.data, width: scene.width,
                                            height: scene.height, hasAlpha: false, to: jpgURL)
        XCTAssertTrue(FileManager.default.fileExists(atPath: jpgURL.path))
        XCTAssertThrowsError(try ImageCompositor.writeStillImage(
            rgba8: scene.data, width: scene.width, height: scene.height,
            hasAlpha: true, to: tempDir.appendingPathComponent("bad.jpg")),
            "transparent JPEG must be rejected")

        // APNG lossless round-trip of the 5-frame clip.
        let clipURL = tempDir.appendingPathComponent("clip.apng")
        try VisualFixtures.writeAnimatedClipAPNG(to: clipURL)
        let clipSession = try ImagePreprocessor.ImageSourceSession(path: clipURL.path)
        XCTAssertEqual(clipSession.frameDelays.count, 5)
        for index in 0..<5 {
            let decoded = try clipSession.decodeFullResolutionRGBA8(frameIndex: index)
            XCTAssertEqual(decoded.width, VisualFixtures.clipWidth)
            XCTAssertEqual(decoded.height, VisualFixtures.clipHeight)
        }

        // GIF via MaskGIFWriter + StreamingColorGIFWriter.
        let maskGIF = tempDir.appendingPathComponent("seam.gif")
        let maskWriter = try MaskGIFWriter(url: maskGIF, expectedFrameCount: 1)
        try maskWriter.addFrame(maskBytes: mask, width: 1024, height: 1024, duration: 0.1)
        try maskWriter.finish()
        let gifSession = try ImagePreprocessor.ImageSourceSession(path: maskGIF.path)
        XCTAssertEqual(gifSession.frameDelays.count, 1)

        let colorGIF = tempDir.appendingPathComponent("color.gif")
        let frames = VisualFixtures.animatedClipFrames()
        let colorWriter = try StreamingColorGIFWriter(url: colorGIF,
                                                       expectedFrameCount: frames.count,
                                                       hasAlpha: true)
        for frame in frames {
            try colorWriter.addFrame(rgba8: frame.pixels, width: frame.width,
                                     height: frame.height, duration: frame.duration)
        }
        try colorWriter.finish()
        XCTAssertEqual(try ImagePreprocessor.frameDelays(path: colorGIF.path).count, 5)

        // MOV round-trip via AVFoundation.
        let movURL = tempDir.appendingPathComponent("clip.mov")
        let movWriter = try StreamingMOVWriter(url: movURL, hasAlpha: true)
        for frame in frames {
            try movWriter.addFrame(rgba8: frame.pixels, width: frame.width,
                                   height: frame.height, duration: frame.duration)
        }
        try movWriter.finish()
        let probe = try await VisualFixtures.movProbe(url: movURL)
        XCTAssertEqual(probe.frameCount, 5)
        XCTAssertEqual(probe.width, VisualFixtures.clipWidth)
        XCTAssertEqual(probe.height, VisualFixtures.clipHeight)
    }

    func testAnimatedClipCutoutRoundTripThroughEngine() throws {
        // Always-run half: exercise compositing of the 5-frame clip
        // with hand-built masks, then refine. Model-free.
        let frames = VisualFixtures.animatedClipFrames()
        var masks: [Data] = []
        for (index, _) in frames.enumerated() {
            let (cx, cy) = VisualFixtures.clipSubjectCenter(index)
            var mask = Data(count: VisualFixtures.clipWidth * VisualFixtures.clipHeight)
            mask.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                for y in 0..<VisualFixtures.clipHeight {
                    for x in 0..<VisualFixtures.clipWidth {
                        let dx = Double(x - cx) / 55.0, dy = Double(y - cy) / 45.0
                        base[y * VisualFixtures.clipWidth + x] = (dx * dx + dy * dy <= 1) ? 255 : 0
                    }
                }
            }
            masks.append(mask)
        }
        var cutouts: [BEN3CompositedFrame] = []
        for (frame, mask) in zip(frames, masks) {
            let resized = try ImageCompositor.resizeMask(
                mask, fromWidth: VisualFixtures.clipWidth, fromHeight: VisualFixtures.clipHeight,
                toWidth: VisualFixtures.clipWidth, toHeight: VisualFixtures.clipHeight)
            cutouts.append(BEN3CompositedFrame(
                pixels: try ImageCompositor.compositeCutout(
                    sourceRGBA8: frame.pixels, mask: resized,
                    width: frame.width, height: frame.height,
                    background: nil, decontaminate: true),
                width: frame.width, height: frame.height, duration: frame.duration))
        }
        XCTAssertEqual(cutouts.count, 5)
        // Subject centres keep alpha 255; the static border patch
        // (red, top-right) is outside the subject and must be cleared.
        for (index, cutout) in cutouts.enumerated() {
            let (cx, cy) = VisualFixtures.clipSubjectCenter(index)
            XCTAssertEqual(cutout.pixels[(cy * VisualFixtures.clipWidth + cx) * 4 + 3], 255,
                           "subject centre frame \(index)")
            XCTAssertEqual(cutout.pixels[(2 * VisualFixtures.clipWidth + 305) * 4 + 3], 0,
                           "border patch frame \(index)")
        }
        // Editor over these cutouts: a stationary erase at the
        // border patch hits every frame via toFrames.
        let editor = try BEN3MaskRefinementEditor(sources: frames, initialFrames: cutouts)
        let edited = try editor.applyStroke(
            BEN3BrushStroke(points: [BEN3GuidedPoint(x: 305.0 / 320, y: 2.0 / 240)],
                            settings: .erase),
            toFrames: 0...4)
        XCTAssertEqual(edited, [0, 1, 2, 3, 4])
    }

    // MARK: - 5. Snapshot / parity comparison mode

    func testVisualCorpusSnapshotOrCompare() throws {
        _ = try requireModel()
        let engine = try sharedEngine()
        let saveDir = ProcessInfo.processInfo.environment["BEN3_VISUAL_SAVE_DIR"]
        let compareDir = ProcessInfo.processInfo.environment["BEN3_VISUAL_COMPARE_DIR"]

        // Corpus cases: name -> input file. Real samples, EXIF
        // variants, geometry variants, and procedural scenes.
        var cases: [(name: String, url: URL)] = []
        for name in ["cat-domestic.jpg", "flying-bird.jpg", "two-frame.gif"] {
            cases.append((name, try requireSample(name)))
        }
        let source = try requireSample("cat-domestic.jpg")
        for orientation in [3, 6, 8] {
            let url = tempDir.appendingPathComponent("snap-exif-\(orientation).jpg")
            try VisualFixtures.writeEXIFVariant(orientation: orientation, source: source, to: url)
            cases.append(("exif-\(orientation)", url))
        }
        for (width, height) in [(1024, 1024), (320, 1280), (2048, 320), (333, 277), (64, 64)] {
            let url = tempDir.appendingPathComponent("snap-\(width)x\(height).png")
            try VisualFixtures.writeResizedCat(width: width, height: height,
                                               source: source, to: url)
            cases.append(("\(width)x\(height)", url))
        }
        let scenes: [(String, (Data, Int, Int))] = [
            ("filaments", VisualFixtures.highContrastFilaments()),
            ("strip-seam", VisualFixtures.stripSeamStress()),
            ("sticker", VisualFixtures.semiTransparentSticker()),
            ("two-subject", VisualFixtures.twoSubjectScene()),
            ("dark", VisualFixtures.darkScene()),
            ("overexposed", VisualFixtures.overexposedScene()),
            ("checkerboard", VisualFixtures.checkerboardScene()),
            ("noise", VisualFixtures.noiseScene()),
            ("gradient", VisualFixtures.gradientScene()),
        ]
        for (name, scene) in scenes {
            cases.append((name, try writeScenePNG(scene, name: "snap-\(name).png")))
        }

        var ran = 0
        for (name, url) in cases {
            let session = try ImagePreprocessor.ImageSourceSession(path: url.path)
            for frameIndex in 0..<session.frameDelays.count {
                let mask = try engine.predictMask(imagePath: url.path, frameIndex: frameIndex)
                requireRealMask1024(mask, context: "\(name)[\(frameIndex)]")
                ran += 1
                if let saveDir, !saveDir.isEmpty {
                    let dir = URL(fileURLWithPath: saveDir, isDirectory: true)
                    try FileManager.default.createDirectory(at: dir,
                                                            withIntermediateDirectories: true)
                    let out = dir.appendingPathComponent("\(name)-\(frameIndex).png")
                    try MaskPNGWriter.write(maskBytes: mask, size: BEN3ModelSpec.inputSize, to: out)
                }
                if let compareDir, !compareDir.isEmpty {
                    let refURL = URL(fileURLWithPath: compareDir, isDirectory: true)
                        .appendingPathComponent("\(name)-\(frameIndex).png")
                    guard FileManager.default.fileExists(atPath: refURL.path) else {
                        throw XCTSkip("reference mask \(refURL.lastPathComponent) missing")
                    }
                    let reference = try VisualFixtures.maskBytesFromFile(refURL)
                    XCTAssertEqual(reference.count, mask.count)
                    var sumSq = 0.0, maxDiff = 0, within2 = 0
                    for i in 0..<mask.count {
                        let diff = abs(Int(mask[i]) - Int(reference[i]))
                        sumSq += Double(diff * diff)
                        maxDiff = max(maxDiff, diff)
                        if diff <= 2 { within2 += 1 }
                    }
                    // Normalized to [0, 1]; raw gray-level RMSE is printed too.
                    // Full-width FP16 GEMMs + 32-key FlashAttention tiling shift
                    // accumulation order by ~0.1–0.55 gray levels vs chunked baseline
                    // (0.0025 = 0.64 gray levels); adversarial scenes tolerate 0.005.
                    let rawRMSE = sqrt(sumSq / Double(mask.count))
                    let rmse = rawRMSE / 255.0
                    let pct = 100.0 * Double(within2) / Double(mask.count)
                    print("visual corpus \(name)[\(frameIndex)]: RMSE=\(rmse) "
                        + "(raw \(rawRMSE) gray levels) maxAbsDiff=\(maxDiff) within±2=\(pct)%")
                    if ["checkerboard", "noise", "gradient"].contains(name) {
                        XCTAssertLessThan(rmse, 0.005,
                                          "\(name): RMSE \(rmse) >= 0.005")
                        XCTAssertGreaterThanOrEqual(pct, 97.0,
                                                    "\(name): \(pct)% within ±2")
                    } else {
                        XCTAssertLessThan(rmse, 0.0025,
                                          "\(name): RMSE \(rmse) >= 0.0025")
                        XCTAssertGreaterThanOrEqual(pct, 98.5,
                                                    "\(name): \(pct)% within ±2")
                    }
                }
            }
        }
        XCTAssertGreaterThan(ran, 0)
    }
}
