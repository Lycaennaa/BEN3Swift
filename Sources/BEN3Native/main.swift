import BEN3Kit
import Darwin
import Foundation

@main
struct BEN3Native {
    static func main() {
        do {
            try run(arguments: Array(CommandLine.arguments.dropFirst()))
        } catch {
            fputs("ben3-native: \(error)\n", stderr)
            exit(EXIT_FAILURE)
        }
    }

    private struct ParsedOptions {
        var precision: BEN3Precision = .fp16
        var isCutout: Bool
        var originalSize: Bool
        var background: BEN3RGBColor? = nil
        var decontaminate: Bool = true
        var modelPath: String? = nil
        var noDownload: Bool = false
        var temporalConsistency: Bool = false
        /// Forces candidate mask head 0 (the tightest of the three nested heads)
        /// for every frame of animated inputs; stills ignore it. Off by default.
        var tightHead: Bool = false
        var headOverride: Int? = nil
        /// Opt-in persistent-background cleanup for animated inputs.
        var backgroundCleanup: Bool = false
        var positionals: [String] = []

        var outputMode: BEN3OutputMode {
            if isCutout {
                return .cutout(background: background, decontaminate: decontaminate)
            }
            return .mask(originalSize: originalSize)
        }
    }

    private static func parseOptions(
        _ args: ArraySlice<String>,
        defaultCutout: Bool,
        defaultOriginalSize: Bool,
        allowTrailingPrecision: Bool
    ) throws -> ParsedOptions {
        var opts = ParsedOptions(isCutout: defaultCutout, originalSize: defaultOriginalSize)
        var i = args.startIndex
        while i < args.endIndex {
            let arg = args[i]
            switch arg {
            case "--model", "-m":
                let next = args.index(after: i)
                guard next < args.endIndex else { throw CommandError.missingOptionValue(arg) }
                opts.modelPath = args[next]
                i = args.index(after: next)
            case "--no-download":
                opts.noDownload = true
                i = args.index(after: i)
            case "--precision":
                let next = args.index(after: i)
                guard next < args.endIndex else { throw CommandError.missingOptionValue(arg) }
                guard let p = BEN3Precision(rawValue: args[next]) else {
                    throw CommandError.invalidPrecision(args[next])
                }
                opts.precision = p
                i = args.index(after: next)
            case "--mode":
                let next = args.index(after: i)
                guard next < args.endIndex else { throw CommandError.missingOptionValue(arg) }
                switch args[next].lowercased() {
                case "mask", "alpha":
                    opts.isCutout = false
                case "cutout", "rgba", "remove-bg":
                    opts.isCutout = true
                default:
                    throw CommandError.invalidOptionValue(arg, args[next])
                }
                i = args.index(after: next)
            case "--alpha-only":
                opts.isCutout = false
                opts.originalSize = true
                i = args.index(after: i)
            case "--original-size":
                opts.originalSize = true
                i = args.index(after: i)
            case "--size-1024":
                opts.originalSize = false
                i = args.index(after: i)
            case "--decontaminate":
                opts.decontaminate = true
                i = args.index(after: i)
            case "--no-decontaminate":
                opts.decontaminate = false
                i = args.index(after: i)
            case "--temporal-consistency":
                // Opt-in isolated single-frame mask-spike correction for animated
                // inputs; off by default (stills and raw mask API unaffected).
                opts.temporalConsistency = true
                i = args.index(after: i)
            case "--tight-head":
                // Animated inputs only: force candidate head 0 (tightest) for
                // every frame, so a per-frame classifier switch to a looser
                // head cannot reintroduce background. Stills ignore it.
                opts.tightHead = true
                i = args.index(after: i)
            case "--background-cleanup":
                opts.backgroundCleanup = true
                i = args.index(after: i)
            case "--head":
                let next = args.index(after: i)
                guard next < args.endIndex else { throw CommandError.missingOptionValue(arg) }
                guard let head = Int(args[next]), (0..<BEN3ModelSpec.candidateMaskCount).contains(head) else {
                    throw CommandError.invalidOptionValue(arg, args[next])
                }
                opts.headOverride = head
                i = args.index(after: next)
            case "--background", "--bg":
                let next = args.index(after: i)
                guard next < args.endIndex else { throw CommandError.missingOptionValue(arg) }
                let raw = args[next].trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                if raw == "transparent" || raw == "none" || raw == "alpha" {
                    opts.background = nil
                } else if let color = BEN3RGBColor.parse(raw) {
                    opts.background = color
                } else {
                    throw CommandError.invalidOptionValue(arg, args[next])
                }
                opts.isCutout = true
                i = args.index(after: next)
            default:
                if arg.hasPrefix("--") {
                    throw CommandError.unknownOption(arg)
                }
                opts.positionals.append(arg)
                i = args.index(after: i)
            }
        }

        if allowTrailingPrecision {
            if opts.modelPath != nil {
                if opts.positionals.count == 3, let p = BEN3Precision(rawValue: opts.positionals[2]) {
                    opts.precision = p
                    opts.positionals.removeLast()
                }
            } else if opts.positionals.count == 4 {
                let last = opts.positionals[3]
                guard let p = BEN3Precision(rawValue: last) else {
                    throw CommandError.invalidPrecision(last)
                }
                opts.precision = p
                opts.positionals.removeLast()
            } else if opts.positionals.count == 3, let p = BEN3Precision(rawValue: opts.positionals[2]) {
                opts.precision = p
                opts.positionals.removeLast()
            }
        }
        return opts
    }

    private static func resolveCheckpoint(
        explicitPath: String?,
        precision: BEN3Precision,
        allowAutoDownload: Bool
    ) throws -> URL {
        let targetFormat: BEN3ModelFormat = (precision == .fp32) ? .pth : .fp16
        let targetURL = BEN3ModelStore.defaultModelFileURL(for: targetFormat)
        let reporter = StderrProgressReporter(destinationPath: targetURL.path)
        defer { reporter.finishIfNeeded() }
        return try BEN3ModelStore.resolveModelURL(
            explicitPath: explicitPath,
            precision: precision,
            autoDownload: allowAutoDownload,
            autoDownloadFormat: targetFormat,
            progressHandler: { reporter.update($0) },
            statusHandler: { msg in
                reporter.finishIfNeeded()
                fputs("\(msg)\n", stderr)
                fflush(stderr)
            }
        )
    }

    private static func resolveSingleInputOutput(
        opts: ParsedOptions
    ) throws -> (checkpointURL: URL, inputPath: String, outputPath: String) {
        if let explicitModel = opts.modelPath {
            guard opts.positionals.count == 2 else {
                printUsage()
                throw CommandError.invalidArguments
            }
            let url = try resolveCheckpoint(explicitPath: explicitModel, precision: opts.precision, allowAutoDownload: false)
            return (url, opts.positionals[0], opts.positionals[1])
        }
        if opts.positionals.count == 3 {
            let url = try resolveCheckpoint(explicitPath: opts.positionals[0], precision: opts.precision, allowAutoDownload: false)
            return (url, opts.positionals[1], opts.positionals[2])
        }
        if opts.positionals.count == 2 {
            let url = try resolveCheckpoint(explicitPath: nil, precision: opts.precision, allowAutoDownload: !opts.noDownload)
            return (url, opts.positionals[0], opts.positionals[1])
        }
        printUsage()
        throw CommandError.invalidArguments
    }

    private static func resolveModelOnlyCommand(opts: ParsedOptions) throws -> URL {
        if let explicitModel = opts.modelPath {
            guard opts.positionals.isEmpty else {
                printUsage()
                throw CommandError.invalidArguments
            }
            return try resolveCheckpoint(explicitPath: explicitModel, precision: opts.precision, allowAutoDownload: false)
        }
        if opts.positionals.count == 1 {
            return try resolveCheckpoint(explicitPath: opts.positionals[0], precision: opts.precision, allowAutoDownload: false)
        }
        if opts.positionals.isEmpty {
            return try resolveCheckpoint(explicitPath: nil, precision: opts.precision, allowAutoDownload: !opts.noDownload)
        }
        printUsage()
        throw CommandError.invalidArguments
    }

    private static func run(arguments: [String]) throws {
        guard let command = arguments.first else {
            printUsage()
            return
        }
        let rest = arguments.dropFirst()

        switch command {
        case "info":
            try printModelInfo()

        case "download-model":
            try runDownloadModel(rest)

        case "repack":
            try runRepack(rest)
        case "inspect":
            let opts = try parseOptions(rest, defaultCutout: false, defaultOriginalSize: false, allowTrailingPrecision: false)
            let checkpointURL = try resolveModelOnlyCommand(opts: opts)
            let summary = try BEN3Engine.inspectCheckpoint(url: checkpointURL)
            print("Tensor count: \(summary.tensors.count)")
            print("Parameter elements: \(summary.parameterCount)")
            for tensor in summary.tensors {
                let shape = tensor.shape.map(String.init).joined(separator: "×")
                let layout = tensor.isContiguous ? "contiguous" : "strided"
                print("\(tensor.name) [\(shape)] \(tensor.dtype) \(layout)")
            }

        case "verify-weights":
            let opts = try parseOptions(rest, defaultCutout: false, defaultOriginalSize: false, allowTrailingPrecision: false)
            let checkpointURL = try resolveModelOnlyCommand(opts: opts)
            let (count, totalBytes) = try BEN3Engine.verifyCheckpointWeights(url: checkpointURL)
            print("Validated payloads for \(count) tensors (\(totalBytes) bytes).")

        case "encode":
            let opts = try parseOptions(rest, defaultCutout: false, defaultOriginalSize: false, allowTrailingPrecision: false)
            let checkpointURL: URL
            let imagePath: String
            if let explicitModel = opts.modelPath {
                guard opts.positionals.count == 1 else {
                    printUsage()
                    throw CommandError.invalidArguments
                }
                checkpointURL = try resolveCheckpoint(explicitPath: explicitModel, precision: opts.precision, allowAutoDownload: false)
                imagePath = opts.positionals[0]
            } else if opts.positionals.count == 2 {
                checkpointURL = try resolveCheckpoint(explicitPath: opts.positionals[0], precision: opts.precision, allowAutoDownload: false)
                imagePath = opts.positionals[1]
            } else if opts.positionals.count == 1 {
                checkpointURL = try resolveCheckpoint(explicitPath: nil, precision: opts.precision, allowAutoDownload: !opts.noDownload)
                imagePath = opts.positionals[0]
            } else {
                printUsage()
                throw CommandError.invalidArguments
            }
            let shapes = try BEN3Engine.encodeFeatureShapes(
                checkpointURL: checkpointURL,
                imagePath: imagePath,
                precision: opts.precision
            )
            print("DINOv3 selected feature maps: \(shapes.count)")
            for (index, shape) in shapes.enumerated() {
                let text = shape.map(String.init).joined(separator: "×")
                print("Feature \(index): [\(text)]")
            }

        case "infer":
            let opts = try parseOptions(rest, defaultCutout: false, defaultOriginalSize: false, allowTrailingPrecision: true)
            let resolved = try resolveSingleInputOutput(opts: opts)
            let results = try BEN3Engine.processOneShot(
                checkpointURL: resolved.checkpointURL,
                pairs: [(inputPath: resolved.inputPath, outputPath: resolved.outputPath)],
                precision: opts.precision,
                mode: opts.outputMode,
                temporalConsistency: opts.temporalConsistency,
                tightHead: opts.tightHead,
                headOverride: opts.headOverride,
                backgroundCleanup: opts.backgroundCleanup
            )
            for result in results { printResult(result) }

        case "remove-bg", "cutout":
            let opts = try parseOptions(rest, defaultCutout: true, defaultOriginalSize: true, allowTrailingPrecision: true)
            let resolved = try resolveSingleInputOutput(opts: opts)
            let results = try BEN3Engine.processOneShot(
                checkpointURL: resolved.checkpointURL,
                pairs: [(inputPath: resolved.inputPath, outputPath: resolved.outputPath)],
                precision: opts.precision,
                mode: opts.outputMode,
                temporalConsistency: opts.temporalConsistency,
                tightHead: opts.tightHead,
                headOverride: opts.headOverride,
                backgroundCleanup: opts.backgroundCleanup
            )
            for result in results { printResult(result) }

        case "infer-batch":
            let opts = try parseOptions(rest, defaultCutout: false, defaultOriginalSize: false, allowTrailingPrecision: false)
            let checkpointURL: URL
            let pairStart: Int
            if let explicitModel = opts.modelPath {
                guard opts.positionals.count >= 2, opts.positionals.count % 2 == 0 else {
                    printUsage()
                    throw CommandError.invalidArguments
                }
                checkpointURL = try resolveCheckpoint(explicitPath: explicitModel, precision: opts.precision, allowAutoDownload: false)
                pairStart = 0
            } else if opts.positionals.count >= 3, opts.positionals.count % 2 == 1 {
                checkpointURL = try resolveCheckpoint(explicitPath: opts.positionals[0], precision: opts.precision, allowAutoDownload: false)
                pairStart = 1
            } else if opts.positionals.count >= 2, opts.positionals.count % 2 == 0 {
                checkpointURL = try resolveCheckpoint(explicitPath: nil, precision: opts.precision, allowAutoDownload: !opts.noDownload)
                pairStart = 0
            } else {
                printUsage()
                throw CommandError.invalidArguments
            }
            let pairs = stride(from: pairStart, to: opts.positionals.count, by: 2).map {
                (inputPath: opts.positionals[$0], outputPath: opts.positionals[$0 + 1])
            }
            let results = try BEN3Engine.processOneShot(
                checkpointURL: checkpointURL,
                pairs: pairs,
                precision: opts.precision,
                mode: opts.outputMode,
                temporalConsistency: opts.temporalConsistency,
                tightHead: opts.tightHead,
                headOverride: opts.headOverride,
                backgroundCleanup: opts.backgroundCleanup
            )
            for result in results { printResult(result) }

        case "serve":
            let opts = try parseOptions(rest, defaultCutout: true, defaultOriginalSize: true, allowTrailingPrecision: false)
            let checkpointURL = try resolveModelOnlyCommand(opts: opts)
            try runServeLoop(checkpointURL: checkpointURL, precision: opts.precision)

        case "prepare":
            guard arguments.count == 3 else {
                printUsage()
                throw CommandError.invalidArguments
            }
            let prepared = try ImagePreprocessor.prepare(path: arguments[1])
            let outputURL = URL(fileURLWithPath: arguments[2]).standardizedFileURL
            guard outputURL.isFileURL else {
                throw CommandError.invalidArguments
            }
            try prepared.encoded().write(to: outputURL, options: .atomic)
            print("Wrote normalized \(prepared.size)x\(prepared.size) RGB tensor to \(outputURL.path)")

        case "help", "--help", "-h":
            printUsage()

        default:
            printUsage()
            throw CommandError.unknownCommand(command)
        }
    }

    private static func runDownloadModel(_ args: ArraySlice<String>) throws {
        var force = false
        var explicitFormat: BEN3ModelFormat? = nil
        var destinationPath: String? = nil
        var i = args.startIndex
        while i < args.endIndex {
            let arg = args[i]
            switch arg {
            case "--force", "-f":
                force = true
                i = args.index(after: i)
            case "--format":
                let next = args.index(after: i)
                guard next < args.endIndex else { throw CommandError.missingOptionValue(arg) }
                guard let parsed = BEN3ModelFormat(rawValue: args[next].lowercased()) else {
                    throw CommandError.invalidOptionValue(arg, args[next])
                }
                explicitFormat = parsed
                i = args.index(after: next)
            case "--fp16":
                explicitFormat = .fp16
                i = args.index(after: i)
            case "--int8":
                explicitFormat = .int8
                i = args.index(after: i)
            case "--pth", "--keep-pth":
                explicitFormat = .pth
                i = args.index(after: i)
            case "--output", "-o":
                let next = args.index(after: i)
                guard next < args.endIndex else { throw CommandError.missingOptionValue(arg) }
                destinationPath = args[next]
                i = args.index(after: next)
            default:
                if arg.hasPrefix("-") {
                    throw CommandError.unknownOption(arg)
                }
                guard destinationPath == nil else {
                    printUsage()
                    throw CommandError.invalidArguments
                }
                destinationPath = arg
                i = args.index(after: i)
            }
        }

        let format: BEN3ModelFormat
        if let explicitFormat {
            format = explicitFormat
        } else if let path = destinationPath, path.lowercased().hasSuffix(".pth") {
            format = .pth
        } else {
            format = .fp16
        }

        let destinationURL = destinationPath.map { URL(fileURLWithPath: $0).standardizedFileURL }
            ?? BEN3ModelStore.defaultModelFileURL(for: format)

        let reporter = StderrProgressReporter(destinationPath: destinationURL.path)
        let result: BEN3ModelStore.DownloadResult
        do {
            result = try BEN3ModelStore.downloadPreparedModel(
                to: destinationURL,
                format: format,
                force: force,
                progressHandler: { reporter.update($0) },
                statusHandler: { msg in
                    reporter.finishIfNeeded()
                    fputs("\(msg)\n", stderr)
                    fflush(stderr)
                }
            )
            reporter.finishIfNeeded()
        } catch {
            reporter.finishIfNeeded()
            throw error
        }

        let sizeMB = String(format: "%.1f MB", Double(result.byteCount) / 1_000_000.0)
        if result.downloaded {
            if result.format == .pth {
                print("Downloaded and verified \(result.fileURL.lastPathComponent) (\(sizeMB), SHA-256 \(result.sha256)) to \(result.fileURL.path)")
            } else {
                print("Downloaded, repacked (\(result.format.rawValue)), and verified \(result.fileURL.lastPathComponent) (\(sizeMB), SHA-256 \(result.sha256)) to \(result.fileURL.path)")
            }
        } else {
            print("Model already present and verified (\(result.format.rawValue), \(sizeMB), SHA-256 \(result.sha256)) at \(result.fileURL.path)")
        }
    }

    private static func runRepack(_ args: ArraySlice<String>) throws {
        var format: BEN3PackFormat = .fp16
        var force = false
        var deleteSource = false
        var positionals: [String] = []
        var i = args.startIndex
        while i < args.endIndex {
            let arg = args[i]
            switch arg {
            case "--format":
                let next = args.index(after: i)
                guard next < args.endIndex else { throw CommandError.missingOptionValue(arg) }
                guard let parsed = BEN3PackFormat(rawValue: args[next].lowercased()) else {
                    throw CommandError.invalidOptionValue(arg, args[next])
                }
                format = parsed
                i = args.index(after: next)
            case "--fp16":
                format = .fp16
                i = args.index(after: i)
            case "--int8":
                format = .int8
                i = args.index(after: i)
            case "--force", "-f":
                force = true
                i = args.index(after: i)
            case "--delete-source":
                deleteSource = true
                i = args.index(after: i)
            default:
                if arg.hasPrefix("-") {
                    throw CommandError.unknownOption(arg)
                }
                positionals.append(arg)
                i = args.index(after: i)
            }
        }

        guard positionals.count <= 2 else {
            printUsage()
            throw CommandError.invalidArguments
        }

        let sourceURL: URL
        if let srcPath = positionals.first {
            sourceURL = URL(fileURLWithPath: srcPath).standardizedFileURL
        } else if let found = BEN3ModelStore.findExistingModelURL(precision: .fp32) {
            sourceURL = found
        } else {
            throw BEN3ModelStore.ModelStoreError.modelNotFound(searchedPaths: [
                URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent("Models/ben3.pth").path,
                BEN3ModelStore.defaultModelFileURL(for: .pth).path
            ])
        }

        let outputURL: URL? = positionals.count == 2
            ? URL(fileURLWithPath: positionals[1]).standardizedFileURL
            : nil

        let result = try BEN3ModelStore.repackModel(
            from: sourceURL,
            to: outputURL,
            format: format,
            deleteSource: deleteSource,
            force: force
        )
        let srcMB = String(format: "%.1f MB", Double(result.sourceByteCount) / 1_000_000.0)
        let dstMB = String(format: "%.1f MB", Double(result.packedByteCount) / 1_000_000.0)
        let pct = result.sourceByteCount > 0
            ? String(format: "%.1f%% smaller", (1.0 - Double(result.packedByteCount) / Double(result.sourceByteCount)) * 100.0)
            : "packed"
        let deletedNote = deleteSource ? " (deleted source .pth)" : ""
        print("Repacked \(result.sourceURL.lastPathComponent) (\(srcMB)) -> \(result.outputURL.path) (\(dstMB), \(pct), \(result.format.rawValue), \(result.tensorCount) tensors, SHA-256 \(result.contentSHA256))\(deletedNote)")
    }

    private static func printModelInfo() throws {
        let deviceName = try BEN3Engine.defaultMetalDeviceName()
        print("Model: BEN3 public hypothesis generator")
        print("Input: RGB \(BEN3ModelSpec.inputSize)x\(BEN3ModelSpec.inputSize)")
        print("Encoder: DINOv3 ViT-B/16, \(BEN3ModelSpec.layerCount) layers, \(BEN3ModelSpec.hiddenSize) hidden, \(BEN3ModelSpec.headCount) heads")
        print("Image tokens: \(BEN3ModelSpec.imageTokenCount); total sequence tokens: \(BEN3ModelSpec.sequenceTokenCount)")
        print("DPT feature layers: \(BEN3ModelSpec.selectedFeatureLayers)")
        print("Candidate masks: \(BEN3ModelSpec.candidateMaskCount)")
        print("Metal device: \(deviceName)")
        print("Default model cache: \(BEN3ModelStore.defaultPackedModelFileURL.path) (fp16 repack)")
        if let local = BEN3ModelStore.findExistingModelURL(precision: .fp16) {
            print("Resolved local model: \(local.path)")
        } else {
            print("Resolved local model: not found (auto-downloads & repacks fp16 on first run, or run 'ben3-native download-model [--int8]')")
        }
        print("Inference status: native DINOv3 encoder, DPT mask decoder, and background removal are implemented on Metal.")
    }

    private static func printResult(_ result: BEN3ProcessResult) {
        let kind: String
        switch result.mode {
        case .mask:
            kind = "selected BEN3 mask"
        case .cutout(let bg, _):
            kind = (bg == nil) ? "transparent cutout" : "background-replaced cutout"
        }
        if result.frameCount > 1 {
            print("Wrote \(result.frameCount) \(kind) frames (\(result.width)×\(result.height)) to \(result.outputPath)")
        } else {
            print("Wrote the \(kind) (\(result.width)×\(result.height)) to \(result.outputPath)")
        }
    }

    // MARK: - Stderr Download Progress Reporter

    private final class StderrProgressReporter {
        private let destinationPath: String
        private let isTTY: Bool
        private var started = false
        private var needsTrailingNewline = false
        private var lastPrintedBucket = -1

        init(destinationPath: String) {
            self.destinationPath = destinationPath
            self.isTTY = isatty(STDERR_FILENO) != 0
        }

        func update(_ progress: BEN3ModelStore.DownloadProgress) {
            if !started {
                started = true
                fputs("Downloading \(BEN3ModelStore.defaultFilename) to \(destinationPath)...\n", stderr)
                fflush(stderr)
            }

            let receivedMB = Double(progress.bytesReceived) / 1_000_000.0
            let totalBytes = progress.totalBytes ?? BEN3ModelStore.expectedByteCount
            let totalMB = Double(totalBytes) / 1_000_000.0
            let pct = totalBytes > 0 ? min(100.0, (Double(progress.bytesReceived) / Double(totalBytes)) * 100.0) : 0.0

            if isTTY {
                let line = String(format: "\rDownloading %@: %5.1f%% (%.1f / %.1f MB)", BEN3ModelStore.defaultFilename, pct, receivedMB, totalMB)
                fputs(line, stderr)
                if progress.bytesReceived >= totalBytes && totalBytes > 0 {
                    fputs("\n", stderr)
                    needsTrailingNewline = false
                } else {
                    needsTrailingNewline = true
                }
                fflush(stderr)
            } else {
                let bucket = Int(pct / 10.0)
                if bucket > lastPrintedBucket || (progress.bytesReceived >= totalBytes && totalBytes > 0 && lastPrintedBucket < 10) {
                    lastPrintedBucket = min(10, bucket)
                    let line = String(format: "Downloading %@: %3.0f%% (%.1f / %.1f MB)\n", BEN3ModelStore.defaultFilename, pct, receivedMB, totalMB)
                    fputs(line, stderr)
                    fflush(stderr)
                }
            }
        }

        func finishIfNeeded() {
            if needsTrailingNewline {
                fputs("\n", stderr)
                fflush(stderr)
                needsTrailingNewline = false
            }
        }
    }

    // MARK: - Persistent JSONL Worker Mode

    private struct ServeRequest: Decodable {
        let command: String?
        let input: String?
        let output: String?
        let mode: String?
        let originalSize: Bool?
        let decontaminate: Bool?
        let background: String?
        let temporalConsistency: Bool?
        let tightHead: Bool?
        let headOverride: Int?
        let backgroundCleanup: Bool?
    }

    private static func runServeLoop(checkpointURL: URL, precision: BEN3Precision) throws {
        let engine = try BEN3Engine(checkpointURL: checkpointURL, precision: precision)
        emitJSON([
            "ready": true,
            "device": engine.deviceName,
            "precision": engine.precision.rawValue,
            "format": engine.modelFormatDescription,
            "model": checkpointURL.path
        ])

        let decoder = JSONDecoder()
        // One autoreleasepool per request so transient Foundation / CoreGraphics /
        // ImageIO / Metal autoreleased objects drain after every request instead
        // of accumulating in the main-thread root pool for the daemon's lifetime.
        while let line = readLine() {
            var shouldQuit = false
            autoreleasepool {
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.isEmpty { return }
                guard let data = trimmed.data(using: .utf8) else {
                    emitJSON(["ok": false, "error": "Invalid UTF-8 request."])
                    return
                }
                let req: ServeRequest
                do {
                    req = try decoder.decode(ServeRequest.self, from: data)
                } catch {
                    emitJSON(["ok": false, "error": "Malformed JSON request: \(error.localizedDescription)"])
                    return
                }

                if req.command?.lowercased() == "quit" {
                    emitJSON(["ok": true, "quit": true])
                    shouldQuit = true
                    return
                }

                guard let input = req.input, let output = req.output, !input.isEmpty, !output.isEmpty else {
                    emitJSON(["ok": false, "error": "Request requires non-empty 'input' and 'output' paths."])
                    return
                }
                do {
                    let mode = try resolveServeMode(req)
                    let result = try engine.process(inputPath: input, outputPath: output, mode: mode,
                                                   temporalConsistency: req.temporalConsistency ?? false,
                                                   tightHead: req.tightHead ?? false,
                                                   headOverride: req.headOverride,
                                                   backgroundCleanup: req.backgroundCleanup ?? false)
                    let modeLabel: String
                    switch result.mode {
                    case .mask: modeLabel = "mask"
                    case .cutout(let bg, _): modeLabel = (bg == nil) ? "cutout-rgba" : "cutout-solid"
                    }
                    emitJSON([
                        "ok": true,
                        "output": result.outputPath,
                        "frames": result.frameCount,
                        "width": result.width,
                        "height": result.height,
                        "mode": modeLabel,
                        "elapsedSeconds": (result.elapsedSeconds * 1000.0).rounded() / 1000.0
                    ])
                } catch {
                    emitJSON(["ok": false, "error": "\(error)"])
                }
            }
            if shouldQuit { return }
        }
    }

    private static func resolveServeMode(_ req: ServeRequest) throws -> BEN3OutputMode {
        let rawMode = (req.mode ?? "cutout").lowercased()
        switch rawMode {
        case "mask", "alpha":
            return .mask(originalSize: req.originalSize ?? false)
        case "cutout", "rgba", "remove-bg":
            var bg: BEN3RGBColor? = nil
            if let rawBg = req.background?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
               !rawBg.isEmpty, rawBg != "transparent", rawBg != "none", rawBg != "alpha" {
                guard let parsed = BEN3RGBColor.parse(rawBg) else {
                    throw CommandError.invalidOptionValue("background", rawBg)
                }
                bg = parsed
            }
            return .cutout(background: bg, decontaminate: req.decontaminate ?? true)
        default:
            throw CommandError.invalidOptionValue("mode", rawMode)
        }
    }

    private static func emitJSON(_ object: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys, .withoutEscapingSlashes]),
              let text = String(data: data, encoding: .utf8) else {
            return
        }
        print(text)
        fflush(stdout)
    }

    private static func printUsage() {
        print("""
        Usage:
          ben3-native info
          ben3-native download-model [output-path] [--format fp16|int8|pth] [--fp16|--int8|--pth] [--force]
          ben3-native repack [source.pth] [output.ben3] [--format fp16|int8] [--fp16|--int8] [--delete-source] [--force]
          ben3-native remove-bg [model] <input> <output> [--model <path>] [--no-download] [--precision fp16|fp32|mixed] [--background <#RRGGBB|white|transparent>] [--alpha-only] [--no-decontaminate] [--temporal-consistency]
          ben3-native infer [model] <input> <output> [fp16|fp32|mixed] [--model <path>] [--no-download] [--mode mask|cutout] [--original-size] [--background <#RRGGBB>] [--no-decontaminate] [--temporal-consistency]
          ben3-native infer-batch [model] [--model <path>] [--no-download] [--precision fp16|fp32|mixed] [--mode mask|cutout] [--original-size] [--background <#RRGGBB>] [--temporal-consistency] <in-1> <out-1> [<in-2> <out-2> ...]
          ben3-native serve [model] [--model <path>] [--no-download] [--precision fp16|fp32|mixed]
          ben3-native encode [model] <input-image> [--model <path>] [--no-download] [--precision fp16|fp32|mixed]
          ben3-native prepare <input-image> <output.ben3f32>
          ben3-native inspect [model] [--model <path>] [--no-download]
          ben3-native verify-weights [model] [--model <path>] [--no-download]

        Model resolution when [model] (.ben3 or .pth) is omitted:
          1. --model <path>  2. $BEN3_MODEL_PATH  3. ./Models/{ben3-fp16.ben3,ben3-int8.ben3,ben3.pth}
          4. ~/Library/Application Support/BEN3Native/{ben3-fp16.ben3,ben3-int8.ben3,ben3.pth}
          If none exists, ben3.pth is downloaded, SHA-256 verified, repacked to ben3-fp16.ben3 (~230 MB),
          and the temporary .pth is deleted (pass --no-download to disable, or run `download-model --int8` for ~117 MB).

        Default precision is fp16 (pass fp32 or mixed with ben3.pth for higher precision).
        remove-bg outputs a full-resolution transparent RGBA cutout (.png, .apng, .heic, .gif, or ProRes 4444 .mov),
        a solid-background composite (--background #RRGGBB, including .jpg), or an original-size grayscale alpha mask (--alpha-only).
        infer defaults to a 1024x1024 grayscale alpha mask (pass --original-size for native dimensions, or --mode cutout).
        --temporal-consistency (animated inputs only, off by default) blends a mask that flips
        for exactly one frame halfway toward the mean of its two neighboring masks; stills,
        first/last frames, and multi-frame flips are unaffected.
        serve keeps a warm Metal engine alive and processes newline-delimited JSON requests on stdin/stdout.
        --head 0|1|2 forces a fixed candidate mask head instead of the per-frame classifier
        (experimental; head choice is otherwise frame-dependent).
        --background-cleanup (animated inputs only, off by default, stacks with --tight-head
        and --temporal-consistency) drops persistent, static, border-touching background
        patches the three candidate heads disagree on; never changes stills or the raw
        mask interface. Off by default.
        --tight-head (animated inputs only) forces candidate head 0, the tightest
        of the three nested heads, for every frame. Prevents the per-frame
        classifier from switching to a looser head mid-clip (background leak);
        stills ignore it. Off by default.
        """)
    }

    private enum CommandError: Error, CustomStringConvertible {
        case invalidArguments
        case unknownCommand(String)
        case unknownOption(String)
        case missingOptionValue(String)
        case invalidOptionValue(String, String)
        case invalidPrecision(String)

        var description: String {
            switch self {
            case .invalidArguments:
                return "Invalid command arguments."
            case .unknownCommand(let command):
                return "Unknown command: \(command)"
            case .unknownOption(let opt):
                return "Unknown option: \(opt)"
            case .missingOptionValue(let opt):
                return "Option \(opt) requires a value."
            case .invalidOptionValue(let opt, let val):
                return "Invalid value '\(val)' for option \(opt)."
            case .invalidPrecision(let value):
                return "Unsupported precision '\(value)'. Use fp16, fp32, or mixed."
            }
        }
    }
}
