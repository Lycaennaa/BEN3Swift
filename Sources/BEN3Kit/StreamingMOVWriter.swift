import AVFoundation
import CoreVideo
import Foundation

/// Streaming QuickTime `.mov` writer via `AVFoundation`:
/// writes Apple ProRes 4444 (`32BGRA` premultiplied alpha) for transparent cutouts, or HEVC for opaque cutouts.
public final class StreamingMOVWriter {
    public enum WriterError: Error, CustomStringConvertible {
        case invalidDimensions
        case couldNotCreateWriter(String)
        case couldNotWriteFrame(String)
        case noFrames

        public var description: String {
            switch self {
            case .invalidDimensions:
                return "Frame buffer does not match declared MOV dimensions."
            case .couldNotCreateWriter(let msg):
                return "Could not initialize MOV writer: \(msg)"
            case .couldNotWriteFrame(let msg):
                return "Could not encode MOV frame: \(msg)"
            case .noFrames:
                return "Cannot write a MOV without any frames."
            }
        }
    }

    private let destinationURL: URL
    private let tempURL: URL
    private let hasAlpha: Bool
    private var assetWriter: AVAssetWriter?
    private var videoInput: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var canvasDimensions: (width: Int, height: Int)?
    private var currentTicks: Int64 = 0
    private var frameCount = 0
    private var finalized = false
    private let timescale: CMTimeScale = 600

    public init(url: URL, hasAlpha: Bool) throws {
        let targetURL = url.standardizedFileURL
        guard targetURL.isFileURL else {
            throw WriterError.couldNotCreateWriter("Output path must be a local file URL.")
        }
        self.destinationURL = targetURL
        self.tempURL = targetURL.deletingLastPathComponent()
            .appendingPathComponent(".ben3-mov-\(UUID().uuidString).mov")
        self.hasAlpha = hasAlpha
    }

    deinit {
        if !finalized {
            assetWriter?.cancelWriting()
            try? FileManager.default.removeItem(at: tempURL)
        }
    }

    public func addFrame(rgba8: Data, width: Int, height: Int, duration: Double) throws {
        guard !finalized else { throw WriterError.couldNotWriteFrame("Writer already finalized.") }
        let (pixelCount, overflow) = width.multipliedReportingOverflow(by: height)
        let (byteCount, byteOverflow) = pixelCount.multipliedReportingOverflow(by: 4)
        guard !overflow, !byteOverflow, width > 0, height > 0, rgba8.count == byteCount else {
            throw WriterError.invalidDimensions
        }

        if let expected = canvasDimensions {
            guard width == expected.width && height == expected.height else {
                throw WriterError.invalidDimensions
            }
        } else {
            try setupWriter(width: width, height: height)
            canvasDimensions = (width, height)
        }

        guard let writer = assetWriter, let input = videoInput, let adaptor = adaptor else {
            throw WriterError.couldNotWriteFrame("AVAssetWriter not initialized.")
        }
        guard let pool = adaptor.pixelBufferPool else {
            throw WriterError.couldNotWriteFrame("Pixel buffer pool unavailable.")
        }

        var pbOut: CVPixelBuffer?
        let status = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &pbOut)
        guard status == kCVReturnSuccess, let pixelBuffer = pbOut else {
            throw WriterError.couldNotWriteFrame("CVPixelBuffer allocation failed (\(status)).")
        }

        CVPixelBufferLockBaseAddress(pixelBuffer, [])
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }
        guard let dstBase = CVPixelBufferGetBaseAddress(pixelBuffer)?.assumingMemoryBound(to: UInt8.self) else {
            throw WriterError.couldNotWriteFrame("Pixel buffer base address unavailable.")
        }
        let dstRowBytes = CVPixelBufferGetBytesPerRow(pixelBuffer)

        rgba8.withUnsafeBytes { srcRaw in
            guard let src = srcRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            for y in 0..<height {
                let sRow = src.advanced(by: y * width * 4)
                let dRow = dstBase.advanced(by: y * dstRowBytes)
                if hasAlpha {
                    // ProRes 4444 expects premultiplied BGRA.
                    for x in 0..<width {
                        let o = x << 2
                        let a = Int(sRow[o &+ 3])
                        if a == 0 {
                            UnsafeMutableRawPointer(mutating: dRow.advanced(by: o)).assumingMemoryBound(to: UInt32.self)[0] = 0
                            continue
                        }
                        if a == 255 {
                            dRow[o] = sRow[o &+ 2]
                            dRow[o &+ 1] = sRow[o &+ 1]
                            dRow[o &+ 2] = sRow[o]
                            dRow[o &+ 3] = 255
                            continue
                        }
                        // Division-free `(v * a + 127) / 255` via shift-mul,
                        // exact for all 65,536 (v, a) pairs.
                        let tB = Int(sRow[o &+ 2]) * a &+ 128
                        let tG = Int(sRow[o &+ 1]) * a &+ 128
                        let tR = Int(sRow[o]) * a &+ 128
                        dRow[o] = UInt8((tB &+ (tB >> 8)) >> 8)
                        dRow[o &+ 1] = UInt8((tG &+ (tG >> 8)) >> 8)
                        dRow[o &+ 2] = UInt8((tR &+ (tR >> 8)) >> 8)
                        dRow[o &+ 3] = UInt8(a)
                    }
                } else {
                    for x in 0..<width {
                        let o = x << 2
                        dRow[o] = sRow[o &+ 2]
                        dRow[o &+ 1] = sRow[o &+ 1]
                        dRow[o &+ 2] = sRow[o]
                        dRow[o &+ 3] = 255
                    }
                }
            }
        }

        while !input.isReadyForMoreMediaData {
            if writer.status == .failed {
                throw WriterError.couldNotWriteFrame(writer.error?.localizedDescription ?? "Writer failed.")
            }
            RunLoop.current.run(mode: .default, before: Date(timeIntervalSinceNow: 0.002))
        }

        let pts = CMTime(value: currentTicks, timescale: timescale)
        guard adaptor.append(pixelBuffer, withPresentationTime: pts) else {
            throw WriterError.couldNotWriteFrame(writer.error?.localizedDescription ?? "Append failed.")
        }
        let frameTicks = max(1, Int64((min(max(duration, 0.02), 10.0) * Double(timescale)).rounded()))
        currentTicks += frameTicks
        frameCount += 1
    }

    public func finish() throws {
        guard frameCount > 0 else { throw WriterError.noFrames }
        guard !finalized else { return }
        guard let writer = assetWriter, let input = videoInput else {
            throw WriterError.couldNotWriteFrame("Writer not initialized.")
        }
        input.markAsFinished()
        writer.endSession(atSourceTime: CMTime(value: currentTicks, timescale: timescale))

        let semaphore = DispatchSemaphore(value: 0)
        writer.finishWriting {
            semaphore.signal()
        }
        semaphore.wait()

        guard writer.status == .completed else {
            try? FileManager.default.removeItem(at: tempURL)
            throw WriterError.couldNotWriteFrame(writer.error?.localizedDescription ?? "finishWriting failed.")
        }
        guard rename(tempURL.path, destinationURL.path) == 0 else {
            try? FileManager.default.removeItem(at: tempURL)
            throw WriterError.couldNotWriteFrame("Could not move finished MOV into place.")
        }
        finalized = true
    }

    private func setupWriter(width: Int, height: Int) throws {
        let writer: AVAssetWriter
        do {
            writer = try AVAssetWriter(outputURL: tempURL, fileType: .mov)
        } catch {
            throw WriterError.couldNotCreateWriter(error.localizedDescription)
        }

        let codec: AVVideoCodecType = hasAlpha ? .proRes4444 : .hevc
        let settings: [String: Any] = [
            AVVideoCodecKey: codec,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height
        ]
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        input.expectsMediaDataInRealTime = false

        let pixelAttrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height
        ]
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: pixelAttrs)
        guard writer.canAdd(input) else {
            throw WriterError.couldNotCreateWriter("AVAssetWriter rejected video input.")
        }
        writer.add(input)
        guard writer.startWriting() else {
            throw WriterError.couldNotCreateWriter(writer.error?.localizedDescription ?? "startWriting failed.")
        }
        writer.startSession(atSourceTime: .zero)

        self.assetWriter = writer
        self.videoInput = input
        self.adaptor = adaptor
    }
}
