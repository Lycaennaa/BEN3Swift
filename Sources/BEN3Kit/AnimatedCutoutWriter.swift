import Compression
import Foundation

/// Pure-Swift streaming APNG encoder (`O(1)` memory for any frame count) supporting
/// lossless 32-bit RGBA (smooth 8-bit alpha), 24-bit RGB, and 8-bit grayscale animations.
public final class StreamingAPNGWriter {
    public enum PixelLayout {
        case rgba8      // PNG colorType 6 (4 bytes/pixel)
        case rgb8       // PNG colorType 2 (3 bytes/pixel, accepts 4-byte RGBA input and drops alpha)
        case grayscale8 // PNG colorType 0 (1 byte/pixel)

        var pngColorType: UInt8 {
            switch self {
            case .rgba8: return 6
            case .rgb8: return 2
            case .grayscale8: return 0
            }
        }

        var encodedBytesPerPixel: Int {
            switch self {
            case .rgba8: return 4
            case .rgb8: return 3
            case .grayscale8: return 1
            }
        }

        var inputBytesPerPixel: Int {
            switch self {
            case .rgba8, .rgb8: return 4
            case .grayscale8: return 1
            }
        }
    }

    public enum WriterError: Error, CustomStringConvertible {
        case invalidDimensions
        case couldNotCreateDestination
        case compressionFailed
        case couldNotWriteImage
        case noFrames

        public var description: String {
            switch self {
            case .invalidDimensions:
                return "Frame buffer does not match declared APNG dimensions."
            case .couldNotCreateDestination:
                return "Could not create the APNG output file."
            case .compressionFailed:
                return "Zlib compression failed while encoding an APNG frame."
            case .couldNotWriteImage:
                return "Could not finish writing the APNG output."
            case .noFrames:
                return "Cannot write an APNG without any frames."
            }
        }
    }

    private static let pngSignature: [UInt8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
    private static let acTLOffset: UInt64 = 8 + 25 // PNG signature (8) + IHDR chunk (25)
    private static let crcTable: [UInt32] = (0..<256).map { idx in
        var c = UInt32(idx)
        for _ in 0..<8 {
            c = (c & 1) != 0 ? (0xEDB8_8320 ^ (c >> 1)) : (c >> 1)
        }
        return c
    }

    private let destinationURL: URL
    private let tempURL: URL
    private let layout: PixelLayout
    private var fileHandle: FileHandle?
    private var canvasDimensions: (width: Int, height: Int)?
    private var frameCount: UInt32 = 0
    private var sequenceNumber: UInt32 = 0
    private var finalized = false

    public init(url: URL, layout: PixelLayout) throws {
        let targetURL = url.standardizedFileURL
        guard targetURL.isFileURL else { throw WriterError.couldNotCreateDestination }
        let stagingURL = targetURL.deletingLastPathComponent()
            .appendingPathComponent(".ben3-apng-\(UUID().uuidString).tmp")
        guard FileManager.default.createFile(atPath: stagingURL.path, contents: nil) else {
            throw WriterError.couldNotCreateDestination
        }
        do {
            self.fileHandle = try FileHandle(forWritingTo: stagingURL)
        } catch {
            try? FileManager.default.removeItem(at: stagingURL)
            throw WriterError.couldNotCreateDestination
        }
        self.destinationURL = targetURL
        self.tempURL = stagingURL
        self.layout = layout
    }

    deinit {
        if let h = fileHandle { try? h.close() }
        if !finalized { try? FileManager.default.removeItem(at: tempURL) }
    }

    public func addFrame(pixels: Data, width: Int, height: Int, duration: Double) throws {
        guard !finalized, let handle = fileHandle else { throw WriterError.couldNotWriteImage }
        let (pixelCount, overflow) = width.multipliedReportingOverflow(by: height)
        let (expectedBytes, byteOverflow) = pixelCount.multipliedReportingOverflow(by: layout.inputBytesPerPixel)
        guard !overflow, !byteOverflow, width > 0, height > 0, pixels.count == expectedBytes else {
            throw WriterError.invalidDimensions
        }

        if let expected = canvasDimensions {
            guard width == expected.width && height == expected.height else {
                throw WriterError.invalidDimensions
            }
        } else {
            canvasDimensions = (width, height)
            try writeHeader(handle: handle, width: UInt32(width), height: UInt32(height))
        }

        let delayMs = UInt16(clamping: Int((min(max(duration, 0.02), 10.0) * 1000.0).rounded()))
        var fcTL = Data(capacity: 26)
        appendBE(sequenceNumber, to: &fcTL); sequenceNumber += 1
        appendBE(UInt32(width), to: &fcTL)
        appendBE(UInt32(height), to: &fcTL)
        appendBE(UInt32(0), to: &fcTL) // x_offset
        appendBE(UInt32(0), to: &fcTL) // y_offset
        appendBE(delayMs, to: &fcTL)   // delay_num
        appendBE(UInt16(1000), to: &fcTL) // delay_den
        fcTL.append(1) // APNG_DISPOSE_OP_BACKGROUND
        fcTL.append(0) // APNG_BLEND_OP_SOURCE
        try writeChunk(handle: handle, type: "fcTL", payload: fcTL)

        let zlibPayload = try encodeZlibImage(pixels: pixels, width: width, height: height)
        if frameCount == 0 {
            try writeChunk(handle: handle, type: "IDAT", payload: zlibPayload)
        } else {
            var fdAT = Data(capacity: 4 + zlibPayload.count)
            appendBE(sequenceNumber, to: &fdAT); sequenceNumber += 1
            fdAT.append(zlibPayload)
            try writeChunk(handle: handle, type: "fdAT", payload: fdAT)
        }
        frameCount += 1
    }

    public func finish() throws {
        guard frameCount > 0 else { throw WriterError.noFrames }
        guard !finalized else { return }
        guard let handle = fileHandle else { throw WriterError.couldNotWriteImage }

        try writeChunk(handle: handle, type: "IEND", payload: Data())

        // Patch acTL with final frameCount and fresh CRC-32.
        var acTL = Data(capacity: 8)
        appendBE(frameCount, to: &acTL)
        appendBE(UInt32(0), to: &acTL) // infinite loop
        do {
            try handle.seek(toOffset: Self.acTLOffset)
            try writeChunk(handle: handle, type: "acTL", payload: acTL)
            try handle.close()
        } catch {
            throw WriterError.couldNotWriteImage
        }
        fileHandle = nil

        guard rename(tempURL.path, destinationURL.path) == 0 else {
            try? FileManager.default.removeItem(at: tempURL)
            throw WriterError.couldNotWriteImage
        }
        finalized = true
    }

    private func writeHeader(handle: FileHandle, width: UInt32, height: UInt32) throws {
        do {
            try handle.write(contentsOf: Self.pngSignature)
        } catch {
            throw WriterError.couldNotWriteImage
        }
        var ihdr = Data(capacity: 13)
        appendBE(width, to: &ihdr)
        appendBE(height, to: &ihdr)
        ihdr.append(contentsOf: [8, layout.pngColorType, 0, 0, 0])
        try writeChunk(handle: handle, type: "IHDR", payload: ihdr)

        var acTL = Data(capacity: 8)
        appendBE(UInt32(1), to: &acTL) // placeholder patched in finish()
        appendBE(UInt32(0), to: &acTL) // infinite loop
        try writeChunk(handle: handle, type: "acTL", payload: acTL)
    }

    private func encodeZlibImage(pixels: Data, width: Int, height: Int) throws -> Data {
        let outBpp = layout.encodedBytesPerPixel
        let inBpp = layout.inputBytesPerPixel
        let rowStride = 1 + width * outBpp
        let rawSize = rowStride * height

        return try MetalRuntime.withTransientPageBuffer(count: rawSize) { (rawPtr: UnsafeMutablePointer<UInt8>) in
            pixels.withUnsafeBytes { srcRaw in
                guard let src = srcRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                for y in 0..<height {
                    let dstRow = rawPtr.advanced(by: y * rowStride)
                    dstRow[0] = 1 // PNG Sub filter (fast + strong compression on smooth images/masks)
                    let outPixels = dstRow.advanced(by: 1)
                    let srcRow = src.advanced(by: y * width * inBpp)
                    if outBpp == inBpp {
                        for c in 0..<outBpp {
                            outPixels[c] = srcRow[c]
                        }
                        for i in outBpp..<(width * outBpp) {
                            outPixels[i] = srcRow[i] &- srcRow[i - outBpp]
                        }
                    } else {
                        // RGBA8 input -> RGB8 output (drop alpha byte)
                        outPixels[0] = srcRow[0]
                        outPixels[1] = srcRow[1]
                        outPixels[2] = srcRow[2]
                        for x in 1..<width {
                            let si = x << 2
                            let pi = (x - 1) << 2
                            let di = x * 3
                            outPixels[di] = srcRow[si] &- srcRow[pi]
                            outPixels[di + 1] = srcRow[si + 1] &- srcRow[pi + 1]
                            outPixels[di + 2] = srcRow[si + 2] &- srcRow[pi + 2]
                        }
                    }
                }
            }

            let adler = Self.adler32(rawPtr, count: rawSize)
            let maxCompressed = rawSize + (rawSize >> 3) + 64
            return try MetalRuntime.withTransientPageBuffer(count: maxCompressed) { (cmpPtr: UnsafeMutablePointer<UInt8>) in
                let compressedSize = compression_encode_buffer(
                    cmpPtr, maxCompressed, rawPtr, rawSize, nil, COMPRESSION_ZLIB
                )
                guard compressedSize > 0 else { throw WriterError.compressionFailed }
                var out = Data(capacity: 2 + compressedSize + 4)
                // RFC 1950 zlib header: CMF=0x78 (deflate, 32K), FLG=0x01 (FCHECK valid: 0x7801 % 31 == 0)
                out.append(contentsOf: [0x78, 0x01])
                out.append(cmpPtr, count: compressedSize)
                appendBE(adler, to: &out)
                return out
            }
        }
    }

    private func writeChunk(handle: FileHandle, type: String, payload: Data) throws {
        let typeBytes = Array(type.utf8)
        guard typeBytes.count == 4 else { throw WriterError.couldNotWriteImage }
        var crc: UInt32 = 0xFFFF_FFFF
        for b in typeBytes {
            crc = Self.crcTable[Int((crc ^ UInt32(b)) & 0xFF)] ^ (crc >> 8)
        }
        payload.withUnsafeBytes { raw in
            for b in raw {
                crc = Self.crcTable[Int((crc ^ UInt32(b)) & 0xFF)] ^ (crc >> 8)
            }
        }
        crc ^= 0xFFFF_FFFF

        var header = Data(capacity: 8)
        appendBE(UInt32(payload.count), to: &header)
        header.append(contentsOf: typeBytes)
        var trailer = Data(capacity: 4)
        appendBE(crc, to: &trailer)
        do {
            try handle.write(contentsOf: header)
            if !payload.isEmpty { try handle.write(contentsOf: payload) }
            try handle.write(contentsOf: trailer)
        } catch {
            throw WriterError.couldNotWriteImage
        }
    }

    private static func adler32(_ ptr: UnsafePointer<UInt8>, count: Int) -> UInt32 {
        var s1: UInt32 = 1
        var s2: UInt32 = 0
        let mod: UInt32 = 65521
        var i = 0
        while i < count {
            let chunkEnd = min(count, i + 5552)
            while i < chunkEnd {
                s1 &+= UInt32(ptr[i])
                s2 &+= s1
                i += 1
            }
            s1 %= mod
            s2 %= mod
        }
        return (s2 << 16) | s1
    }

    private func appendBE(_ value: UInt32, to data: inout Data) {
        var be = value.bigEndian
        withUnsafeBytes(of: &be) { data.append(contentsOf: $0) }
    }

    private func appendBE(_ value: UInt16, to data: inout Data) {
        var be = value.bigEndian
        withUnsafeBytes(of: &be) { data.append(contentsOf: $0) }
    }
}

/// Streaming color/transparent GIF89a writer using per-frame median-cut quantization
/// (`255` opaque colors + transparent index `255`, or `256` opaque colors) over `MaskGIFWriter`'s
/// `O(1)` LZW encoder.
public final class StreamingColorGIFWriter {
    private let gifWriter: MaskGIFWriter
    private let hasAlpha: Bool
    private var lut = [UInt8](repeating: 0, count: 32 * 32 * 32)
    private var lutStamps = [UInt16](repeating: 0, count: 32 * 32 * 32)
    private var currentStamp: UInt16 = 0

    public init(url: URL, expectedFrameCount: Int, hasAlpha: Bool) throws {
        self.gifWriter = try MaskGIFWriter(url: url, expectedFrameCount: expectedFrameCount)
        self.hasAlpha = hasAlpha
    }

    public func addFrame(rgba8: Data, width: Int, height: Int, duration: Double) throws {
        let (pixelCount, overflow) = width.multipliedReportingOverflow(by: height)
        let (byteCount, byteOverflow) = pixelCount.multipliedReportingOverflow(by: 4)
        guard !overflow, !byteOverflow, width > 0, height > 0, rgba8.count == byteCount else {
            throw MaskGIFWriter.WriterError.invalidMaskDimensions
        }

        let maxColors = hasAlpha ? 255 : 256
        let transparentIdx: UInt8? = hasAlpha ? 255 : nil
        let (palette, colorCount) = Self.buildMedianCutPalette(
            rgba8: rgba8, pixelCount: pixelCount, hasAlpha: hasAlpha, maxColors: maxColors
        )

        currentStamp &+= 1
        if currentStamp == 0 {
            lutStamps.withUnsafeMutableBufferPointer { buf in
                if let p = buf.baseAddress { memset(p, 0, buf.count * MemoryLayout<UInt16>.size) }
            }
            currentStamp = 1
        }
        let stamp = currentStamp
        var indices = Data(count: pixelCount)

        rgba8.withUnsafeBytes { srcRaw in
            indices.withUnsafeMutableBytes { dstRaw in
                palette.withUnsafeBufferPointer { palBuf in
                    lut.withUnsafeMutableBufferPointer { lutBuf in
                        lutStamps.withUnsafeMutableBufferPointer { stampBuf in
                            guard let src = srcRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                                  let dst = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                                  let pal = palBuf.baseAddress,
                                  let lutPtr = lutBuf.baseAddress,
                                  let stPtr = stampBuf.baseAddress else { return }

                            for i in 0..<pixelCount {
                                let base = i << 2
                                if hasAlpha && src[base &+ 3] < 128 {
                                    dst[i] = 255
                                    continue
                                }
                                let r = Int(src[base])
                                let g = Int(src[base &+ 1])
                                let b = Int(src[base &+ 2])
                                let key = ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3)
                                if stPtr[key] == stamp {
                                    dst[i] = lutPtr[key]
                                } else {
                                    var bestIdx = 0
                                    var bestDist = Int.max
                                    for c in 0..<colorCount {
                                        let p = c * 3
                                        let dr = r - Int(pal[p])
                                        let dg = g - Int(pal[p &+ 1])
                                        let db = b - Int(pal[p &+ 2])
                                        let d = dr * dr + dg * dg + db * db
                                        if d < bestDist {
                                            bestDist = d
                                            bestIdx = c
                                            if d == 0 { break }
                                        }
                                    }
                                    let mapped = UInt8(bestIdx)
                                    lutPtr[key] = mapped
                                    stPtr[key] = stamp
                                    dst[i] = mapped
                                }
                            }
                        }
                    }
                }
            }
        }

        try gifWriter.addIndexedFrame(
            indices: indices,
            localPaletteRGB: palette,
            transparentIndex: transparentIdx,
            width: width,
            height: height,
            duration: duration
        )
    }

    public func finish() throws {
        try gifWriter.finish()
    }

    private static func buildMedianCutPalette(
        rgba8: Data,
        pixelCount: Int,
        hasAlpha: Bool,
        maxColors: Int
    ) -> (palette: [UInt8], colorCount: Int) {
        let strideStep = max(1, pixelCount / 32768)
        var samples: [UInt32] = []
        samples.reserveCapacity(min(pixelCount, 32768))

        rgba8.withUnsafeBytes { raw in
            guard let ptr = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            var i = 0
            while i < pixelCount {
                let base = i << 2
                if !hasAlpha || ptr[base &+ 3] >= 128 {
                    let packed = (UInt32(ptr[base]) << 16) | (UInt32(ptr[base &+ 1]) << 8) | UInt32(ptr[base &+ 2])
                    samples.append(packed)
                }
                i += strideStep
            }
        }

        var palette = [UInt8](repeating: 0, count: 256 * 3)
        guard !samples.isEmpty else {
            return (palette, 1)
        }

        struct Box {
            var start: Int
            var end: Int
            var range: Int
            var channel: Int
        }

        func makeBox(_ start: Int, _ end: Int) -> Box {
            var minR = 255, maxR = 0, minG = 255, maxG = 0, minB = 255, maxB = 0
            for idx in start..<end {
                let p = samples[idx]
                let r = Int((p >> 16) & 0xFF)
                let g = Int((p >> 8) & 0xFF)
                let b = Int(p & 0xFF)
                if r < minR { minR = r }; if r > maxR { maxR = r }
                if g < minG { minG = g }; if g > maxG { maxG = g }
                if b < minB { minB = b }; if b > maxB { maxB = b }
            }
            let rR = maxR - minR, rG = maxG - minG, rB = maxB - minB
            if rR >= rG && rR >= rB { return Box(start: start, end: end, range: rR, channel: 0) }
            if rG >= rB { return Box(start: start, end: end, range: rG, channel: 1) }
            return Box(start: start, end: end, range: rB, channel: 2)
        }

        var boxes: [Box] = [makeBox(0, samples.count)]
        boxes.reserveCapacity(maxColors)

        while boxes.count < maxColors {
            var bestIdx = -1
            var bestScore = 0
            for i in boxes.indices {
                let count = boxes[i].end - boxes[i].start
                if count > 1 && boxes[i].range > 0 {
                    let score = boxes[i].range * count
                    if score > bestScore {
                        bestScore = score
                        bestIdx = i
                    }
                }
            }
            guard bestIdx >= 0 else { break }
            let box = boxes.remove(at: bestIdx)
            let shift = (2 - box.channel) * 8
            samples[box.start..<box.end].sort { (($0 >> shift) & 0xFF) < (($1 >> shift) & 0xFF) }
            let mid = (box.start + box.end) >> 1
            boxes.append(makeBox(box.start, mid))
            boxes.append(makeBox(mid, box.end))
        }

        for (i, box) in boxes.enumerated() {
            var sumR = 0, sumG = 0, sumB = 0
            let count = box.end - box.start
            for idx in box.start..<box.end {
                let p = samples[idx]
                sumR += Int((p >> 16) & 0xFF)
                sumG += Int((p >> 8) & 0xFF)
                sumB += Int(p & 0xFF)
            }
            let half = count >> 1
            palette[i * 3] = UInt8((sumR + half) / count)
            palette[i * 3 + 1] = UInt8((sumG + half) / count)
            palette[i * 3 + 2] = UInt8((sumB + half) / count)
        }
        return (palette, boxes.count)
    }
}
