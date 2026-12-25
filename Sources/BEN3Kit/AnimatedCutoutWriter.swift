import Foundation
import zlib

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
        do {
            return try pixels.withUnsafeBytes { raw -> Data in
                guard let base = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                    throw WriterError.invalidDimensions
                }
                return try FastPNGCodec.encodeZlibImage(
                    pixels: base, width: width, height: height,
                    inputBytesPerPixel: layout.inputBytesPerPixel,
                    outputBytesPerPixel: layout.encodedBytesPerPixel
                )
            }
        } catch let error as FastPNGCodec.CodecError {
            switch error {
            case .invalidDimensions: throw WriterError.invalidDimensions
            case .compressionFailed, .couldNotWriteImage: throw WriterError.compressionFailed
            }
        }
    }

    private func writeChunk(handle: FileHandle, type: String, payload: Data) throws {
        let typeBytes = Array(type.utf8)
        guard typeBytes.count == 4 else { throw WriterError.couldNotWriteImage }
        var crc: UInt32 = 0
        typeBytes.withUnsafeBufferPointer { typeRaw in
            if let base = typeRaw.baseAddress {
                crc = UInt32(truncatingIfNeeded: zlib.crc32_z(
                    0, UnsafeRawPointer(base).assumingMemoryBound(to: Bytef.self), typeBytes.count))
            }
        }
        payload.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                crc = UInt32(truncatingIfNeeded: zlib.crc32_z(
                    uLong(crc), base.assumingMemoryBound(to: Bytef.self), payload.count))
            }
        }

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
                            if pixelCount >= 262_144 {
                                // Large frames: resolve each distinct 15-bit
                                // key once, in parallel, then map pixels by
                                // pure read-only LUT lookups. No races: the
                                // resolution phase owns the LUT exclusively
                                // and the mapping phase only reads it.
                                let keys = UnsafeMutablePointer<Int>.allocate(capacity: pixelCount)
                                defer { keys.deallocate() }
                                for i in 0..<pixelCount {
                                    let base = i << 2
                                    if hasAlpha && src[base &+ 3] < 128 {
                                        keys[i] = -1
                                    } else {
                                        keys[i] = ((Int(src[base]) >> 3) << 10)
                                            | ((Int(src[base &+ 1]) >> 3) << 5)
                                            | (Int(src[base &+ 2]) >> 3)
                                    }
                                }
                                // Record the first pixel index for each key
                                // (sequential scan), then resolve each key
                                // once in parallel from its representative.
                                // Resolution reads only src/pal and writes
                                // only this key's LUT slots, so it is race-free.
                                var reps = [Int](repeating: -1, count: 32768)
                                for i in 0..<pixelCount {
                                    let key = keys[i]
                                    if key >= 0 && reps[key] < 0 {
                                        reps[key] = i
                                    }
                                }
                                let uniqueKeys = reps.indices.filter { reps[$0] >= 0 }
                                DispatchQueue.concurrentPerform(iterations: uniqueKeys.count) { j in
                                    let key = uniqueKeys[j]
                                    if stPtr[key] == stamp { return }
                                    let base = reps[key] &<< 2
                                    let r = Int(src[base])
                                    let g = Int(src[base &+ 1])
                                    let b = Int(src[base &+ 2])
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
                                    lutPtr[key] = UInt8(bestIdx)
                                    stPtr[key] = stamp
                                }
                                DispatchQueue.concurrentPerform(iterations: pixelCount) { i in
                                    let key = keys[i]
                                    dst[i] = key < 0 ? UInt8(255) : lutPtr[key]
                                }
                            } else {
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
            // Counting-sort split on the 8-bit channel (O(N), no
            // comparator sort). The median split lands on the same
            // sample index as a full sort.
            var counts = [Int](repeating: 0, count: 256)
            for idx in box.start..<box.end {
                counts[Int((samples[idx] >> shift) & 0xFF)] += 1
            }
            let total = box.end - box.start
            var writePos = [Int](repeating: 0, count: 256)
            var running = 0
            for v in 0..<256 {
                writePos[v] = running
                running += counts[v]
            }
            var sorted = [UInt32](repeating: 0, count: total)
            for idx in box.start..<box.end {
                let v = Int((samples[idx] >> shift) & 0xFF)
                sorted[writePos[v]] = samples[idx]
                writePos[v] += 1
            }
            for (offset, value) in sorted.enumerated() {
                samples[box.start + offset] = value
            }
            let mid = box.start + (total >> 1)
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
