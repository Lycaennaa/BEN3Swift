import Foundation
import zlib

/// Fast, parallel-striped RFC 1950 zlib PNG encoder.
///
/// Each filtered scanline stripe is deflated independently with raw deflate
/// (`windowBits = -15`) and joined into one zlib stream: every stripe except
/// the last ends with `Z_SYNC_FLUSH` (byte-aligned, `BFINAL = 0`) and the last
/// uses `Z_FINISH` (`BFINAL = 1`). Stripe Adler-32 checksums are combined
/// with `adler32_combine` in row order, so the result is a bit-exact zlib
/// stream that `inflate` and ImageIO decode identically.
///
/// Filtering happens on the fly inside each stripe worker, so no full-frame
/// filtered buffer is ever materialized.
enum FastPNGCodec {
    enum CodecError: Error {
        case invalidDimensions
        case compressionFailed
        case couldNotWriteImage
    }

    /// Small frames take a single deflate call (dispatch overhead not worth
    /// it); larger frames split into parallel stripes.
    static let stripeThreshold = 256 * 1024
    static let maxStripes = 8

    /// Default deflate level. Level 2 keeps most of level 1's speed with
    /// noticeably better compression on photographic cutouts.
    static var defaultLevel: Int32 = 2

    // MARK: - Still PNG (atomic temp-file + rename)

    static func writeStillPNG(rgba8: Data, width: Int, height: Int, hasAlpha: Bool, to url: URL) throws {
        let (pixelCount, overflow) = width.multipliedReportingOverflow(by: height)
        let (byteCount, byteOverflow) = pixelCount.multipliedReportingOverflow(by: 4)
        guard !overflow, !byteOverflow, width > 0, height > 0, rgba8.count == byteCount else {
            throw CodecError.invalidDimensions
        }
        try writePNG(
            pixels: rgba8, width: width, height: height,
            inputBytesPerPixel: 4, outputBytesPerPixel: hasAlpha ? 4 : 3,
            colorType: hasAlpha ? 6 : 2, to: url
        )
    }

    static func writeGrayscalePNG(maskBytes: Data, width: Int, height: Int, to url: URL) throws {
        let (pixelCount, overflow) = width.multipliedReportingOverflow(by: height)
        guard !overflow, width > 0, height > 0, maskBytes.count == pixelCount else {
            throw CodecError.invalidDimensions
        }
        try writePNG(
            pixels: maskBytes, width: width, height: height,
            inputBytesPerPixel: 1, outputBytesPerPixel: 1,
            colorType: 0, to: url
        )
    }

    private static func writePNG(
        pixels: Data, width: Int, height: Int,
        inputBytesPerPixel inBpp: Int, outputBytesPerPixel outBpp: Int,
        colorType: UInt8, to url: URL
    ) throws {
        let targetURL = url.standardizedFileURL
        let stagingURL = targetURL.deletingLastPathComponent()
            .appendingPathComponent(".ben3-png-\(UUID().uuidString).tmp")
        guard FileManager.default.createFile(atPath: stagingURL.path, contents: nil) else {
            throw CodecError.couldNotWriteImage
        }
        do {
            let handle = try FileHandle(forWritingTo: stagingURL)
            defer { try? handle.close() }
            try handle.write(contentsOf: pngSignature)
            var ihdr = Data(capacity: 13)
            appendBE(UInt32(width), to: &ihdr)
            appendBE(UInt32(height), to: &ihdr)
            ihdr.append(8) // bit depth
            ihdr.append(colorType)
            ihdr.append(contentsOf: [0, 0, 0]) // compression, filter, interlace
            try writeChunk(handle: handle, type: "IHDR", payload: ihdr)
            let payload = try pixels.withUnsafeBytes { raw -> Data in
                guard let base = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                    throw CodecError.invalidDimensions
                }
                return try encodeZlibImage(
                    pixels: base, width: width, height: height,
                    inputBytesPerPixel: inBpp, outputBytesPerPixel: outBpp
                )
            }
            try writeChunk(handle: handle, type: "IDAT", payload: payload)
            try writeChunk(handle: handle, type: "IEND", payload: Data())
            try handle.close()
        } catch {
            try? FileManager.default.removeItem(at: stagingURL)
            throw error
        }
        guard rename(stagingURL.path, targetURL.path) == 0 else {
            try? FileManager.default.removeItem(at: stagingURL)
            throw CodecError.couldNotWriteImage
        }
    }

    // MARK: - Zlib stream encoding

    /// Encodes filtered scanlines for `width` x `height` pixels into a
    /// complete RFC 1950 zlib stream (header + raw deflate + Adler-32).
    /// Input rows are `inputBytesPerPixel` bytes/pixel; output rows are
    /// `outputBytesPerPixel` bytes/pixel (alpha dropped when output < input).
    static func encodeZlibImage(
        pixels: UnsafePointer<UInt8>, width: Int, height: Int,
        inputBytesPerPixel inBpp: Int, outputBytesPerPixel outBpp: Int,
        level: Int32 = defaultLevel
    ) throws -> Data {
        guard width > 0, height > 0, inBpp > 0, outBpp > 0, outBpp <= inBpp else {
            throw CodecError.invalidDimensions
        }
        // RFC 1950 header: CMF 0x78 (deflate, 32K window), FLG chosen so
        // (CMF * 256 + FLG) % 31 == 0. Level 1 uses 0x01; levels 2-5 use 0x5E.
        let header: [UInt8] = level == 1 ? [0x78, 0x01] : [0x78, 0x5E]
        let rowStride = 1 + width * outBpp
        let rawSize = rowStride * height

        if rawSize < stripeThreshold {
            let (compressed, adler) = try deflateStripe(
                pixels: pixels, width: width, yStart: 0, yEnd: height,
                inBpp: inBpp, outBpp: outBpp, level: level
            )
            var out = Data(capacity: 2 + compressed.count + 2 + 4)
            out.append(contentsOf: header)
            out.append(compressed)
            out.append(contentsOf: [0x03, 0x00]) // BFINAL=1 empty stored block
            appendBE(adler, to: &out)
            return out
        }

        let stripeCount = min(
            maxStripes,
            min(ProcessInfo.processInfo.activeProcessorCount, max(1, height / 64))
        )
        guard stripeCount > 1 else {
            let (compressed, adler) = try deflateStripe(
                pixels: pixels, width: width, yStart: 0, yEnd: height,
                inBpp: inBpp, outBpp: outBpp, level: level
            )
            var out = Data(capacity: 2 + compressed.count + 2 + 4)
            out.append(contentsOf: header)
            out.append(compressed)
            out.append(contentsOf: [0x03, 0x00]) // BFINAL=1 empty stored block
            appendBE(adler, to: &out)
            return out
        }

        struct StripeResult {
            var ok = false
            var data = Data()
            var adler: UInt32 = 0
            var rawBytes = 0
        }
        var results = [StripeResult](repeating: StripeResult(), count: stripeCount)
        let rowsPerStripe = height / stripeCount
        results.withUnsafeMutableBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            DispatchQueue.concurrentPerform(iterations: stripeCount) { idx in
                let yStart = idx * rowsPerStripe
                let yEnd = (idx + 1 < stripeCount) ? (idx + 1) * rowsPerStripe : height
                do {
                    let (data, adler) = try deflateStripe(
                        pixels: pixels, width: width, yStart: yStart, yEnd: yEnd,
                        inBpp: inBpp, outBpp: outBpp, level: level
                    )
                    base[idx] = StripeResult(
                        ok: true, data: data, adler: adler,
                        rawBytes: (yEnd - yStart) * rowStride
                    )
                } catch {
                    base[idx] = StripeResult()
                }
            }
        }
        var totalCompressed = 0
        for idx in 0..<stripeCount {
            guard results[idx].ok else { throw CodecError.compressionFailed }
            totalCompressed += results[idx].data.count
        }
        var combinedAdler = results[0].adler
        for idx in 1..<stripeCount {
            combinedAdler = UInt32(truncatingIfNeeded: zlib.adler32_combine(
                UInt(combinedAdler), UInt(results[idx].adler), Int(results[idx].rawBytes)
            ))
        }
        var out = Data(capacity: 2 + totalCompressed + 2 + 4)
        out.append(contentsOf: header)
        for idx in 0..<stripeCount {
            out.append(results[idx].data)
        }
        out.append(contentsOf: [0x03, 0x00]) // BFINAL=1 empty stored block
        appendBE(combinedAdler, to: &out)
        return out
    }

    /// Filters rows `[yStart, yEnd)` in 64-row blocks and deflates them as
    /// one raw-deflate stripe, streaming output into a growing `Data`
    /// through a 64 KiB chunk buffer. Per-worker scratch is therefore
    /// ~1 MiB (64 rows) + 64 KiB regardless of stripe size, instead of a
    /// full-stripe `deflateBound` allocation. Non-final stripes end with
    /// `Z_SYNC_FLUSH` so the stream stays byte-aligned for concatenation;
    /// the Adler-32 is accumulated incrementally across row blocks.
    private static func deflateStripe(
        pixels: UnsafePointer<UInt8>, width: Int, yStart: Int, yEnd: Int,
        inBpp: Int, outBpp: Int, level: Int32
    ) throws -> (Data, UInt32) {
        let rowStride = 1 + width * outBpp
        let totalRows = yEnd - yStart
        guard totalRows > 0 else { throw CodecError.compressionFailed }
        // 64 rows ≈ 1 MiB of filtered scratch at 12 MP (16 KiB/row).
        let rowsPerBlock = min(64, totalRows)
        let filteredSize = rowsPerBlock * rowStride
        guard let filtered = malloc(filteredSize) else {
            throw CodecError.compressionFailed
        }
        defer { free(filtered) }
        let filteredPtr = filtered.assumingMemoryBound(to: UInt8.self)

        let outputCapacity = 64 * 1024
        guard let outBuf = malloc(outputCapacity) else {
            throw CodecError.compressionFailed
        }
        defer { free(outBuf) }
        let outBase = outBuf.assumingMemoryBound(to: UInt8.self)

        var strm = z_stream()
        strm.zalloc = nil
        strm.zfree = nil
        strm.opaque = nil
        let initResult = deflateInit2_(
            &strm, level, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY,
            zlibVersion(), Int32(MemoryLayout<z_stream>.size)
        )
        guard initResult == Z_OK else { throw CodecError.compressionFailed }
        defer { deflateEnd(&strm) }

        var out = Data()
        var outUsed = 0
        func flushOutputBuffer() {
            out.append(outBase, count: outUsed)
            outUsed = 0
        }
        var adler: UInt32 = 1
        var y = yStart
        while y < yEnd {
            let blockEnd = min(y + rowsPerBlock, yEnd)
            let blockSize = (blockEnd - y) * rowStride
            filterRows(
                pixels: pixels, dst: filteredPtr, width: width,
                yStart: y, yEnd: blockEnd,
                inBpp: inBpp, outBpp: outBpp, rowStride: rowStride
            )
            adler = UInt32(truncatingIfNeeded: zlib.adler32_z(
                UInt(adler), UnsafeRawPointer(filteredPtr).assumingMemoryBound(to: Bytef.self), blockSize
            ))
            // Feed the block with Z_NO_FLUSH, chunking output into the
            // 64 KiB buffer (appended to `out` as it fills).
            strm.next_in = filteredPtr
            strm.avail_in = UInt32(blockSize)
            while strm.avail_in > 0 {
                let beforeIn = strm.avail_in
                strm.next_out = outBase.advanced(by: outUsed)
                strm.avail_out = UInt32(outputCapacity - outUsed)
                guard deflate(&strm, Z_NO_FLUSH) == Z_OK else {
                    throw CodecError.compressionFailed
                }
                let made = (outputCapacity - outUsed) - Int(strm.avail_out)
                outUsed += made
                if outUsed == outputCapacity { flushOutputBuffer() }
                guard strm.avail_in < beforeIn || made > 0 else {
                    throw CodecError.compressionFailed
                }
            }
            if blockEnd == yEnd {
                // Flush the pending block and emit the sync marker.
                // 8192-byte flush chunks: a large single flush call
                // emits the pending block but leaves the empty stored
                // block marker stranded in the bit buffer. Continue
                // until a call makes no progress.
                while true {
                    let avail = UInt32(min(8192, outputCapacity - outUsed))
                    strm.next_out = outBase.advanced(by: outUsed)
                    strm.avail_out = avail
                    let ret = deflate(&strm, Z_SYNC_FLUSH)
                    guard ret == Z_OK || ret == Z_BUF_ERROR else {
                        throw CodecError.compressionFailed
                    }
                    let made = Int(avail) - Int(strm.avail_out)
                    outUsed += made
                    if outUsed == outputCapacity { flushOutputBuffer() }
                    if made == 0 { break }
                }
            }
            y = blockEnd
        }
        if outUsed > 0 { flushOutputBuffer() }
        guard strm.avail_in == 0, !out.isEmpty else {
            throw CodecError.compressionFailed
        }
        return (out, adler)
    }

    /// PNG Sub filter (byte 1): first pixel verbatim, every later byte is
    /// the wrapping difference from the byte `outBpp` positions earlier.
    /// When input is RGBA but output is RGB, differences are taken between
    /// the previous pixel's RGB channels (alpha dropped).
    private static func filterRows(
        pixels: UnsafePointer<UInt8>, dst: UnsafeMutablePointer<UInt8>,
        width: Int, yStart: Int, yEnd: Int,
        inBpp: Int, outBpp: Int, rowStride: Int
    ) {
        let rowStrideIn = width * inBpp
        for y in yStart..<yEnd {
            let dRow = dst.advanced(by: (y - yStart) * rowStride)
            dRow[0] = 1
            let out = dRow.advanced(by: 1)
            let sRow = pixels.advanced(by: y * rowStrideIn)
            if inBpp == outBpp {
                for c in 0..<outBpp { out[c] = sRow[c] }
                var i = outBpp
                let end = width * outBpp
                while i < end {
                    out[i] = sRow[i] &- sRow[i - outBpp]
                    i += 1
                }
            } else {
                // RGBA8 -> RGB8.
                out[0] = sRow[0]
                out[1] = sRow[1]
                out[2] = sRow[2]
                var x = 1
                while x < width {
                    let si = x * 4, pi = (x - 1) * 4, di = x * 3
                    out[di] = sRow[si] &- sRow[pi]
                    out[di + 1] = sRow[si + 1] &- sRow[pi + 1]
                    out[di + 2] = sRow[si + 2] &- sRow[pi + 2]
                    x += 1
                }
            }
        }
    }

    // MARK: - Chunk helpers

    static let pngSignature: [UInt8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]

    static func writeChunk(handle: FileHandle, type: String, payload: Data) throws {
        let typeBytes = Array(type.utf8)
        guard typeBytes.count == 4 else { throw CodecError.couldNotWriteImage }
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
            throw CodecError.couldNotWriteImage
        }
    }

    static func appendBE(_ value: UInt32, to data: inout Data) {
        var be = value.bigEndian
        withUnsafeBytes(of: &be) { data.append(contentsOf: $0) }
    }
    static func appendBE(_ value: UInt16, to data: inout Data) {
        var be = value.bigEndian
        withUnsafeBytes(of: &be) { data.append(contentsOf: $0) }
    }
}
