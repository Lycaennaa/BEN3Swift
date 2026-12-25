import Accelerate
import CryptoKit
import Foundation


/// Single-pass streaming binary writer for `BEN3PACK` v1 files.
/// Writes 64-byte aligned tensor payloads, hashes `[112..<EOF]` incrementally, and backfills the fixed header.
struct BEN3PackWriter {
    private let handle: FileHandle
    private var hasher = SHA256()
    private var currentOffset: Int64 = 0
    private var entries: [BEN3PackFile.TensorEntry] = []

    init(handle: FileHandle) {
        self.handle = handle
    }

    mutating func writeHeaderPlaceholder() throws {
        let zeros = Data(count: BEN3PackFile.headerByteCount)
        try handle.write(contentsOf: zeros)
        currentOffset = Int64(BEN3PackFile.headerByteCount)
    }

    private mutating func appendPayload(_ raw: UnsafeRawBufferPointer) throws {
        guard !raw.isEmpty, let base = raw.baseAddress else { return }
        let data = Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: base), count: raw.count, deallocator: .none)
        try handle.write(contentsOf: data)
        hasher.update(bufferPointer: raw)
        currentOffset += Int64(raw.count)
    }

    private mutating func alignPayload(to alignment: Int) throws {
        let rem = Int(currentOffset % Int64(alignment))
        if rem != 0 {
            let pad = Data(count: alignment - rem)
            try pad.withUnsafeBytes { try appendPayload($0) }
        }
    }

    mutating func writeTensor(
        name: String,
        encoding: BEN3PackFile.TensorEncoding,
        layout: BEN3PackFile.TensorLayout,
        shape: [Int],
        data: UnsafeRawBufferPointer,
        scales: UnsafeRawBufferPointer?
    ) throws {
        let elemCount = try MetalRuntime.validatedElementCount(shape: shape)

        var scaleOffset = 0
        var scaleLength = 0
        if let scales, !scales.isEmpty {
            try alignPayload(to: BEN3PackFile.tensorAlignment)
            scaleOffset = Int(currentOffset)
            scaleLength = scales.count
            try appendPayload(scales)
        }

        try alignPayload(to: BEN3PackFile.tensorAlignment)
        let dataOffset = Int(currentOffset)
        let dataLength = data.count
        try appendPayload(data)

        entries.append(BEN3PackFile.TensorEntry(
            name: name,
            encoding: encoding,
            layout: layout,
            shape: shape,
            elementCount: elemCount,
            dataOffset: dataOffset,
            dataByteLength: dataLength,
            scaleOffset: scaleOffset,
            scaleByteLength: scaleLength
        ))
    }

    mutating func finalize(
        format: BEN3PackFormat,
        sourceSHA256Hex: String?
    ) throws -> (totalBytes: Int64, contentSHA256Hex: String, tensorCount: Int) {
        try alignPayload(to: 8)
        let tocOffset = UInt64(currentOffset)
        var tocData = Data()
        tocData.reserveCapacity(entries.count * 64)

        for entry in entries {
            let nameUTF8 = Data(entry.name.utf8)
            guard nameUTF8.count <= Int(UInt16.max), entry.shape.count <= 8 else {
                throw BEN3PackFile.PackError.packFailed("Tensor metadata out of range: \(entry.name)")
            }
            BEN3PackFile.appendLE16(UInt16(nameUTF8.count), to: &tocData)
            tocData.append(nameUTF8)
            tocData.append(entry.encoding.rawValue)
            tocData.append(entry.layout.rawValue)
            tocData.append(UInt8(entry.shape.count))
            tocData.append(0)
            for dim in entry.shape {
                BEN3PackFile.appendLE32(UInt32(dim), to: &tocData)
            }
            BEN3PackFile.appendLE64(UInt64(entry.dataOffset), to: &tocData)
            BEN3PackFile.appendLE64(UInt64(entry.dataByteLength), to: &tocData)
            BEN3PackFile.appendLE64(UInt64(entry.scaleOffset), to: &tocData)
            BEN3PackFile.appendLE64(UInt64(entry.scaleByteLength), to: &tocData)
        }

        try tocData.withUnsafeBytes { try appendPayload($0) }
        let tocByteLength = UInt64(tocData.count)
        let totalFileBytes = currentOffset

        let contentDigest = hasher.finalize()
        let contentDigestBytes = Array(contentDigest)
        let contentDigestHex = contentDigestBytes.map { String(format: "%02x", $0) }.joined()

        var sourceDigestBytes = [UInt8](repeating: 0, count: 32)
        if let hex = sourceSHA256Hex, hex.count == 64 {
            var idx = hex.startIndex
            for i in 0..<32 {
                let next = hex.index(idx, offsetBy: 2)
                if let b = UInt8(hex[idx..<next], radix: 16) {
                    sourceDigestBytes[i] = b
                }
                idx = next
            }
        }

        var header = Data()
        header.reserveCapacity(BEN3PackFile.headerByteCount)
        header.append(contentsOf: BEN3PackFile.magicBytes)
        BEN3PackFile.appendLE32(BEN3PackFile.formatVersion, to: &header)
        BEN3PackFile.appendLE32(format.formatCode, to: &header)
        BEN3PackFile.appendLE32(UInt32(entries.count), to: &header)
        BEN3PackFile.appendLE32(0, to: &header)
        BEN3PackFile.appendLE64(tocOffset, to: &header)
        BEN3PackFile.appendLE64(tocByteLength, to: &header)
        header.append(contentsOf: contentDigestBytes)
        header.append(contentsOf: sourceDigestBytes)
        BEN3PackFile.appendLE64(UInt64(totalFileBytes), to: &header)
        precondition(header.count == BEN3PackFile.headerByteCount)

        try handle.seek(toOffset: 0)
        try handle.write(contentsOf: header)
        try handle.synchronize()
        try handle.close()

        return (totalFileBytes, contentDigestHex, entries.count)
    }
}

// MARK: - Quantization, Precision Conversion & Layout Primitives

extension BEN3PackFile {
    static func quantizePerChannelInt8(
        source: UnsafePointer<Float>,
        outerCount: Int,
        innerCount: Int,
        dstInt8: UnsafeMutablePointer<Int8>,
        dstScales: UnsafeMutablePointer<Float>
    ) {
        let gSize = int8GroupSize
        let groupsPerRow = int8GroupsPerRow(innerCount: innerCount)
        let work = { (o: Int) in
            let row = source.advanced(by: o * innerCount)
            let qRow = dstInt8.advanced(by: o * innerCount)
            let sRow = dstScales.advanced(by: o * groupsPerRow)
            for g in 0..<groupsPerRow {
                let start = g * gSize
                let count = min(gSize, innerCount - start)
                let blk = row.advanced(by: start)
                let qBlk = qRow.advanced(by: start)
                var maxAbs: Float = 0
                vDSP_maxmgv(blk, 1, &maxAbs, vDSP_Length(count))
                if maxAbs > 0 {
                    let scale = maxAbs / 127.0
                    let invScale = 127.0 / maxAbs
                    sRow[g] = scale
                    // Vectorized: vDSP_vsmul scales, then SIMD rounds
                    // with round-to-nearest-even (lrintf semantics) and
                    // clamps to [-127, 127]. The scalar path is kept
                    // for the tail (count % 8) so group sizes < 8 or
                    // non-multiples of 8 stay exact.
                    var tmp = [Float](repeating: 0, count: 8)
                    var invScaleMutable = invScale
                    var i = 0
                    while i + 8 <= count {
                        vDSP_vsmul(blk.advanced(by: i), 1, &invScaleMutable, &tmp, 1, 8)
                        var vec = SIMD8<Float>(tmp)
                        vec = vec.rounded(.toNearestOrEven)
                        var clamped = SIMD8<Float>(repeating: 0)
                        for k in 0..<8 {
                            clamped[k] = max(-127, min(127, vec[k]))
                        }
                        var bytes = [Int8](repeating: 0, count: 8)
                        for k in 0..<8 { bytes[k] = Int8(Int(clamped[k])) }
                        qBlk.advanced(by: i).update(from: bytes, count: 8)
                        i += 8
                    }
                    while i < count {
                        let v = lrintf(blk[i] * invScale)
                        qBlk[i] = Int8(max(-127, min(127, v)))
                        i += 1
                    }
                } else {
                    sRow[g] = 0
                    memset(qBlk, 0, count)
                }
            }
        }
        if outerCount * innerCount >= 65_536 && outerCount >= 8 {
            DispatchQueue.concurrentPerform(iterations: outerCount, execute: work)
        } else {
            for o in 0..<outerCount { work(o) }
        }
    }

    static func dequantizePerChannelInt8ToFloat16(
        srcInt8: UnsafePointer<Int8>,
        scales: UnsafePointer<Float>,
        outerCount: Int,
        innerCount: Int,
        dstFloat16: UnsafeMutablePointer<BEN3Half.Storage>
    ) {
        let gSize = int8GroupSize
        let groupsPerRow = int8GroupsPerRow(innerCount: innerCount)
        let work = { (o: Int) in
            let sRow = srcInt8.advanced(by: o * innerCount)
            let dRow = dstFloat16.advanced(by: o * innerCount)
            let scRow = scales.advanced(by: o * groupsPerRow)
            for g in 0..<groupsPerRow {
                let scale = scRow[g]
                let start = g * gSize
                let end = min(start + gSize, innerCount)
                // SIMD8 path: Int8 -> Int32 -> Float, scale, then
                // BEN3Half.encodedBits per lane. Float(Int8) is exact,
                // and the multiply is the same IEEE single-precision
                // operation as the scalar path.
                let vecEnd = start + ((end - start) & ~7)
                var i = start
                while i < vecEnd {
                    var lanes = SIMD8<Int32>()
                    for k in 0..<8 { lanes[k] = Int32(sRow[i + k]) }
                    var scaled = SIMD8<Float>(repeating: 0)
                    for k in 0..<8 { scaled[k] = Float(lanes[k]) * scale }
                    for k in 0..<8 {
                        dRow[i + k] = BEN3Half.encodedBits(of: scaled[k])
                    }
                    i += 8
                }
                while i < end {
                    dRow[i] = BEN3Half.encodedBits(of: Float(sRow[i]) * scale)
                    i &+= 1
                }
            }
        }
        if outerCount * innerCount >= 65_536 && outerCount >= 8 {
            DispatchQueue.concurrentPerform(iterations: outerCount, execute: work)
        } else {
            for o in 0..<outerCount { work(o) }
        }
    }

    static func dequantizePerChannelInt8ToFloat32(
        srcInt8: UnsafePointer<Int8>,
        scales: UnsafePointer<Float>,
        outerCount: Int,
        innerCount: Int,
        dstFloat32: UnsafeMutablePointer<Float>
    ) {
        let gSize = int8GroupSize
        let groupsPerRow = int8GroupsPerRow(innerCount: innerCount)
        let work = { (o: Int) in
            let sRow = srcInt8.advanced(by: o * innerCount)
            let dRow = dstFloat32.advanced(by: o * innerCount)
            let scRow = scales.advanced(by: o * groupsPerRow)
            for g in 0..<groupsPerRow {
                let scale = scRow[g]
                let start = g * gSize
                let end = min(start + gSize, innerCount)
                // vDSP_vflt8 converts Int8 -> Float exactly (values
                // in [-128, 127] are all representable), then vDSP_vsmul
                // applies the same single-precision multiply as the
                // scalar path. Tail (< 8 elements) uses the scalar loop.
                let vecEnd = start + ((end - start) & ~7)
                if vecEnd > start {
                    // vDSP_vflt8 expects `const char*` (Int8 layout is identical).
                    let srcRaw = UnsafeRawPointer(sRow.advanced(by: start))
                    let charPtr = srcRaw.assumingMemoryBound(to: Int8.self)
                        .withMemoryRebound(to: CChar.self, capacity: vecEnd - start) { $0 }
                    vDSP_vflt8(charPtr, 1, dRow.advanced(by: start), 1,
                               vDSP_Length(vecEnd - start))
                    var one = scale
                    vDSP_vsmul(dRow.advanced(by: start), 1, &one, dRow.advanced(by: start), 1,
                               vDSP_Length(vecEnd - start))
                }
                for i in vecEnd..<end {
                    dRow[i] = Float(sRow[i]) * scale
                }
            }
        }
        if outerCount * innerCount >= 65_536 && outerCount >= 8 {
            DispatchQueue.concurrentPerform(iterations: outerCount, execute: work)
        } else {
            for o in 0..<outerCount { work(o) }
        }
    }

    static func convertFloat16ToFloat32(
        source: UnsafeRawPointer,
        destination: UnsafeMutableRawPointer,
        count: Int
    ) throws {
        guard count > 0 else { return }
        let chunkWidth = 4096
        let fullRows = count / chunkWidth
        let remainder = count % chunkWidth

        if fullRows > 0 {
            var srcBuf = vImage_Buffer(
                data: UnsafeMutableRawPointer(mutating: source),
                height: vImagePixelCount(fullRows),
                width: vImagePixelCount(chunkWidth),
                rowBytes: chunkWidth * BEN3Half.byteCount
            )
            var dstBuf = vImage_Buffer(
                data: destination,
                height: vImagePixelCount(fullRows),
                width: vImagePixelCount(chunkWidth),
                rowBytes: chunkWidth * MemoryLayout<Float>.size
            )
            let err = vImageConvert_Planar16FtoPlanarF(&srcBuf, &dstBuf, vImage_Flags(kvImageNoFlags))
            guard err == kvImageNoError else { throw PackError.truncatedOrCorrupt("FP16->FP32 conversion failed") }
        }

        if remainder > 0 {
            let offsetElems = fullRows * chunkWidth
            var srcBuf = vImage_Buffer(
                data: UnsafeMutableRawPointer(mutating: source.advanced(by: offsetElems * BEN3Half.byteCount)),
                height: 1,
                width: vImagePixelCount(remainder),
                rowBytes: remainder * BEN3Half.byteCount
            )
            var dstBuf = vImage_Buffer(
                data: destination.advanced(by: offsetElems * MemoryLayout<Float>.size),
                height: 1,
                width: vImagePixelCount(remainder),
                rowBytes: remainder * MemoryLayout<Float>.size
            )
            let err = vImageConvert_Planar16FtoPlanarF(&srcBuf, &dstBuf, vImage_Flags(kvImageNoFlags))
            guard err == kvImageNoError else { throw PackError.truncatedOrCorrupt("FP16->FP32 conversion failed") }
        }
    }

    static func transposeOIHWToOHWIFloat32(
        source: UnsafePointer<Float>,
        destination: UnsafeMutablePointer<Float>,
        cout: Int,
        cin: Int,
        kernelArea k2: Int
    ) {
        let perOut = cin * k2
        DispatchQueue.concurrentPerform(iterations: cout) { co in
            let srcOut = source.advanced(by: co * perOut)
            let dstOut = destination.advanced(by: co * perOut)
            for p in 0..<k2 {
                let dstRow = dstOut.advanced(by: p * cin)
                for ci in 0..<cin {
                    dstRow[ci] = srcOut[ci * k2 + p]
                }
            }
        }
    }
}
