import Foundation

/// Pure-Swift streaming GIF89a encoder supporting both lossless 256-level grayscale masks
/// (fixed identity Global Color Table) and color/transparent cutouts (per-frame 256-entry
/// Local Color Table). Each frame is LZW-compressed and flushed directly to disk during
/// `addFrame`, keeping memory strictly O(1) (~128 KB) regardless of frame count.
public final class MaskGIFWriter {
    public enum WriterError: Error, CustomStringConvertible {
        case invalidMaskDimensions
        case couldNotCreateDestination
        case couldNotWriteImage
        case noFrames

        public var description: String {
            switch self {
            case .invalidMaskDimensions:
                return "Mask values do not match the requested image dimensions."
            case .couldNotCreateDestination:
                return "Could not create the GIF output file."
            case .couldNotWriteImage:
                return "Could not finish writing the GIF output."
            case .noFrames:
                return "Cannot write an animated mask without any frames."
            }
        }
    }

    private static let tableSize = 8192
    private static let tableMask = tableSize - 1
    private static let clearCode = 256
    private static let eoiCode = 257
    private static let firstFreeCode = 258
    private static let maxCodeCount = 4096
    private static let flushThresholdBytes = 65536

    private let destinationURL: URL
    private let tempURL: URL
    private var fileHandle: FileHandle?
    private var canvasDimensions: (width: Int, height: Int)?
    private var frameCount = 0
    private var finalized = false

    // Reusable O(1)-clear LZW open-addressing hash table (~64 KB) and output staging buffer.
    private var hashKeys = [UInt32](repeating: 0, count: tableSize)
    private var hashCodes = [UInt16](repeating: 0, count: tableSize)
    private var hashGens = [UInt16](repeating: 0, count: tableSize)
    private var currentGen: UInt16 = 0
    private var writeBuffer: [UInt8] = []

    public init(url: URL, expectedFrameCount: Int) throws {
        _ = expectedFrameCount
        let targetURL = url.standardizedFileURL
        guard targetURL.isFileURL else {
            throw WriterError.couldNotCreateDestination
        }
        let parentDir = targetURL.deletingLastPathComponent()
        let stagingURL = parentDir.appendingPathComponent(".ben3-gif-\(UUID().uuidString).tmp")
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
        self.writeBuffer.reserveCapacity(Self.flushThresholdBytes + 1024)
    }

    deinit {
        if let handle = fileHandle {
            try? handle.close()
        }
        if !finalized {
            try? FileManager.default.removeItem(at: tempURL)
        }
    }

    public func addFrame(maskBytes: Data, size: Int, duration: Double) throws {
        try addFrame(maskBytes: maskBytes, width: size, height: size, duration: duration)
    }

    public func addFrame(maskBytes: Data, width: Int, height: Int, duration: Double) throws {
        try addIndexedFrame(
            indices: maskBytes,
            localPaletteRGB: nil,
            transparentIndex: nil,
            width: width,
            height: height,
            duration: duration
        )
    }

    /// Writes a paletted color frame (with optional 1-bit transparency index) using a 768-byte
    /// 256-entry RGB Local Color Table.
    func addIndexedFrame(
        indices: Data,
        localPaletteRGB: [UInt8]?,
        transparentIndex: UInt8?,
        width: Int,
        height: Int,
        duration: Double
    ) throws {
        guard !finalized, fileHandle != nil else {
            throw WriterError.couldNotWriteImage
        }
        let (pixelCount, overflow) = width.multipliedReportingOverflow(by: height)
        guard !overflow, width > 0, height > 0,
              width <= Int(UInt16.max), height <= Int(UInt16.max),
              indices.count == pixelCount else {
            throw WriterError.invalidMaskDimensions
        }
        if let palette = localPaletteRGB {
            guard palette.count == 256 * 3 else {
                throw WriterError.invalidMaskDimensions
            }
        }
        if let expected = canvasDimensions {
            guard width == expected.width && height == expected.height else {
                throw WriterError.invalidMaskDimensions
            }
        } else {
            canvasDimensions = (width, height)
            writeHeader(width: UInt16(width), height: UInt16(height), includeGrayscaleGCT: localPaletteRGB == nil)
        }

        let frameDelay = min(max(duration, 0.02), 10.0)
        let delayCentiseconds = UInt16(clamping: Int((frameDelay * 100.0).rounded()))
        let w16 = UInt16(width)
        let h16 = UInt16(height)

        // Graphic Control Extension (8 bytes):
        // Transparent frames use disposal = 2 (restore to background) so cleared pixels don't smear.
        let gcePacked: UInt8 = (transparentIndex != nil) ? 0x09 : 0x04
        writeBuffer.append(contentsOf: [
            0x21, 0xF9, 0x04, gcePacked,
            UInt8(delayCentiseconds & 0xFF),
            UInt8(delayCentiseconds >> 8),
            transparentIndex ?? 0x00, 0x00
        ])
        // Image Descriptor (10 bytes): packed 0x87 = 256-entry Local Color Table, 0x00 = use GCT.
        let imgPacked: UInt8 = (localPaletteRGB != nil) ? 0x87 : 0x00
        writeBuffer.append(contentsOf: [
            0x2C,
            0x00, 0x00, 0x00, 0x00,
            UInt8(w16 & 0xFF), UInt8(w16 >> 8),
            UInt8(h16 & 0xFF), UInt8(h16 >> 8),
            imgPacked
        ])
        if let palette = localPaletteRGB {
            writeBuffer.append(contentsOf: palette)
        }
        // LZW minimum code size = 8 bits for 256 palette indices.
        writeBuffer.append(0x08)

        try encodeLZW(maskBytes: indices)
        writeBuffer.append(0x00) // Image data sub-block terminator.
        try flushWriteBuffer()
        frameCount += 1
    }

    public func finish() throws {
        guard frameCount > 0 else {
            throw WriterError.noFrames
        }
        guard !finalized else {
            return
        }
        guard let handle = fileHandle else {
            throw WriterError.couldNotWriteImage
        }
        writeBuffer.append(0x3B) // GIF trailer.
        try flushWriteBuffer()
        do {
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

    private func writeHeader(width: UInt16, height: UInt16, includeGrayscaleGCT: Bool) {
        // GIF89a header (6 bytes) + Logical Screen Descriptor (7 bytes):
        // packed 0xF7 = 256-entry GCT present; 0x70 = no GCT (frames carry Local Color Tables).
        let lsdPacked: UInt8 = includeGrayscaleGCT ? 0xF7 : 0x70
        writeBuffer.append(contentsOf: [
            0x47, 0x49, 0x46, 0x38, 0x39, 0x61,
            UInt8(width & 0xFF), UInt8(width >> 8),
            UInt8(height & 0xFF), UInt8(height >> 8),
            lsdPacked, 0x00, 0x00
        ])
        if includeGrayscaleGCT {
            // 256-entry identity grayscale Global Color Table (768 bytes).
            for value in 0..<256 {
                let byte = UInt8(value)
                writeBuffer.append(byte)
                writeBuffer.append(byte)
                writeBuffer.append(byte)
            }
        }
        // NETSCAPE2.0 Application Extension (19 bytes) for infinite loop (loopCount = 0).
        writeBuffer.append(contentsOf: [
            0x21, 0xFF, 0x0B,
            0x4E, 0x45, 0x54, 0x53, 0x43, 0x41, 0x50, 0x45, 0x32, 0x2E, 0x30,
            0x03, 0x01, 0x00, 0x00, 0x00
        ])
    }

    private func flushWriteBuffer() throws {
        guard !writeBuffer.isEmpty else { return }
        guard let handle = fileHandle else {
            throw WriterError.couldNotWriteImage
        }
        do {
            try writeBuffer.withUnsafeBufferPointer { ptr in
                guard let base = ptr.baseAddress else { return }
                let chunk = Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: base), count: ptr.count, deallocator: .none)
                try handle.write(contentsOf: chunk)
            }
        } catch {
            throw WriterError.couldNotWriteImage
        }
        writeBuffer.removeAll(keepingCapacity: true)
    }

    private func encodeLZW(maskBytes: Data) throws {
        // Bit-exact rewrite of the previous encoder: a UInt64
        // accumulator replaces the UInt32 one, and the sub-block is a
        // malloc'd buffer written through a raw pointer instead of a
        // Swift Array, avoiding repeated bridging copies.
        var bitAcc: UInt64 = 0
        var bitCount = 0
        var nextCode = Self.firstFreeCode
        var codeSize = 9
        var codeLimit = 512

        guard let subBlock = malloc(256) else {
            throw WriterError.couldNotWriteImage
        }
        defer { free(subBlock) }
        let subPtr = subBlock.assumingMemoryBound(to: UInt8.self)
        var subCount = 0

        func flushSubBlock() throws {
            guard subCount > 0 else { return }
            subPtr[0] = UInt8(subCount)
            writeBuffer.append(contentsOf: UnsafeBufferPointer(start: subPtr, count: subCount + 1))
            subCount = 0
            if writeBuffer.count >= Self.flushThresholdBytes {
                try flushWriteBuffer()
            }
        }

        func emit(_ code: Int, bits: Int) throws {
            bitAcc |= UInt64(code) << bitCount
            bitCount += bits
            while bitCount >= 8 {
                subCount += 1
                subPtr[subCount] = UInt8(bitAcc & 0xFF)
                bitAcc >>= 8
                bitCount -= 8
                if subCount == 255 {
                    try flushSubBlock()
                }
            }
        }

        try maskBytes.withUnsafeBytes { rawPixels in
            guard let pixels = rawPixels.baseAddress?.assumingMemoryBound(to: UInt8.self),
                  rawPixels.count > 0 else {
                return
            }
            let pixelCount = rawPixels.count

            try hashKeys.withUnsafeMutableBufferPointer { keysBuf in
                try hashCodes.withUnsafeMutableBufferPointer { codesBuf in
                    try hashGens.withUnsafeMutableBufferPointer { gensBuf in
                        guard let keysPtr = keysBuf.baseAddress,
                              let codesPtr = codesBuf.baseAddress,
                              let gensPtr = gensBuf.baseAddress else {
                            return
                        }

                        var gen = currentGen
                        func resetTable() {
                            gen &+= 1
                            if gen == 0 {
                                memset(gensPtr, 0, Self.tableSize * MemoryLayout<UInt16>.size)
                                gen = 1
                            }
                            nextCode = Self.firstFreeCode
                            codeSize = 9
                            codeLimit = 512
                        }

                        resetTable()
                        try emit(Self.clearCode, bits: codeSize)

                        var prefix = Int(pixels[0])
                        for i in 1..<pixelCount {
                            let k = Int(pixels[i])
                            let key = UInt32((prefix << 8) | k)
                            var slot = Int((key &* 2654435761) >> 19)
                            var matched = false
                            while gensPtr[slot] == gen {
                                if keysPtr[slot] == key {
                                    prefix = Int(codesPtr[slot])
                                    matched = true
                                    break
                                }
                                slot = (slot &+ 1) & Self.tableMask
                            }
                            if !matched {
                                try emit(prefix, bits: codeSize)
                                if nextCode < Self.maxCodeCount {
                                    if nextCode == codeLimit && codeSize < 12 {
                                        codeSize += 1
                                        codeLimit = 1 << codeSize
                                    }
                                    gensPtr[slot] = gen
                                    keysPtr[slot] = key
                                    codesPtr[slot] = UInt16(nextCode)
                                    nextCode += 1
                                } else {
                                    try emit(Self.clearCode, bits: codeSize)
                                    resetTable()
                                }
                                prefix = k
                            }
                        }

                        try emit(prefix, bits: codeSize)
                        if nextCode == codeLimit && codeSize < 12 {
                            codeSize += 1
                        }
                        try emit(Self.eoiCode, bits: codeSize)
                        if bitCount > 0 {
                            subCount += 1
                            subPtr[subCount] = UInt8(bitAcc & 0xFF)
                            bitAcc = 0
                            bitCount = 0
                        }
                        try flushSubBlock()
                        currentGen = gen
                    }
                }
            }
        }
    }
}
