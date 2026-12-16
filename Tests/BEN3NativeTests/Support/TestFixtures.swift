import Compression
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import BEN3Kit

class BEN3TestCase: XCTestCase {
    var tempDir: URL!

    override func setUpWithError() throws {
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ben3-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempDir {
            try? FileManager.default.removeItem(at: tempDir)
        }
    }
}

enum TestArchiveFixtures {
    struct ZipEntrySpec {
        let name: String
        let method: UInt16
        let compressed: Data
        let uncompressedSize: Int
        let crc32: UInt32

        init(
            name: String,
            method: UInt16 = 0,
            compressed: Data,
            uncompressedSize: Int? = nil,
            crc32: UInt32? = nil
        ) {
            self.name = name
            self.method = method
            self.compressed = compressed
            self.uncompressedSize = uncompressedSize ?? compressed.count
            self.crc32 = crc32 ?? ZipArchive.crc32(of: compressed)
        }
    }

    static func rawDeflate(_ data: Data) throws -> Data {
        var out = Data(count: max(data.count + 64, 128))
        let written = data.withUnsafeBytes { src in
            out.withUnsafeMutableBytes { dst in
                compression_encode_buffer(
                    dst.baseAddress!.assumingMemoryBound(to: UInt8.self),
                    dst.count,
                    src.baseAddress!.assumingMemoryBound(to: UInt8.self),
                    data.count,
                    nil,
                    COMPRESSION_ZLIB
                )
            }
        }
        XCTAssertGreaterThan(written, 0)
        return out.prefix(written)
    }

    static func writeSyntheticZip(to url: URL, entries: [ZipEntrySpec]) throws {
        var file = Data()
        var centralDir = Data()

        func appendU16(_ v: UInt16, to d: inout Data) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { d.append(contentsOf: $0) }
        }
        func appendU32(_ v: UInt32, to d: inout Data) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { d.append(contentsOf: $0) }
        }

        for entry in entries {
            let nameData = Data(entry.name.utf8)
            let localOffset = UInt32(file.count)
            appendU32(0x04034b50, to: &file)
            appendU16(20, to: &file)
            appendU16(0, to: &file)
            appendU16(entry.method, to: &file)
            appendU16(0, to: &file); appendU16(0, to: &file)
            appendU32(entry.crc32, to: &file)
            appendU32(UInt32(entry.compressed.count), to: &file)
            appendU32(UInt32(entry.uncompressedSize), to: &file)
            appendU16(UInt16(nameData.count), to: &file)
            appendU16(0, to: &file)
            file.append(nameData)
            file.append(entry.compressed)

            appendU32(0x02014b50, to: &centralDir)
            appendU16(20, to: &centralDir); appendU16(20, to: &centralDir)
            appendU16(0, to: &centralDir)
            appendU16(entry.method, to: &centralDir)
            appendU16(0, to: &centralDir); appendU16(0, to: &centralDir)
            appendU32(entry.crc32, to: &centralDir)
            appendU32(UInt32(entry.compressed.count), to: &centralDir)
            appendU32(UInt32(entry.uncompressedSize), to: &centralDir)
            appendU16(UInt16(nameData.count), to: &centralDir)
            appendU16(0, to: &centralDir); appendU16(0, to: &centralDir)
            appendU16(0, to: &centralDir); appendU16(0, to: &centralDir)
            appendU32(0, to: &centralDir)
            appendU32(localOffset, to: &centralDir)
            centralDir.append(nameData)
        }

        let cdOffset = UInt32(file.count)
        file.append(centralDir)
        appendU32(0x06054b50, to: &file)
        appendU16(0, to: &file); appendU16(0, to: &file)
        appendU16(UInt16(entries.count), to: &file)
        appendU16(UInt16(entries.count), to: &file)
        appendU32(UInt32(centralDir.count), to: &file)
        appendU32(cdOffset, to: &file)
        appendU16(0, to: &file)

        try file.write(to: url)
    }

    static func writeSyntheticZip64(
        to url: URL,
        name: String,
        payload: Data,
        localOffsetOverride: UInt64? = nil
    ) throws {
        var file = Data()
        var centralDir = Data()
        func appendU16(_ v: UInt16, to d: inout Data) {
            var le = v.littleEndian; withUnsafeBytes(of: &le) { d.append(contentsOf: $0) }
        }
        func appendU32(_ v: UInt32, to d: inout Data) {
            var le = v.littleEndian; withUnsafeBytes(of: &le) { d.append(contentsOf: $0) }
        }
        func appendU64(_ v: UInt64, to d: inout Data) {
            var le = v.littleEndian; withUnsafeBytes(of: &le) { d.append(contentsOf: $0) }
        }

        let nameData = Data(name.utf8)
        let localOffset = localOffsetOverride ?? UInt64(file.count)
        let crc = ZipArchive.crc32(of: payload)
        appendU32(0x04034b50, to: &file)
        appendU16(45, to: &file); appendU16(0, to: &file); appendU16(0, to: &file)
        appendU16(0, to: &file); appendU16(0, to: &file); appendU32(crc, to: &file)
        appendU32(UInt32(payload.count), to: &file); appendU32(UInt32(payload.count), to: &file)
        appendU16(UInt16(nameData.count), to: &file); appendU16(0, to: &file)
        file.append(nameData)
        file.append(payload)

        var zip64Extra = Data()
        appendU16(0x0001, to: &zip64Extra)
        appendU16(24, to: &zip64Extra)
        appendU64(UInt64(payload.count), to: &zip64Extra)
        appendU64(UInt64(payload.count), to: &zip64Extra)
        appendU64(localOffset, to: &zip64Extra)

        appendU32(0x02014b50, to: &centralDir)
        appendU16(45, to: &centralDir); appendU16(45, to: &centralDir)
        appendU16(0, to: &centralDir); appendU16(0, to: &centralDir)
        appendU16(0, to: &centralDir); appendU16(0, to: &centralDir); appendU32(crc, to: &centralDir)
        appendU32(0xFFFF_FFFF, to: &centralDir)
        appendU32(0xFFFF_FFFF, to: &centralDir)
        appendU16(UInt16(nameData.count), to: &centralDir)
        appendU16(UInt16(zip64Extra.count), to: &centralDir)
        appendU16(0, to: &centralDir); appendU16(0, to: &centralDir); appendU16(0, to: &centralDir)
        appendU32(0, to: &centralDir)
        appendU32(0xFFFF_FFFF, to: &centralDir)
        centralDir.append(nameData)
        centralDir.append(zip64Extra)

        let cdOffset = UInt64(file.count)
        file.append(centralDir)

        let zip64EOCDOffset = UInt64(file.count)
        appendU32(0x06064b50, to: &file)
        appendU64(44, to: &file)
        appendU16(45, to: &file); appendU16(45, to: &file)
        appendU32(0, to: &file); appendU32(0, to: &file)
        appendU64(1, to: &file); appendU64(1, to: &file)
        appendU64(UInt64(centralDir.count), to: &file)
        appendU64(cdOffset, to: &file)

        appendU32(0x07064b50, to: &file)
        appendU32(0, to: &file)
        appendU64(zip64EOCDOffset, to: &file)
        appendU32(1, to: &file)

        appendU32(0x06054b50, to: &file)
        appendU16(0, to: &file); appendU16(0, to: &file)
        appendU16(0xFFFF, to: &file); appendU16(0xFFFF, to: &file)
        appendU32(0xFFFF_FFFF, to: &file); appendU32(0xFFFF_FFFF, to: &file)
        appendU16(0, to: &file)

        try file.write(to: url)
    }

    static func encodePickleStateDict(
        descriptors: [(name: String, key: String, shape: [Int], storageCount: Int)]
    ) -> Data {
        var pkl = Data([0x80, 0x02, 0x7d, 0x28]) // PROTO 2, EMPTY_DICT, MARK
        func appendBinUnicode(_ s: String) {
            let utf8 = Data(s.utf8)
            pkl.append(0x58)
            var len = UInt32(utf8.count).littleEndian
            withUnsafeBytes(of: &len) { pkl.append(contentsOf: $0) }
            pkl.append(utf8)
        }
        func appendGlobal(_ mod: String, _ name: String) {
            pkl.append(0x63)
            pkl.append(Data("\(mod)\n\(name)\n".utf8))
        }
        func appendInt(_ v: Int) {
            if v >= 0 && v <= 255 {
                pkl.append(contentsOf: [0x4b, UInt8(v)])
            } else if v >= Int(Int32.min) && v <= Int(Int32.max) {
                pkl.append(0x4a)
                var le = Int32(v).littleEndian
                withUnsafeBytes(of: &le) { pkl.append(contentsOf: $0) }
            } else {
                pkl.append(0x8a) // LONG1
                pkl.append(8)
                var le = Int64(v).littleEndian
                withUnsafeBytes(of: &le) { pkl.append(contentsOf: $0) }
            }
        }
        func appendTuple(_ ints: [Int]) {
            pkl.append(0x28)
            for d in ints { appendInt(d) }
            pkl.append(0x74)
        }

        for desc in descriptors {
            var strides = [Int](repeating: 1, count: desc.shape.count)
            if desc.shape.count > 1 {
                for d in stride(from: desc.shape.count - 2, through: 0, by: -1) {
                    let (next, overflow) = strides[d + 1].multipliedReportingOverflow(by: desc.shape[d + 1])
                    strides[d] = overflow ? 1 : next
                }
            }
            appendBinUnicode(desc.name)
            appendGlobal("torch._utils", "_rebuild_tensor_v2")
            pkl.append(0x28)
            pkl.append(0x28)
            appendBinUnicode("storage")
            appendGlobal("torch", "FloatStorage")
            appendBinUnicode(desc.key)
            appendBinUnicode("cpu")
            appendInt(desc.storageCount)
            pkl.append(0x74)
            pkl.append(0x51)
            appendInt(0)
            appendTuple(desc.shape)
            appendTuple(strides)
            pkl.append(0x89)
            pkl.append(0x7d)
            pkl.append(0x74)
            pkl.append(0x52)
        }
        pkl.append(0x75) // SETITEMS
        pkl.append(0x2e) // STOP
        return pkl
    }

    static func buildSyntheticCheckpointData(
        in directory: URL,
        specs: [(name: String, shape: [Int], values: [Float])]
    ) throws -> Data {
        let descriptors = specs.enumerated().map { idx, spec in
            (name: spec.name, key: "\(idx)", shape: spec.shape, storageCount: spec.values.count)
        }
        let pkl = encodePickleStateDict(descriptors: descriptors)

        var zipEntries: [ZipEntrySpec] = [
            ZipEntrySpec(name: "m/data.pkl", compressed: pkl),
            ZipEntrySpec(name: "m/byteorder", compressed: Data("little".utf8))
        ]
        for (idx, spec) in specs.enumerated() {
            let raw = spec.values.withUnsafeBytes { Data($0) }
            zipEntries.append(ZipEntrySpec(name: "m/data/\(idx)", compressed: raw))
        }

        let zipURL = directory.appendingPathComponent("synth-\(UUID().uuidString).pth")
        try writeSyntheticZip(to: zipURL, entries: zipEntries)
        return try Data(contentsOf: zipURL)
    }

    static func buildMinimalCheckpointData(in directory: URL) throws -> Data {
        try buildSyntheticCheckpointData(
            in: directory,
            specs: [("w", [4], [1.0, 2.0, 3.0, 4.0])]
        )
    }

    static func buildRichSyntheticCheckpointData(in directory: URL) throws -> Data {
        try buildSyntheticCheckpointData(
            in: directory,
            specs: [
                ("encoder.embeddings.patch_embeddings.weight", [8, 3, 2, 2], (0..<(8 * 3 * 4)).map { Float($0) * 0.01 - 0.5 }),
                ("encoder.embeddings.mask_token", [1, 1, 8], [Float](repeating: 0.1, count: 8)),
                ("encoder.layer.0.attention.q_proj.weight", [16, 128], (0..<(16 * 128)).map { Float(($0 % 37) - 18) * 0.02 }),
                ("seg_head.projects.0.weight", [8, 16, 1, 1], (0..<(8 * 16)).map { Float(($0 % 23) - 11) * 0.03 }),
                ("seg_head.resize_layers.1.weight", [4, 4, 2, 2], (0..<(4 * 4 * 4)).map { Float($0 + 1) * 0.02 }),
                ("seg_head.scratch.refinenet1.resConfUnit1.conv1.weight", [4, 4, 3, 3], (0..<(4 * 4 * 9)).map { Float(($0 % 19) - 9) * 0.05 }),
                ("seg_head.scratch.refinenet1.resConfUnit1.conv1.bias", [4], [0.1, 0.2, 0.3, 0.4]),
                ("seg_head.scratch.refinenet1.resConfUnit1.bn1.running_mean", [4], [0.05, -0.05, 0.1, -0.1]),
                ("seg_head.scratch.refinenet1.resConfUnit1.bn1.running_var", [4], [1.0, 4.0, 0.25, 0.04]),
                ("seg_head.scratch.refinenet1.resConfUnit1.bn1.weight", [4], [2.0, 1.5, 0.5, 1.0]),
                ("seg_head.scratch.refinenet1.resConfUnit1.bn1.bias", [4], [0.25, -0.25, 0.5, -0.5]),
                ("seg_head.scratch.refinenet4.resConfUnit1.conv1.weight", [4, 4, 3, 3], [Float](repeating: 0.2, count: 144)),
                ("seg_head.mask_head.mask_heads.0.0.weight", [4, 4, 3, 3], (0..<(4 * 4 * 9)).map { Float(($0 % 11) - 5) * 0.04 }),
                ("seg_head.mask_head.mask_heads.0.2.weight", [1, 32, 1, 1], (0..<32).map { Float($0) * 0.01 })
            ]
        )
    }
}

enum TestImageFixtures {
    static func writeQuadrantRGBPNG(
        to url: URL,
        size: Int,
        tl: (UInt8, UInt8, UInt8),
        tr: (UInt8, UInt8, UInt8),
        bl: (UInt8, UInt8, UInt8),
        br: (UInt8, UInt8, UInt8)
    ) throws {
        let half = size / 2
        var bytes = [UInt8](repeating: 0, count: size * size * 4)
        for y in 0..<size {
            for x in 0..<size {
                let c = y < half ? (x < half ? tl : tr) : (x < half ? bl : br)
                let i = (y * size + x) * 4
                bytes[i] = c.0; bytes[i + 1] = c.1; bytes[i + 2] = c.2; bytes[i + 3] = 255
            }
        }
        let provider = try XCTUnwrap(CGDataProvider(data: Data(bytes) as CFData))
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.noneSkipLast.rawValue
        let image = try XCTUnwrap(CGImage(
            width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: size * 4, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: bitmapInfo), provider: provider,
            decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
        let dst = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dst, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dst))
    }
}
