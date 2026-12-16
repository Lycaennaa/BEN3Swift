import Foundation
import XCTest
@testable import BEN3Kit

final class ZipAndCheckpointTests: BEN3TestCase {
    func testZipArchiveReadsStoredDeflatedAndEmptyEntries() throws {
        let storedPayload = Data("hello stored bytes".utf8)
        let deflatedSource = Data(repeating: 0x41, count: 4096) + Data("tail-marker".utf8)
        let deflatedCompressed = try TestArchiveFixtures.rawDeflate(deflatedSource)
        let emptyPayload = Data()

        let zipURL = tempDir.appendingPathComponent("mixed.zip")
        try TestArchiveFixtures.writeSyntheticZip(
            to: zipURL,
            entries: [
                .init(name: "model/byteorder", method: 0, compressed: storedPayload),
                .init(
                    name: "model/data/0",
                    method: 8,
                    compressed: deflatedCompressed,
                    uncompressedSize: deflatedSource.count,
                    crc32: ZipArchive.crc32(of: deflatedSource)
                ),
                .init(name: "model/empty", method: 0, compressed: emptyPayload)
            ]
        )

        let archive = try ZipArchive(url: zipURL)
        XCTAssertEqual(archive.entries.count, 3)

        let storedEntry = try XCTUnwrap(archive.entry(named: "model/byteorder"))
        XCTAssertTrue(storedEntry.isStored)
        XCTAssertEqual(try archive.readData(for: storedEntry), storedPayload)
        XCTAssertEqual(try archive.rawBytes(for: storedEntry).map { Data($0) }, storedPayload)

        let deflatedEntry = try XCTUnwrap(archive.entry(named: "model/data/0"))
        XCTAssertFalse(deflatedEntry.isStored)
        XCTAssertNil(try archive.rawBytes(for: deflatedEntry))
        XCTAssertEqual(try archive.readData(for: deflatedEntry), deflatedSource)

        let emptyEntry = try XCTUnwrap(archive.entry(named: "model/empty"))
        XCTAssertEqual(try archive.readData(for: emptyEntry), Data())
    }

    func testZipArchiveRejectsUnsafePathsAndCorruptInputs() throws {
        for unsafeName in ["../escape.bin", "/abs/path.bin", "-flag.bin", "dir/../nested"] {
            let url = tempDir.appendingPathComponent("unsafe-\(UUID().uuidString).zip")
            let body = Data([1, 2, 3, 4])
            try TestArchiveFixtures.writeSyntheticZip(
                to: url,
                entries: [.init(name: unsafeName, compressed: body)]
            )
            XCTAssertThrowsError(try ZipArchive(url: url), "Expected unsafe entry \(unsafeName) to be rejected") { err in
                guard case ZipArchive.ZipError.unsafeEntry(let rejected) = err else {
                    XCTFail("Expected ZipError.unsafeEntry, got \(err)")
                    return
                }
                XCTAssertEqual(rejected, unsafeName)
            }
        }

        let corruptURL = tempDir.appendingPathComponent("corrupt.zip")
        try Data("not a zip archive at all".utf8).write(to: corruptURL)
        XCTAssertThrowsError(try ZipArchive(url: corruptURL))

        let missingURL = tempDir.appendingPathComponent("does-not-exist.zip")
        XCTAssertThrowsError(try ZipArchive(url: missingURL)) { err in
            guard case ZipArchive.ZipError.fileMissing = err else {
                XCTFail("Expected ZipError.fileMissing, got \(err)")
                return
            }
        }
    }

    func testZipArchiveReadsZip64HeadersAndRejectsOverflowingLocalOffsets() throws {
        let payload = Data("zip64-entry-payload-bytes".utf8)
        let zipURL = tempDir.appendingPathComponent("zip64.zip")
        try TestArchiveFixtures.writeSyntheticZip64(to: zipURL, name: "model/data/0", payload: payload)

        let archive = try ZipArchive(url: zipURL)
        XCTAssertEqual(archive.entries.count, 1)
        let entry = try XCTUnwrap(archive.entry(named: "model/data/0"))
        XCTAssertTrue(entry.isStored)
        XCTAssertEqual(entry.uncompressedSize, payload.count)
        XCTAssertEqual(try archive.readData(for: entry), payload)
        XCTAssertEqual(try archive.rawBytes(for: entry).map { Data($0) }, payload)

        // Malformed ZIP64 local-header offset == Int.max must throw invalidArchive, never trap.
        let overflowURL = tempDir.appendingPathComponent("zip64-overflow.zip")
        try TestArchiveFixtures.writeSyntheticZip64(
            to: overflowURL,
            name: "model/data/0",
            payload: payload,
            localOffsetOverride: UInt64(Int.max)
        )
        XCTAssertThrowsError(try ZipArchive(url: overflowURL)) { err in
            guard case ZipArchive.ZipError.invalidArchive = err else {
                XCTFail("Expected ZipError.invalidArchive, got \(err)")
                return
            }
        }
    }

    func testZipArchiveEnforcesUncompressedBoundsAndDetectsCRC32Corruption() throws {
        // 1. Deflated m/byteorder claiming 16 MiB uncompressed must be rejected before decompression.
        let bombSource = Data(repeating: 0x00, count: 16 * 1024 * 1024)
        let bombCompressed = try TestArchiveFixtures.rawDeflate(bombSource)
        let bombPTH = tempDir.appendingPathComponent("bomb-byteorder.pth")
        let minimalPkl = TestArchiveFixtures.encodePickleStateDict(
            descriptors: [(name: "w", key: "0", shape: [1], storageCount: 1)]
        )
        try TestArchiveFixtures.writeSyntheticZip(
            to: bombPTH,
            entries: [
                .init(name: "m/data.pkl", compressed: minimalPkl),
                .init(
                    name: "m/byteorder",
                    method: 8,
                    compressed: bombCompressed,
                    uncompressedSize: bombSource.count,
                    crc32: ZipArchive.crc32(of: bombSource)
                ),
                .init(name: "m/data/0", compressed: Data(repeating: 0, count: 4))
            ]
        )
        XCTAssertThrowsError(try CheckpointPayloadLoader(url: bombPTH)) { err in
            guard case ZipArchive.ZipError.entryTooLarge = err else {
                XCTFail("Expected ZipError.entryTooLarge, got \(err)")
                return
            }
        }

        // 2. Deflated entry whose actual stream exceeds its small declared uncompressedSize is rejected.
        let lyingZip = tempDir.appendingPathComponent("lying-size.zip")
        let actualPayload = Data(repeating: 0x42, count: 4096)
        let lyingCompressed = try TestArchiveFixtures.rawDeflate(actualPayload)
        try TestArchiveFixtures.writeSyntheticZip(
            to: lyingZip,
            entries: [
                .init(
                    name: "m/byteorder",
                    method: 8,
                    compressed: lyingCompressed,
                    uncompressedSize: 6,
                    crc32: ZipArchive.crc32(of: Data("little".utf8))
                )
            ]
        )
        let lyingArchive = try ZipArchive(url: lyingZip)
        let lyingEntry = try XCTUnwrap(lyingArchive.entry(named: "m/byteorder"))
        XCTAssertThrowsError(try lyingArchive.readData(for: lyingEntry, maxBytes: 64))

        // 3. Flipping 1 byte in a stored tensor payload fails both rawBytes and verifyCheckpointWeights with crcMismatch.
        let pthData = try TestArchiveFixtures.buildMinimalCheckpointData(in: tempDir)
        let validPTH = tempDir.appendingPathComponent("valid-crc.pth")
        try pthData.write(to: validPTH)
        let verified = try BEN3Engine.verifyCheckpointWeights(url: validPTH)
        XCTAssertEqual(verified.tensorCount, 1)
        XCTAssertEqual(verified.totalBytes, 16)

        let origArchive = try ZipArchive(url: validPTH)
        let tensorEntry = try XCTUnwrap(origArchive.entry(named: "m/data/0"))
        var tamperedData = pthData
        tamperedData[tensorEntry.dataOffset] ^= 0x01
        let tamperedPTH = tempDir.appendingPathComponent("tampered-crc.pth")
        try tamperedData.write(to: tamperedPTH)

        let tamperedArchive = try ZipArchive(url: tamperedPTH)
        let tamperedEntry = try XCTUnwrap(tamperedArchive.entry(named: "m/data/0"))
        XCTAssertThrowsError(try tamperedArchive.rawBytes(for: tamperedEntry)) { err in
            guard case ZipArchive.ZipError.crcMismatch = err else {
                XCTFail("Expected ZipError.crcMismatch, got \(err)")
                return
            }
        }
        XCTAssertThrowsError(try BEN3Engine.verifyCheckpointWeights(url: tamperedPTH)) { err in
            guard case ZipArchive.ZipError.crcMismatch = err else {
                XCTFail("Expected ZipError.crcMismatch from verifyCheckpointWeights, got \(err)")
                return
            }
        }

        // 4. Deflated entry with corrupted CRC header is also rejected.
        let badDeflateURL = tempDir.appendingPathComponent("bad-deflate-crc.zip")
        let plain = Data("hello deflated checksum".utf8)
        let comp = try TestArchiveFixtures.rawDeflate(plain)
        try TestArchiveFixtures.writeSyntheticZip(
            to: badDeflateURL,
            entries: [
                .init(
                    name: "m/payload",
                    method: 8,
                    compressed: comp,
                    uncompressedSize: plain.count,
                    crc32: ZipArchive.crc32(of: plain) ^ 0xFFFF_FFFF
                )
            ]
        )
        let badDeflateArchive = try ZipArchive(url: badDeflateURL)
        let badDeflateEntry = try XCTUnwrap(badDeflateArchive.entry(named: "m/payload"))
        XCTAssertThrowsError(try badDeflateArchive.readData(for: badDeflateEntry)) { err in
            guard case ZipArchive.ZipError.crcMismatch = err else {
                XCTFail("Expected ZipError.crcMismatch on deflated entry, got \(err)")
                return
            }
        }
    }

    func testInspectCheckpointRejectsAggregateParameterCountOverflowWithoutTrapping() throws {
        // Two tensors each with 8e18 elements fit individually in Int64, but their sum overflows Int.
        let pkl = TestArchiveFixtures.encodePickleStateDict(descriptors: [
            (name: "a", key: "0", shape: [2_000_000_000, 2_000_000_000, 2], storageCount: 8_000_000_000_000_000_000),
            (name: "b", key: "1", shape: [2_000_000_000, 2_000_000_000, 2], storageCount: 8_000_000_000_000_000_000)
        ])
        let overflowPTH = tempDir.appendingPathComponent("param-sum-overflow.pth")
        try TestArchiveFixtures.writeSyntheticZip(
            to: overflowPTH,
            entries: [
                .init(name: "m/data.pkl", compressed: pkl),
                .init(name: "m/byteorder", compressed: Data("little".utf8))
            ]
        )
        XCTAssertThrowsError(try BEN3Engine.inspectCheckpoint(url: overflowPTH)) { err in
            guard case CheckpointError.invalidTensor = err else {
                XCTFail("Expected CheckpointError.invalidTensor, got \(err)")
                return
            }
        }
    }

    func testCheckpointPayloadLoaderValidatesKeysBoundsAndSlices() throws {
        let floats: [Float] = [1.25, -2.5, 3.75, 4.5, -5.0, 6.25]
        let rawStorage = floats.withUnsafeBytes { Data($0) }
        let zipURL = tempDir.appendingPathComponent("ckpt.pth")
        try TestArchiveFixtures.writeSyntheticZip(
            to: zipURL,
            entries: [
                .init(name: "m/data.pkl", compressed: Data([0x80, 0x02, 0x2e])),
                .init(name: "m/byteorder", compressed: Data("little".utf8)),
                .init(name: "m/data/42", compressed: rawStorage)
            ]
        )

        let loader = try CheckpointPayloadLoader(url: zipURL)
        let validTensor = CheckpointTensor(
            name: "w",
            storageKey: "42",
            dtype: .float32,
            storageElementCount: 6,
            storageOffset: 2,
            shape: [2, 2],
            strides: [2, 1]
        )
        let extracted: [Float] = try loader.withTensorBytes(for: validTensor) { slice in
            slice.bindMemory(to: Float.self).map { $0 }
        }
        XCTAssertEqual(extracted, [3.75, 4.5, -5.0, 6.25])
        XCTAssertNotNil(try loader.mappedByteRange(for: validTensor))

        let badKeyTensor = CheckpointTensor(
            name: "bad", storageKey: "../0", dtype: .float32,
            storageElementCount: 6, storageOffset: 0, shape: [6], strides: [1]
        )
        XCTAssertThrowsError(try loader.data(for: badKeyTensor))

        let stridedTensor = CheckpointTensor(
            name: "strided", storageKey: "42", dtype: .float32,
            storageElementCount: 6, storageOffset: 0, shape: [2, 2], strides: [1, 2]
        )
        XCTAssertThrowsError(try loader.data(for: stridedTensor))

        let outOfBoundsTensor = CheckpointTensor(
            name: "oob", storageKey: "42", dtype: .float32,
            storageElementCount: 6, storageOffset: 4, shape: [3], strides: [1]
        )
        XCTAssertThrowsError(try loader.data(for: outOfBoundsTensor))
    }
}
