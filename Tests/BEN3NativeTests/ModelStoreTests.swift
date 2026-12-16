import CryptoKit
import Darwin
import Foundation
import XCTest
@testable import BEN3Kit

final class ModelStoreTests: BEN3TestCase {
    func testModelStoreSHA256AndCheckpointResolutionPrecedence() throws {
        let abcURL = tempDir.appendingPathComponent("abc.bin")
        try Data("abc".utf8).write(to: abcURL)
        XCTAssertEqual(
            try BEN3ModelStore.sha256Hex(ofFileAt: abcURL),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        )

        var multiChunk = Data(count: 1_300_000)
        for i in 0..<multiChunk.count {
            multiChunk[i] = UInt8((i &* 31 &+ 17) & 0xFF)
        }
        let bigURL = tempDir.appendingPathComponent("big.bin")
        try multiChunk.write(to: bigURL)
        let expectedBig = SHA256.hash(data: multiChunk).map { String(format: "%02x", $0) }.joined()
        XCTAssertEqual(try BEN3ModelStore.sha256Hex(ofFileAt: bigURL), expectedBig)

        let workspaceDir = tempDir.appendingPathComponent("workspace", isDirectory: true)
        let localModelsDir = workspaceDir.appendingPathComponent("Models", isDirectory: true)
        let cacheDir = tempDir.appendingPathComponent("cache", isDirectory: true)
        try FileManager.default.createDirectory(at: localModelsDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)

        let explicitURL = tempDir.appendingPathComponent("explicit.pth")
        let envURL = tempDir.appendingPathComponent("env.pth")
        let localURL = localModelsDir.appendingPathComponent("ben3.pth")
        let cacheURL = cacheDir.appendingPathComponent("ben3.pth")
        for url in [explicitURL, envURL, localURL, cacheURL] {
            try Data([1, 2, 3]).write(to: url)
        }

        let envWithModel = [BEN3ModelStore.environmentVariable: envURL.path]
        XCTAssertEqual(
            try BEN3ModelStore.resolveCheckpointURL(
                explicitPath: explicitURL.path,
                environment: envWithModel,
                currentDirectoryURL: workspaceDir,
                defaultCacheURL: cacheURL,
                autoDownload: false
            ),
            explicitURL.standardizedFileURL
        )
        XCTAssertEqual(
            try BEN3ModelStore.resolveCheckpointURL(
                explicitPath: nil,
                environment: envWithModel,
                currentDirectoryURL: workspaceDir,
                defaultCacheURL: cacheURL,
                autoDownload: false
            ),
            envURL.standardizedFileURL
        )
        XCTAssertEqual(
            try BEN3ModelStore.resolveCheckpointURL(
                explicitPath: nil,
                environment: [:],
                currentDirectoryURL: workspaceDir,
                defaultCacheURL: cacheURL,
                autoDownload: false
            ),
            localURL.standardizedFileURL
        )

        try FileManager.default.removeItem(at: localURL)
        XCTAssertEqual(
            try BEN3ModelStore.resolveCheckpointURL(
                explicitPath: nil,
                environment: [:],
                currentDirectoryURL: workspaceDir,
                defaultCacheURL: cacheURL,
                autoDownload: false
            ),
            cacheURL.standardizedFileURL
        )

        let missingExplicit = tempDir.appendingPathComponent("typo.pth").path
        XCTAssertThrowsError(try BEN3ModelStore.resolveCheckpointURL(
            explicitPath: missingExplicit,
            environment: [:],
            currentDirectoryURL: workspaceDir,
            defaultCacheURL: cacheURL,
            autoDownload: true
        )) { error in
            guard case BEN3ModelStore.ModelStoreError.explicitCheckpointMissing = error else {
                XCTFail("Expected explicitCheckpointMissing, got \(error)")
                return
            }
        }
        XCTAssertThrowsError(try BEN3ModelStore.resolveCheckpointURL(
            explicitPath: nil,
            environment: [BEN3ModelStore.environmentVariable: missingExplicit],
            currentDirectoryURL: workspaceDir,
            defaultCacheURL: cacheURL,
            autoDownload: true
        )) { error in
            guard case BEN3ModelStore.ModelStoreError.explicitCheckpointMissing = error else {
                XCTFail("Expected explicitCheckpointMissing, got \(error)")
                return
            }
        }

        try FileManager.default.removeItem(at: cacheURL)
        XCTAssertThrowsError(try BEN3ModelStore.resolveCheckpointURL(
            explicitPath: nil,
            environment: [:],
            currentDirectoryURL: workspaceDir,
            defaultCacheURL: cacheURL,
            autoDownload: false
        )) { error in
            guard case BEN3ModelStore.ModelStoreError.modelNotFound = error else {
                XCTFail("Expected modelNotFound, got \(error)")
                return
            }
        }
    }

    func testModelStoreStreamingDownloadVerifiesHashSkipsCacheHitAndRejectsCorruption() throws {
        let checkpointArchive = try TestArchiveFixtures.buildMinimalCheckpointData(in: tempDir)
        let checkpointSHA = SHA256.hash(data: checkpointArchive).map { String(format: "%02x", $0) }.joined()

        let originURL = URL(string: "https://example.test/ben3.pth")!
        let cdnURL = URL(string: "https://cdn.example.test/ben3.pth")!
        let notFoundURL = URL(string: "https://example.test/missing.pth")!
        let downgradeURL = URL(string: "https://example.test/downgrade.pth")!
        let plainHTTPURL = URL(string: "http://example.test/ben3.pth")!
        let invalidArchiveURL = URL(string: "https://example.test/not-a-zip.pth")!
        let invalidArchiveBytes = Data("definitely-not-a-pytorch-zip-archive".utf8)
        let invalidArchiveSHA = SHA256.hash(data: invalidArchiveBytes).map { String(format: "%02x", $0) }.joined()

        MockModelURLProtocol.reset()
        defer { MockModelURLProtocol.reset() }
        MockModelURLProtocol.register(url: originURL, behavior: .redirect(to: cdnURL))
        MockModelURLProtocol.register(url: cdnURL, behavior: .stream(data: checkpointArchive, chunkSize: 37))
        MockModelURLProtocol.register(url: notFoundURL, behavior: .status(404))
        MockModelURLProtocol.register(url: downgradeURL, behavior: .redirect(to: plainHTTPURL))
        MockModelURLProtocol.register(url: invalidArchiveURL, behavior: .stream(data: invalidArchiveBytes, chunkSize: 16))

        let config = MockModelURLProtocol.makeSessionConfiguration()

        let cacheDir = tempDir.appendingPathComponent("downloads", isDirectory: true)
        let destURL = cacheDir.appendingPathComponent("ben3.pth")
        var progressEvents: [BEN3ModelStore.DownloadProgress] = []
        let firstResult = try BEN3ModelStore.downloadModel(
            from: originURL,
            to: destURL,
            expectedSHA256: checkpointSHA,
            validateCheckpoint: true,
            force: false,
            sessionConfiguration: config,
            progressHandler: { progressEvents.append($0) }
        )
        XCTAssertTrue(firstResult.downloaded)
        XCTAssertEqual(firstResult.fileURL, destURL.standardizedFileURL)
        XCTAssertEqual(firstResult.sha256, checkpointSHA)
        XCTAssertEqual(firstResult.byteCount, Int64(checkpointArchive.count))
        XCTAssertEqual(try Data(contentsOf: destURL), checkpointArchive)
        XCTAssertEqual(progressEvents.last?.bytesReceived, Int64(checkpointArchive.count))
        XCTAssertEqual(progressEvents.last?.totalBytes, Int64(checkpointArchive.count))
        let leftoverTemps = try FileManager.default.contentsOfDirectory(atPath: cacheDir.path)
            .filter { $0.hasPrefix(".ben3-download-") }
        XCTAssertTrue(leftoverTemps.isEmpty, "Temporary staging file was not cleaned up")
        let requestsAfterFirst = MockModelURLProtocol.requestCount
        XCTAssertEqual(requestsAfterFirst, 2)

        let secondResult = try BEN3ModelStore.downloadModel(
            from: originURL,
            to: destURL,
            expectedSHA256: checkpointSHA,
            validateCheckpoint: true,
            force: false,
            sessionConfiguration: config
        )
        XCTAssertFalse(secondResult.downloaded)
        XCTAssertEqual(MockModelURLProtocol.requestCount, requestsAfterFirst)

        try Data("corrupted-local-file".utf8).write(to: destURL)
        XCTAssertThrowsError(try BEN3ModelStore.downloadModel(
            from: originURL,
            to: destURL,
            expectedSHA256: checkpointSHA,
            validateCheckpoint: true,
            force: false,
            sessionConfiguration: config
        )) { error in
            guard case BEN3ModelStore.ModelStoreError.existingFileChecksumMismatch = error else {
                XCTFail("Expected existingFileChecksumMismatch, got \(error)")
                return
            }
        }
        let forcedResult = try BEN3ModelStore.downloadModel(
            from: originURL,
            to: destURL,
            expectedSHA256: checkpointSHA,
            validateCheckpoint: true,
            force: true,
            sessionConfiguration: config
        )
        XCTAssertTrue(forcedResult.downloaded)
        XCTAssertEqual(try Data(contentsOf: destURL), checkpointArchive)

        let badHashDir = tempDir.appendingPathComponent("bad-hash", isDirectory: true)
        let badHashDest = badHashDir.appendingPathComponent("ben3.pth")
        XCTAssertThrowsError(try BEN3ModelStore.downloadModel(
            from: cdnURL,
            to: badHashDest,
            expectedSHA256: String(repeating: "0", count: 64),
            validateCheckpoint: false,
            force: false,
            sessionConfiguration: config
        )) { error in
            guard case BEN3ModelStore.ModelStoreError.checksumMismatch = error else {
                XCTFail("Expected checksumMismatch, got \(error)")
                return
            }
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: badHashDest.path))
        XCTAssertTrue((try FileManager.default.contentsOfDirectory(atPath: badHashDir.path)).isEmpty)

        let badZipDest = badHashDir.appendingPathComponent("bad-zip.pth")
        XCTAssertThrowsError(try BEN3ModelStore.downloadModel(
            from: invalidArchiveURL,
            to: badZipDest,
            expectedSHA256: invalidArchiveSHA,
            validateCheckpoint: true,
            force: false,
            sessionConfiguration: config
        )) { error in
            guard case BEN3ModelStore.ModelStoreError.invalidCheckpointArchive = error else {
                XCTFail("Expected invalidCheckpointArchive, got \(error)")
                return
            }
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: badZipDest.path))

        XCTAssertThrowsError(try BEN3ModelStore.downloadModel(
            from: plainHTTPURL, to: badHashDest, expectedSHA256: nil,
            validateCheckpoint: false, sessionConfiguration: config
        )) { error in
            guard case BEN3ModelStore.ModelStoreError.invalidURL = error else {
                XCTFail("Expected invalidURL for plain HTTP, got \(error)")
                return
            }
        }
        XCTAssertThrowsError(try BEN3ModelStore.downloadModel(
            from: downgradeURL, to: badHashDest, expectedSHA256: nil,
            validateCheckpoint: false, sessionConfiguration: config
        )) { error in
            guard case BEN3ModelStore.ModelStoreError.invalidURL = error else {
                XCTFail("Expected invalidURL for HTTP downgrade redirect, got \(error)")
                return
            }
        }
        XCTAssertThrowsError(try BEN3ModelStore.downloadModel(
            from: notFoundURL, to: badHashDest, expectedSHA256: nil,
            validateCheckpoint: false, sessionConfiguration: config
        )) { error in
            guard case BEN3ModelStore.ModelStoreError.httpError(let status, _) = error else {
                XCTFail("Expected httpError, got \(error)")
                return
            }
            XCTAssertEqual(status, 404)
        }
        XCTAssertThrowsError(try BEN3ModelStore.downloadModel(
            from: cdnURL, to: badHashDest, expectedSHA256: nil,
            maxByteCount: 64, validateCheckpoint: false, sessionConfiguration: config
        )) { error in
            guard case BEN3ModelStore.ModelStoreError.downloadTooLarge = error else {
                XCTFail("Expected downloadTooLarge, got \(error)")
                return
            }
        }
        XCTAssertTrue((try FileManager.default.contentsOfDirectory(atPath: badHashDir.path)).isEmpty)

        let emptyWorkspace = tempDir.appendingPathComponent("empty-ws", isDirectory: true)
        let autoCacheURL = tempDir.appendingPathComponent("auto-cache/ben3.pth")
        let resolvedAuto = try BEN3ModelStore.resolveCheckpointURL(
            explicitPath: nil,
            environment: [:],
            currentDirectoryURL: emptyWorkspace,
            defaultCacheURL: autoCacheURL,
            autoDownload: true,
            downloadSourceURL: originURL,
            expectedSHA256: checkpointSHA,
            validateCheckpoint: true,
            sessionConfiguration: config
        )
        XCTAssertEqual(resolvedAuto, autoCacheURL.standardizedFileURL)
        XCTAssertEqual(try Data(contentsOf: autoCacheURL), checkpointArchive)
    }

    func testModelStoreDownloadPreparedModelDefaultsToFP16RepackAndDeletesTempPTH() throws {
        let syntheticPTH = try TestArchiveFixtures.buildRichSyntheticCheckpointData(in: tempDir)
        let pthSHA = SHA256.hash(data: syntheticPTH).map { String(format: "%02x", $0) }.joined()
        let modelURL = URL(string: "https://example.test/ben3-repack.pth")!

        MockModelURLProtocol.reset()
        defer { MockModelURLProtocol.reset() }
        MockModelURLProtocol.register(url: modelURL, behavior: .stream(data: syntheticPTH, chunkSize: 1024))

        let config = MockModelURLProtocol.makeSessionConfiguration()
        let cacheDir = tempDir.appendingPathComponent("repack-cache", isDirectory: true)

        let fp16Dest = cacheDir.appendingPathComponent(BEN3ModelFormat.fp16.defaultFilename)
        let fp16Download = try BEN3ModelStore.downloadPreparedModel(
            from: modelURL,
            to: fp16Dest,
            format: .fp16,
            expectedSourceSHA256: pthSHA,
            force: false,
            sessionConfiguration: config
        )
        XCTAssertTrue(fp16Download.downloaded)
        XCTAssertEqual(fp16Download.format, .fp16)
        XCTAssertTrue(BEN3PackFile.isPackFile(url: fp16Dest))
        let fp16Files = try FileManager.default.contentsOfDirectory(atPath: cacheDir.path)
        XCTAssertEqual(fp16Files, [BEN3ModelFormat.fp16.defaultFilename])
        let countAfterFirst = MockModelURLProtocol.requestCount
        XCTAssertEqual(countAfterFirst, 1)

        let cached = try BEN3ModelStore.downloadPreparedModel(
            from: modelURL,
            to: fp16Dest,
            format: .fp16,
            expectedSourceSHA256: pthSHA,
            force: false,
            sessionConfiguration: config
        )
        XCTAssertFalse(cached.downloaded)
        XCTAssertEqual(MockModelURLProtocol.requestCount, countAfterFirst)

        let int8Dest = cacheDir.appendingPathComponent(BEN3ModelFormat.int8.defaultFilename)
        let int8Download = try BEN3ModelStore.downloadPreparedModel(
            from: modelURL,
            to: int8Dest,
            format: .int8,
            expectedSourceSHA256: pthSHA,
            force: false,
            sessionConfiguration: config
        )
        XCTAssertTrue(int8Download.downloaded)
        XCTAssertEqual(int8Download.format, .int8)
        XCTAssertLessThan(int8Download.byteCount, fp16Download.byteCount)
        let allCacheFiles = Set(try FileManager.default.contentsOfDirectory(atPath: cacheDir.path))
        XCTAssertEqual(allCacheFiles, [BEN3ModelFormat.fp16.defaultFilename, BEN3ModelFormat.int8.defaultFilename])

        let wsDir = tempDir.appendingPathComponent("ws-pref", isDirectory: true)
        let wsModels = wsDir.appendingPathComponent("Models", isDirectory: true)
        try FileManager.default.createDirectory(at: wsModels, withIntermediateDirectories: true)
        let wsPTH = wsModels.appendingPathComponent("ben3.pth")
        try syntheticPTH.write(to: wsPTH)

        let wsInt8 = wsModels.appendingPathComponent("ben3-int8.ben3")
        try FileManager.default.copyItem(at: int8Dest, to: wsInt8)
        let resolvedFP16 = try BEN3ModelStore.resolveModelURL(
            precision: .fp16,
            environment: [:],
            currentDirectoryURL: wsDir,
            cacheDirectoryURL: cacheDir,
            autoDownload: false
        )
        XCTAssertEqual(resolvedFP16, wsInt8.standardizedFileURL)

        let resolvedFP32 = try BEN3ModelStore.resolveModelURL(
            precision: .fp32,
            environment: [:],
            currentDirectoryURL: wsDir,
            cacheDirectoryURL: cacheDir,
            autoDownload: false
        )
        XCTAssertEqual(resolvedFP32, wsPTH.standardizedFileURL)
    }

    func testAtomicPublishAndConcurrentDownloadsHonorForcePolicy() throws {
        // 1. AtomicFilePublisher never overwrites when overwrite == false and replaces when overwrite == true.
        let existingURL = tempDir.appendingPathComponent("existing.bin")
        let stagedURL = tempDir.appendingPathComponent("staged.bin")
        try Data("winner-bytes".utf8).write(to: existingURL)
        try Data("loser-bytes".utf8).write(to: stagedURL)

        let noReplace = try AtomicFilePublisher.publish(stagedURL: stagedURL, to: existingURL, overwrite: false)
        XCTAssertEqual(noReplace, .destinationAlreadyExists)
        XCTAssertEqual(try Data(contentsOf: existingURL), Data("winner-bytes".utf8))
        XCTAssertTrue(FileManager.default.fileExists(atPath: stagedURL.path))

        let replace = try AtomicFilePublisher.publish(stagedURL: stagedURL, to: existingURL, overwrite: true)
        XCTAssertEqual(replace, .published)
        XCTAssertEqual(try Data(contentsOf: existingURL), Data("loser-bytes".utf8))

        // 2. Concurrent downloadModel(force: false) never overwrites a file that appeared mid-flight.
        let syntheticPTH = try TestArchiveFixtures.buildRichSyntheticCheckpointData(in: tempDir)
        let pthSHA = SHA256.hash(data: syntheticPTH).map { String(format: "%02x", $0) }.joined()
        let config = MockModelURLProtocol.makeSessionConfiguration()

        MockModelURLProtocol.reset()
        defer { MockModelURLProtocol.reset() }

        let raceDir = tempDir.appendingPathComponent("race", isDirectory: true)
        let raceCorruptDest = raceDir.appendingPathComponent("corrupt-race.pth")
        let raceCorruptURL = URL(string: "https://example.test/race-corrupt.pth")!
        MockModelURLProtocol.register(
            url: raceCorruptURL,
            behavior: .stream(data: syntheticPTH, chunkSize: 512, onBeforeFinish: {
                try? Data("concurrent-corrupt".utf8).write(to: raceCorruptDest)
            })
        )
        XCTAssertThrowsError(try BEN3ModelStore.downloadModel(
            from: raceCorruptURL,
            to: raceCorruptDest,
            expectedSHA256: pthSHA,
            validateCheckpoint: true,
            force: false,
            sessionConfiguration: config
        )) { err in
            guard case BEN3ModelStore.ModelStoreError.existingFileChecksumMismatch = err else {
                XCTFail("Expected existingFileChecksumMismatch, got \(err)")
                return
            }
        }
        XCTAssertEqual(try Data(contentsOf: raceCorruptDest), Data("concurrent-corrupt".utf8))

        // When a valid file appears mid-flight during downloadModel(force: false), its inode is preserved.
        let raceValidDest = raceDir.appendingPathComponent("valid-race.pth")
        var winnerInode: ino_t = 0
        let raceValidURL = URL(string: "https://example.test/race-valid.pth")!
        MockModelURLProtocol.register(
            url: raceValidURL,
            behavior: .stream(data: syntheticPTH, chunkSize: 512, onBeforeFinish: {
                try? syntheticPTH.write(to: raceValidDest)
                var st = stat()
                if stat(raceValidDest.path, &st) == 0 {
                    winnerInode = st.st_ino
                }
            })
        )
        let validRaceResult = try BEN3ModelStore.downloadModel(
            from: raceValidURL,
            to: raceValidDest,
            expectedSHA256: pthSHA,
            validateCheckpoint: true,
            force: false,
            sessionConfiguration: config
        )
        XCTAssertFalse(validRaceResult.downloaded)
        var afterStat = stat()
        XCTAssertEqual(stat(raceValidDest.path, &afterStat), 0)
        XCTAssertEqual(afterStat.st_ino, winnerInode, "Existing published inode must not be replaced when force == false")

        // 3. Concurrent downloadPreparedModel(force: false) preserves a file that appeared mid-flight.
        let prepRaceDest = raceDir.appendingPathComponent("prepared-race.ben3")
        let prepRaceURL = URL(string: "https://example.test/prepared-race.pth")!
        MockModelURLProtocol.register(
            url: prepRaceURL,
            behavior: .stream(data: syntheticPTH, chunkSize: 512, onBeforeFinish: {
                try? Data("concurrent-bad-pack".utf8).write(to: prepRaceDest)
            })
        )
        XCTAssertThrowsError(try BEN3ModelStore.downloadPreparedModel(
            from: prepRaceURL,
            to: prepRaceDest,
            format: .fp16,
            expectedSourceSHA256: pthSHA,
            force: false,
            sessionConfiguration: config
        )) { err in
            guard case BEN3ModelStore.ModelStoreError.existingPackInvalid = err else {
                XCTFail("Expected existingPackInvalid, got \(err)")
                return
            }
        }
        XCTAssertEqual(try Data(contentsOf: prepRaceDest), Data("concurrent-bad-pack".utf8))
    }
}
