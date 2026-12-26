import Foundation
import Metal
import XCTest
@testable import BEN3Kit

final class InferenceMathTests: XCTestCase {
    @available(macOS 15.0, *)
    func testBatchNormFoldingMatchesReferenceAffineTransform() {
        let outC = 3, perC = 4
        let weights: [Float] = [
            0.5, -1.0, 0.25, 2.0,
            -0.75, 0.5, 1.5, -0.25,
            0.1, 0.2, 0.3, 0.4
        ]
        let convBias: [Float] = [0.2, -0.3, 0.5]
        let mean: [Float] = [0.1, -0.5, 0.25]
        let variance: [Float] = [0.04, 1.5, 0.0001]
        let gamma: [Float] = [1.2, -0.8, 0.5]
        let beta: [Float] = [-0.1, 0.4, 0.9]
        let input: [Float] = [1.0, -2.0, 0.5, 3.0]

        let (scales, foldedBias) = DPTWeightPreparer.foldBatchNormParameters(
            convBias: convBias, runningMean: mean, runningVar: variance, gamma: gamma, beta: beta
        )
        var foldedWeights = [Float](repeating: 0, count: weights.count)
        weights.withUnsafeBufferPointer { src in
            foldedWeights.withUnsafeMutableBufferPointer { dst in
                DPTWeightPreparer.scaleWeightChannels(
                    source: src.baseAddress!, destination: dst.baseAddress!,
                    scales: scales, perChannelCount: perC
                )
            }
        }

        for c in 0..<outC {
            var convOut: Double = Double(convBias[c])
            var foldedOut: Double = Double(foldedBias[c])
            for k in 0..<perC {
                convOut += Double(weights[c * perC + k]) * Double(input[k])
                foldedOut += Double(foldedWeights[c * perC + k]) * Double(input[k])
            }
            let refBN = Double(gamma[c]) * (convOut - Double(mean[c])) / sqrt(Double(variance[c]) + 1e-5) + Double(beta[c])
            XCTAssertEqual(foldedOut, refBN, accuracy: 1e-5, "Channel \(c) mismatch")
        }
    }

    @available(macOS 15.0, *)
    func testConvTransposeRemapsMatchReferenceSpatialOutputs() {
        for s in [2, 4] {
            let cin = 2, cout = 2, h = 2, w = 3
            let x = (0..<(cin * h * w)).map { Float($0 + 1) * 0.1 }
            let wt = (0..<(cin * cout * s * s)).map { Float(($0 % 7) - 3) * 0.25 }

            let oh = h * s, ow = w * s
            var ref = [Float](repeating: 0, count: cout * oh * ow)
            for ci in 0..<cin {
                for iy in 0..<h {
                    for ix in 0..<w {
                        let xv = x[(ci * h + iy) * w + ix]
                        for co in 0..<cout {
                            for ky in 0..<s {
                                for kx in 0..<s {
                                    let wv = wt[((ci * cout + co) * s + ky) * s + kx]
                                    ref[(co * oh + iy * s + ky) * ow + ix * s + kx] += xv * wv
                                }
                            }
                        }
                    }
                }
            }

            var w1x1 = [Float](repeating: 0, count: cout * s * s * cin)
            wt.withUnsafeBufferPointer { src in
                w1x1.withUnsafeMutableBufferPointer { dst in
                    DPTWeightPreparer.remapStrideKernelConvTranspose(
                        source: src.baseAddress!, destination: dst.baseAddress!,
                        cin: cin, cout: cout, stride: s
                    )
                }
            }
            var alt = [Float](repeating: 0, count: cout * oh * ow)
            for co in 0..<cout {
                for ky in 0..<s {
                    for kx in 0..<s {
                        let oc = co * s * s + ky * s + kx
                        for iy in 0..<h {
                            for ix in 0..<w {
                                var acc: Float = 0
                                for ci in 0..<cin {
                                    acc += x[(ci * h + iy) * w + ix] * w1x1[oc * cin + ci]
                                }
                                alt[(co * oh + iy * s + ky) * ow + ix * s + kx] = acc
                            }
                        }
                    }
                }
            }
            for i in ref.indices {
                XCTAssertEqual(alt[i], ref[i], accuracy: 1e-6, "s=\(s) index=\(i)")
            }
        }

        do {
            let cin = 2, cout = 2, h = 3, w = 5
            let x = (0..<(cin * h * w)).map { Float(sin(Double($0) * 0.5)) }
            let wt = (0..<(cin * cout * 16)).map { Float(cos(Double($0) * 0.3)) }

            let oh = h * 2, ow = w * 2
            var ref = [Float](repeating: 0, count: cout * oh * ow)
            for ci in 0..<cin {
                for iy in 0..<h {
                    for ix in 0..<w {
                        let xv = x[(ci * h + iy) * w + ix]
                        for co in 0..<cout {
                            for ky in 0..<4 {
                                let oy = iy * 2 + ky - 1
                                guard oy >= 0 && oy < oh else { continue }
                                for kx in 0..<4 {
                                    let ox = ix * 2 + kx - 1
                                    guard ox >= 0 && ox < ow else { continue }
                                    ref[(co * oh + oy) * ow + ox] += xv * wt[((ci * cout + co) * 4 + ky) * 4 + kx]
                                }
                            }
                        }
                    }
                }
            }

            var w3x3 = [Float](repeating: 0, count: cout * 4 * cin * 9)
            wt.withUnsafeBufferPointer { src in
                w3x3.withUnsafeMutableBufferPointer { dst in
                    DPTWeightPreparer.remapConvTranspose4x4S2P1To3x3(
                        source: src.baseAddress!, destination: dst.baseAddress!,
                        cin: cin, cout: cout
                    )
                }
            }

            var alt = [Float](repeating: 0, count: cout * oh * ow)
            for co in 0..<cout {
                for dy in 0..<2 {
                    for dx in 0..<2 {
                        let oc = co * 4 + dy * 2 + dx
                        for iy in 0..<h {
                            for ix in 0..<w {
                                var acc: Float = 0
                                for ci in 0..<cin {
                                    for ry in 0..<3 {
                                        let sy = iy + ry - 1
                                        guard sy >= 0 && sy < h else { continue }
                                        for rx in 0..<3 {
                                            let sx = ix + rx - 1
                                            guard sx >= 0 && sx < w else { continue }
                                            acc += x[(ci * h + sy) * w + sx] * w3x3[((oc * cin + ci) * 3 + ry) * 3 + rx]
                                        }
                                    }
                                }
                                alt[(co * oh + iy * 2 + dy) * ow + ix * 2 + dx] = acc
                            }
                        }
                    }
                }
            }
            for i in ref.indices {
                XCTAssertEqual(alt[i], ref[i], accuracy: 1e-5)
            }
        }
    }

    @available(macOS 15.0, *)
    func testStripPlansCoverFullOutputWithExactInteriorHalos() {
        // The one builder, parameterized: (inputTotal, halo, outputScale)
        // covers the 256-row dead builder the old code kept for tests,
        // Fine (64 -> 256, halo 2), and Scale 2 (64 -> 128, halo 4).
        for (inputTotal, halo, outputScale) in [(256, 3, 4), (64, 2, 4), (64, 4, 2)] {
            for count in [1, 2, 4, 8, 16] {
                let (uniformHeight, plans) = DPTDecoder.makeStripPlans(
                    inputTotal: inputTotal, stripCount: count, halo: halo, outputScale: outputScale)
                XCTAssertEqual(plans.count, count)
                var nextGlobalOutRow = 0
                for (idx, plan) in plans.enumerated() {
                    XCTAssertGreaterThanOrEqual(plan.inputStart, 0)
                    XCTAssertLessThanOrEqual(plan.inputStart + uniformHeight, inputTotal)
                    XCTAssertEqual(plan.globalOutputStart, nextGlobalOutRow)
                    XCTAssertEqual(plan.inputStart * outputScale + plan.validOutputStart, nextGlobalOutRow)
                    XCTAssertLessThanOrEqual(plan.validOutputStart + plan.validOutputHeight, uniformHeight * outputScale)
                    if idx > 0 {
                        XCTAssertGreaterThanOrEqual(plan.validOutputStart, halo * outputScale)
                    }
                    if idx + 1 < count {
                        let bottomHalo = uniformHeight * outputScale - (plan.validOutputStart + plan.validOutputHeight)
                        XCTAssertGreaterThanOrEqual(bottomHalo, halo * outputScale)
                    }
                    nextGlobalOutRow += plan.validOutputHeight
                }
                XCTAssertEqual(nextGlobalOutRow, inputTotal * outputScale)
            }
        }

        // Named builders stay as the production call sites use them.
        for count in [1, 2, 4, 8, 16] {
            let (uniformHeight64, plans) = DPTDecoder.makeFineStripPlans(stripCount: count)
            XCTAssertEqual(uniformHeight64, DPTDecoder.makeStripPlans(inputTotal: 64, stripCount: count, halo: 2, outputScale: 4).uniformHeight)
            XCTAssertEqual(plans, DPTDecoder.makeStripPlans(inputTotal: 64, stripCount: count, halo: 2, outputScale: 4).plans)
        }
        for count in [1, 2, 4, 8] {
            let (uniformHeight64, plans) = DPTDecoder.makeScale2StripPlans(stripCount: count)
            XCTAssertEqual(uniformHeight64, DPTDecoder.makeStripPlans(inputTotal: 64, stripCount: count, halo: 4, outputScale: 2).uniformHeight)
            XCTAssertEqual(plans, DPTDecoder.makeStripPlans(inputTotal: 64, stripCount: count, halo: 4, outputScale: 2).plans)
        }

        let (fineH64, finePlans) = DPTDecoder.makeFineStripPlans(stripCount: 16)
        let fineH256 = fineH64 * 4
        for subCount in [4, 8] {
            var nextGlobal1024 = 0
            for finePlan in finePlans {
                let (subH256, subPlans) = DPTDecoder.makeTailSubStripPlans(
                    finePlan: finePlan, fineHeight256: fineH256, subCount: subCount
                )
                XCTAssertEqual(subPlans.count, subCount)
                for sub in subPlans {
                    XCTAssertGreaterThanOrEqual(sub.inputStart, 0)
                    XCTAssertLessThanOrEqual(sub.inputStart + subH256, fineH256)
                    XCTAssertEqual(sub.globalOutputStart, nextGlobal1024)
                    XCTAssertEqual((finePlan.inputStart * 4 + sub.inputStart) * 4 + sub.validOutputStart, nextGlobal1024)
                    XCTAssertLessThanOrEqual(sub.validOutputStart + sub.validOutputHeight, subH256 * 4)
                    let requiredTopHalo = min(12, nextGlobal1024)
                    XCTAssertGreaterThanOrEqual(sub.validOutputStart, requiredTopHalo)
                    let globalEnd1024 = nextGlobal1024 + sub.validOutputHeight
                    let requiredBottomHalo = min(12, 1024 - globalEnd1024)
                    let bottomHalo = subH256 * 4 - (sub.validOutputStart + sub.validOutputHeight)
                    XCTAssertGreaterThanOrEqual(bottomHalo, requiredBottomHalo)
                    nextGlobal1024 = globalEnd1024
                }
            }
            XCTAssertEqual(nextGlobal1024, 1024)
        }
    }

    func testTransposeOIHWToOHWIFloat16MatchesExpectedAxisOrder() {
        let cout = 3, cin = 5, k = 3, k2 = k * k
        var src = [Float](repeating: 0, count: cout * cin * k2)
        for o in 0..<cout {
            for i in 0..<cin {
                for p in 0..<k2 {
                    src[(o * cin + i) * k2 + p] = Float(o * 100 + i * 10 + p) * 0.25
                }
            }
        }
        var dst = [BEN3Half.Storage](repeating: 0, count: src.count)
        src.withUnsafeBufferPointer { s in
            dst.withUnsafeMutableBufferPointer { d in
                DPTWeightPreparer.transposeOIHWToOHWIFloat16(
                    source: s.baseAddress!, destination: d.baseAddress!,
                    cout: cout, cin: cin, kernelArea: k2
                )
            }
        }
        for o in 0..<cout {
            for p in 0..<k2 {
                for i in 0..<cin {
                    let expected = BEN3Half.encodedBits(of: Float(o * 100 + i * 10 + p) * 0.25)
                    XCTAssertEqual(dst[(o * k2 + p) * cin + i], expected)
                }
            }
        }
    }
    func testSoftwareFloat16EncodingUsesIEEE754RoundToNearestEven() {
        let cases: [(Float, UInt16)] = [
            (0, 0x0000),
            (-0.0, 0x8000),
            (1, 0x3c00),
            (-2, 0xc000),
            (0.00006103515625, 0x0400),
            (0.00006097555160522461, 0x03ff),
            (0.000000059604644775390625, 0x0001),
            (0.0000000298023223876953125, 0x0000),
            (1.00048828125, 0x3c00),
            (1.00146484375, 0x3c02),
            (65_504, 0x7bff),
            (65_520, 0x7c00),
            (Float.infinity, 0x7c00),
            (-Float.infinity, 0xfc00),
            (Float(bitPattern: 0x7fc0_0000), 0x7e00),
            (Float(bitPattern: 0x7f80_2000), 0x7e00),
            (Float(bitPattern: 0xff80_2000), 0xfe00)
        ]
        for (value, expected) in cases {
            XCTAssertEqual(BEN3Half.softwareEncodedBits(of: value), expected)
        }
    }

    func testMetalKernelsGeluApproximationMatchesExactErf() {
        let invSqrt2: Float = 0.7071067811865475
        var maxErr: Float = 0
        for step in -200...200 {
            let x = Float(step) * 0.05
            let expected = 0.5 * x * (1.0 + erff(x * invSqrt2))
            let got = MetalKernels.geluApprox(x)
            maxErr = max(maxErr, abs(got - expected))
        }
        XCTAssertLessThan(maxErr, 1e-6)
    }

    func testDefaultMetalDeviceNameMatchesSystemDefaultDevice() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            XCTAssertThrowsError(try BEN3Engine.defaultMetalDeviceName())
            return
        }
        XCTAssertEqual(try BEN3Engine.defaultMetalDeviceName(), device.name)
    }
}
