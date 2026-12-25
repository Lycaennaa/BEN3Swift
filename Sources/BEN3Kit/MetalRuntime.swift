import Accelerate
import Foundation
import Metal
import MetalPerformanceShaders

/// Owns the Metal device, command queue, compiled MSL kernels, cached MPS GEMM pipelines,
/// a purging MPSHeapProvider for MPSCNNConvolution temporaries, and a single tracked unified
/// MTLHeap (buffers + textures) sized tightly to peak live tensors.
final class MetalRuntime {
    enum ComputePrecision: String {
        case fp16
        case fp32
        case mixed

        var isFP16Activation: Bool {
            self == .fp16
        }

        var isFP16Weight: Bool {
            self == .fp16 || self == .mixed
        }

        var mpsDataType: MPSDataType {
            isFP16Activation ? .float16 : .float32
        }

        var weightDataType: MPSDataType {
            isFP16Weight ? .float16 : .float32
        }

        var elementByteSize: Int {
            isFP16Activation ? BEN3Half.byteCount : MemoryLayout<Float>.size
        }

        var weightByteSize: Int {
            isFP16Weight ? BEN3Half.byteCount : MemoryLayout<Float>.size
        }

        var texturePixelFormat: MTLPixelFormat {
            isFP16Activation ? .rgba16Float : .rgba32Float
        }

        var imageChannelFormat: MPSImageFeatureChannelFormat {
            isFP16Activation ? .float16 : .float32
        }
    }

    private struct GemmKey: Hashable {
        let transposeLeft: Bool
        let transposeRight: Bool
        let resultRows: Int
        let resultColumns: Int
        let interiorColumns: Int
    }

    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let precision: ComputePrecision
    let kernels: MetalKernels
    private let sharedHeap: MTLHeap?
    private let heapLock = NSLock()
    private let mpsHeapProvider: ReusableMPSHeapProvider
    private var gemmCache: [GemmKey: MPSMatrixMultiplication] = [:]

    init(precision: ComputePrecision = .fp16) throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw RuntimeError.noMetalDevice
        }
        guard let commandQueue = device.makeCommandQueue() else {
            throw RuntimeError.couldNotCreateCommandQueue
        }

        self.device = device
        self.commandQueue = commandQueue
        self.precision = precision
        self.kernels = try MetalKernels(device: device, precision: precision)
        self.mpsHeapProvider = ReusableMPSHeapProvider(device: device)

        // Single tracked unified heap for both Encoder buffers and DPT textures.
        // Peak live allocations: ~48 MiB (FP16, zero-copy encoder workspace) /
        // ~88 MiB (FP32 & mixed).
        let heapDesc = MTLHeapDescriptor()
        heapDesc.size = (precision == .fp16) ? (48 * 1024 * 1024) : (88 * 1024 * 1024)
        heapDesc.storageMode = .shared
        heapDesc.type = .automatic
        heapDesc.hazardTrackingMode = .tracked
        self.sharedHeap = device.makeHeap(descriptor: heapDesc)
    }

    /// Persistent buffer allocated directly from the device (never `sharedHeap`),
    /// so long-lived cached resources cannot fill or fragment the tracked heap.
    func makePersistentBuffer(byteLength: Int) throws -> MTLBuffer {
        guard byteLength > 0 else { throw RuntimeError.invalidTensorData }
        guard let buffer = device.makeBuffer(length: byteLength, options: .storageModeShared) else {
            throw RuntimeError.invalidTensorData
        }
        return buffer
    }

    static func defaultDeviceName() throws -> String {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw RuntimeError.noMetalDevice
        }
        return device.name
    }

    func makeCommandBuffer() throws -> MTLCommandBuffer {
        guard let cb = commandQueue.makeCommandBuffer() else {
            throw RuntimeError.gpuExecutionFailed("Could not create Metal command buffer.")
        }
        return cb
    }

    static func makeComputeEncoder(
        on commandBuffer: MTLCommandBuffer,
        label: String
    ) throws -> MTLComputeCommandEncoder {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw RuntimeError.gpuExecutionFailed("Could not create \(label) encoder.")
        }
        return encoder
    }

    static func makeBlitEncoder(
        on commandBuffer: MTLCommandBuffer,
        label: String
    ) throws -> MTLBlitCommandEncoder {
        guard let encoder = commandBuffer.makeBlitCommandEncoder() else {
            throw RuntimeError.gpuExecutionFailed("Could not create \(label) encoder.")
        }
        return encoder
    }

    func makeMPSCommandBuffer() -> MPSCommandBuffer {
        let cb = MPSCommandBuffer(from: commandQueue)
        cb.heapProvider = mpsHeapProvider
        return cb
    }

    func purgeScratchHeaps() {
        mpsHeapProvider.purge()
    }

    func matrixMultiplication(
        transposeLeft: Bool,
        transposeRight: Bool,
        resultRows: Int,
        resultColumns: Int,
        interiorColumns: Int
    ) -> MPSMatrixMultiplication {
        let key = GemmKey(
            transposeLeft: transposeLeft,
            transposeRight: transposeRight,
            resultRows: resultRows,
            resultColumns: resultColumns,
            interiorColumns: interiorColumns
        )
        if let cached = gemmCache[key] {
            return cached
        }
        let mm = MPSMatrixMultiplication(
            device: device,
            transposeLeft: transposeLeft,
            transposeRight: transposeRight,
            resultRows: resultRows,
            resultColumns: resultColumns,
            interiorColumns: interiorColumns,
            alpha: 1.0,
            beta: 0.0
        )
        gemmCache[key] = mm
        return mm
    }

    /// Immediately recycles a heap-backed buffer via `makeAliasable()`, or purges physical pages
    /// if it fell back to a standalone device allocation. Must only be called after GPU completion.
    static func purgeBufferIfStandalone(_ buffer: MTLBuffer) {
        if buffer.heap != nil {
            buffer.makeAliasable()
        } else {
            _ = buffer.setPurgeableState(.empty)
        }
    }

    /// Immediately recycles a heap-backed texture via `makeAliasable()`, or purges physical pages
    /// if it fell back to a standalone device allocation. Must only be called after GPU completion.
    static func purgeTextureIfStandalone(_ texture: MTLTexture) {
        if texture.heap != nil {
            texture.makeAliasable()
        } else {
            _ = texture.setPurgeableState(.empty)
        }
    }

    func makeSharedBuffer(byteLength: Int) throws -> MTLBuffer {
        guard byteLength > 0 else {
            throw RuntimeError.invalidTensorData
        }
        if let heap = sharedHeap {
            heapLock.lock()
            let heapBuf = heap.makeBuffer(length: byteLength, options: [.storageModeShared, .hazardTrackingModeTracked])
            heapLock.unlock()
            if let heapBuf {
                return heapBuf
            }
        }
        guard let buffer = device.makeBuffer(length: byteLength, options: .storageModeShared) else {
            throw RuntimeError.invalidTensorData
        }
        return buffer
    }

    /// Allocates a 4-channel-packed `MTLTexture` (`.type2DArray`) from the shared heap and wraps it in `MPSImage`.
    func makeTextureImage(width: Int, height: Int, channels: Int) throws -> MPSImage {
        guard width > 0, height > 0, channels > 0, channels % 4 == 0 else {
            throw RuntimeError.invalidTensorData
        }
        let desc = MTLTextureDescriptor()
        desc.textureType = .type2DArray
        desc.pixelFormat = precision.texturePixelFormat
        desc.width = width
        desc.height = height
        desc.arrayLength = channels / 4
        desc.storageMode = .shared
        desc.hazardTrackingMode = .tracked
        desc.usage = [.shaderRead, .shaderWrite]

        var texture: MTLTexture?
        if let heap = sharedHeap {
            heapLock.lock()
            texture = heap.makeTexture(descriptor: desc)
            heapLock.unlock()
        }
        if texture == nil {
            texture = device.makeTexture(descriptor: desc)
        }
        guard let finalTex = texture else {
            throw RuntimeError.invalidTensorData
        }
        return MPSImage(texture: finalTex, featureChannels: channels)
    }

    /// Allocates a 4-channel-packed `MTLTexture` (`.type2DArray`) directly
    /// from the device as `.storageModePrivate`, never from `sharedHeap`.
    /// For the large `path1` intermediate this keeps the shared heap free
    /// for Fine/Tail strip textures instead of spilling them standalone.
    func makePrivateTextureImage(width: Int, height: Int, channels: Int) throws -> MPSImage {
        guard width > 0, height > 0, channels > 0, channels % 4 == 0 else {
            throw RuntimeError.invalidTensorData
        }
        let desc = MTLTextureDescriptor()
        desc.textureType = .type2DArray
        desc.pixelFormat = precision.texturePixelFormat
        desc.width = width
        desc.height = height
        desc.arrayLength = channels / 4
        desc.storageMode = .private
        desc.hazardTrackingMode = .tracked
        desc.usage = [.shaderRead, .shaderWrite]
        guard let texture = device.makeTexture(descriptor: desc) else {
            throw RuntimeError.invalidTensorData
        }
        return MPSImage(texture: texture, featureChannels: channels)
    }

    /// Allocates an anonymous mmap buffer that returns 100% of its physical pages to the kernel
    /// immediately on exit rather than lingering in malloc magazine caches.
    static func withTransientPageBuffer<T, R>(count: Int, _ body: (UnsafeMutablePointer<T>) throws -> R) throws -> R {
        guard count > 0 else { throw RuntimeError.invalidTensorData }
        let byteCount = count * MemoryLayout<T>.stride
        let raw = mmap(nil, byteCount, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0)
        guard raw != MAP_FAILED, let ptr = raw else {
            throw RuntimeError.invalidTensorData
        }
        defer { munmap(ptr, byteCount) }
        return try body(ptr.assumingMemoryBound(to: T.self))
    }

    /// Copies and converts a checkpoint float32 tensor directly into a pre-allocated Metal buffer.
    func copyTensor(
        for descriptor: CheckpointTensor,
        into buffer: MTLBuffer,
        byteOffset: Int = 0,
        payloadLoader: CheckpointPayloadLoader,
        targetType: MPSDataType
    ) throws {
        let elementCount = try Self.validatedElementCount(shape: descriptor.shape)
        let elemBytes = (targetType == .float16) ? BEN3Half.byteCount : MemoryLayout<Float>.size
        guard byteOffset >= 0, byteOffset + elementCount * elemBytes <= buffer.length else {
            throw RuntimeError.invalidTensorData
        }
        try payloadLoader.withTensorBytes(for: descriptor) { slice in
            guard slice.count == elementCount * MemoryLayout<Float>.size,
                  let srcBase = slice.baseAddress else {
                throw RuntimeError.invalidTensorData
            }
            let dst = buffer.contents().advanced(by: byteOffset)
            if targetType == .float16 {
                try Self.convertFloat32ToFloat16(source: srcBase, destination: dst, count: elementCount)
            } else {
                memcpy(dst, srcBase, slice.count)
            }
        }
    }

    static func validatedElementCount(shape: [Int]) throws -> Int {
        var elementCount = 1
        for dimension in shape {
            guard dimension > 0 else { throw RuntimeError.invalidTensorData }
            let (nextCount, overflow) = elementCount.multipliedReportingOverflow(by: dimension)
            guard !overflow else { throw RuntimeError.invalidTensorData }
            elementCount = nextCount
        }
        return elementCount
    }

    static func convertFloat32ToFloat16(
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
                rowBytes: chunkWidth * MemoryLayout<Float>.size
            )
            var dstBuf = vImage_Buffer(
                data: destination,
                height: vImagePixelCount(fullRows),
                width: vImagePixelCount(chunkWidth),
                rowBytes: chunkWidth * BEN3Half.byteCount
            )
            let err = vImageConvert_PlanarFtoPlanar16F(&srcBuf, &dstBuf, vImage_Flags(kvImageNoFlags))
            guard err == kvImageNoError else { throw RuntimeError.invalidTensorData }
        }

        if remainder > 0 {
            let offsetElems = fullRows * chunkWidth
            var srcBuf = vImage_Buffer(
                data: UnsafeMutableRawPointer(mutating: source.advanced(by: offsetElems * MemoryLayout<Float>.size)),
                height: 1,
                width: vImagePixelCount(remainder),
                rowBytes: remainder * MemoryLayout<Float>.size
            )
            var dstBuf = vImage_Buffer(
                data: destination.advanced(by: offsetElems * BEN3Half.byteCount),
                height: 1,
                width: vImagePixelCount(remainder),
                rowBytes: remainder * BEN3Half.byteCount
            )
            let err = vImageConvert_PlanarFtoPlanar16F(&srcBuf, &dstBuf, vImage_Flags(kvImageNoFlags))
            guard err == kvImageNoError else { throw RuntimeError.invalidTensorData }
        }
    }

    private final class ReusableMPSHeapProvider: NSObject, MPSHeapProvider {
        private let device: MTLDevice
        private let lock = NSLock()
        private var retiredHeaps: [MTLHeap] = []
        private let maxCachedHeaps = 1

        init(device: MTLDevice) {
            self.device = device
            super.init()
        }

        func newHeap(with descriptor: MTLHeapDescriptor) -> MTLHeap? {
            lock.lock()
            var bestIdx: Int?
            var bestSize = Int.max
            for (idx, heap) in retiredHeaps.enumerated() {
                if heap.storageMode == descriptor.storageMode &&
                    heap.cpuCacheMode == descriptor.cpuCacheMode &&
                    heap.hazardTrackingMode == descriptor.hazardTrackingMode &&
                    heap.type == descriptor.type &&
                    heap.size >= descriptor.size &&
                    heap.size < bestSize {
                    bestIdx = idx
                    bestSize = heap.size
                }
            }
            if let idx = bestIdx {
                let heap = retiredHeaps.remove(at: idx)
                lock.unlock()
                return heap
            }
            let evicted = retiredHeaps
            retiredHeaps.removeAll(keepingCapacity: false)
            lock.unlock()
            for heap in evicted {
                _ = heap.setPurgeableState(.empty)
            }
            return device.makeHeap(descriptor: descriptor)
        }

        func retire(_ heap: MTLHeap, cacheDelay seconds: Double) {
            lock.lock()
            if retiredHeaps.count < maxCachedHeaps {
                retiredHeaps.append(heap)
                lock.unlock()
                return
            }
            lock.unlock()
            _ = heap.setPurgeableState(.empty)
        }

        func purge() {
            lock.lock()
            let heaps = retiredHeaps
            retiredHeaps.removeAll(keepingCapacity: false)
            lock.unlock()
            for heap in heaps {
                _ = heap.setPurgeableState(.empty)
            }
        }
    }

    enum RuntimeError: Error, CustomStringConvertible {
        case noMetalDevice
        case couldNotCreateCommandQueue
        case invalidTensorData
        case gpuExecutionFailed(String)

        var description: String {
            switch self {
            case .noMetalDevice:
                return "No Metal device is available."
            case .couldNotCreateCommandQueue:
                return "Could not create a Metal command queue."
            case .invalidTensorData:
                return "Tensor data does not match its declared shape."
            case .gpuExecutionFailed(let message):
                return "Metal execution failed: \(message)"
            }
        }
    }
}
