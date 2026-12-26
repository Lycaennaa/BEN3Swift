# BEN3 Native & BEN3Kit Reference

Complete command-line, `serve` JSONL worker, format, precision, and Swift library (`BEN3Kit`) reference for `BEN3Native`.

## Requirements & Build

- **Platform**: macOS 15+ on Apple Silicon (or any macOS Metal device); package manifest targets `.macOS(.v14)` for SwiftPM compilation.
- **Runtime dependencies**: None beyond macOS system frameworks (`Metal`, `MetalPerformanceShaders`, `Accelerate`, `ImageIO`, `CoreGraphics`, `Compression`, `AVFoundation`). No Python, Core ML, MPSGraph, C++, or ggml.

```sh
distill swift build -c release
distill swift test
```

Release executable: `.build/release/ben3-native`

---

## Model Download, Repacking & Discovery

No Python, Core ML, ONNX, or ggml toolchain is required. `BEN3Kit` runs directly from either:
- **Native `.ben3` weight packs** (`BEN3PACK` v1, 64-byte aligned, SHA-256 verified, pre-folded BatchNorm, pre-remapped ConvTranspose, OHWI DPT convs, dead tensors stripped):
  - **`fp16` *(default)***: **230.5 MB** (`50.4%` smaller than `ben3.pth`), zero-copy `mmap` weight loading (`RMSE = 0.00060` vs `ben3.pth` FP32 on `cat-domestic.jpg`), low RSS (**124.3 MB** max RSS on `infer`, **41.8 MB** on `encode`), and ~10× lower CPU load than `.pth`.
  - **`int8` *(optional)***: **123.9 MB** (`73.3%` smaller than `ben3.pth`), group-64 block-wise symmetric INT8 on encoder/pyramid weights with GPU dequantization and FP16 patch embedding / 1024×1024 mask tail (`cat-domestic.jpg`: `RMSE = 0.0061`, `99.96%` fg agreement; `flying-bird.jpg`: `RMSE = 0.0154`, `99.71%` fg agreement; **86–91 MB** max RSS).
- **Raw PyTorch `ben3.pth`** (`464.5 MB`, FP32 ZIP archive): required only for `--precision fp32` reference mode (or `--precision mixed`).

### `download-model`

Streams `ben3.pth` (`464,534,494` bytes) over HTTPS from Hugging Face (`PramaLLC/BEN3`) in `O(1)` memory, verifies exact SHA-256 (`9cdac727cb8df75158fc996af8c311b5f61590e638710b6b8af3c6eee4f90e97`), repacks to `.ben3` (`fp16` by default, or `int8`), verifies the packed file, and immediately deletes the temporary `.pth`. Progress is written to `stderr`.

```sh
.build/release/ben3-native download-model [output-path] [--format fp16|int8|pth] [--fp16|--int8|--pth] [--force]
```

- **Default cache paths**:
  - `--format fp16` *(default)*: `~/Library/Application Support/BEN3Native/ben3-fp16.ben3` (**230.5 MB**)
  - `--format int8` / `--int8`: `~/Library/Application Support/BEN3Native/ben3-int8.ben3` (**123.9 MB**)
  - `--format pth` / `--pth`: `~/Library/Application Support/BEN3Native/ben3.pth` (`464.5 MB`, also inferred if `output-path` ends with `.pth`)
- **Cache hit**: Reuses an existing verified file without network traffic unless `--force` is passed. Fails closed if an existing file fails integrity verification or format check.

### `repack`

Converts an existing local `ben3.pth` directly into a `.ben3` pack file in parallel (~1.2 s for `fp16` default, ~3.5 s for `--format int8` / `--int8`) without downloading:

```sh
.build/release/ben3-native repack [source.pth] [output.ben3] [--format fp16|int8] [--fp16|--int8] [--delete-source] [--force]
```

- Pass `--delete-source` to remove the source `ben3.pth` after the packed `.ben3` is verified and atomically moved into place.

### Automatic Model Resolution

All model-consuming commands (`remove-bg`, `infer`, `infer-batch`, `serve`, `encode`, `inspect`, `verify-weights`) make `[model]` optional and resolve in order:

1. Explicit positional `[model]` or `--model <path>` / `-m <path>` (fails closed if missing — never auto-downloads over an explicit path).
2. `$BEN3_MODEL_PATH` environment variable (fails closed if set to a missing path).
3. `./Models/` (`ben3-fp16.ben3` → `ben3-int8.ben3` → `ben3.pth` for default `fp16`/`mixed`; `ben3.pth` only for `--precision fp32`).
4. `~/Library/Application Support/BEN3Native/` in the same format order.
5. Automatic first-run download + FP16 `.ben3` repack (or raw `.pth` for `--precision fp32`) into the per-user cache (pass `--no-download` to disable).
---

## CLI Commands

### `remove-bg` (alias: `cutout`)

Removes the background and writes a full-resolution transparent RGBA cutout by default (preserving EXIF orientation and original dimensions, with foreground edge color decontamination enabled).

```sh
.build/release/ben3-native remove-bg [model] <input> <output> [fp16|fp32|mixed] [options]
```

**Options**

| Flag | Default | Description |
|---|---|---|
| `--model <path>` / `-m <path>` | auto | Explicit path to a `.ben3` pack or `ben3.pth` (alternative to the optional leading positional path). |
| `--no-download` | off | Fail instead of auto-downloading and repacking when no local model is found. |
| `--precision <fp16\|fp32\|mixed>` | `fp16` | Compute precision (can also be passed as a trailing positional argument). |
| `--background <color>` / `--bg <color>` | `transparent` | Replace background with a solid RGB color (`#RRGGBB`, `RRGGBB`, `#RGB`, or `white`, `black`, `red`, `green`, `blue`, `gray`/`grey`, `cyan`, `magenta`, `yellow`). Pass `transparent`, `none`, or `alpha` for transparency. |
| `--alpha-only` | off | Output an original-size 8-bit grayscale alpha mask instead of an RGBA cutout. |
| `--mode <cutout\|mask>` | `cutout` | Explicit output mode (`cutout`/`rgba`/`remove-bg` vs `mask`/`alpha`). |
| `--original-size` / `--size-1024` | `--original-size` | Controls output dimensions in mask mode (`cutout` always uses full native resolution). |
| `--decontaminate` / `--no-decontaminate` | `--decontaminate` | Enables or disables 2-pass `alpha²`-weighted foreground color spill removal on semi-transparent hair/fur/feather edges. |

**Examples**

```sh
# Transparent RGBA cutout (full original resolution)
.build/release/ben3-native remove-bg Models/ben3.pth Samples/cat-domestic.jpg cutout.png

# Solid dark slate background (works with .jpg, .png, .heic, .gif, .apng, .mov)
.build/release/ben3-native remove-bg Models/ben3.pth Samples/cat-domestic.jpg cutout-slate.jpg --background "#1e293b"

# Original-resolution grayscale alpha mask
.build/release/ben3-native remove-bg Models/ben3.pth Samples/flying-bird.jpg alpha.png --alpha-only

# Animated background removal (8-bit alpha APNG, transparent GIF, or ProRes 4444 alpha MOV)
.build/release/ben3-native remove-bg Models/ben3.pth Samples/two-frame.gif cutout.apng
.build/release/ben3-native remove-bg Models/ben3.pth Samples/two-frame.gif cutout.gif
.build/release/ben3-native remove-bg Models/ben3.pth Samples/two-frame.gif cutout.mov
```

### `infer`

Runs inference and writes a `1024×1024` grayscale alpha mask by default (backward-compatible with earlier scripts). Accepts all `remove-bg` flags.

```sh
.build/release/ben3-native infer [ben3.pth] <input> <output> [fp16|fp32|mixed] [options]
```

**Examples**

```sh
# 1024×1024 grayscale mask (lowest peak RAM: ~77 MB FP16)
.build/release/ben3-native infer Models/ben3.pth Samples/cat-domestic.jpg mask.png

# Full reference FP32 mask
.build/release/ben3-native infer Models/ben3.pth Samples/cat-domestic.jpg mask-fp32.png fp32

# Original-aspect-ratio grayscale mask
.build/release/ben3-native infer Models/ben3.pth Samples/cat-domestic.jpg mask-orig.png --original-size

# Animated grayscale mask GIF (lossless 256-level grayscale palette)
.build/release/ben3-native infer Models/ben3.pth Samples/two-frame.gif mask.gif
```

### `infer-batch`

Processes multiple `<input> <output>` pairs sequentially on one warm `BEN3Engine`. Rejects duplicate output paths and in-place input overwrites.

```sh
.build/release/ben3-native infer-batch [ben3.pth] [options] <in-1> <out-1> [<in-2> <out-2> ...]
```

```sh
.build/release/ben3-native infer-batch Models/ben3.pth --mode cutout \
  Samples/cat-domestic.jpg cat-cutout.png \
  Samples/flying-bird.jpg bird-cutout.png
```

### `serve` (Persistent JSONL Worker)

Initializes one warm `BEN3Engine` and serves newline-delimited JSON requests from `stdin` to `stdout` (flushing after every line), eliminating process startup and shader compilation overhead across requests.

```sh
.build/release/ben3-native serve [model] [--model <path>] [--no-download] [--precision fp16|fp32|mixed]
```

**Startup banner (`stdout`)**

```json
{"device":"Apple M1 Pro","format":"ben3-fp16","model":"/path/to/ben3-fp16.ben3","precision":"fp16","ready":true}
```

**Request schema (`stdin`, one JSON object per line)**

| Field | Type | Default | Description |
|---|---|---|---|
| `input` | `string` | required | Local path to input image or animated GIF/APNG. |
| `output` | `string` | required | Local output path (must not equal `input`). |
| `mode` | `string` | `"cutout"` | `"cutout"` (`"rgba"`, `"remove-bg"`) or `"mask"` (`"alpha"`). |
| `background` | `string` | `null` | Solid color (`"#RRGGBB"`, `"white"`, etc.) or `"transparent"`. |
| `decontaminate` | `bool` | `true` | Edge spill decontamination for cutout mode. |
| `originalSize` | `bool` | `false` | Resize mask output back to original oriented dimensions. |
| `command` | `string` | `null` | Send `{"command":"quit"}` to exit cleanly (EOF also exits cleanly). |

**Responses (`stdout`)**

```json
{"elapsedSeconds":1.353,"frames":1,"height":960,"mode":"cutout-solid","ok":true,"output":"/abs/path/out.jpg","width":1280}
{"error":"JPEG does not support transparency; use .png/.heic or pass --background #RRGGBB.","ok":false}
{"ok":true,"quit":true}
```

### Utility Commands

| Command | Description |
|---|---|
| `ben3-native info` | Print model architecture metadata, active Metal device, and local model cache status. |
| `ben3-native download-model [path] [--format fp16\|int8\|pth] [--force]` | Download `ben3.pth`, SHA-256 verify, repack (`fp16` default or `int8`), and delete temp `.pth`. |
| `ben3-native repack [src.pth] [out.ben3] [--format fp16\|int8] [--delete-source]` | Convert a local `ben3.pth` into a compact `.ben3` pack file (optionally removing `.pth`). |
| `ben3-native inspect [model]` | List all tensors, shapes, dtypes/layouts, and total parameter count (`.ben3` or `.pth`). |
| `ben3-native verify-weights [model]` | Verify full SHA-256 content integrity of `.ben3` packs or every tensor range in `.pth`. |
| `ben3-native encode [model] <input>` | Run the 12-layer DINOv3 encoder only and print the 4 feature tensor shapes. |
| `ben3-native prepare <input> <out.ben3f32>` | Write versioned little-endian `BEN3F32` normalized CHW float32 tensor. |

---

## Supported Formats

### Inputs
- Any still image supported by macOS ImageIO (`.jpg`, `.png`, `.heic`, `.tiff`, `.webp`, etc., up to 100 MP), automatically EXIF-oriented.
- Animated GIF and APNG inputs (up to 1000 frames), preserving per-frame delays (`[0.02 s, 10.0 s]`).

### Outputs

| Extension | Still `mask` | Still `cutout` | Animated `mask` | Animated `cutout` | Alpha Support |
|---|---|---|---|---|---|
| `.png` | 8-bit grayscale PNG | Straight 32-bit RGBA or 24-bit RGB PNG | Streaming 8-bit grayscale APNG | Streaming 32-bit RGBA or 24-bit RGB APNG | Full 8-bit alpha |
| `.apng` | Streaming 8-bit grayscale APNG | Streaming RGBA/RGB APNG | Streaming 8-bit grayscale APNG | Streaming RGBA/RGB APNG | Full 8-bit alpha |
| `.gif` | Streaming lossless 256-gray GIF89a | Streaming 255-color + transparent GIF89a | Streaming lossless 256-gray GIF89a | Streaming 255-color + transparent GIF89a | 1-bit transparency (`disposal=2`) |
| `.mov` | Streaming HEVC MOV | Streaming ProRes 4444 (alpha) or HEVC (solid) | Streaming HEVC MOV | Streaming ProRes 4444 (alpha) or HEVC (solid) | Full 8-bit premultiplied alpha (ProRes 4444) |
| `.heic` | Opaque HEIC | RGBA or RGB HEIC | Rejected (use animated format) | Rejected (use animated format) | Full 8-bit alpha |
| `.jpg` / `.jpeg` | Opaque JPEG | Requires `--background` (fails closed on alpha) | Rejected (use animated format) | Rejected (use animated format) | Opaque only |

---

## Precision Modes & Quality

Measured on Apple M1 Pro (116.1M parameters, release build):

| Model / Precision | Disk Size | Max RSS (`infer` cat) | Peak Footprint | Wall Time | `cat-domestic.jpg` vs FP32 (`ben3.pth`) | Recommended Use |
|---|---:|---:|---:|---:|---|---|
| **`ben3-fp16.ben3`** *(default)* | **230.5 MB** | **124.3 MB** | 228.1 MB | **0.86 s** | `RMSE 0.00060` (`0.15` gray levels) | Default for all still/animated work (indistinguishable on 4K displays, zero-copy mmap, lowest latency). |
| **`ben3-int8.ben3`** *(group-64 INT8)* | **123.9 MB** | **95.6 MB** | 205.1 MB | **1.32–1.38 s** | `RMSE 0.00610` (`99.96%` fg agreement; `flying-bird`: `0.0154`) | Smallest disk & RSS footprint (`73.3%` smaller than `.pth`); slight softening possible on ambiguous backgrounds. |
| `ben3.pth` (`mixed`) | 464.5 MB | 546.6 MB | 347.6 MB | 3.16 s | `RMSE 0.00013` | Near-FP32 accuracy with FP16 conv weights and FP32 activations (requires `ben3.pth`). |
| `ben3.pth` (`fp32`) | 464.5 MB | 567.4 MB | 384.2 MB | 2.04 s | Reference | Mathematical reference parity (requires `ben3.pth`). |

### Verified End-to-End Benchmarks (M1 Pro, Release, `/usr/bin/time -l`)

Measured with warm `MTLBinaryArchive` shader cache on Apple M1 Pro:

| Workload | Output | Max RSS | Peak Footprint | Wall Time |
|---|---|---:|---:|---:|
| `encode` (`cat-domestic.jpg`, FP16) | 4 DINOv3 feature maps | **41.8 MB** | **76.4 MB** | **0.56 s** (`0.03 s` CPU) |
| `infer` (`cat-domestic.jpg`, FP16) | `1024×1024` mask PNG | **124.3 MB** | **228.1 MB** | **0.86 s** (`0.07 s` CPU) |
| `remove-bg` (`cat-domestic.jpg`, FP16) | `1280×960` RGBA PNG + decontam | **124.4 MB** | **239.5 MB** | **0.95 s** (`0.11 s` CPU) |
| `remove-bg` (`flying-bird.jpg`, FP16) | `4111×2912` (12 MP) RGBA PNG + decontam | **207.6 MB** | **242.1 MB** | **1.37 s** (`0.57 s` CPU) |
| `remove-bg` (`two-frame.gif` → `.apng`, FP16) | 2× `256×256` RGBA APNG | **160.2 MB** | **292.1 MB** | **1.55–1.83 s** (`0.07 s` CPU) |
| `serve` (5 warm requests: 3× cat, 12 MP bird, GIF) | Cutouts & APNG | **332.7 MB** | **420.9 MB** | **cat `0.82–0.83 s` · bird `1.13 s` · GIF `1.80 s`** |
| `remove-bg` (`cat-domestic.jpg`, INT8) | `1280×960` RGBA PNG + decontam | **86.1 MB** | **215.3 MB** | **1.32 s** (`0.13 s` CPU) |
| `remove-bg` (`flying-bird.jpg`, INT8) | `4111×2912` (12 MP) RGBA PNG + decontam | **185.2 MB** | **230.9 MB** | **1.35 s** (`0.60 s` CPU) |
| `repack` (`ben3.pth` → FP16 / INT8) | Byte-exact `.ben3` pack | ~500–516 MB | — | **1.16 s** (FP16) / **3.54 s** (INT8) |

*CPU hot-path microbenchmarks (M1 Pro, release)*: 12 MP RGBA PNG encode (`FastPNGCodec`) `0.137 s` vs ImageIO `0.740 s` (`5.4×` faster, `1.16×` file size); `BackgroundContamination.clean` 1024² adversarial `~0.05 s` (was `3.7–4.9 s`); `BEN3MaskRefinementEditor.influences` 64-pt 1024² `~0.01 s` (was `0.36 s`).

---

## Embedding `BEN3Kit` in Swift

Add this package as a local SwiftPM dependency and depend on the `BEN3Kit` library product:

```swift
import BEN3Kit
import Foundation

// Auto-discovers packed .ben3 or .pth in ./Models/ or ~/Library/Application Support/BEN3Native/,
// downloading and repacking to FP16 .ben3 on first run (or pass `checkpointURL:` explicitly).
let engine = try BEN3Engine(precision: .fp16, autoDownload: true)

// Transparent RGBA cutout with edge decontamination
let cutout = try engine.process(
    inputPath: "/path/to/photo.jpg",
    outputPath: "/path/to/cutout.png",
    mode: .cutout(background: nil, decontaminate: true)
)

// Solid white background JPEG
_ = try engine.process(
    inputPath: "/path/to/photo.jpg",
    outputPath: "/path/to/cutout-white.jpg",
    mode: .cutout(background: .white, decontaminate: true)
)

// Raw 1024x1024 grayscale alpha bytes (1,048,576 bytes)
let mask1024: Data = try engine.predictMask(imagePath: "/path/to/photo.jpg")
```

**Public `BEN3Kit` Types**

- `BEN3Engine`: Warm Metal inference engine (`init(checkpointURL:precision:convCacheEnabled:)`, `init(precision:autoDownload:autoDownloadFormat:progressHandler:)`, `modelFormatDescription`, `packFormat`, `predictMask(imagePath:frameIndex:)`, `process(inputPath:outputPath:mode:)`, `processBatch(pairs:mode:)`, `purgeTransientCaches()` (releases scratch heaps and the decoder prepared-conv cache), `processOneShot(...)`, `inspectCheckpoint(url:)`, `verifyCheckpointWeights(url:)`, `encodeFeatureShapes(...)`, `defaultMetalDeviceName()`).
- `BEN3ModelStore`: Model discovery, streaming SHA-256 downloader, and `.ben3` repacker (`defaultModelURL`, `expectedSHA256`, `expectedByteCount`, `defaultModelFileURL(for:)`, `defaultPackedModelFileURL`, `findExistingModelURL(...)`, `resolveModelURL(...)`, `downloadPreparedModel(...)`, `repackModel(...)`, `downloadModel(...)`, `sha256Hex(ofFileAt:)`).
- `BEN3PackFormat` (`.fp16`, `.int8`), `BEN3ModelFormat` (`.fp16`, `.int8`, `.pth`), `BEN3RepackResult`.
- `BEN3Precision`: `.fp16`, `.fp32`, `.mixed`.
- `BEN3OutputMode`: `.mask(originalSize: Bool)`, `.cutout(background: BEN3RGBColor?, decontaminate: Bool)`.
- `BEN3RGBColor`: `init(r:g:b:)`, `.white`, `.black`, `parse(_:)`.
- `BEN3ProcessResult`, `BEN3InspectionSummary`, `BEN3ModelSpec`.
- `ImagePreprocessor` (`ImageSourceSession`, `PreparedImage`, `PreparedRGBA8Image`, `FullResolutionFrame`).
- `ImageCompositor` (`resizeMask`, `decontaminateForeground`, `compositeCutout`, `compositeCutoutInPlace`, `writeStillImage`).
- `MaskPNGWriter`, `MaskGIFWriter`, `StreamingAPNGWriter`, `StreamingColorGIFWriter`, `StreamingMOVWriter`.

---

## Direct RGBA frame API (no files)
`BEN3Engine.processFrames(_:mode:tightHead:headOverride:temporalConsistency:backgroundCleanup:guidance:emit:)` and the single-frame `processFrame(_:mode:tightHead:headOverride:guidance:)` accept caller-supplied `BEN3RGBAFrame`s (row-major RGBA8, straight alpha, durations in seconds) and emit `BEN3CompositedFrame`s through a callback. No file I/O, no intermediate APNG/GIF, and neither package depends on the other — feed the emitted frames to `APNGCrushKit`'s `APNGEncoder.encode(frames:width:height:alphaLayout:options:)` (durations × 100 → centiseconds) for stickers.

### Foreground guidance

`BEN3Guidance` carries normalized foreground/background points and/or a rough region, in source-frame pixel space (`x`/`y` in `0...1`, top-left origin, before any 1024² letterbox). Guidance only re-scores the three candidate heads the model already produces — it never paints, crops, multiplies alpha, or conditions the model. `headOverride`/`tightHead` still wins; with no guidance the classifier's choice is byte-identical. Per-frame guidance is not yet exposed: one `BEN3Guidance` applies to every frame of a `processFrames` call.

### Interactive mask refinement

`BEN3MaskRefinementEditor` refines cutouts after inference — no
re-run, no model load. Run `processFrames` once with
`.cutout(background: nil, ...)` and hand the sources plus the
emitted frames to the editor. The host owns cropping, UI, and
gestures; the editor only knows normalized stroke points
(top-left origin, `y` down, in source-frame pixel space).
Erase and restore strokes use a round brush (`radius` is a
fraction of the frame's shorter side, so it stays round on
non-square frames; `hardness` feathers the edge). Restore takes
RGB from the original source pixels, bounded by the source
alpha, and never touches dimensions or durations. `previewStroke`
edits a copy for low-latency dragging; `applyStroke` commits.
Commits and undo are incremental (only the frames a stroke
touches are rewritten) and byte-identical to replaying the
whole stroke log. `applyStroke(_:toFrames:)` applies one
stroke in fixed source coordinates to a whole frame range as
a single undo operation — the right tool for stationary
background leaks, distinct from tracked propagation.
Propagation is opt-in and short-range: each neighbour is matched
to the previous frame by a 5×5 patch offset, must be
confident *and* unambiguous, and the chain stops on a cut or
occlusion; propagated strokes never override manual edits.

```swift
import BEN3Kit
import APNGCrushKit

let engine = try BEN3Engine(checkpointURL: modelURL, precision: .fp16)
var cutouts: [BEN3CompositedFrame] = []
try engine.processFrames(sources, mode: .cutout(background: nil, decontaminate: true)) {
    cutouts.append($0)
}
let editor = try BEN3MaskRefinementEditor(sources: sources, initialFrames: cutouts)

// Build a stroke from gesture points. Coordinates are
// normalized (0...1, top-left origin, y down) in source-frame
// pixel space; radius is a fraction of the shorter side.
// Convert view-space points to normalized here, then feed
// the accumulated polyline as one stroke per gesture.
func stroke(points: [BEN3GuidedPoint], mode: BEN3BrushMode,
            radius: Double = 0.04, hardness: Double = 0.75) -> BEN3BrushStroke {
    BEN3BrushStroke(points: points,
                    settings: BEN3BrushSettings(mode: mode, radius: radius, hardness: hardness))
}

// Live preview while dragging (does not commit).
let preview = try editor.previewStroke(stroke, onFrame: currentFrame)
// Commit on release, with opt-in propagation to neighbours.
_ = try editor.applyStroke(stroke, onFrame: currentFrame,
                           propagation: .init(enabled: true, maxFrames: 3))
// Stationary leak: same stroke on every frame, one undo op.
_ = try editor.applyStroke(stroke, toFrames: 0...(sources.count - 1))
// Undo drops the most recent operation (propagation included).
_ = editor.undo()

// Export the *current* edited frames through APNGCrushKit
// (durations × 100 → centiseconds).
let edited = editor.frames()
let frames = edited.map {
    RGBAFrame(pixels: [UInt8]($0.pixels),
              delayCentis: max(1, Int(($0.duration * 100).rounded())))
}
let result = try APNGEncoder.encode(
    frames: frames, width: edited[0].width, height: edited[0].height,
    options: APNGEncodeOptions(quality: .sticker))
try result.data.write(to: exportURL)
```

## Architecture Summary

- **Zero `MPSGraph`**: Custom MSL compute kernels (`Sources/BEN3Kit/MetalKernels.swift`) paired with `MPSMatrixMultiplication` (encoder GEMMs & FP32 reference convs) and `MPSCNNConvolution` (FP16/mixed DPT convs).
- **Unified `MTLHeap`**: Single `48 MiB` (FP16) / `88 MiB` (FP32 & mixed) tracked heap with encoder feature buffers (`f0..f2`) pre-allocated at the bottom of the heap so the upper workspace frees into one contiguous block for DPT, and immediate `makeAliasable()` slot recycling.
- **Strip-tiled DPT**: `resize_layers.3` as a full conv for FP16 packs unless `--precision fp32` (otherwise 4×256-channel quarters); Scale 2 in 1 strip (FP16) / 4 strips (FP32 & mixed); Fine + Tail fused into 4 Fine strips × 4 sub-strips (16 Tail units) with a standalone `.private` `path1` intermediate (256×256×256) and fused `mask_head.2` 1×1 + sigmoid + `UInt8`.
- **Encoder attention & caches**: Direct-L1 head-contiguous FlashAttention-2 (zero threadgroup barriers) on zero-copy mmap pack weights; `MTLBinaryArchive` shader cache keyed by device, OS, precision, and MSL hash. PNG/APNG encoding is parallel-striped `zlib` (`FastPNGCodec`), and `.ben3` pack export prepares tensors in parallel (window of 4).
- **Note on checkpoint scope**: `Models/ben3.pth` is the public hypothesis-generator checkpoint from [PramaLLC/BEN3](https://github.com/PramaLLC/BEN3) (3 candidate masks + scorer); it does not include PramaLLC's commercial fusion stage.
