# BEN3 Native

A native macOS port of [BEN3](https://backgrounderase.com/research/ben3), with no Python, Core ML, or MPSGraph runtime. Compute runs directly on Metal compute shaders plus Metal Performance Shaders (MPS) GEMM and convolution kernels; ImageIO and Accelerate handle image preparation.

## Ported

- Memory-maps either compact native `.ben3` weight packs (`ben3-fp16.ben3` at **230.5 MB** or group-64 `ben3-int8.ben3` at **123.9 MB**, with pre-folded BatchNorm, pre-remapped ConvTranspose, and OHWI conv layouts) or the raw `464.5 MB` PyTorch `.pth` ZIP archive directly in Swift without Python or external unzip subprocesses.
- Runs the 12-layer DINOv3 ViT-B/16 encoder (chunked streaming weights, zero-copy mmap packs, direct-L1 head-contiguous FlashAttention-2, RoPE/LayerNorm/GELU kernels, and per-channel INT8 cached intermediate features in `fp16`) and strip-tiled DPT decoder (folded BatchNorm, PixelShuffle upsampling, 1-strip Scale 2, fused 4-strip Fine + 16-strip Tail mask heads with a standalone `.private` `path1` intermediate, and an `MTLBinaryArchive` shader cache) on a single unified `MTLHeap` (`48 MiB` FP16 / `88 MiB` FP32 & mixed). PNG/APNG output uses parallel-striped `zlib` encoding, and pack export prepares tensors in parallel.
- Uses ImageIO and Accelerate to orient and resize images to a compact `4 MiB` `RGBA8` buffer (ImageNet-normalized on GPU during patch embedding), with overlapped first-frame prefetch.
- Outputs either grayscale alpha masks (`1024×1024` or original oriented dimensions via `--original-size`) or full-resolution background-removed cutouts (transparent RGBA or solid `--background #RRGGBB`) with fast foreground color decontamination along semi-transparent hair/fur/feather edges.
- Streams animated masks and cutouts in `O(1)` memory to lossless APNG (`.png`/`.apng`, full 8-bit alpha), GIF89a (`.gif`), or QuickTime `.mov` (Apple ProRes 4444 with alpha, or HEVC with solid background).
- Ships both the embeddable `BEN3Kit` Swift library (`BEN3Engine`, `BEN3ModelStore`) and the `ben3-native` CLI, including automatic first-run download + FP16 `.ben3` repack (deleting the temporary `.pth`), optional INT8 repack, and a persistent `serve` JSONL worker mode that keeps the Metal runtime warm across requests.

## Build

    distill swift build -c release
    distill swift test

Requires macOS 14 or newer and a Mac with an available Metal device.

## Usage

See [REFERENCE.md](REFERENCE.md) for the complete CLI flag, `serve` JSONL protocol, format matrix, benchmark, and `BEN3Kit` Swift API reference.

    # Download ben3.pth, SHA-256 verify, repack to FP16 (~230.5 MB), and delete the temporary .pth:
    # (Auto-runs on first use if no local model exists; pass --int8 for ~123.9 MB or --pth to keep FP32.)
    .build/release/ben3-native download-model
    .build/release/ben3-native download-model --int8

    # Or repack an existing local ben3.pth directly (pass --delete-source to remove the .pth after verifying):
    .build/release/ben3-native repack Models/ben3.pth --format fp16
    .build/release/ben3-native repack Models/ben3.pth --format int8

    .build/release/ben3-native info
    .build/release/ben3-native verify-weights

    # Background removal (full original resolution, transparent RGBA PNG + edge decontamination)
    .build/release/ben3-native remove-bg input.jpg cutout.png
    .build/release/ben3-native remove-bg input.jpg cutout-white.jpg --background #ffffff
    .build/release/ben3-native remove-bg input.jpg alpha.png --alpha-only

    # Animated background removal (smooth 8-bit alpha APNG, transparent GIF, or ProRes 4444 MOV)
    .build/release/ben3-native remove-bg input.gif cutout.apng
    .build/release/ben3-native remove-bg input.gif cutout.gif
    .build/release/ben3-native remove-bg input.gif cutout.mov

    # Grayscale alpha masks (1024×1024 default, or --original-size)
    .build/release/ben3-native infer input.jpg mask.png
    .build/release/ben3-native infer input.jpg mask-orig.png --original-size
    .build/release/ben3-native infer input.gif mask.gif

    # Batch & persistent warm worker (explicit [model] or --model <path> also supported everywhere)
    .build/release/ben3-native infer-batch --mode cutout in-1.jpg out-1.png in-2.jpg out-2.png
    .build/release/ben3-native serve

No Python or Core ML conversion is required. On first run (or via `download-model`), `ben3-native` streams the official PyTorch `ben3.pth` from Hugging Face, verifies its SHA-256, repacks it in Swift into `~/Library/Application Support/BEN3Native/ben3-fp16.ben3` (**230.5 MB**, 50.4% smaller, **bit-identical** to runtime FP16 with ~75 MB peak RAM and half the CPU load), and deletes the temporary `.pth`. Pass `--format int8` / `--int8` for a **123.9 MB** (73.3% smaller, group-64 INT8) pack, or `--format pth` / an explicit `ben3.pth` when `--precision fp32` or `mixed` is required.

In `serve` mode, `ben3-native` initializes one warm `BEN3Engine`, prints `{"device":"...","format":"ben3-fp16","model":"...","precision":"fp16","ready":true}`, and processes newline-delimited JSON requests (`{"input":"...","output":"...","mode":"cutout","background":"#ffffff","decontaminate":true,"originalSize":true}`) until EOF or `{"command":"quit"}`. Embed `BEN3Kit` directly in macOS apps via Swift Package Manager (`import BEN3Kit` / `try BEN3Engine()`).

Animated inputs are processed one frame at a time (up to 1000 frames), streaming each encoded frame directly to disk so memory stays flat across frame counts. BEN3 predicts frames independently without temporal smoothing.

`verify-weights` reads and validates each tensor payload in the checkpoint. `inspect` lists tensor names and shapes. `prepare` writes a little-endian `BEN3F32` header, `UInt32` version, width, height, channel count, then planar float32 RGB values.

`Models/ben3.pth` is the public hypothesis-generator checkpoint from [PramaLLC/BEN3](https://github.com/PramaLLC/BEN3). The public release does not include the commercial fusion stage; use remains subject to the MIT license and third-party DINOv3 terms.
