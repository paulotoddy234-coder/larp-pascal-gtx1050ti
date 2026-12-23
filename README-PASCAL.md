# larp-pascal-gtx1050ti (`v0.3.0`)

Open-source compatibility layer tuned for **GPUs without hardware mesh shaders and without DXR 1.1** (tested on **GTX 1050 Ti 4 GB + 4-core CPU + 8 GB RAM + HDD**), built on **VODKA (`0.8.1` + `0.9.0` fixes)** and **cgz12345's Vodka Legacy (`v0.8.11`)**, plus low-VRAM, low-RAM, and HDD-to-SSD pack read-cache optimizations.

**This repository contains no game files, game code, game assets, saves, or proprietary SDK binaries.** Supply your own copy of the Xbox Series title. Licensed under **GPL-3.0-or-later**.

## Highlights (`v0.3.0`)
- **Vodka `0.8.1` + Vodka Legacy `v0.8.11` engine base** with native no-mesh-shader emulation, no-RT shader replacements (`no-ray/`, `no-ray64/`, `heap-2097152/`, `nvidia-od/`), fast 6-tap ambient diffuse resolve, and `prepare-shaders` pre-translation.
- **Vodka `v0.9.0` stability & CPU/GPU fixes**: root-signature delta elision (`LARP_MESH_ROOT_DELTA=1`), scoped mesh-emulation barriers (`LARP_MESH_SCOPED_BARRIERS=1`), fast ambient resolve (`LARP_AMBIENT_FAST_RESOLVE=1`), VRAM/slab & residency fixes (`LARP_RESIDENCY_IDLE_LOW=1`, `LARP_COPY_SLAB_BUDGET=1`), and startup/audio/streaming fixes.
- **Low-VRAM 4 GB / 6 GB knobs** (opt-in via `LARP_*`):
  - `LARP_MESH_ARENAS=2`, `LARP_MESH_ARENA_MB=64`, `LARP_MESH_EMU_MB=4`
  - `LARP_MESH_EMU_DEFER_PS_STORES=1` (batched PS-store emulation without immediate per-draw flushes)
  - `LARP_SHADOW_CARD_MAX_MB=128`, `LARP_CARD_HEAP_MB=16`, `LARP_TEX_BLOCK_MB=16`
  - `LARP_GEOMETRY_CHUNK_MB=1`, `LARP_POOL_PACK=1`, `LARP_STREAM_TOTAL_CAP=1`, `LARP_ALIAS_OVERLAP_LIMIT=0`, `LARP_OWNED_SLAB_SLACK_MB=8`, `LARP_KEPT_MIPS_MB=0`
  - `LARP_SKIP_SHADOW_MESH=far` (also supports `sun` / `smart3`)
- **Low-RAM 8 GB knobs** (opt-in via `LARP_*`):
  - `LARP_TITLE_MEMORY=title`, `LARP_XMEM_LAZY_PHYSICAL=1`
  - `LARP_PC_HEAP_MB=16`, `LARP_SCRATCH_SPARE_MB=16`, `LARP_SNAPSHOT_POOL_MB=8`, `LARP_PIECES_UPLOAD_MB=8`, `LARP_DSTORAGE_QUEUE_MB=32`, `LARP_DSTORAGE_STORE_ZLIB=0`
- **HDD-to-SSD Pack Read Cache** (opt-in via `LARP_*`):
  - `LARP_READ_CACHE_PACK=1` + `LARP_READ_CACHE_GB=<n>`: single-file `pack.bin` + `index.bin` container with S3-FIFO eviction on SSD (eliminates NTFS fragmentation and random HDD seeks).
  - `LARP_READ_CACHE_RAM_MB=256`: bounded Clock-LRU in-RAM hot block cache.
  - `LARP_DSTORAGE_ELEVATOR=1`: SSD fast-lane + HDD C-SCAN elevator scheduler for DirectStorage misses.
- **LarpPascalLauncher (`v0.3.0`)**: one-click graphical installer & launcher (auto-detects GPU/VRAM/RAM/HDD, downloads Agility SDK + FSR 3.1 + SHA-256 verified `larp.exe` & `shader-replace.zip`, runs `prepare-shaders`, and applies the recommended `v0.3.0` profile automatically).

## Quick Start
1. Download **`LarpPascalLauncher.exe`** from [**Releases**](https://github.com/paulotoddy234-coder/larp-pascal-gtx1050ti/releases/latest) (recommended — handles everything automatically), or download `larp.exe`, `shader-replace.zip`, and `SHA256SUMS.txt` for manual setups.
2. Run shader pre-translation once via the launcher (**Pré-carregar shaders**) or CLI:
   ```powershell
   .\larp.exe prepare-shaders "D:\Path\To\Game" --console series-s --prepare-mode fast
   ```
3. Launch the game via the launcher (**Jogar**) or CLI with `--console series-s --stream-budget 1500`.

## Building from Source
Requires Rust (`rust-toolchain.toml`), MSVC build tools, and Windows SDK (`dxc`):
```powershell
cargo build --release -p larp --bin vodka
```
The compiled binary (`target\release\vodka.exe`) is distributed as `larp.exe` alongside `target\shader-replace\`.

## Credits
- **VODKA** (`skuza-oss/vodka`), **Vodka Legacy** (`cgz12345/vodka-legacy`), **LarpCity / CNF**, **Vice-Pascal** (`balci3/Vice-Pascal`), **Old Wolf** (`bymsec/victory-rx580`), **spoffer**, and community contributors.
- Everything remains **GPL-3.0-or-later** (`LICENSE`).
