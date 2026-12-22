# larp for Pascal / no-mesh-shader GPUs (GTX 1050 Ti tested)

This is **LarpCity's larp** (v1.3.1-rc.3, GPL-3.0-or-later) merged with community optimizations so that it runs
an Xbox Series title you own on **GPUs without mesh shaders and without DXR 1.1**, tested on a
**GTX 1050 Ti 4 GB + i5-6500 (4 cores) + 8 GB RAM**. It contains **no game files, code or assets**.

Honest numbers on that PC (`1664x936`, Series S profile, FSR 3.1 Ultra Performance + MVFG 4x):
- **`auto-v18-v023-pack` (`tree_quality=medium`, v0.2.3 default)**: **9.95 real median FPS** (`10.0` walk med / `p25 8.90–9.00`, **10.60** in 2000–3500 draws, **9.90** / `p25 9.00` in heavy 3500–5500 draws `[+8.8% med / +12.5% p25 vs v0.2.2]`, **8.40** / `p25 8.00` in 5500+ draws `[+6.3%]`), **-16% overall CPU prep (`15.4 -> 12.9 ms`)** and **-23% prep in 3500–5500 (`17.3 -> 13.3 ms`)**, **-50% severe hitches >=1 s (`8 -> 4`, worst `1992 -> 1567 ms`)**, **-63 s faster boot-to-world**, **-0.8 GB system commit** (`+890 MB` free RAM), clean 3D trees and **0 GPU errors** (zero preload needed from v0.2.0–v0.2.2).
- **`auto-v16-vodka077-lean` (`tree_quality=medium`, v0.2.2)**: **9.55 real median FPS** (`9.6` walk med, **10.70** / `p25 10.00` in 2000–3500 draws, **9.10** in 3500–5500 draws, **7.90** / `p25 7.40` in 5500+ draws, ~31–62 fps displayed with MVFG 4x), crisp 3D trees, **-35% GPU queue wait** (`2.6 -> 1.7 ms`), **-26% post-world hitches (`102 -> 75`)**, **-65% pager hitches (`79 -> 28`)**, **-0.7 GB RAM Commit (`13.8-14.0 -> 12.9-13.3 GB`)**, and **-30+ MB bind scratch (`95 -> <57-64 MB`)**.
- **`auto-v11` (`tree_quality=medium`, v0.2.1)**: **9.30 real median FPS** (10.70 in 2000–3500 draws, 9.05 in 3500–5500 draws), `102` post-world hitches (`79` pager), `gpu_queue 2.6 ms`.
- **`auto-v4-936p` (`tree_quality=low`)**: **10.2 real median FPS** (p25 **9.5**, max **15.2**, **10.2** in heavy 3500–5500 draw scenes), `82` post-world hitches.

## What is in here (on top of upstream LarpCity)
- **Old Wolf's Mesh-as-VS (`LARP_MESH_VS=1`)** (from `bymsec/victory-rx580` `84b3f22`) + **Deferred PS-store batching (`LARP_MESH_EMU_DEFER_PS_STORES=1`)** (from `balci3/Vice-Pascal` `d601372`): translates mesh emulation into an index-only compute prepass + standard vertex shader, using **0 extra VRAM** and eliminating immediate per-draw flushes (`imm=0`).
- **cgz12345's no-mesh patch** (`github.com/cgz12345/larp-nomesh-patch`, including `263f263`, `1c12db3`, `9ece0cd`, `fe96bba`): fallback mesh emulation in compute + unpack vertex shader with native barycentrics/PSV0/aliasing fixes.
- **spoffer's no-RT shader replacements** (`git.gtahub.st/spoffer/larp-gtx-edition`): 64 `no-rt/` ray-query compute replacements (`target/shader-replace/no-rt/<hash>.compute.dxil`), selected automatically when DXR 1.1 is absent (`LARP_NO_RT_REPLACE=0` to disable), plus size-aware texture trim and raw UAV zero-element fix.
- **CPU & Zero-Hitch Pack (all opt-in, off by default)** (ported from `skuza-oss/vodka` `bcda79b` + `balci3/Vice-Pascal` `d601372` + LarpCity `#5145`/`#4362`):
  - `LARP_CLZERO_PATCH=1`: patches console CLZERO loops into native thunks (fixes CPUs without hardware CLZERO like Intel i5-6500).
  - `LARP_PAGER_BACKOFF=1`: backs off guest pager spinning on exhausted memory/budget.
  - `LARP_MT_DETILE=1`: multi-threaded texture detiling (`larp-formats`).
  - `LARP_HEAPFEED_SHARDS=1`: 8-shard lock-free graphics heap feed queues.
  - `LARP_TEX_ARENA_SERIAL=1`: serializes texture upload arena allocation (`ARENA_MAKE`), preventing thundering-herd stalls.
  - Optional (off by default, test per hardware): `LARP_QUERY_POOL=1`, `LARP_ASYNC_LOG=1`, `LARP_DSTORAGE_URGENT=1` (from `skuza-oss/vodka` `v0.7.6` `3f1f5ef` / `19c68e6`: query chunk pool cap 32, bounded non-blocking stderr log, reader-0 aged read boost + Win32 error 1450 retry — on our GTX 1050 Ti + i5-6500 + HDD, `auto-v11` with `tree_quality=medium` + all 3 flags cut `dstorage` hitches `70 -> 26` and max hitch `1467.8 -> 1151.5 ms` with `9.30` med FPS; on `tree_quality=low`, `auto-v13` reached `10.40–10.50` med FPS with `112` world hitches / `p25 8.50`, whereas `auto-v14` without `DSTORAGE_URGENT` dropped to `8.80` med — keep `auto-v4-936p` (`10.20` med / `9.50` p25) as baseline and opt into these when prioritizing HDD hitch reduction), `LARP_OPUS_ASYNC=1`, `LARP_LASTING_LIVE_WAIT_MS=<ms>` (from Old Wolf `533901a`), `LARP_PACK_COPIES=1` (AMD <= 8 GB only — **do not enable on NVIDIA**), `LARP_MIP_BIAS` (`auto` / `auto-soft` / `<offset>`, from `baianoleek2/acontese-amd-legacy` — for **6 GB+ cards only**; **do not enable on 4 GB cards** as negative bias overflows streaming VRAM), `LARP_RENDER_SIZE_ALIGN=1` (from `baianoleek2/acontese-amd-legacy`, avoids half-width white blowouts), `LARP_FSR_RCAS` (`<0..1>` / `on` / `hdr` + `LARP_SHARPEN_MODE=rcas|cas`, HDR-safe perceptual Reinhard sharpening from `baianoleek2/acontese-amd-legacy` / `vodka` — off by default; **not recommended on GTX 1050 Ti 4 GB / i5-6500** where extra scratch pass & stalls dropped FPS `10.20 -> 6.40` with minor speckles), `LARP_READ_CACHE_READAHEAD=<0..16>`, `LARP_READ_CACHE_HDD_SERIAL=1` (diagnostic only — leave off when streaming across multiple `.rpf` files), `LARP_TEX_DRAIN_MAX_MS/MB/UPLOADS`.
- **Vodka v0.7.7 VRAM & CPU Pack (all opt-in, off by default)** (ported from `skuza-oss/vodka` `6cf4b1b`, `7132b81`, `41441a0`, `f6426ea`, `2898e85`; zero shader/cache changes):
  - **Recommended on 4 GB / 8 GB (`v0.2.2` / `auto-v16-vodka077-lean`)**:
    - `LARP_GEOMETRY_TILE_HEAPS=1`: isolates 4 MiB streamed geometry chunks into dedicated 16 MiB card tile heaps (`Kind::CardGeometryTiles`) so they stop pinning transient frame buffer heaps.
    - `LARP_SPARSE_PRESSURE_UNMAP=1`: lock-free `NEXT_IDLE_US` fast-path + shortens sparse chunk idle unmap from 2.0 s to 0.5 s when VRAM is over budget.
    - `LARP_BIND_SPARE_TRIM=1`: trims two-window cold bind/scratch chunks off-thread on a dedicated worker even during cooldown (`95 -> <57-64 MB`).
    - `LARP_PAGER_YIELD_TIER=1`: 3-tier bounded pager refusal backoff (`1..=16` spin -> `17..=64` yield -> `>64` 1 ms bounded wait), cutting pager hitches `79 -> 28` (`-65%`).
    - `LARP_LAZY_SPARE_LIST=1`: acquires replacement `HostList` lazily on `reset()` instead of eagerly on every `detach()`, saving host list memory and Commit (`-0.7 GB`).
  - **Optional / OFF in 4 GB preset** (tested in `auto-v15-vodka077` vs `auto-v16-vodka077-lean`):
    - `LARP_COPY_SLAB_REUSE=1`: 4 MiB reusable copy slabs with GPU `CopyBufferRegion` zero-fill + safe `retire(tag.slot)` (F1) and A1 growth policy — saved ~0 MB on our 4 GB preset (where `LARP_OWNED_SLAB_SLACK_MB=16` already caps dead slack) while adding extra copy-queue lists and `Signal/Wait` latency (`gpu_queue 1.7 -> 3.3 ms`).
    - `LARP_COALESCE_MIXED_BARRIERS=1`: ordered mixed enhanced barrier coalescing (`T_prefix -> G -> T_suffix`) on `HostList` — adds per-barrier mutex/COM-clone CPU overhead on direct-recording lists (`prep_ms +1.3..+2.6 ms` on i5-6500); leave off on 4-core CPUs.
- **v0.2.3 Zero-Preload CPU / GPU / Audio Pack (all opt-in, off by default)** (ported from `CheatoOfficial/pascalvodka` `7e11294` / `4d323f0` / `da2d8a6` + `skuza-oss/vodka` `c4a948a` / `fcffdc1` / `2b49376`; zero shader/cache changes):
  - `LARP_DISABLE_ECOQOS=1`: opts `larp.exe` out of Windows 11 EcoQoS execution-speed power throttling (crucial when running at `BelowNormal` priority on 4-core CPUs) while preserving the 1 ms mixer timer opt-out with independent fallback on older Windows builds.
  - `LARP_MIPS_DEFER_SENT=1`: batches `mips::sent` per submission and defers `MIPS` lock acquisition onto a lightweight `"larp-mip-sent"` worker on contention so `Host::texture_send` never blocks.
  - `LARP_XMA_SIMD=1`: 64-bit XMA bit reservoir, wide 64-bit frame read, bit-exact runtime-detected x86_64 AVX2/SSE2 PCM packing, and two-slice little-endian ring copy.
  - `LARP_DSP_SIMD=1`: runtime-detected x86_64 AVX2+FMA 1024-pt FFT/R2C/C2R and 4-way unrolled partitioned convolution MAC + silent-block skipping.
  - `LARP_SCOPED_CARD_BARRIERS=1`: replaces legacy `ResourceBarrier` transitions and unscoped UAV barrier in `card_constants_at` with scoped D3D12 Enhanced Buffer Barriers (no `SYNC_ALL` / `ACCESS_COMMON`).
  - `LARP_FSR_NATIVE_FULL=1`: renders native (`scale == 1.0`) FSR/DLSS at the full output rectangle (`1920x1080` instead of stretching `1920x1072`) while keeping scaled modes 16-pixel aligned.
- **SSD Read Cache v2 (`LARP_READ_CACHE_GB=<n>` + `LARP_READ_CACHE_V2=1`)**: keeps raw DirectStorage file reads in `<cache>/readcache` (64 KiB blocks, RAM pending hits, Clock LRU, 16-block coalescing, 4-block readahead, 2 sharded writer threads) for games stored on slow/failing HDDs. Game files are only read.
- **Low-VRAM & Low-RAM knobs** (all off unless set): `LARP_MESH_EMU_COMPACT=0`, `LARP_MESH_EMU_SLOTS=32`, `LARP_MESH_EMU_MB=4`, `LARP_CARD_HEAP_MB=16`, `LARP_TEXHEAP_BLOCK_MB=16`, `LARP_OWNED_SLAB_SLACK_MB=16`, `LARP_SHADOW_CARD_MAX_MB=128`, `LARP_KEPT_MIPS_MB=0`, `LARP_XMEM_LAZY_PHYSICAL=1`, `LARP_PC_HEAP_MB=16`, `LARP_SCRATCH_SPARE_MB=16`, `LARP_SNAPSHOT_POOL_MB=8`, `LARP_PIECES_UPLOAD_MB=8`, `LARP_DSTORAGE_QUEUE_MB=32`, `LARP_TITLE_MEMORY=title`, `LARP_RESIDENCY_PRIORITY=0`, `LARP_TEXTURE_AT_CACHE=1`, `LARP_COPY_MEMO=1`.
- **Shade without RT & Shadows**: `LARP_AMBIENT_SKY=1.0 LARP_AMBIENT_SCALE=2 LARP_AMBIENT_AO_SAMPLES=4 LARP_AMBIENT_EVERY=4 LARP_AMBIENT_SPECULAR=0`, `LARP_SKIP_SHADOW_MESH=far` (also supports Vice-Pascal's opt-in `sun`/`sunonly`/`sun=N` and `smart3`/`smart3=N`; keep `far` on GTX 1050 Ti — `sun` hit `10.20` med FPS with `tree_quality=medium` in `auto-v12-beauty-sun` but increased hitches `82 -> 106` and added shaded speckles).

## Recommended Settings on GTX 1050 Ti 4 GB + 8 GB RAM (`v0.2.3` / `auto-v18-v023-pack` champion)
```powershell
$env:LARP_RESOLUTION = '1664x936'          # FSR internal render 560x320 (+31% real fps, no FSR4 crash)
$env:LARP_MESH_VS = '1'                    # run pre-load once when enabling
$env:LARP_MESH_EMU_DEFER_PS_STORES = '1'
$env:LARP_CLZERO_PATCH = '1'; $env:LARP_PAGER_BACKOFF = '1'; $env:LARP_MT_DETILE = '1'
$env:LARP_HEAPFEED_SHARDS = '1'; $env:LARP_TEX_ARENA_SERIAL = '1'
$env:LARP_QUERY_POOL = '1'; $env:LARP_ASYNC_LOG = '1'; $env:LARP_DSTORAGE_URGENT = '1'
$env:LARP_GEOMETRY_TILE_HEAPS = '1'; $env:LARP_SPARSE_PRESSURE_UNMAP = '1'; $env:LARP_BIND_SPARE_TRIM = '1'
$env:LARP_PAGER_YIELD_TIER = '1'; $env:LARP_LAZY_SPARE_LIST = '1'
$env:LARP_SCOPED_CARD_BARRIERS = '1'; $env:LARP_DISABLE_ECOQOS = '1'; $env:LARP_MIPS_DEFER_SENT = '1'
$env:LARP_XMA_SIMD = '1'; $env:LARP_DSP_SIMD = '1'; $env:LARP_FSR_NATIVE_FULL = '1'
$env:LARP_AMBIENT_SKY = '1.0'; $env:LARP_AMBIENT_SCALE = '2'; $env:LARP_AMBIENT_AO_SAMPLES = '4'
$env:LARP_AMBIENT_EVERY = '4'; $env:LARP_AMBIENT_SPECULAR = '0'
$env:LARP_SKIP_SHADOW_MESH = 'far'; $env:LARP_TITLE_MEMORY = 'title'
$env:LARP_READ_CACHE_GB = '3'; $env:LARP_READ_CACHE_V2 = '1' # only if game is on an HDD
$env:LARP_RESIDENCY_PRIORITY = '0'; $env:LARP_TEXTURE_AT_CACHE = '1'; $env:LARP_COPY_MEMO = '1'
$env:LARP_MESH_EMU_COMPACT = '0'; $env:LARP_MESH_EMU_SLOTS = '32'; $env:LARP_MESH_EMU_MB = '4'
$env:LARP_CARD_HEAP_MB = '16'; $env:LARP_TEXHEAP_BLOCK_MB = '16'; $env:LARP_OWNED_SLAB_SLACK_MB = '16'
$env:LARP_SHADOW_CARD_MAX_MB = '128'; $env:LARP_KEPT_MIPS_MB = '0'
$env:LARP_XMEM_LAZY_PHYSICAL = '1'; $env:LARP_PC_HEAP_MB = '16'; $env:LARP_SCRATCH_SPARE_MB = '16'
$env:LARP_SNAPSHOT_POOL_MB = '8'; $env:LARP_PIECES_UPLOAD_MB = '8'; $env:LARP_DSTORAGE_QUEUE_MB = '32'
```
In `settings.ini`: `upscaler = fsr`, `upscaler_mode = ultra performance`, `upscaler_sharpening = 0`, `frame_generation = 4x`,
`frame_generator = mvfg`, `texture_detail = 1 level down`, `tree_quality = medium` (clean 3D trees; set `low` for `~10.2` med FPS), `tree_tessellation_enabled = off`, console `series-s`. MVFG needs the AMD FSR 3.1 DLLs in `fsr\` (from AMD's FidelityFX SDK release, not shipped here).

## Building
Same as upstream larp (Rust, MSVC, Windows SDK with dxc): `cargo build --release -p larp`.
Then compile the `no-rt/` variants as described in `shaders/replace-no-rt/`.

## Credits
LarpCity / CNF and upstream contributors (larp v1.3.1-rc.3, GPL-3.0-or-later), **cgz12345** (`larp-nomesh-patch`),
**spoffer** (`larp-gtx-edition`), **Old Wolf** (`bymsec/victory-rx580`), **VODKA** (`skuza-oss/vodka`), **PascalVodka** (`CheatoOfficial/pascalvodka`), **Vice-Pascal** (`balci3/Vice-Pascal`), and **Acontese AMD Legacy** (`baianoleek2/acontese-amd-legacy`). Everything stays GPL-3.0-or-later.
