# larp for Pascal / no-mesh-shader GPUs (GTX 1050 Ti tested)

This is **LarpCity's larp** (v1.3.1-rc.1, GPL-3.0-or-later) merged with community work so that it runs
an Xbox Series title you own on **GPUs without mesh shaders and without DXR 1.1**, tested on a
**GTX 1050 Ti 4 GB + i5-6500 + 8 GB RAM**. It contains **no game files, code or assets**.

Honest numbers on that PC: **~8–10 fps real, ~25–35 shown with MVFG 4x frame generation +
FSR 3.1 ultra performance**, Series S profile. Playable-ish, not great. A GTX 1070/1080 should do
noticeably better.

## What is in here (on top of upstream LarpCity)
- **cgz12345's no-mesh patch** (github.com/cgz12345/larp-nomesh-patch): mesh shaders emulated in
  compute + an unpack vertex shader, so the world draws on Pascal / Turing GTX / RDNA1.
- **spoffer's no-RT shader replacements** (git.gtahub.st/spoffer/larp-gtx-edition): the 64 ray-query
  programs get `no-rt/` variants (miss at TMax, clean-miss ambient, sentinel records) that are used
  automatically when the GPU lacks Raytracing Tier 1.1. Sources: `shaders/replace-no-rt/`
  (compile them with `dxc -T cs_6_6 -E main -HV 2021 -O3 -DLARP_VIEW_HEAP_SIZE=1000000u -DLARP_NO_RT=1`
  into `target/shader-replace/no-rt/<hash>.compute.dxil`). Turn off with `LARP_NO_RT_REPLACE=0`.
  Also spoffer's size-aware kept-texture trim and the zero-element raw UAV flicker fix.
- **Position-only mesh emulation** for pipelines without a pixel shader (shadow passes):
  mesh emulation ~30 → ~14 ms/frame on a 1050 Ti. `LARP_MESH_POSITION_ONLY=0` turns it off.
- **Low-VRAM knobs** (all off unless set): `LARP_MESH_EMU_COMPACT`, `LARP_MESH_EMU_SLOTS`,
  `LARP_MESH_EMU_MB`, `LARP_CARD_HEAP_MB`, `LARP_TEXHEAP_BLOCK_MB`, `LARP_OWNED_SLAB_SLACK_MB`,
  `LARP_SHADOW_CARD_MAX_MB` (together ~600 MB less VRAM on a 4 GB card).
- **Low-RAM knobs** (8 GB PCs, off unless set): `LARP_XMEM_LAZY_PHYSICAL`, `LARP_PC_HEAP_MB`,
  `LARP_SCRATCH_SPARE_MB`, `LARP_SNAPSHOT_POOL_MB`, `LARP_PIECES_UPLOAD_MB`, `LARP_DSTORAGE_QUEUE_MB`,
  plus a `host ram:` line in the log every minute.
- **SSD read cache for slow/failing hard drives**: `LARP_READ_CACHE_GB=<n>` keeps raw DirectStorage
  file reads in `<cache>/readcache` (64 KiB blocks, oldest out first). Game files are only read.
- **Shade without RT**: `LARP_AMBIENT=constant:0.6` (simple), or the estimate + sky-light floor
  `LARP_AMBIENT_SKY=1.0 LARP_AMBIENT_SCALE=2 LARP_AMBIENT_AO_SAMPLES=4 LARP_AMBIENT_EVERY=4`.
- **Hitch detector**: a `hitch:` log line for every frame over `LARP_HITCH_MS` (300 ms default),
  saying what the layer did in that frame (submits, copies, fences, DirectStorage reads, pager refusals).
- **Game-save logging and fixes**: every XGameSave call logged; the 6 missing provider slots implemented;
  retries on transient Windows I/O errors.
- `LARP_TITLE_MEMORY=title` (upstream option) is recommended on 8 GB PCs.

## Settings used on the GTX 1050 Ti
```powershell
$env:LARP_AMBIENT = 'constant:0.6'
$env:LARP_SKIP_SHADOW_MESH = 'far'        # skip far shadow cascades (+~20% fps)
$env:LARP_TITLE_MEMORY = 'title'
$env:LARP_READ_CACHE_GB = '3'             # only if the game is on an HDD
$env:LARP_MESH_EMU_COMPACT = '0'; $env:LARP_MESH_EMU_SLOTS = '32'; $env:LARP_MESH_EMU_MB = '4'
$env:LARP_CARD_HEAP_MB = '16'; $env:LARP_TEXHEAP_BLOCK_MB = '16'; $env:LARP_OWNED_SLAB_SLACK_MB = '16'
$env:LARP_SHADOW_CARD_MAX_MB = '128'; $env:LARP_KEPT_MIPS_MB = '0'
$env:LARP_XMEM_LAZY_PHYSICAL = '1'; $env:LARP_PC_HEAP_MB = '16'; $env:LARP_SCRATCH_SPARE_MB = '16'
$env:LARP_SNAPSHOT_POOL_MB = '8'; $env:LARP_PIECES_UPLOAD_MB = '8'; $env:LARP_DSTORAGE_QUEUE_MB = '32'
```
In `settings.ini`: `upscaler = fsr`, `upscaler_mode = ultra performance`, `frame_generation = 4x`,
`frame_generator = mvfg`, `texture_detail = 1 level down`, console `series-s`. MVFG needs the AMD FSR
3.1 DLLs in `fsr\` (from AMD's FidelityFX SDK release, not shipped here).

## Known issues
- Autosave sometimes fails: the title queries the quota (OK) and gives up before submitting. Save by hand.
- Hitches of 0.5–2 s on a hard drive (DirectStorage reads); an SSD for the game helps most.
- Mesh emulation and no-RT GI are approximations: lighting in shade is flatter than on console.

## Building
Same as upstream larp (Rust, MSVC, Windows SDK with dxc): `cargo build --release -p larp`.
Then compile the `no-rt/` variants as described above.

## Credits
LarpCity / CNF and contributors (larp, GPL-3.0-or-later), **cgz12345** (no-mesh patch),
**spoffer** (larp-gtx-edition no-RT shaders and texture fixes). Integration and the extra knobs were
done with the help of Anthropic's Claude and Google's Gemini. Everything stays GPL-3.0-or-later.
