# aquarat/reims-vgpu: Asahi Linux (arm64) host build

Reims is [steelbrain-bot/reims-vgpu](https://github.com/steelbrain-bot/reims-vgpu)
(see [README.md](README.md)); all credit for the device, its design and the
Metal-to-Vulkan path goes to its authors. This fork adds what is needed to
run it on Apple Silicon hosts running Asahi Linux, with macOS 26 guests under
KVM. Nothing here is submitted upstream, and this file describes only this
fork.

This fork's `master` is steelbrain-bot/reims-vgpu `master` plus the commits
below. The device runs either inside QEMU or as its own program
(`reims-vgpu-backend`, below). For the in-process build `vendor/qemu` pins
[aquarat/qemu-reims-vgpu](https://github.com/aquarat/qemu-reims-vgpu) at
6740a49344, the last commit with the in-process shims; that repository's
`master` has only the out-of-process device.
metal2vulkan comes from
[aquarat/metal2vulkan](https://github.com/aquarat/metal2vulkan): steelbrain's
metal2vulkan plus two commits: a narrower vector load from a union (macOS 26
Core Animation shaders) and a byte pointee kept as bytes at the load (packed
vertex attributes read through a byte-record GEP).

This build is the GPU of a macOS CI runner setup that runs production CI
daily: one runner slot with the GPU serves an iOS app's UI tests. The host
side (kernel patches, images, runners) is in
[aquarat/experiment-macos-arm64-on-asahi-linux-arm64](https://github.com/aquarat/experiment-macos-arm64-on-asahi-linux-arm64).

## Commits on top of upstream

- arm64 Linux build: `c_char` for Vulkan extension name pointers (`u8` on
  aarch64 Linux, `i8` elsewhere) and in the QEMU ABI test; native FP16
  reported as unsupported on CPU Vulkan devices (Anees Iqbal), since
  llvmpipe cannot compile the native-FP16 shader path.
- macOS 26 guests: the macOS 26 IOSurface mapper kext, its request ring read
  at the wrapped slot, the device brought up before it answers device info,
  memoryless and heap-placed textures, framebuffer fetch of any colour
  attachment, RGB10A2Unorm and R16Float formats, private heap textures on
  hosts without Metal, and work stranded by a pipeline delete.
- Correctness and speed under load: a refused packet's completion word
  released in channel order, a generation base per guest task namespace,
  dependency-graph compaction at admission, compute sampling a draw's
  resident texture instead of re-uploading its pages, and a drain that ends
  its tranche when a vCPU waits and takes busy channels in turns.
- Logging: overridable, capped log sink paths; the AIR of a failed
  translation captured in the m2v cache.
- Copy path: guest data moves directly between guest RAM and mapped Vulkan
  memory instead of through an intermediate buffer. A packed buffer laid
  over the guest runs that hold a buffer's bytes, one page walk for every
  span copier, sampled linear levels gathered straight into staging and
  storage readbacks scattered straight into their surface mapping. A
  binding the resident already holds sends no zero-filled placeholder, and
  the translation cache's bucket digest uses a fast fold instead of SipHash.
- Rendering on macOS 26: render pipelines with no fragment function (Skia's
  stencil passes), a slot's type checked before it is asked for a texture
  view, and metal2vulkan's byte-record attribute loads, so Compose/Skia
  apps draw their real UI. The linear-texture alignment (device-info keys
  13 and 40) is served as Apple's 16 bytes instead of 256, so the guest's
  Metal validation stops aborting `iconservicesagent` in a loop
  ([found](https://github.com/aquarat/apple-macos-arm64-vm-guest/issues/1)
  by Izzy Mansurov, sapoepsilon). Blits to and from a texture laid over a
  buffer copy at the guest's `bytesPerRow` instead of being refused.
- Login window and simulator rendering on macOS 26: compute writes to the
  8-bit sRGB formats as themselves; fragment shaders that write storage
  textures; two-plane Y'CbCr and `RGB10A8_2P_XR10` textures and render
  targets; raster order groups through `VK_EXT_fragment_shader_interlock`
  where the driver has it; primitive restart on indexed strips (render
  opcode `0x91`); multisample samples kept across the draws of one encoder;
  `RG11B10Float` targets and native linear sampling of wide formats; a
  stencil-only pass's stencil loaded by its own attachment; half-float and
  secondary (MRT) attachments stored, seeded and loaded as their own texel;
  shared-IOSurface Stores published before a submission completes; a
  clear-only pass superseding the frame owed to the plane it cleared; the
  translator's synthesized null textures bound on the draw path; a pipeline
  name reused after its destroy held until the new translation lands. The
  metal2vulkan side is pinned in `crates/reims-vgpu/Cargo.toml`
  (aquarat/metal2vulkan, branch `asahi`).
- Out of process: `reims-vgpu-backend`, the device as its own program,
  serving QEMU's `apv-gpu-proxy` device over a unix socket, shared memory
  and eventfds; the hot register words in memory both processes map; a
  driver quarantine per host, keyed by the driver build.
- A display refresh-rate cap (`REIMS_VGPU_MAX_REFRESH_HZ`) and optional
  surface pacing (`REIMS_VGPU_FRAME_PACING`), below.
- `vendor/qemu`: aquarat/qemu-reims-vgpu 6740a49344, for the in-process
  build.

`git log` has the details of each.

## Running on Asahi

Use Mesa's Honeykrisp (Asahi Vulkan) driver with the 16-bit varying patches
from the host repository (`patches/mesa/`, built by
`scripts/build-mesa-honeykrisp.sh`) and point `VK_DRIVER_FILES` at it. Stock
Honeykrisp aborts on the iOS simulator's 16-bit varyings. llvmpipe
(`lvp_icd.aarch64.json`) renders the desktop but cannot compile a shader the
iOS simulator uses.

Guest RAM must be a shared memfd (`memory-backend-memfd,share=on`), so the
device can map scattered guest pages.

### Out of process

```sh
cargo build --release -p reims-vgpu-backend
target/release/reims-vgpu-backend --socket /run/gpu.sock &
qemu-system-aarch64 -M vmapple,gfx-device=apv-gpu-proxy,aux-ram-share=on \
    -global apv-gpu-proxy.socket=/run/gpu.sock ...
```

with a QEMU built from aquarat/qemu-reims-vgpu `master`, which contains no
Reims, Rust or Vulkan code. The backend takes the same `REIMS_VGPU_*`
settings and `VK_DRIVER_FILES` from its environment. If the host GPU driver
crashes, only the backend dies: QEMU stops the guest with the reason, and the
driver call that was in flight is quarantined so later runs refuse it until
the driver changes. The host repository's `launch-kvm.sh` runs it all with
`GPU_BACKEND_BIN`, and `MODE=oop scripts/build-qemu.sh` builds both programs.

### Refresh-rate cap

`REIMS_VGPU_MAX_REFRESH_HZ` (default 60; `0` = the native 120;
`reims-vgpu-backend --max-refresh-hz` is the same setting) caps the refresh
rate the display modes advertise and the VBL cadence.

`REIMS_VGPU_FRAME_PACING=on` (`--frame-pacing on`; off by default) also paces
guest surfaces to that rate: work that writes a guest IOSurface completes at
most once per refresh interval per surface, holding its channel's later
completion words in order. A headless guest's other compositors — a sleeping
display's, the iOS simulator's — otherwise redraw as fast as the guest's CPU
allows. The simulator's queues dozens of frames ahead, so pacing it makes the
channel's completions trail by up to about a second. On the simulator
unit-test benchmark it made no clear difference (161.7–166.8 s paced, against
157.8 and 163.6 s), and it cost about 10 % of UI-test time, so it stays off.

## Performance

macOS 26.4 guest running the iOS 26.4 simulator, Vulkan on Honeykrisp,
this fork at 71029b4d00 with QEMU 6740a49344 (drain on a worker thread):

- Simulator unit tests (4 vCPU / 8 GB): 155.8 s, against 154.4 s and
  160.0 s with no paravirtual GPU (`gfx-device=none`), and 204–225 s for
  earlier builds that drained on QEMU's main loop.
- An app's 14 offline XCUITests (8 vCPU / 12 GB): 640–766 s over five runs,
  against 1119–1170 s with the drain on the main loop.
- Longest drain tranche over a UI-test session: 2.6–3.5 s (6.2–9.7 s before
  dependency-graph compaction); vCPU wait for the device lock 17–19 s per
  session (100–135 s).
- 5 of 5 sustained stress runs with no guest panic and no host GPU hang.

Out of process (40c5bc1c38 as `reims-vgpu-backend`, QEMU c6d87a8406, Mesa
with both patches; in production since 2026-10-19): simulator unit tests
157.8 and 163.6 s against 156.8–158.6 s for the same tree in process (one
more out-of-process run took 209.7 s, a host-side slowdown that did not
repeat); the app's suite 690–801 s over three sustained runs with no backend
loss. A backend killed mid-job fails that job in 2 s with the reason.

Charts, data and method: [PERFORMANCE.md](https://github.com/aquarat/experiment-macos-arm64-on-asahi-linux-arm64/blob/master/docs/PERFORMANCE.md)
in the host repository.

## Known gaps

- A cold app launch takes 20–40 s before its UI settles. The drain is
  saturated by the per-draw path (one queue submission per draw), not by the
  GPU or shader compilation.
- `memcpy` is still about two thirds of the drain's CPU time. Honeykrisp
  cannot import guest RAM as host pointers (no
  `VK_EXT_external_memory_host`), so guest data is copied into and out of
  Vulkan memory once each way. The out-of-process backend can import it as
  dma-bufs instead: QEMU passes it `/dev/udmabuf` (`apv-gpu-proxy`
  `udmabuf=on`, off by default), and it makes 64 MiB udmabufs of the
  guest-RAM memfds as GPU work first touches them, which fits udmabuf's stock
  limits. The GPU then reads guest data in place and writes compute outputs
  and render targets straight into guest pages. Simulator unit tests (4 vCPU
  / 8 GB, interleaved): 161.6 and 155.8 s with it against 170.8 and 173.4 s
  without, with 19 % less drain time. The 12 GB SwiftUI UI test: 211, 178
  and 193 s against 213 s. It pins all guest RAM for the life of the guest.
  `REIMS_VGPU_UDMABUF=off` keeps the backend from asking for it.
- Honeykrisp needs the 16-bit flat fragment input patch as well
  (`patches/mesa/0002-*` in the host repository); without it a Compose
  app's shaders abort the driver.

- Raster order groups need a Mesa with `VK_EXT_fragment_shader_interlock`
  on Honeykrisp (aquarat/mesa, branch `coopmat`, commit d4098c2428; sample
  granularity). Released Mesa lacks it: the login window's full-screen
  compositor pass is then refused with
  `draw_prepare_raster_ordered_texture_unsupported` and the window draws
  only its date and password prompt. Multisampled targets with sample-only
  interlock are refused by name.

### Open rendering work

What is known about the gaps left in a macOS 26.4 guest (login window and
an iOS 26.4 simulator home screen), so the work can be picked up again.

- **Blur-pyramid levels are served for uniform storage LODs.** The Vulkan
  compute rail resolves the translator's reflected level operand from the
  dispatch's immutable staged buffers, binds that level, and writes back
  its own guest rows. A packed pair of 16-bit levels supplies the source
  and destination; the destination also controls its width/height queries.
  The observed 603x1311 sRGB chain writes levels 2, 4, 6 and 8. Draw sampling
  uploads the full tight chain for native uncompressed 2D linear textures,
  so explicit LOD samples and dimension queries see the same pyramid.
  Two arm64 Linux/Vulkan simulator UI runs showed smooth glass without the
  former seam or side streaks and passed the UI test.

  Multi-level storage writes publish synchronously: the deferred linear
  cache owns one window per texture, not an entire chain. Nonuniform or
  conflicting storage levels and out-of-range selections are refused by
  name. Texture-view/heap selections beyond their base and native mip
  uploads for other shapes/formats remain outside this path. The two
  `*_base_level_only` diagnostics remain only for paths that still serve
  a base level; neither appeared in those two UI runs.
- **Multisample colour fetch with depth and resolve is capability-gated.**
  The translator derives a `SubpassData MS=1` fragment variant reading at
  `SampleId`. The Vulkan rail enables sample-rate shading and colour
  rasterization-order attachment access together, sets the subpass and
  pipeline ordering flags, and binds the multisampled source as the input.
  The resolved pixel cannot supply the per-sample colour input. Hosts missing
  either feature retain the precise `multisample_resolve_shape_unsupported`
  refusal; multisampled MRT remains refused.

  Honeykrisp needs Mesa fork commits `30a943fc91b` and `f086df291d1` (aquarat/mesa
  branch `reims-hk-roa`, on `reims-guest`: `coopmat` 20e478a plus the guest
  repository's three Mesa patches). Ordinary
  input attachments read image memory while colour outputs remain in the
  tilebuffer. The first ordered draw publishes the tilebuffer and keeps colour
  targets in memory through the existing eMRT path. Its prolog waits for older overlapping
  fragments, and its epilog fences writes before thread termination releases
  the pixel fence. Pipeline binds replace the ordering state and relink the
  prolog when its flags change. Depth/stencil ordering is not advertised.
  Standalone overlapping-triangle tests pass at 1, 2 and 4 samples. The focused
  dEQP attachment-order suite passes 96 cases with 184 unsupported and no failures.
  An engine regression covers translated sRGB fetch, depth and resolve at
  2 and 4 samples.

  Three arm64 Linux/Vulkan simulator runs had zero multisample refusals;
  two passed XCUITest. The third missed the second tap, the same failure
  present in older master evidence. One passing run also repeated existing
  surface-page collision/write-refusal diagnostics; the other two runs had
  no new reason kinds against the current master baseline. These intermittent
  diagnostics and the input-test failure remain outside the verified ordering
  fix. The final login window was complete against its baseline. Guest runs
  used `30a943fc91b`; the subsequent pipeline-state correction was validated
  off-VM with a failing-before/passing-after state-copy test, pipeline-switching
  probes and the same dEQP suite. Native Metal conformance has not been rerun.
- **A cold compile of an exact-thread compute kernel is synchronous.** The
  guest's ASTC decoder needs one pipeline per region local size, each about
  a second of driver compile for a 170 KB module. They now compile
  together, but a cold first launch at a new set of boundary sizes still
  holds the engine lock for 1.3 to 1.8 s. The pipeline-cache blob with this
  kernel exceeds the 8 MiB warm cap (`vk_pipeline_cache_too_large`), so
  only Mesa's disk cache keeps it warm. The current preflight carries just
  `(pipeline, nominal local size)`, not the boundary regions, specialized
  storage formats or final descriptor layout that key the Vulkan pipelines.
  Moving the driver compile there requires a retained preparation plan and a
  device-epoch-owned worker: queueing the existing warm call under the engine
  mutex would still block unrelated work. The 8 MiB cap is a heuristic from
  other workloads, not a Vulkan limit; neither raising it nor removing it has
  been qualified against those workloads here. A fresh-cache UI run with
  `MESA_SHADER_CACHE_DISABLE=true` still reports two compute calls outstanding
  at 2,000 ms and discards a 10,954,452-byte blob; this item remains open.
- **Null texture contents are assumed.** A sampled null texture
  (`air.get_null_texture_2d()`) is bound as a 1x1 zero image, which is what
  the translator folds a null read to. What Metal returns was not measured.
  The compute rail does not bind synthesized null textures at all; it
  refuses by name.
- **Aggregate metadata can describe a union the emitted type does not.**
  RenderBox's colour block describes three alternatives at offset zero in
  its nested union; the LLVM type holds one representative. The structural
  mapper therefore reports `EmittedShapeMismatch` before matching the
  later packed-half matrices. This is distinct from the alignment floors:
  metal2vulkan's Raw and Memcpy arrays now inherit element alignment, and
  its metadata overlap check no longer floors structs at four bytes
  (metal2vulkan commit `19b470a`). The 413-module UI capture passes
  translation and SPIR-V validation before
  and after; one particle-update module changes, correcting its record
  stride from 36 to 32 bytes and its trailing float offset from 32 to 28.
- **Private two-plane format `0x226` (550).** The four-byte-element alpha
  plane's within-row addressing and code interpretation remain unrecovered
  (`two_plane_alpha_layout_unrecovered`). The recovered guest allocation
  contract for 550 and its sRGB twin 551 declares four-byte elements for
  both planes. The transfer contract carries
  each plane's own offset and row pitch unchanged; allocation geometry does
  not establish alpha's encoding. Neither choosing a byte lane nor dividing
  the pitch by four is justified. Format 551 also retains its independent
  `two_plane_extended_srgb_table` refusal.

  The observed producer is GPU drawing in task 4 for the login-screen clock.
  Its intermediate is sampled by the clock's effect passes and final surface
  pass. Two arm64 Linux/Vulkan probes captured twelve pairs of guest planes
  at sampling boundaries, at 320x128, 160x64 and 288x128: every guest byte
  was zero while the RGBA16Float resident contained the clock. This path
  already samples the host-only resident and never writes the guest planes;
  those zero bytes verify neither plane's native packing and cannot select
  an alpha-layout hypothesis. A nonzero native transfer with known alpha is
  still needed. CPU-written and blit-written contents were not qualified.

  Guest SDK inspection identifies the public IOSurface format as
  `kCVPixelFormatType_30RGBLE_8A_BiPlanar` (`'b3a8'`): a little-endian
  RGB10 colour word with two high padding bits, plus full-range byte alpha.
  On the arm64 macOS 26.4 guest, CoreVideo allocates both planes at full
  resolution, with bytes per element `[4, 1]` and 1x1 elements. At widths
  1, 3, 17, 65 and 256, the observed row pitches are respectively
  `align(4 * width, 64)` and `align(width, 64)`. These are allocation
  observations, not a replacement for each descriptor's explicit pitch or
  evidence about a private four-byte alpha element. The public SDK does
  not name Metal ordinals 550/551; `'b3a8'` alone does not select their
  linear versus sRGB interpretation.

  The attempted CPU conversion oracle on that guest did not produce pixels:
  vImage rejects `'b3a8'` as an unknown pixel format (error -21778), and
  VideoToolbox returns -12905 with hardware transfer explicitly disabled,
  from both BGRA8 and RGBA32Float. Core Image rejects a `'b3a8'` render
  destination; moreover, its software-renderer option still creates a Metal
  context, including when backed by a bitmap CGContext. Its output cannot
  serve as a CPU oracle on this guest. The x86 software route was unavailable.
  Sentinel-filled planes remained untouched, so neither alpha packing nor
  XR10 bias/scale nor the 551 transfer table was verified from conversion
  bytes. The existing byte-alpha CPU read conversion remains the only
  qualified layout; no new guest-plane read or write conversion was enabled.

  The driverless heap query now distinguishes known two-plane formats as
  `heap_query_two_plane_placement_unsupported`, rather than calling 550 an
  unknown pixel format. That is a separate missing heap placement/resident
  contract, not evidence about alpha packing. The existing byte-alpha CPU
  conversion continues to honor its declared pitch, including padded rows.
- **The task unmap and IOSurface mapper have separate lifetimes.** Opcode
  `0x22` retires a task GPU-VA interval. The recurring 1 MiB interval at
  `0x4000` is the serialized-resource heap containing that task's object list,
  not an IOSurface pixel allocation. The guest queues the notice before
  removing its PTEs and can prepare the heap again without a `0x39` map
  packet. An instrumented arm64 Linux/Vulkan UI run saw 164 notices: 139
  intervals already absent and 25 fully translated. Fourteen changes of all
  64 physical pages were observed between full samples under unchanged task
  directories. The earlier release log printed only positive translation
  samples. A still-walkable interval at consumption is a timing snapshot,
  not a no-op contract.

  Overlapping task views and bound-buffer resolutions are retired; constructed
  resources and retained contents survive. An unmap without an observed map is
  counted rather than falsely diagnosed as guest page-table corruption.
  The arm64 IOSurface mapper's physical list has its own wired lease: the guest
  waits for that ring's UNMAP completion before unwiring the surface. Thus
  `mapw_unwit_no_walk` on a MappingInternal-backed surface needs no task-PTE
  re-walk in response to `0x22`. Its own MAP/UNMAP/replacement lifecycle still
  invalidates page lists, aliases and write tokens. Owner tests cover the two
  retirement boundaries separately. This does not justify every `no_walk`
  source, nor generalize the arm64 contract to other guest drivers.

  The released-page detector samples a live translation, which may already
  belong to a subsequent mapping. Its hit is an investigation lead, not proof
  that an independent surface lease ended. `GuestRamImport` proves RAM bounds,
  not guest ownership; the mapper protocol supplies the latter lifetime.
  The uninstrumented UI test passed with no new refusal kinds against its
  control, and the final login capture showed the complete window on this rail.
- **Not verified on Apple hardware.** The IOSurface conformance cases
  compile and type-check as far as Linux allows but have not run on a macOS
  host. Opcode `0x1c8` (the plural physical-to-screen query) is decoded
  from existing captures. Nothing here was run on the Metal rail or the x86
  pathway.
- **Separate depth and stencil textures are refused.** Metal describes the
  two attachments independently. The current Vulkan rail has one combined
  resident and cannot preserve two textures' aspect contents and lifetimes;
  `draw_prepare_separate_depth_stencil_attachments` now refuses that shape
  instead of keying both by the depth texture. Supporting it requires
  independent aspect import/store and lifetime tracking.
- **Smaller items.** Eight-bit BGRA secondary attachment Load seeds now undo
  the sampled loader's RGBA channel ordering, preserving sRGB-encoded bytes.
  Wrong-type MTLB failures are now latched per rail, task, reference and
  observed type. Eight-bit sRGB fragment storage uses native format-less
  views where the device reports read/write support; allocation and view
  storage support are checked separately. The Vulkan pixel test verifies
  encoded RGB and linear alpha for both RGBA and BGRA views.

## Contributing

Contributions to this fork are welcome: bug reports, results from other
machines, and pull requests, including work done with AI coding assistants or
agents. Please review and test what you submit, say in the pull request what
you tested it on, and mention the AI tool if you used one. Contributions to
upstream Reims follow [README.md](README.md) and its `AGENTS.md`.

Asahi Linux does not accept generative-AI material in contributions, because
of its clean-room reverse-engineering requirements
([policy](https://asahilinux.org/llm-policy/)). If you contribute to Asahi,
read that policy before you read the code here.

## Taking upstream changes

```sh
git remote add upstream https://github.com/steelbrain-bot/reims-vgpu.git
git fetch upstream master && git merge upstream/master
```

Merges keep upstream's `.gitmodules` URL changes in view: keep ours
(aquarat/qemu-reims-vgpu). `vendor/qemu` stays at 6740a49344 for the
in-process build; aquarat/qemu-reims-vgpu `master` no longer carries the
in-process shims, so bumping the submodule to it would break that build.
