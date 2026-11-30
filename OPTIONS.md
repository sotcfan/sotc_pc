# sotcport options

Everything sotcport can be told at startup: command line options and environment variables.

## Syntax

```sh
VARIABLE=value OTHER=value ./build-clang/sotcport /path/to/your/dump [options] [-- game arguments]
```

Environment variables go before the command, separated by spaces. Switches turn on with `=1`;
the ones that are on by default turn off with `=0` (or with their `NO_` variant, as noted).
Anything after `--` is passed to the game as its own command line.

A typical play session (steady 30 FPS, two-stage draw pipeline), with a memory cap so a runaway
process cannot take the machine down:

```sh
SOTC_FPS_LIMIT=30 SOTC_DRAW_PIPE=1 \
  systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 \
  ./build-clang/sotcport ~/path/to/CUSA08809
```

## Command line options

| Option | What it does |
|---|---|
| `--log <level>` | Log detail: `trace`, `debug`, `info` (default), `warning`, `error`. |
| `--data <folder>` | Where saves and the game's writable data live (default `~/.local/share/sotcport`). |
| `--trace <file>` | Records, in order, the first call to each Sony function the game imports. |
| `--dump-after <s>` | After `s` seconds every game thread prints where it is (`kill -USR1 <pid>` does the same at any time). |
| `--list-displays` | Lists the monitors, one per line, tab separated: number (what `SOTC_DISPLAY` takes), name, desktop size, refresh rate, 1 for the primary one. Then exits. |
| `-- +<ConVar>=<value> ...` | Everything after `--` is the game's own command line. The engine reads its console variables (ConVars) from it: `+r_motionBlurEnable=0`, `+r_dofEnable=0`, `+linearSamplerAnisoLevel=16`... `+help` writes every command and ConVar with its current value to the log. The launcher sets its graphics options this way. `+r_Wants4K=WantsHigh` / `WantsPerf` picks the PS4 Pro video mode (see `SOTC_VIDEO_OUT`). Checked to change the picture (2026-10-20): `r_enableCascadeShadows`, `r_virtualGeometryNumShadowCascades`, `AO_Mode`, `r_aaMethod`, `r_motionBlurEnable`, `r_dofEnable`, `r_bloomEnable`, `filmGrain_enable`, `r_vignetteScale`, `r_virtualGeometryScaleMultiplier` (distant vegetation and props), `particleResolution`; `samplerLodBias` showed no change, longer shadow cascades (`sunShadowMaxDistance`, `sunShadowCascadeDistance*`) soften the near shadows, and names with spaces (`"FOV Adjustment"`) cannot be set this way. |

## Building

| CMake option | What it does |
|---|---|
| `-DSOTC_LTO=ON` | Link-time optimization (ThinLTO; needs clang). |
| `-DSOTC_PGO=generate` | Instrumented build that records a profile while the game runs (`tools/pgo_train.sh`). |
| `-DSOTC_PGO=use` | Optimizes with the recorded profile. Retrain after big changes to the GPU layer; the final build needs `--clean-first`. |

## Display

| Variable | What it does |
|---|---|
| `SOTC_FULLSCREEN=1` | Fills the monitor (borderless, at the desktop's own resolution: no mode switch). Alt+Enter toggles it while playing. |
| `SOTC_DISPLAY=<n or name>` | The monitor the window (or fullscreen) goes to: its number in `--list-displays` (1 = the first) or its name. |
| `SOTC_WINDOW_SIZE=<w>x<h>` | The window's size (default 1280x720). |
| `SOTC_RESOLUTION=<w>x<h>` | With `SOTC_NEO_MODE=1`: the game renders its 3D scene and outputs at that size, with no upscaling (its PS4 Pro 4K mode, resized: `src/game/render_resolution.cpp`). The game's camera is 16:9, so other aspect ratios come out stretched; above 2560x1440 the game's render target pool grows with the pixels (3840x2160: 1.3 GB instead of 573 MB). Forest route, uncapped, 7900 XT: 2560x1440 87 FPS, 3840x2160 69 FPS. The launcher's "Native" picks the monitor's. |
| `SOTC_RENDER_RESOLUTION=<w>x<h>` | With `SOTC_RESOLUTION`: the 3D scene at this size instead of the output's, enlarged by the game's own final pass (a plain filter) or, later, by FSR. Default: the output's (native). |
| `SOTC_UPSCALER=fsr` | With `SOTC_RESOLUTION`: FSR 3.1 (AMD FidelityFX, native Vulkan) draws the scene smaller and rebuilds it at the output size, in place of the game's temporal anti-aliasing (turned off with `+r_aaMethod=Off`). It runs right before the game's final draw, on the post-processed scene with its depth, motion vectors and camera jitter (`src/game/upscaler.cpp`, `vk_fsr.cpp`). Off by default: the game draws natively. |
| `SOTC_FSR_MODE=<mode>` | The scene size for FSR: `quality` (1.5 times smaller each way), `balanced` (1.7), `performance` (2), `ultra` (3), `native` (same size: FSR only as anti-aliasing). Or `SOTC_RENDER_RESOLUTION`. |
| `SOTC_FSR_SHARPNESS=<0..1>` | FSR's sharpening (default 0.5; 0 turns it off). |
| `SOTC_VIDEO_OUT=<w>x<h>` | The TV the game is told it is connected to (default 1280x720). With `SOTC_NEO_MODE=1` and `3840x2160` the game offers its PS4 Pro 4K mode (Options, or `+r_Wants4K=WantsHigh`): the 3D scene at 2560x1440 instead of 1600x900, output at 3840x2160 (fitted to the window). The launcher sets it in PS4 Pro mode. |
| `SOTC_PRESENT_MODE=<mode>` | How frames reach the screen: `Mailbox` (default: no tearing, no waiting), `Fifo` (VSync: waits for the monitor's refresh), `FifoRelaxed` (VSync that tears when a frame is late), `Immediate` (no waiting, tears). |

## Language

| Variable | What it does |
|---|---|
| `SOTC_LANGUAGE=<language>` | The game's language for menus and subtitles: `pt-BR`, `pt`, `en-US`, `en-GB`, `es`, `es-419`, `fr`, `fr-CA`, `de`, `it`, `nl`, `da`, `fi`, `no`, `sv`, `pl`, `ru`, `tr`, `ar` (or a `SCE_SYSTEM_PARAM_LANG_*` number). It is the system language the game is told, and it also replaces the language kept in the game's profile on every start (`src/game/language.cpp`). Unset: English (US) on the first start, then the game's own choice. The game (this dump is the European one) also offers the Americas' variants (US English, Canadian French, Brazilian Portuguese, Latin American Spanish): their text is in its data. |

## Frame rate

The game paces itself at 30 FPS, or at 60 with `SOTC_NEO_MODE=1` (the PS4 Pro's official 60 FPS
mode, played through the whole game on 2026-10-13). `SOTC_FPS_LIMIT` and `SOTC_UNCAPPED` change that.

- On an original PS4 the game's logic breaks at 60 (the fifth colossus flies straight up out of its
  arena): for anything above 30, use `SOTC_NEO_MODE=1`.
- The game moved its physics (Wander's cape, Agro) by a fixed 1/60 s per frame while the world moved
  by the measured frame time, so only a steady 30 or 60 behaved: at other rates, or with an uneven
  frame time, the cape whipped around and Agro overshot. sotcport now gives the physics the frame's
  step, and smooths that step (`src/game/frame_step.cpp`), so any frame rate behaves (2026-10-19;
  checked in play on horseback, 2026-10-20).

| Variable | What it does |
|---|---|
| `SOTC_FPS_LIMIT=<n>` | Frame limiter with even frame pacing. With a list, it starts at the first rate, drops to the next when frames keep missing the beat, and climbs back after a while with room to spare. A single value (`=60`) holds that rate. Above 30, add `SOTC_NEO_MODE=1`. |
| `SOTC_UNCAPPED=1` | No frame rate cap: flips are presented at once and the 60 Hz vblank only drives the game's events. |
| `SOTC_NEO_MODE=1` | Tells the game it runs on a PS4 Pro, where it officially supports 60 FPS. On an original PS4 the game logic breaks at 60 (the fifth colossus flies out of its arena). Experimental. |
| `SOTC_GAME_STEP=game` | Keeps the game's own step of time per frame instead of the smoothed one. The game's step is a whole number of half-frames (8.34 ms at 60): at 85 FPS it jumps between 8.34 and 16.68 ms from one frame to the next, and above 120 FPS some frames get none. |
| `SOTC_PHYSICS_STEP=nominal` | Moves the physics by a fixed 1/60 s per frame (1/30 in the 30 FPS mode), as the game does, instead of by the frame's step. |
| `SOTC_LOG_FRAME_STEP=1` | Logs every frame: the measured frame time, the game's step, the step given to the game and the physics step. |
| `SOTC_FLIP_RATE=0` | Ignores the game's own request for 30 FPS (`sceVideoOutSetFlipRate`). Older way to uncap; `SOTC_FPS_LIMIT` paces frames better. |

## GPU layer: performance switches

| Variable | Default | What it does |
|---|---|---|
| `SOTC_DRAW_PIPE=1` | off | Two-stage draw pipeline: the command processor thread decodes while a second thread (`sotc:DrawRec`) records Vulkan draws. |
| `SOTC_ASYNC_READBACK=1` | off | When the game reads results the GPU wrote, the game thread waits for the GPU instead of the command processor thread. |
| `SOTC_ASYNC_SHADERS=1` | off | Builds new graphics pipelines on background threads (`sotc:ShaderBuild`), so a new area stutters less. A draw whose pipeline is not ready yet is skipped for that frame. |
| `SOTC_VK_RECORD_THREAD=0` | on | Turns off recording Vulkan commands on a separate thread. |
| `SOTC_FLUSH_EVERY=<n>` | 256 | With the draw pipeline, submits GPU work early every `n` draws and dispatches, so the GPU starts sooner. |
| `SOTC_SLOW_PENDING_OPS=1` | off | Goes back to checking pending GPU operations with a system call per draw (A/B measurements). |
| `SOTC_NO_SHADOW_COPY=1` | on | The game copies tables of constants and descriptors with a small compute shader, and later draws read them: the command processor thread then had to wait for the GPU (~0.5 ms, up to ~1,500 times a second). The CPU computes those copies as the commands arrive, so nothing waits, and the GPU's memory gets the CPU's bytes in order instead of running the copy (+20% in the forest, 2026-10-19). It was off from 2026-10-14 to 2026-10-19: objects blinked after the bridge cutscene when the GPU's own copy diverged from the CPU's. This turns it off. `SOTC_VERIFY_SHADOW_COPY=<n>` runs every n-th copy on the GPU too and compares (diagnostics). |
| `SOTC_SHADOW_GUARD=0` | on | With the two-stage draw pipeline, stage A writes a shadow copy's result to guest memory ahead of stage B, which copies guest memory to the GPU as it records the draws before the copy (small read-only buffers, uploads): those draws read the copy's result early (~390 times a second in the forest; the 8th colossus' arena flickered: vegetation vanishing, level of detail switching). Stage B puts back the bytes from before the copy until it reaches it. `0` turns that off (A/B). `SOTC_LOG_SHADOW_GUARD=1` reports every 10 s how many reads it corrected (diagnostics: comparing every byte costs about half the frame rate). |
| `SOTC_NO_SRT_PATCHES=1` | on | Constants a shader reads that the GPU itself computed are copied on the GPU, right before the draw, instead of being read back on the CPU. This turns it off. |
| `SOTC_NO_BIND_MEMO=1` | on | Most draws bind exactly the buffers, textures and samplers of the draw before them: their bindings are reused and only the per-draw constants are redone. This turns it off. |
| `SOTC_NO_COMPUTE_MEMO=1` | on | Half of the game's dispatches bind exactly what the dispatch before them bound: their bindings are reused too, while no memory became CPU-modified, no GPU-written range was read back and nothing was recorded in between (2026-10-19). This turns it off for dispatches (`SOTC_NO_BIND_MEMO=1` turns it off for everything). |
| `SOTC_NO_DRAW_CHAIN=1` | on | Half of the game's indirect draws come in runs that differ only in where their arguments are (the next ones in the same buffer). When nothing changed since the draw before (no register, no user data, nothing recorded in between), such a draw skips the pipeline lookup and the binding work and records only the draw command (2026-10-19). This turns it off. |
| `SOTC_NO_LABEL_MIRROR=1` | on | The fences and labels the command processor writes into the game's memory (end-of-pipe and end-of-shader events) were written only to the CPU's copy: the GPU's copy of that memory kept the old values (`SOTC_VERIFY_BUFFERS` found ~0.5% of the clean pages it sampled stale, all holding labels). They are now written to the GPU's copy too, in order with the recorded work (2026-11-30, no measurable cost). This turns that off. |
| `SOTC_STRICT_BARRIERS=1` | off | The PS4's GPU starts a dispatch or draw without waiting for the ones before it; a game that needs their results waits itself (ACQUIRE_MEM, WAIT_REG_MEM, end-of-pipe events). Between two of the game's own shaders, sotcport now puts a memory barrier only where the game synchronizes, instead of at every hazard it tracks (~1,800 barriers a frame in the forest, which made the GPU run the game's small dispatches one at a time): +25% in the forest, heaviest frames from ~24 to ~16 ms (2026-10-19). Copies, uploads, downloads, indirect arguments, indices, vertices and image layouts keep their barriers. This puts a barrier at every hazard again (if something flickers or shows garbage, try this first). |
| `SOTC_UNBOUNDED_WINDOW=<MB>` | 64 | Many of the game's read-only buffers are bound without a real size (~4 GiB: the console does not check), each draw pointing at its own data. They were made resident and kept up to date up to the end of their memory mapping, up to 2.7 GB at once, more than a 4 GB card has. They now cover this many MB from their base (GTX 1650, Pro mode: 27 to 39 FPS, 2026-10-19). `0` covers the whole mapping again (if something goes missing on screen, try this). |
| `SOTC_TEXTURE_REDUCE=<size>` | 1024 below 5 GB of VRAM, 2048 below 6 GB, else 0 | Textures at least this wide and tall (block-compressed 2D ones with mips, only sampled) leave out their top mip on the GPU: a quarter of their memory, a little less sharp up close. Below 6 GB of VRAM the game's textures do not fit and the driver moves memory over PCIe every frame (GTX 1650, normal mode, uncapped: Forest of Giants 23 to 37 FPS, a steady 30 with `SOTC_FPS_LIMIT=30`; open plain 23.9 to 30.5 FPS with the 1024x1024 ones too, 2026-10-20). `0` keeps every texture whole; a size applies it on any GPU. |
| `SOTC_NO_TARGET_CACHE=1` | on | Render targets are looked up again only when their registers change. This turns it off. |
| `SOTC_NO_TEXTURE_CACHE_LOOKUP=1` | on | Textures are looked up in the texture cache again only when the cache's set of images changes. This turns it off. |
| `SOTC_ASYNC_WRITE_TRACKING=1` | off | Needs `SOTC_BATCH_SYNC=1` and Linux 6.7 or later. CPU writes to memory the GPU uses were caught by write-protecting it, a fault per page written (~176,000 a second in the forest, ~9 ms of CPU a frame on the game's threads). Now a 2 MiB piece of memory that the game writes to is watched instead by the kernel's asynchronous userfaultfd write protection (a write costs ~0.3 us, no fault handler), and a thread of ours (`sotc:WriteTrack`) asks the kernel which pages were written after each of the game's submissions (`PAGEMAP_SCAN`); the command processor waits for that before using a submission's data. Memory not written for a while goes back to the old way. `SOTC_ASYNC_DEMOTE_SCANS=<n>` (2000): scans without a write before that. |
| `SOTC_LEAN_DRAWS=1` | off | With the draw pipeline, `SOTC_BATCH_SYNC=1 SOTC_BATCH_READS=1` and pipelines that only read (`SOTC_BDA_FORMATTED=1 SOTC_BINDLESS_IMAGES=1`): a draw that stays in the render pass the draw before it opened and needs nothing uploaded or transitioned is recorded by a lean path (~0.6 us, or ~0.1 us chained onto the draw before) instead of the full binding (~1.6 us). +3% in the forest with `SOTC_ASYNC_WRITE_TRACKING=1` (127.6 -> 131.5 FPS, 2026-11-30). |
| `SOTC_DRAW_LANES=<threads>` | off | With the draw pipeline (and `SOTC_BATCH_SYNC=1 SOTC_BATCH_READS=1`), long runs of draws that only read (buffers by address and the global image table: `SOTC_BDA_FORMATTED=1 SOTC_BINDLESS_IMAGES=1`) are recorded on that many more threads, in chunks stitched back in order; a chunk stops at the first draw that would change a cache. Experimental: no gain measured in the forest (2026-11-29), those draws were already cheap. `SOTC_DRAW_LANES_STATS=1` logs runs, stop reasons and time; `SOTC_DRAW_LANES_MIN`, `_CHUNK`, `_SPIN_US` tune it. |
| `SOTC_ASYNC_SUBMIT=1` | off | The Vulkan recording thread ends and submits the command buffers itself, so the thread asking for a submission does not wait for it. Experimental. |

## GPU layer: correctness switches (being tested)

| Variable | Default | What it does |
|---|---|---|
| `SOTC_NO_REPROTECT=1` | on | A new mapping, or a protection change by the game, over memory a GPU cache watches gets the write protection back (otherwise the game's later writes there go unnoticed). This turns it off. |
| `SOTC_LOD_STATS=1` | off | Answers the game's texture streaming requests (`IT_GET_LOD_STATS`): textures drawn since the last request are reported as needing their finest level, the others as unused. Without it every texture the game asks about reads as needing its finest level; suspected cause of textures switching detail levels at the last colossus (being tested). |

## Diagnostics

| Variable | What it does |
|---|---|
| `SOTC_INPUT_RECORD=<file>` | Writes down the controller state the game reads (and the F9 presses), counted in the game's controller reads. |
| `SOTC_INPUT_REPLAY=<file>` | Plays such a recording back instead of the keyboard and controllers, menus included, taking the screenshots at the recorded F9 presses: a stretch of play reproduced as many times as a test needs. |
| `SOTC_LOG_PAD_CALLERS=1` | Logs every place in the game's code that reads the controller, once each, with the buffer it reads into: the starting point for hooking the game's own input code (split actions, `src/input/game_hooks.cpp`). |
| `SOTC_WATCH_DATA=<address>[:<length>[:w]]` | Hardware watchpoint (Linux): logs every 2 s which instructions of the game read or write that memory (`length` 1, 2, 4 or 8, default 4; `w` for writes only). For finding the code that uses a value (`src/diag/data_watch.h`). |
| `SOTC_VERIFY_BUFFERS=<n>` | Every n-th batch sync (`SOTC_BATCH_SYNC=1`), compares the GPU's copy of up to 64 clean pages of memory the CPU writes with the game's memory (waits for the GPU each time) and logs the pages that differ with no CPU write known: buffer data the write tracking missed. |
| `SOTC_B_PROFILE=1` | Every 5 s, the draw recording thread's (stage B) time per kind of packet and path (full binding, reused bindings, chained draws, dispatches, tasks), and its most expensive task functions (offsets in the executable, for `addr2line`). |
| `SOTC_PROBE_CAMERA=1 \| <slots> \| stick \| orient \| menu` | Temporary: the probes that found the camera and menu code for the mouse (`src/diag/camera_probe.cpp`). |
| `SOTC_MOUSE_CAMERA_TEST="<from>:<to>:<yaw>:<pitch>"` | Turns the free camera by itself between those seconds of the run, `yaw`/`pitch` radians per camera update, as the mouse would (right and down positive), and logs the angles: for testing the native mouse camera with a key script (`src/input/mouse_camera.cpp`). |
| `SOTC_MOUSE_SCRIPT="80:move:400:500,82:click:400:545"` | Moves the menu cursor, clicks, presses (`down`) and releases (`up`) the left button, clicks the right button (`right`) or turns the wheel (`wheelup`, `wheeldown`) at those seconds (the `SOTC_KEY_SCRIPT` clock), in the game's UI coordinates (1920 x 1080): for testing the mouse in menus with a script (`src/input/menu_mouse.cpp`). |
| F6 (key) | Mode switch for defects that only show while playing (F7 needs a still camera): each press moves to the next mode and it stays: 1 shadow copies off, 2 frame rate capped at 60, 3 FSR off (the game's own image, no camera jitter; with `SOTC_UPSCALER=fsr`), 4 all three, 5 back to normal. A `MODE` line in the log names it. |
| F7 (key) | Diagnostic sequence (~48 s; keep the camera still where the defect shows): for ~4 s each, switches one GPU layer optimization after another back to the safe way (shadow copies, strict barriers, whole buffers instead of the 64 MB window, synchronous readbacks, bind memo, SRT patches, target cache, texture lookup cache, all of them, then LOD statistics on) and takes 12 screenshots per step, with `DIAG PHASE` lines in the log. For finding which one causes a defect that only shows in one place of the game. |
| F8 (key) | A/B sequence (~60 s, camera still): "as launched", "synchronous readbacks" and "target cache off" in turn, four times each, 5 s and 20 screenshots per step (80 per mode). For a defect that shows in only a few frames, where F7's 12 screenshots per step are too few to tell. |
| `SOTC_LOG_LANGUAGES=1` | Logs the game's localization manager (languages offered per use, their files and system codes) when the language is set. |
| `SOTC_LOG_RT_SIZES=1` | Logs each render target size and format once: the resolution the game renders at. |
| `SOTC_LOG_JITTER=1` | Logs the game's camera jitter calls (and FSR's, with `SOTC_UPSCALER=fsr`). `SOTC_FSR_JITTER_SCALE` / `SOTC_FSR_JITTER_SIGN` change how FSR's jitter is handed to the game (for checking the convention). |
| `SOTC_LOG_RT_TABLE=1` | Logs the game's render target size tables (per video mode) each time it makes the views of its targets. |
| `SOTC_VERIFY_IMAGES=1` | Every 64th texture bound, checks that its memory still holds what its last upload read; logs the stale ones (memory changed without the texture cache noticing): which pages changed, the game's mappings there and its recent map/unmap events. Slows the game down. |
| `SOTC_PERF=1` | Every 5 s, GPU layer counters in the log: time per kind of work, draws and dispatches per second, readbacks, write faults, draw pipeline stalls, frame pacing, VRAM in use. |
| `SOTC_SPIKES=<ms>` | Logs every frame slower than `<ms>` with what its threads waited for (with `SOTC_PERF=1`). |
| `SOTC_SCREENSHOTS="60,90"` | Saves screenshots at those seconds (F9 saves one at any time) to `~/.local/share/sotcport/gpu/screenshots`. |
| `SOTC_SCREENSHOT_DIR=<dir>` | Saves the screenshots (timed or F9) in that folder instead, to keep automated runs out of the player's folder. |
| `SOTC_KEY_SCRIPT="36:Escape,41.5:Space,75:W:20"` | Presses keys by itself: `second:Key[:seconds held]`, comma separated. F9/F10/F11 also trigger their tools. |
| `SOTC_RENDERDOC=""` | Loads RenderDoc; F10 captures the frame. Needs `SDL_VIDEO_DRIVER=x11` (RenderDoc does not support Wayland). X11 is slower; use it only for captures. |
| `SOTC_DUMP_SHADERS=1` | Writes each shader's GCN, IR and SPIR-V to `gpu/shader/dumps`. Use with `SOTC_NO_SHADER_CACHE=1`, or shaders already in the cache are not translated again. |
| `SOTC_NO_SHADER_CACHE=1` | Ignores the on-disk shader cache. |
| `SOTC_VRAM_DUMP=<seconds>` | Once, that many seconds after the first frame: logs the GPU layer's images by kind and by how long ago they were used, and writes the allocator's statistics (every allocation, its size and usage) to `gpu/log/vram_dump.json`. For finding what fills the VRAM. |
| `SOTC_SHADER_CACHE_DIR=<folder>` | Keeps the shader cache in that folder instead of `gpu/cache`. For test builds: each build version keeps one cache and removes the others in its folder, so a test build sharing the player's folder would throw the player's cache away. |
| `SOTC_WATCH_COPIES=1` | Counts the game's memory copies by memory type and call site (log, every 10 s). Slows the game down; short measurements only. |
| `SOTC_PACKET_STATS=1` | Statistics of the GPU command packets the game sends. |
| `SOTC_SRT_FETCH_PAGES=1` | The shader resource walker downloads whole pages the GPU wrote, instead of exact bytes (rules out reads the byte check would miss). |
| `SOTC_TRACE_FLATBUF=<hash>` | Logs the flattened user data and the samplers the GPU layer gives that shader (hex hash, e.g. `bd2fa723`) at every draw or dispatch. |
| `SOTC_GPU_TIMING=1` | Every 5 s, how long the GPU was busy running sotcport's command buffers (timestamps at their start and end), how long it waited between them, how many there were and the longest. |
| `SOTC_FRAME_TIMELINE=<n>` | Every n-th frame, logs a timeline in milliseconds since the previous one: game submissions (`S`, with their size), flips (`F`), presentation (`P`), the command processor waking (`a`) and running out of work (`i`, `d`), stage B running out of packets and getting some (`e`, `b`), stage A waiting for stage B (`w` with the reason, `W`), guest readbacks (`R`, `r`). With `SOTC_GPU_TIMING=1` also when each command buffer started and ended on the GPU (`g`, `G`, on the CPU's clock through VK_EXT_calibrated_timestamps); frames are logged two frames late so that these are in. |
| `SOTC_READBACK_ON_A=1` | Guest readbacks go through the command processor after draining the draw pipeline, as before (A/B measurements; by default stage B records the copy at once). |
| `SOTC_MEMORY_TYPES=1` | Every 10 s, how much the GPU layer reads and binds of each kind of game memory (Onion, Garlic, flexible) and how the game maps memory (sizes, alignments). |
| `SOTC_TRACE_SRT_READBACKS=1` | Logs a sample of the times the command processor thread had to wait for data the GPU wrote (shader, which read, address, value before and after). |
| `SOTC_STREAM_THRESHOLD=<bytes>` | Read-only buffers up to that size are copied straight from game memory at each draw (default 8 KiB) instead of coming from the GPU layer's tracked copies (rules out a missed CPU write). |

## Native renderer (work in progress)

| Variable | What it does |
|---|---|
| `SOTC_RECORD_GNM=1` | Records the game's calls to its GPU library and checks the state model against the GPU registers on every draw. Report: `~/.local/share/sotcport/gnm_recorder.txt` (every 20 s). Much slower (with validation the logos alone take over a minute): the window title then says "diagnostics on: much slower". |
| `SOTC_RECORD_FRAMES="100,200"` | With `SOTC_RECORD_GNM=1`: writes every call of the frames at those seconds to `gnm_frames/`. |
| `SOTC_VALIDATE_NATIVE=all` | With `SOTC_RECORD_GNM=1`: runs compute dispatches again on the native renderer's own Vulkan device and compares the results with the GPU layer's. A list of shader hashes (`=1902028a,2ece299b`) checks only those. |
| `SOTC_VALIDATE_NATIVE_DRAWS=all` | With `SOTC_RECORD_GNM=1`: the same for draws (vertex + pixel shader), reported per shader pair. A list of hashes (vertex or pixel shader) checks only the draws that use them. |
| `SOTC_VALIDATE_NATIVE_COUNT=<n>` | Checks per shader (default 3). A check that matched while changing nothing does not count (up to 30 of them, at most one every 2 s): an empty scene proves little. |
| `SOTC_VALIDATE_NATIVE_START=<s>` | No checks during the first `s` seconds: the logos run at normal speed, so `SOTC_KEY_SCRIPT` times stay those of a normal session. To check gameplay: `SOTC_VALIDATE_NATIVE_START=70 SOTC_KEY_SCRIPT="36:Escape,38:K,39:K,40:K,41.5:Space,50:Space,54:Space,58:Space,75:W:40"` (skips the opening cinematic, continues the save, walks). |
| `SOTC_VALIDATE_NATIVE_DUMP=1` | Saves each check to `~/.local/share/sotcport/native/`: SPIR-V, bindings, samplers, flattened user data and the addresses it was read from, the GPU layer's images over each binding, the images and buffers before and after (native and GPU layer). It also compares the inputs (images and buffers the shaders only read) with the GPU layer's, and runs the check twice to tell order-dependent shaders apart. Slow: use with a short list of hashes. |
| `SOTC_NATIVE_VK_VALIDATION=1` | Turns on the Khronos validation layer for the native renderer's device. |
| `SOTC_NATIVE=shadow` | The native renderer's frontend reads every submission's command buffers itself and, at each draw and dispatch the GPU layer runs, compares its registers with the layer's; differences are reported in the log every 5 s ("Native: frontend"). `SOTC_NATIVE=frontend` only decodes (its cost). |
| `SOTC_TRACE_GNM=<addresses>` | Intercepts the listed GPU library functions and writes the command packets they produce to `gnm_trace.txt`. |
| `SOTC_SURVEY_GNM=1` | With `SOTC_RECORD_GNM=1`: counts calls to the other GPU library functions the game uses. |
| `SOTC_DUMP_RESOURCES=".csdr"` | Saves every resource whose name ends with that suffix as the game decompresses it (e.g. its shaders). |
| `SOTC_RECORDER_TRACE` | Extra tracing inside the recorder (development). |

## A/B switches (development; leave alone for play)

Each turns off an optimization that is on by default, to check whether it causes a problem:

| Variable | Turns off |
|---|---|
| `SOTC_NO_UPLOAD_GUARD=1` | The guard that keeps a texture dirty when the game rewrites it during an upload (the dark stones / glowing door fix). |
| `SOTC_NO_UPLOAD_PRECHECK=1` | The lock-free check that skips buffer uploads with nothing modified. |
| `SOTC_NO_HOT_WINDOWS=1` | Batched downloads of recently read GPU-written memory. |
| `SOTC_NO_IMAGE_DESC_CACHE=1` | The cache of texture descriptions per T#. |
| `SOTC_NO_FINDIMAGE_SHORTCUT=1` | The texture lookup shortcut (an exact match can only be on the first page). |

Experiments that were measured and left off (they did not help): `SOTC_FAULT_WINDOW=<KiB>`
(unprotect a window around each write fault), `SOTC_PIPE_FENCE_IN_CMDBUF=1`,
`SOTC_PIPE_COMMANDS_ON_B=1`.

Draw pipeline fine tuning and measurements: `SOTC_PIPE_SPIN_US=<µs>` (how long the recording
thread spins before sleeping), `SOTC_PIPE_SYNC_FENCES=1`, `SOTC_PIPE_SYNC_COMPUTE=1` (every compute
packet drains the pipeline), `SOTC_PIPE_NO_FENCE_WAITS=1`, `SOTC_PIPE_VERIFY=1`,
`SOTC_UNMAP_ON_GUEST_THREAD=1`.

## Other

| Variable | What it does |
|---|---|
| `SOTC_ALLOW_UNKNOWN_EBOOT=1` | Runs an `eboot.bin` of a version sotcport was not made for (expect crashes). |
| `SOTC_GAME=<dump>`, `SOTC_BUILD=<build folder>` | For `tools/bench_game.sh` (gameplay benchmark), not for the game. |
