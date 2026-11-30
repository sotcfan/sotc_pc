#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <string>

namespace render::translate {
struct ImageBinding;
}

// The GPU layer: window, VideoOut and Gnm (command buffers and shaders translated to Vulkan).
// For now this is shadPS4's renderer (third_party/shadps4), a temporary solution until the
// game's renderer gets a native interface of its own.

namespace gpu {

// Creates the window and the renderer, and registers the Gnm and VideoOut functions. Runs on the
// main thread, before the game is linked (the renderer must exist before the game maps memory).
bool Initialize(int sdk_version);

// `sotcport --list-displays`: one line per monitor, tab separated: its number (what SOTC_DISPLAY
// takes, 1 = the first), name, desktop size (<w>x<h>), refresh rate in Hz and 1 for the primary
// one. For the launcher. Returns the exit status.
int PrintDisplays();

// Handles window events for up to `timeout_ms`. Returns false once the window was closed.
bool ProcessEvents(int timeout_ms);

// Saves the next frame the game shows as a PNG (in <data>/gpu/screenshots; the log says where).
void RequestScreenshot();

// Waits (up to a few seconds) for the screenshots asked for to be written, before exiting.
void FinishScreenshots();

// How many frames have been presented so far (for the freeze watchdog in main.cpp).
unsigned long long FramesPresented();

// Captures the next frame in RenderDoc (<data>/gpu/captures), when it was loaded at startup
// (SOTC_RENDERDOC set).
void CaptureFrame();

// Diagnostics: `observer` sees every PM4 packet the GPU executes (address in game memory, size
// in dwords with the header, queue: 0 graphics, 1 constant engine, 2 compute). Set before the
// game starts; not thread-safe to change later.
using PacketObserver = void (*)(const std::uint32_t* packet, std::uint32_t dwords,
                                std::uint32_t queue);
void SetPacketObserver(PacketObserver observer);

// The native renderer (src/render/native): `observer` gets every submission on the submitting
// thread, before the GPU layer's command processor: queue 0 graphics (`dcb` and the constant
// engine's `ccb`), queue 2 compute (`dcb` only; `vqid` the Gnm virtual queue id). Set before the
// game starts.
using SubmitObserver = void (*)(std::uint32_t queue, std::uint32_t vqid,
                                const std::uint32_t* dcb, std::uint32_t dcb_dwords,
                                const std::uint32_t* ccb, std::uint32_t ccb_dwords);
void SetSubmitObserver(SubmitObserver observer);
// The register file as CLEAR_STATE leaves it in the GPU layer (0xD000 dwords, ReadRegister's
// indices).
void ReadDefaultRegisters(std::uint32_t* out);
// Where the GPU layer keeps the values draw packets set (indices into the register file).
struct DrawRegisterIndices {
    std::uint32_t index_base, draw_initiator, max_index_size, index_type, num_indices,
        num_instances, strmout_cntl;
    std::uint32_t compute_words; // the compute registers of a queue (from 0x2E00)
    std::uint32_t stage_enable;  // VGT_SHADER_STAGES_EN
    std::uint32_t programs[6];   // SPI_SHADER_PGM_LO of PS, VS, GS, ES, HS, LS (by HwStage)
};
DrawRegisterIndices GetDrawRegisterIndices();
// The GPU layer's register file itself (0xD000 dwords), for comparisons from the packet
// observer; and the queue whose commands are running (0 graphics, else the Gnm vqid).
const std::uint32_t* RegisterFile();
std::uint32_t CurrentQueue();
// Validation of the native renderer: `observer` gets the program hashes (the OrbShdr footer's)
// of the pipeline the GPU layer chose for the draw or dispatch its packet observer saw last, by
// hardware stage (fragment, vertex, geometry, export, hull, local, compute; 0 = not used).
// Also each stage's flattened user data as the layer computed it (`flats[stage]`, `flat_dwords`
// dwords: the user data registers, then what the SRT walk read).
// `permutations`: each stage's permutation hash (LoadLayerSpirv).
// `infos`: each stage's Shader::Info (render::translate::DescribeLayerProgram).
using PipelineObserver = void (*)(const std::uint64_t* program_hashes,
                                  const std::uint32_t* const* flats,
                                  const std::uint32_t* flat_dwords,
                                  const std::uint64_t* permutations, const void* const* infos);
void SetPipelineObserver(PipelineObserver observer);
// `observer` gets each program the GPU layer compiles or loads: its OrbShdr hash, its SRT walker
// (Shader::PFN_SrtWalker: walker(user_data, flat_out, read_log) fills the flattened user data
// past the 16 registers; null when the program reads no SRT) and the flattened size in dwords.
// `info` identifies the program for ListProgramBuffers.
using ProgramObserver = void (*)(std::uint64_t hash, const void* walker,
                                 std::uint32_t flat_dwords, const void* info);
void SetProgramObserver(ProgramObserver observer);
// The SPIR-V the GPU layer compiled for program `hash`, permutation `permutation` (from the
// pipeline observer), from its shader cache. False when it is not there.
bool LoadLayerSpirv(std::uint64_t hash, std::uint64_t permutation, std::vector<std::uint32_t>& out);
// `observer` gets every range of game memory the CPU wrote that the GPU layer tracks (a write
// fault or a tracking scan), from the thread that found it. Set before the game starts.
using CpuWriteObserver = void (*)(std::uint64_t address, std::uint64_t size);
void SetCpuWriteObserver(CpuWriteObserver observer);
// `observer` gets every range the GPU layer writes into game memory itself (readbacks of GPU
// data, labels, results computed on the CPU), which write tracking never reports.
void SetLayerWriteObserver(CpuWriteObserver observer);
// Whether the GPU layer's GPU wrote any of [address, address + size) since the CPU's copy was
// last brought up to date (the layer's buffer cache). Validation of the native renderer.
bool LayerGpuModified(std::uint64_t address, std::uint64_t size);
// Whether the GPU layer holds any of [address, address + size) as written by the CPU and not
// uploaded yet: its write tracking is off there, so further CPU writes go unreported.
bool LayerCpuModified(std::uint64_t address, std::uint64_t size);
// Whether the GPU layer tracks CPU writes to the page at `address` now (they are reported to the
// CPU write observer).
bool LayerTracksWrites(std::uint64_t address);
// The GPU layer's tracking state of the page at `address`, as text (diagnostics, slow).
std::string DescribeLayerPage(std::uint64_t address);
// The game memory buffers (V#s) program `info` (from the program observer) reads or writes, for
// the flattened user data `flat` (`flat_dwords` dwords). Any thread.
struct BufferRange {
    std::uint64_t address = 0, size = 0;
    bool written = false;
};
void ListProgramBuffers(const void* info, const std::uint32_t* flat, std::uint32_t flat_dwords,
                        std::vector<BufferRange>& out);

// Diagnostics: a register of the GPU layer's register file (shadPS4's reg_array index: context
// registers at 0xA000 + offset, SH at 0x2C00, uconfig at 0xC000) as it is right now. Only
// meaningful on the GPU thread, from inside a packet observer.
std::uint32_t ReadRegister(std::uint32_t index);
// A compute register (COMPUTE_*, 0x2E00-0x2E4F) of the queue whose commands are running; only
// meaningful from the packet observer (the GPU layer keeps one set per queue).
std::uint32_t ReadComputeRegister(std::uint32_t index);
// The base address of indirect draw arguments (set by SET_BASE; not a register).
std::uint64_t ReadIndirectArgsAddress();
// The whole register file (0xD000 dwords, ReadRegister's indices) as it is right now, and the
// render target extents Gnm passes in NOPs (AmdGpu::CbDbExtent, raw): what the next draw sees,
// from the packet observer. For the native renderer's validation (diag/native_validate.cpp).
void ReadRegisterFile(std::uint32_t* out);
void ReadRenderTargetExtents(std::uint32_t* color /* 8 */, std::uint32_t& depth);
// Whether the GPU layer holds a fast clear it has not applied yet of the target whose metadata
// (a color target's CMASK, a depth target's HTILE) is at `meta_address` (slice `slice`), when it
// binds the target for the next draw. `tracked`: the layer tracks the target's metadata (it then
// registers metadata it does not know yet, and new metadata starts cleared: the first draw to a
// new target clears it).
bool IsFastCleared(std::uint64_t meta_address, std::uint32_t slice, bool tracked);
// Makes game memory [address, address + size) hold what the GPU layer's GPU wrote there:
// finishes the queued GPU work and downloads it (waits). From the packet observer only.
void SyncGuestRange(std::uint64_t address, std::uint64_t size);
// Validation of the native renderer (diag/native_validate.cpp): the contents of the GPU layer's
// own image for `binding`, copied out linearly with the binding's copies into `out`
// (binding.guest_size bytes; only the rows ImageBinding::ForEachRow lists are written). The
// layer's image starts at the same address with the same extent and texel size and the same
// layout for the mips both have; it may have fewer or more mips than the binding (a T# per mip
// of a mip chain describes the image with last_level = that mip, and the layer keeps one image
// for them all). It is first brought up to date the way binding it does (CPU writes uploaded).
// `newer_only`: only an image that then holds GPU writes, which game memory lacks. Returns how
// many of the binding's mips (from 0) were copied: 0, with `why`, when none.
// From the packet observer only; waits for the GPU.
std::uint32_t ReadLayerImage(const render::translate::ImageBinding& binding, bool newer_only,
                             std::uint8_t* out, std::string& why);
// The stencil plane of the GPU layer's depth image for `binding` (found as ReadLayerImage does):
// binding.StencilBytes() bytes. False, with `why`, when it has no such image or no stencil.
bool ReadLayerStencil(const render::translate::ImageBinding& binding, std::uint8_t* out,
                      std::string& why);
// The GPU layer's images that overlap the binding's memory, one line each (offset from it,
// format, extent, texel size, tiling, size, mips, flags, and which one ReadLayerImage takes);
// for dumps.
std::string DescribeLayerImages(const render::translate::ImageBinding& binding);
// Whether the GPU layer's buffer cache holds GPU writes in [address, address + size) that game
// memory may lack (for dumps).
bool IsGpuModified(std::uint64_t address, std::uint64_t size);
// What the GPU layer's buffer arena holds for [address, address + size) (for dumps: may differ
// from game memory when its tracking missed a write). False when not resident there.
bool PeekLayerBuffer(std::uint64_t address, std::uint64_t size, std::uint8_t* out);

} // namespace gpu
