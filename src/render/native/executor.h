#pragma once

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include <xxhash.h>

#include "common/types.h"
#include "render/shader_translate.h"
#include "render/vulkan/device.h"

// The native renderer's executor (N4, ESCOPO_ATUAL.md): runs the game's work on the native
// device with the GPU layer's own translated shaders (their SPIR-V from the layer's shader cache,
// gpu::LoadLayerSpirv) and the native renderer's resources — buffers read from the memory mirror
// (descriptors into its windows, or device addresses in the flatbuf's tail), images from the
// image cache through a global image table of its own, the dynamic-load page table pointing into
// the mirror. The pipeline layouts follow the layer's (ComputePipeline, GraphicsPipeline): set 0
// the buffers that have descriptors, then the images that have descriptors, then the samplers,
// stage after stage (fragment first, then vertex); set 1 the global image table; the
// Shader::PushData block, whose buffer offsets count every buffer of every stage in that order.
//
// For now one dispatch or draw at a time, for validation in shadow mode: buffers the work writes
// get a copy of their own and images it writes are read back, before and after, so the mirror and
// the image cache keep game memory.

namespace render::native {

class ImageCache;
class MemoryMirror;

class Executor {
public:
    Executor(vk::Device& device, MemoryMirror& mirror, ImageCache& images);
    ~Executor();

    // What the work wrote: a buffer's range of game memory and its bytes after the run, or an
    // image (render target, storage image) with its contents before and after (linear, the
    // layout of the binding's copies).
    struct Output {
        u64 address = 0, size = 0;
        std::vector<u8> bytes;
        bool image = false;
        translate::ImageBinding binding;
        std::vector<u8> before;
        // The depth target's stencil plane (ImageBinding::StencilBytes: a byte per texel of mip
        // 0, layer after layer), compared with gpu::ReadLayerStencil.
        bool stencil = false;
    };
    // A program of the layer's, as the work uses it.
    struct Stage {
        const translate::TranslatedProgram* program = nullptr; // DescribeLayerProgram
        u64 permutation = 0; // the layer's permutation hash (its SPIR-V)
        // Images the layer's GPU wrote: linear contents read from the layer (by binding index;
        // empty: from the mirror).
        std::vector<std::vector<u8>> layer_images;
    };
    struct Dispatch {
        Stage stage;
        std::array<u32, 3> groups{}; // workgroups
        u32 lds_bytes = 0;           // shared memory per workgroup
        // DISPATCH_INDIRECT: the game address of the workgroup counts (3 dwords) the GPU wrote;
        // 0 for a direct dispatch. Continuous recording only.
        u64 indirect_args = 0;
    };
    // Runs `dispatch` and waits for it. Returns "" or why it was not run ("skip: ...") or failed
    // ("error: ...").
    std::string Run(const Dispatch& dispatch, std::vector<Output>& outputs);

    struct Draw {
        const translate::TranslatedDraw* state = nullptr; // fixed function state and targets
        Stage vertex, fragment; // fragment.program null: a depth-only draw
        // The targets' contents before the draw, from the layer (linear), by color slot; and
        // the depth target's. Empty: from the mirror.
        std::vector<std::vector<u8>> colors;
        std::vector<u8> depth;
        std::vector<u8> stencil; // the depth target's stencil plane (the layer's GPU holds it)
        // Fast clears the layer holds (CMASK/HTILE): the target starts as its clear value.
        std::vector<bool> color_cleared;
        bool depth_cleared = false;
    };
    // Runs `draw` (a direct draw) and waits for it; its targets are outputs.
    std::string RunDraw(const Draw& draw, std::vector<Output>& outputs);

private:
    struct Pipeline {
        VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
    };
    struct Binder;
    // A batch of continuously recorded work: its command buffer, descriptor pool, ring of small
    // data (flatbufs, shared memory) and what its uploads made, freed when its fence signals.
    struct Batch {
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkDescriptorPool descriptors = VK_NULL_HANDLE;
        vk::HostBuffer ring;
        u64 ring_head = 0;
        bool recording = false, in_flight = false;
        u32 items = 0;
        std::vector<vk::HostBuffer> temporary;
        std::vector<VkDescriptorPool> temporary_pools;
    };
    bool Allocate(Binder& binder, u64 size, VkDescriptorBufferInfo& info, u8*& data);
    // The batch being recorded (begun if none is), or null when none could be.
    Batch* CurrentBatch();
    VkDescriptorSet BatchSet(Batch& batch, VkDescriptorSetLayout layout);
    void WriteSet(Binder& binder, VkDescriptorSet set);
    VkShaderModule Module(const translate::TranslatedProgram& program, u64 permutation,
                          std::string& error);
    // Adds one stage's resources to `binder` (as Rasterizer::BindBuffers and BindTextures do).
    std::string BindStage(Binder& binder, const Stage& stage, VkShaderStageFlags stage_bit,
                          u64 lds_bytes, std::vector<Output>& outputs);
    // Makes set 0's layout, pool and set from what `binder` gathered, and writes it.
    bool MakeSet(Binder& binder, VkDescriptorSetLayout& layout, VkDescriptorPool& pool,
                 VkDescriptorSet& set);
    bool MakeLayout(VkDescriptorSetLayout set_layout, VkShaderStageFlags push_stages,
                    VkPipelineLayout& layout);
    // A draw's graphics pipeline, its fixed function state baked in (the color write masks
    // dynamic, when the device can).
    VkPipeline GraphicsPipeline(const translate::TranslatedDraw& draw, const Draw& d,
                                VkPipelineLayout layout, std::span<const VkFormat> formats,
                                std::span<const VkPipelineColorBlendAttachmentState> blends,
                                VkFormat depth_format, bool stencil,
                                std::vector<VkShaderModule>& aux_modules, std::string& error);
    bool EnsureTable();
    bool EnsurePageTable();
    VkImageView View(const void* entry, const translate::ImageBinding& binding);
    u32 TableIndex(VkImageView view);
    VkSampler Sampler(const translate::SamplerBinding& binding);

    vk::Device& device;
    MemoryMirror& mirror;
    ImageCache& images;
    std::unordered_map<u64, Pipeline> pipelines; // compute, by permutation hash
    std::unordered_map<u64, VkShaderModule> modules;
    // The global image table (set 1), as the layer's BindlessTable: entry 0 the null image.
    VkDescriptorSetLayout table_layout = VK_NULL_HANDLE;
    VkDescriptorPool table_pool = VK_NULL_HANDLE;
    VkDescriptorSet table = VK_NULL_HANDLE;
    std::unordered_map<VkImageView, u32> table_indices;
    u32 next_index = 1;
    // Fixed size keys, hashed whole (zero initialised, so padding never differs): looked up for
    // every image and sampler of every item.
    struct KeyHash {
        template <typename T>
        size_t operator()(const T& key) const {
            return XXH3_64bits(&key, sizeof(key));
        }
    };
    // A view: the image cache's entry and the view's parameters.
    struct ViewKey {
        const void* entry = nullptr;
        std::array<u32, 12> words{};
        bool operator==(const ViewKey&) const = default;
    };
    using SamplerKey = std::array<u32, (sizeof(translate::SamplerBinding) + 3) / 4>;
    std::unordered_map<ViewKey, VkImageView, KeyHash> views;
    std::unordered_map<SamplerKey, VkSampler, KeyHash> samplers;
    // The dynamic loads' page table (one device address per 64 KiB page of the 40-bit space,
    // pointing into the mirror) and fault buffer (a bit per page).
    vk::HostBuffer page_table, fault_buffer;
    // The GDS (Shader::BufferType::GdsBuffer, DMA_DATA to or from it): 64 KiB.
    vk::HostBuffer gds;
    bool EnsureGds();
    // A range of game memory (or of the GDS) as a buffer and offset.
    bool Range(u64 address, u64 size, bool in_gds, VkBuffer& buffer, u64& offset);
    u64 page_table_mirror_size = 0; // the mirror's size when the table was filled

    // Continuous recording.
    std::array<Batch, 3> batches;
    std::unique_ptr<Binder> record_binder; // RecordDispatch/RecordDraw's, reused item after item
    // The render pass open in the batch being recorded: its attachments and area.
    struct OpenPass {
        bool open = false;
        std::array<VkImageView, 8> colors{};
        u32 color_count = 0;
        VkImageView depth = VK_NULL_HANDLE;
        bool stencil = false;
        u32 width = 0, height = 0, layers = 0;
        VkPipeline pipeline = VK_NULL_HANDLE; // bound last in it
        bool wrote_memory = false;            // its last draw wrote a buffer or storage image
        bool operator==(const OpenPass& other) const {
            return open == other.open && colors == other.colors &&
                   color_count == other.color_count && depth == other.depth &&
                   stencil == other.stencil && width == other.width && height == other.height &&
                   layers == other.layers;
        }
    };
    OpenPass pass;
    u32 batch_index = 0;
    struct GraphicsEntry {
        VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        std::vector<VkShaderModule> aux_modules;
    };
    std::unordered_map<u64, GraphicsEntry> graphics_pipelines; // by state key
    std::unordered_map<ViewKey, VkImageView, KeyHash> target_views; // attachment views
    // Progress markers: after each item the GPU writes its serial (VK_AMD_buffer_marker), and the
    // last items' descriptions are kept: when the device is lost, which item it stopped at.
    vk::HostBuffer marker;
    u64 serial = 0;
    struct ItemNote {
        u64 serial = 0, hash = 0, address = 0;
        u32 count = 0, instances = 0;
        bool draw = false, indirect = false;
    };
    std::array<ItemNote, 4096> notes{};
    bool lost = false;
    void Mark(VkCommandBuffer cmd, const ItemNote& note);
    void ReportLost();

public:
    // --- continuous recording (N4d): work recorded into batches, nothing waited for --------------
    std::string RecordDispatch(const Dispatch& dispatch);
    // `state_key`: what the pipeline depends on (the frontend's state cache key); `indirect_args`:
    // the game address of an indirect draw's arguments (0: a direct draw).
    std::string RecordDraw(const Draw& draw, u64 state_key, u64 indirect_args);
    // The command processor's own memory writes, in order with the work (the GPU layer runs
    // them on its GPU; the native renderer has to too): a fill or a copy (DMA_DATA; `gds`: the
    // address is in the GDS, the GPU's small global data share), written dwords (WRITE_DATA, the
    // data an end-of-pipe event writes). False when the range is not in the mirror.
    bool RecordFill(u64 address, u64 size, u32 value, bool gds);
    bool RecordCopy(u64 destination, bool destination_gds, u64 source, bool source_gds, u64 size);
    bool RecordWrite(u64 address, const u32* data, u32 dwords);

    // Submits the batch being recorded (if any).
    void SubmitBatch();
    // Ends the render pass draws are being recorded into, if one is open: consecutive draws into
    // the same targets share one pass (no barrier between them, as on the GPU, where draws into
    // the same targets are ordered by the hardware); the game's cache flushes and waits end it
    // (the frontend calls this on them), as does any other kind of work.
    void EndPass();
    // Called right before a batch is submitted (the memory mirror is brought up to date then:
    // the batch's work reads it when it runs).
    std::function<void()> before_submit;
    // Record only (SOTC_NATIVE_RUN=record): batches are recorded and dropped, never submitted —
    // the CPU's cost measured without running anything on the GPU.
    bool record_only = false;
    // Synchronous (SOTC_NATIVE_RUN=sync): small batches, each waited for before the layer goes
    // on — in shadow mode the native renderer then reads memory at the time the layer does
    // (diagnostics: the game writes data once the layer's GPU is done with it, not ours).
    bool synchronous = false;
    // Consecutive draws into the same targets share a render pass (SOTC_NATIVE_PASSES=0: one
    // pass and a full barrier per draw, as before, for diagnostics).
    bool merge_passes = true;
    struct Counters {
        u64 items = 0, batches = 0, pipelines_made = 0, uploads = 0, waits = 0, memory_ops = 0,
            passes = 0;
    };
    Counters counters;
};

} // namespace render::native
