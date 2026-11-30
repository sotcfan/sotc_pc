#pragma once

#include <array>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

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
    std::map<std::vector<u32>, VkImageView> views; // by {entry, view parameters}
    std::map<std::vector<u32>, VkSampler> samplers; // by the sampler's parameters
    // The dynamic loads' page table (one device address per 64 KiB page of the 40-bit space,
    // pointing into the mirror) and fault buffer (a bit per page).
    vk::HostBuffer page_table, fault_buffer;
    u64 page_table_mirror_size = 0; // the mirror's size when the table was filled
};

} // namespace render::native
