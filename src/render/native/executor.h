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
// the mirror. The pipeline layouts follow the layer's (ComputePipeline): set 0 the buffers that
// have descriptors, then the images that have descriptors, then the samplers; set 1 the global
// image table; the Shader::PushData block.
//
// For now one dispatch at a time, for validation in shadow mode: buffers the dispatch writes get
// a copy of their own, read back after the run, so the mirror keeps game memory.

namespace render::native {

class ImageCache;
class MemoryMirror;

class Executor {
public:
    Executor(vk::Device& device, MemoryMirror& mirror, ImageCache& images);
    ~Executor();

    // A buffer the dispatch wrote: its range of game memory and the bytes after the run.
    struct Output {
        u64 address = 0, size = 0;
        std::vector<u8> bytes;
        // A written image: its binding, and its contents before the run (linear, the layout of
        // the binding's copies, as `bytes` after it).
        bool image = false;
        translate::ImageBinding binding;
        std::vector<u8> before;
    };
    struct Dispatch {
        const translate::TranslatedProgram* program = nullptr; // DescribeLayerProgram
        u64 permutation = 0;           // the layer's permutation hash (its SPIR-V)
        std::array<u32, 3> groups{};   // workgroups
        u32 lds_bytes = 0;             // shared memory per workgroup
        // Images the layer's GPU wrote: linear contents read from the layer (by binding index;
        // empty: from the mirror).
        std::vector<std::vector<u8>> layer_images;
    };
    // Runs `dispatch` and waits for it. Returns "" or why it was not run (a skip) / failed.
    std::string Run(const Dispatch& dispatch, std::vector<Output>& outputs);

private:
    struct Pipeline {
        VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
    };
    const Pipeline* ComputePipeline(const translate::TranslatedProgram& program, u64 permutation,
                                    std::string& error);
    bool EnsureTable();
    bool EnsurePageTable();
    VkImageView View(const void* entry, const translate::ImageBinding& binding);
    u32 TableIndex(VkImageView view);
    VkSampler Sampler(const translate::SamplerBinding& binding);

    vk::Device& device;
    MemoryMirror& mirror;
    ImageCache& images;
    std::unordered_map<u64, Pipeline> pipelines; // by permutation hash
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
