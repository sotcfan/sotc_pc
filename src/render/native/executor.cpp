#include "render/native/executor.h"

#include <algorithm>
#include <cstring>
#include <format>

#include "gpu/gpu.h"
#include "render/native/image_cache.h"
#include "render/native/memory_mirror.h"

namespace render::native {

namespace {

// Shader::PushData: x/y offset and scale, then one byte per buffer binding (how far its bound
// offset was moved down to meet the storage buffer alignment).
struct PushData {
    std::array<float, 4> viewport{};
    std::array<u8, 56> buf_offsets{};
};

// Read-only buffers without a real size (num_records ~4 GiB) get a window from their base, as
// the GPU layer does (Rasterizer::BindSize: SOTC_UNBOUNDED_WINDOW, 64 MiB).
constexpr u64 UnboundedWindow = 64ull << 20;

std::vector<u32> Words(const void* data, size_t bytes) {
    std::vector<u32> words((bytes + 3) / 4);
    std::memcpy(words.data(), data, bytes);
    return words;
}

} // namespace

Executor::Executor(vk::Device& device_, MemoryMirror& mirror_, ImageCache& images_)
    : device{device_}, mirror{mirror_}, images{images_} {}

Executor::~Executor() {
    const auto& api = device.api();
    const VkDevice handle = device.handle();
    for (auto& [key, p] : pipelines) {
        api.vkDestroyPipeline(handle, p.pipeline, nullptr);
        api.vkDestroyPipelineLayout(handle, p.layout, nullptr);
        api.vkDestroyDescriptorSetLayout(handle, p.set_layout, nullptr);
    }
    for (auto& [key, module] : modules) {
        api.vkDestroyShaderModule(handle, module, nullptr);
    }
    for (auto& [key, view] : views) {
        api.vkDestroyImageView(handle, view, nullptr);
    }
    for (auto& [key, sampler] : samplers) {
        api.vkDestroySampler(handle, sampler, nullptr);
    }
    if (table_pool) {
        api.vkDestroyDescriptorPool(handle, table_pool, nullptr);
        api.vkDestroyDescriptorSetLayout(handle, table_layout, nullptr);
    }
    device.Destroy(page_table);
    device.Destroy(fault_buffer);
}

bool Executor::EnsureTable() {
    if (table) {
        return true;
    }
    const auto& api = device.api();
    const VkDevice handle = device.handle();
    const u32 size = translate::BindlessTableSize();
    // As the layer's BindlessTable: partially bound, written while command buffers that use other
    // entries are recorded or run.
    const VkDescriptorBindingFlags flags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                                           VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                                           VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
    const VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
        .bindingCount = 1,
        .pBindingFlags = &flags,
    };
    const VkDescriptorSetLayoutBinding binding{
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .descriptorCount = size,
        .stageFlags = VK_SHADER_STAGE_ALL,
    };
    const VkDescriptorSetLayoutCreateInfo layout_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = &flags_info,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
        .bindingCount = 1,
        .pBindings = &binding,
    };
    if (api.vkCreateDescriptorSetLayout(handle, &layout_info, nullptr, &table_layout) !=
        VK_SUCCESS) {
        return false;
    }
    const VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, size};
    const VkDescriptorPoolCreateInfo pool_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &pool_size,
    };
    if (api.vkCreateDescriptorPool(handle, &pool_info, nullptr, &table_pool) != VK_SUCCESS) {
        return false;
    }
    const VkDescriptorSetAllocateInfo allocate{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = table_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &table_layout,
    };
    if (api.vkAllocateDescriptorSets(handle, &allocate, &table) != VK_SUCCESS) {
        return false;
    }
    // Entry 0: the null image (robustness2's null descriptor), what the layer binds for a null T#.
    const VkDescriptorImageInfo null_image{VK_NULL_HANDLE, VK_NULL_HANDLE,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = table,
        .dstBinding = 0,
        .dstArrayElement = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .pImageInfo = &null_image,
    };
    api.vkUpdateDescriptorSets(handle, 1, &write, 0, nullptr);
    return true;
}

u32 Executor::TableIndex(VkImageView view) {
    if (const auto it = table_indices.find(view); it != table_indices.end()) {
        return it->second;
    }
    if (next_index >= translate::BindlessTableSize()) {
        return 0;
    }
    const u32 index = next_index++;
    const VkDescriptorImageInfo info{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = table,
        .dstBinding = 0,
        .dstArrayElement = index,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .pImageInfo = &info,
    };
    device.api().vkUpdateDescriptorSets(device.handle(), 1, &write, 0, nullptr);
    table_indices.emplace(view, index);
    return index;
}

bool Executor::EnsurePageTable() {
    // One device address per 64 KiB page (translate::DmaPageBits) of the game's 40-bit space:
    // where dynamic loads find the page in the mirror (0: absent, the load sets the page's fault
    // bit and reads 0). Filled again when the mirror grew.
    const u64 entries = translate::DmaPageCount;
    if (!page_table.buffer) {
        if (!device.CreateMappedVramBuffer(entries * 8, page_table) ||
            !device.CreateMappedVramBuffer(entries / 8, fault_buffer)) {
            return false;
        }
        std::memset(fault_buffer.data, 0, entries / 8);
    }
    if (page_table_mirror_size == mirror.Size()) {
        return true;
    }
    page_table_mirror_size = mirror.Size();
    std::vector<u64> table(entries, 0);
    for (const auto& [start, end] : hle::kernel::MappedRanges()) {
        for (u64 page = start >> translate::DmaPageBits;
             page <= (end - 1) >> translate::DmaPageBits && page < entries; ++page) {
            table[page] = mirror.DeviceAddress(page << translate::DmaPageBits);
        }
    }
    std::memcpy(page_table.data, table.data(), entries * 8);
    return true;
}

VkImageView Executor::View(const void* entry_pointer, const translate::ImageBinding& b) {
    const auto& entry = *static_cast<const ImageCache::Entry*>(entry_pointer);
    std::vector<u32> key = Words(&entry_pointer, sizeof(entry_pointer));
    for (const u32 word : {b.view_type, b.view_format, b.swizzle[0], b.swizzle[1], b.swizzle[2],
                           b.swizzle[3], b.view_base_level, b.view_levels, b.view_base_layer,
                           b.view_layers, std::bit_cast<u32>(b.view_min_lod)}) {
        key.push_back(word);
    }
    if (const auto it = views.find(key); it != views.end()) {
        return it->second;
    }
    const VkImageViewMinLodCreateInfoEXT min_lod{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT,
        .minLod = b.view_min_lod,
    };
    const VkImageViewCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = b.view_min_lod != 0 && device.HasMinLod() ? &min_lod : nullptr,
        .image = entry.image.image,
        .viewType = static_cast<VkImageViewType>(b.view_type),
        .format = static_cast<VkFormat>(b.view_format ? b.view_format : b.vk_format),
        .components = {static_cast<VkComponentSwizzle>(b.swizzle[0]),
                       static_cast<VkComponentSwizzle>(b.swizzle[1]),
                       static_cast<VkComponentSwizzle>(b.swizzle[2]),
                       static_cast<VkComponentSwizzle>(b.swizzle[3])},
        .subresourceRange = {entry.aspect, b.view_base_level, b.view_levels,
                             b.volume ? 0u : b.view_base_layer, b.volume ? 1u : b.view_layers},
    };
    VkImageView view = VK_NULL_HANDLE;
    if (device.api().vkCreateImageView(device.handle(), &info, nullptr, &view) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    views.emplace(std::move(key), view);
    return view;
}

VkSampler Executor::Sampler(const translate::SamplerBinding& b) {
    std::vector<u32> key = Words(&b, sizeof(b));
    if (const auto it = samplers.find(key); it != samplers.end()) {
        return it->second;
    }
    const VkSamplerCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = static_cast<VkFilter>(b.mag_filter),
        .minFilter = static_cast<VkFilter>(b.min_filter),
        .mipmapMode = static_cast<VkSamplerMipmapMode>(b.mipmap_mode),
        .addressModeU = static_cast<VkSamplerAddressMode>(b.address_u),
        .addressModeV = static_cast<VkSamplerAddressMode>(b.address_v),
        .addressModeW = static_cast<VkSamplerAddressMode>(b.address_w),
        .mipLodBias = b.lod_bias,
        .anisotropyEnable = b.anisotropy && device.MaxAnisotropy() > 1.0f,
        .maxAnisotropy = std::clamp(b.max_anisotropy, 1.0f, device.MaxAnisotropy()),
        .compareEnable = b.compare,
        .compareOp = static_cast<VkCompareOp>(b.compare_op),
        .minLod = b.min_lod,
        .maxLod = b.max_lod,
        .borderColor = static_cast<VkBorderColor>(b.border),
    };
    VkSampler sampler = VK_NULL_HANDLE;
    if (device.api().vkCreateSampler(device.handle(), &info, nullptr, &sampler) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    samplers.emplace(std::move(key), sampler);
    return sampler;
}

const Executor::Pipeline* Executor::ComputePipeline(const translate::TranslatedProgram& program,
                                                    u64 permutation, std::string& error) {
    if (const auto it = pipelines.find(permutation); it != pipelines.end()) {
        return &it->second;
    }
    const auto& api = device.api();
    const VkDevice handle = device.handle();
    std::vector<u32> spirv;
    if (!gpu::LoadLayerSpirv(program.hash, permutation, spirv)) {
        error = "SPIR-V not in the layer's shader cache";
        return nullptr;
    }
    const VkShaderModuleCreateInfo module_info{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spirv.size() * 4,
        .pCode = spirv.data(),
    };
    VkShaderModule module = VK_NULL_HANDLE;
    if (api.vkCreateShaderModule(handle, &module_info, nullptr, &module) != VK_SUCCESS) {
        error = "could not create the shader module";
        return nullptr;
    }
    modules.emplace(permutation, module);
    // Set 0, as the layer's ComputePipeline: the buffers with descriptors, the images with
    // descriptors, the samplers.
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    for (const auto& buffer : program.buffers) {
        if (!buffer.bda) {
            bindings.push_back({static_cast<u32>(bindings.size()),
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
                                nullptr});
        }
    }
    for (const auto& image : program.image_bindings) {
        if (!image.bindless) {
            bindings.push_back({static_cast<u32>(bindings.size()),
                                image.written ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                              : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        }
    }
    for (size_t s = 0; s < program.sampler_bindings.size(); ++s) {
        bindings.push_back({static_cast<u32>(bindings.size()), VK_DESCRIPTOR_TYPE_SAMPLER, 1,
                            VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    }
    Pipeline p;
    const VkDescriptorSetLayoutCreateInfo set_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = static_cast<u32>(bindings.size()),
        .pBindings = bindings.data(),
    };
    if (api.vkCreateDescriptorSetLayout(handle, &set_info, nullptr, &p.set_layout) != VK_SUCCESS) {
        error = "could not create the descriptor set layout";
        return nullptr;
    }
    const VkDescriptorSetLayout sets[2] = {p.set_layout, table_layout};
    const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushData)};
    const VkPipelineLayoutCreateInfo layout_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 2,
        .pSetLayouts = sets,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &push,
    };
    if (api.vkCreatePipelineLayout(handle, &layout_info, nullptr, &p.layout) != VK_SUCCESS) {
        error = "could not create the pipeline layout";
        return nullptr;
    }
    // The GCN code assumes 64-wide waves.
    const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = 64,
    };
    const VkComputePipelineCreateInfo pipeline_info{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage =
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .pNext = &subgroup,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = module,
                .pName = "main",
            },
        .layout = p.layout,
    };
    if (api.vkCreateComputePipelines(handle, VK_NULL_HANDLE, 1, &pipeline_info, nullptr,
                                     &p.pipeline) != VK_SUCCESS) {
        error = "could not create the compute pipeline";
        return nullptr;
    }
    return &pipelines.emplace(permutation, p).first->second;
}

std::string Executor::Run(const Dispatch& d, std::vector<Output>& outputs) {
    outputs.clear();
    const auto& program = *d.program;
    const auto& api = device.api();
    const VkDevice handle = device.handle();
    if (!EnsureTable() || !EnsurePageTable()) {
        return "error: could not make the image table or the page table";
    }
    std::string error;
    const Pipeline* pipeline = ComputePipeline(program, d.permutation, error);
    if (!pipeline) {
        return "error: " + error;
    }

    // Everything made for this run, freed at the end.
    std::vector<vk::HostBuffer> temporary;
    struct Written {
        size_t output;
        vk::HostBuffer buffer;
        u64 adjust;
    };
    std::vector<Written> written;
    const auto cleanup = [&] {
        for (auto& buffer : temporary) {
            device.Destroy(buffer);
        }
        images.Release();
    };
    const u64 alignment = device.StorageAlignment();
    PushData push{};
    std::vector<u32> tail; // BDA slots, then bindless image indices
    std::vector<VkDescriptorBufferInfo> buffer_infos;
    std::vector<VkDescriptorImageInfo> image_infos;
    buffer_infos.reserve(program.buffers.size());
    image_infos.reserve(program.image_bindings.size() + program.sampler_bindings.size());
    size_t flatbuf_info = ~size_t{0};
    struct Copy {
        VkBuffer source;
        u64 offset;
        VkBuffer destination;
        u64 size;
    };
    std::vector<Copy> copies; // window -> written buffer's copy, before the run

    // --- buffers ---------------------------------------------------------------------------
    for (size_t i = 0; i < program.buffers.size(); ++i) {
        const auto& b = program.buffers[i];
        if (b.bda) {
            u64 address = 0;
            u32 size = 0;
            if (b.address && b.size) {
                address = mirror.DeviceAddress(b.address);
                size = static_cast<u32>(std::min(b.size, MemoryMirror::MaxRange));
            }
            if (!address) {
                // An empty buffer still gets a valid address (the shader reads element 0 and
                // drops it), as the layer does.
                address = device.DeviceAddress(page_table);
                size = 0;
            }
            tail.push_back(static_cast<u32>(address));
            tail.push_back(static_cast<u32>(address >> 32));
            tail.push_back(size);
            tail.push_back(0);
            continue;
        }
        switch (b.kind) {
        case translate::BufferKind::Guest: {
            if (!b.address || !b.size) {
                buffer_infos.push_back({VK_NULL_HANDLE, 0, VK_WHOLE_SIZE});
                break;
            }
            const u64 size = b.written ? b.size : std::min(b.size, UnboundedWindow);
            const u64 aligned = b.address & ~(alignment - 1);
            const u64 adjust = b.address - aligned;
            VkBuffer window;
            u64 offset;
            if (size + adjust > MemoryMirror::MaxRange ||
                !mirror.Locate(aligned, size + adjust, window, offset)) {
                cleanup();
                return std::format("skip: buffer {:#x}+{:#x} not in the mirror", b.address, size);
            }
            push.buf_offsets[i] = static_cast<u8>(adjust);
            if (b.written) {
                // A copy of its own: the run's result is read back; the mirror keeps game memory.
                vk::HostBuffer copy;
                if (!device.CreateHostBuffer(size + adjust, copy)) {
                    cleanup();
                    return "error: no buffer for a written range";
                }
                temporary.push_back(copy);
                copies.push_back({window, offset, copy.buffer, size + adjust});
                outputs.push_back({.address = b.address, .size = size});
                written.push_back({outputs.size() - 1, copy, adjust});
                buffer_infos.push_back({copy.buffer, 0, size + adjust});
            } else {
                buffer_infos.push_back({window, offset, size + adjust});
            }
            break;
        }
        case translate::BufferKind::Flatbuf:
            flatbuf_info = buffer_infos.size();
            buffer_infos.push_back({}); // below, once the tail is known
            break;
        case translate::BufferKind::PageTable:
            buffer_infos.push_back({page_table.buffer, 0, page_table.size});
            break;
        case translate::BufferKind::FaultBuffer:
            buffer_infos.push_back({fault_buffer.buffer, 0, fault_buffer.size});
            break;
        case translate::BufferKind::SharedMemory: {
            const u64 size =
                std::max<u64>(u64{d.lds_bytes} * d.groups[0] * d.groups[1] * d.groups[2], 4);
            vk::HostBuffer lds;
            if (!device.CreateHostBuffer(size, lds)) {
                cleanup();
                return "error: no shared memory buffer";
            }
            temporary.push_back(lds);
            std::memset(lds.data, 0, size);
            buffer_infos.push_back({lds.buffer, 0, size});
            break;
        }
        case translate::BufferKind::Inline: // the user clip planes: compute never reads them
            buffer_infos.push_back({VK_NULL_HANDLE, 0, VK_WHOLE_SIZE});
            break;
        default:
            cleanup();
            return std::format("skip: special buffer {}", b.name);
        }
    }

    // --- images ----------------------------------------------------------------------------
    std::vector<std::pair<ImageCache::Entry*, size_t>> uploads; // entry, binding index
    std::vector<bool> storage_slots; // per image descriptor: a storage image
    struct WrittenImage {
        size_t output;
        ImageCache::Entry* entry;
        vk::HostBuffer before, after;
    };
    std::vector<WrittenImage> written_images;
    std::vector<VkDescriptorImageInfo> table_free_infos;
    for (size_t j = 0; j < program.image_bindings.size(); ++j) {
        const auto& b = program.image_bindings[j];
        if (!b.address) {
            if (b.bindless) {
                tail.push_back(0); // the table's null image
            } else {
                image_infos.push_back({VK_NULL_HANDLE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL});
            }
            continue;
        }
        if (b.per_mip_descriptors) {
            cleanup();
            return "skip: per-mip image descriptors";
        }
        if ((b.written || b.storage) && (b.block || b.depth_image)) {
            cleanup();
            return "skip: storage image of a compressed or depth format";
        }
        ImageCache::Entry* entry = images.Get(b);
        if (!entry) {
            cleanup();
            return "skip: image could not be made";
        }
        uploads.emplace_back(entry, j);
        const VkImageView view = View(entry, b);
        if (!view) {
            cleanup();
            return "error: could not make an image view";
        }
        if (b.bindless) {
            tail.push_back(TableIndex(view));
        } else {
            image_infos.push_back({VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL});
            storage_slots.push_back(b.written); // as the layout (the layer's ComputePipeline)
        }
        if (b.written) {
            // Read back before and after the run.
            vk::HostBuffer before, after;
            if (!device.CreateHostBuffer(b.guest_size, before) ||
                !device.CreateHostBuffer(b.guest_size, after)) {
                cleanup();
                return "error: no image readback buffer";
            }
            std::memset(before.data, 0, b.guest_size);
            std::memset(after.data, 0, b.guest_size);
            temporary.push_back(before);
            temporary.push_back(after);
            Output& output = outputs.emplace_back();
            output.address = b.address;
            output.size = b.guest_size;
            output.image = true;
            output.binding = b;
            written_images.push_back({outputs.size() - 1, entry, before, after});
        }
    }
    const size_t first_sampler = image_infos.size();
    for (const auto& b : program.sampler_bindings) {
        const VkSampler sampler = Sampler(b);
        if (!sampler) {
            cleanup();
            return "error: could not make a sampler";
        }
        image_infos.push_back({sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED});
    }

    // --- the flatbuf: the flattened user data, the BDA slots, the bindless indices -----------
    if (flatbuf_info != ~size_t{0}) {
        const u64 size = (program.flatbuf.size() + tail.size()) * 4;
        vk::HostBuffer flat;
        if (!device.CreateHostBuffer(std::max<u64>(size, 4), flat)) {
            cleanup();
            return "error: no flatbuf";
        }
        temporary.push_back(flat);
        std::memcpy(flat.data, program.flatbuf.data(), program.flatbuf.size() * 4);
        std::memcpy(flat.data + program.flatbuf.size() * 4, tail.data(), tail.size() * 4);
        buffer_infos[flatbuf_info] = {flat.buffer, 0, std::max<u64>(size, 4)};
    }

    // --- set 0 -------------------------------------------------------------------------------
    const u32 buffer_count = static_cast<u32>(buffer_infos.size());
    const u32 image_count = static_cast<u32>(first_sampler);
    const u32 sampler_count = static_cast<u32>(image_infos.size() - first_sampler);
    const VkDescriptorPoolSize sizes[4] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, std::max(buffer_count, 1u)},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, std::max(image_count, 1u)},
        {VK_DESCRIPTOR_TYPE_SAMPLER, std::max(sampler_count, 1u)},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, std::max(image_count, 1u)},
    };
    const VkDescriptorPoolCreateInfo pool_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 4,
        .pPoolSizes = sizes,
    };
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (api.vkCreateDescriptorPool(handle, &pool_info, nullptr, &pool) != VK_SUCCESS) {
        cleanup();
        return "error: no descriptor pool";
    }
    const VkDescriptorSetAllocateInfo allocate{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &pipeline->set_layout,
    };
    if (api.vkAllocateDescriptorSets(handle, &allocate, &set) != VK_SUCCESS) {
        api.vkDestroyDescriptorPool(handle, pool, nullptr);
        cleanup();
        return "error: no descriptor set";
    }
    std::vector<VkWriteDescriptorSet> writes;
    u32 binding = 0;
    for (const auto& info : buffer_infos) {
        writes.push_back({.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                          .dstSet = set,
                          .dstBinding = binding++,
                          .descriptorCount = 1,
                          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                          .pBufferInfo = &info});
    }
    for (size_t k = 0; k < image_infos.size(); ++k) {
        writes.push_back({.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                          .dstSet = set,
                          .dstBinding = binding++,
                          .descriptorCount = 1,
                          .descriptorType = k >= first_sampler ? VK_DESCRIPTOR_TYPE_SAMPLER
                                            : storage_slots[k] ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                               : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                          .pImageInfo = &image_infos[k]});
    }
    api.vkUpdateDescriptorSets(handle, static_cast<u32>(writes.size()), writes.data(), 0, nullptr);

    // --- run ---------------------------------------------------------------------------------
    bool uploaded = true;
    const bool ran = device.Run([&](VkCommandBuffer cmd) {
        for (const auto& [entry, j] : uploads) {
            const bool from_layer = j < d.layer_images.size() && !d.layer_images[j].empty();
            uploaded &= from_layer ? images.RecordUploadLinear(cmd, *entry, d.layer_images[j])
                                   : images.RecordUpload(cmd, *entry);
        }
        for (const Copy& copy : copies) {
            const VkBufferCopy region{copy.offset, 0, copy.size};
            api.vkCmdCopyBuffer(cmd, copy.source, copy.destination, 1, &region);
        }
        if (!written_images.empty()) {
            const VkMemoryBarrier uploaded_barrier{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            };
            api.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &uploaded_barrier, 0,
                                     nullptr, 0, nullptr);
            for (const auto& w : written_images) {
                images.RecordReadback(cmd, *w.entry, w.before);
            }
        }
        const VkMemoryBarrier ready{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        api.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT |
                                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &ready, 0, nullptr, 0,
                                 nullptr);
        api.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->pipeline);
        const VkDescriptorSet sets[2] = {set, table};
        api.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->layout, 0, 2,
                                    sets, 0, nullptr);
        api.vkCmdPushConstants(cmd, pipeline->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               sizeof(push), &push);
        api.vkCmdDispatch(cmd, d.groups[0], d.groups[1], d.groups[2]);
        const VkMemoryBarrier done{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        };
        api.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &done, 0, nullptr, 0, nullptr);
        if (!written_images.empty()) {
            const VkMemoryBarrier written_barrier{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            };
            api.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &written_barrier, 0,
                                     nullptr, 0, nullptr);
            for (const auto& w : written_images) {
                images.RecordReadback(cmd, *w.entry, w.after);
            }
            const VkMemoryBarrier read_barrier{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
            };
            api.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &read_barrier, 0, nullptr,
                                     0, nullptr);
        }
    });
    api.vkDestroyDescriptorPool(handle, pool, nullptr);
    if (!ran || !uploaded) {
        cleanup();
        return ran ? "skip: an image could not be uploaded" : "error: the run failed";
    }
    for (const auto& w : written) {
        auto& output = outputs[w.output];
        output.bytes.assign(w.buffer.data + w.adjust, w.buffer.data + w.adjust + output.size);
    }
    for (const auto& w : written_images) {
        auto& output = outputs[w.output];
        output.before.assign(w.before.data, w.before.data + output.size);
        output.bytes.assign(w.after.data, w.after.data + output.size);
    }
    cleanup();
    return "";
}

} // namespace render::native
