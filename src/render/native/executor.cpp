#include "render/native/executor.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <string_view>

#include "common/log.h"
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

} // namespace

// What one piece of work binds, gathered stage by stage (BindStage) before set 0 is made.
struct Executor::Binder {
    std::vector<VkDescriptorSetLayoutBinding> layout; // set 0's bindings, in order
    // Per binding: a buffer or an image/sampler descriptor (index into the vectors below).
    struct Write {
        VkDescriptorType type;
        size_t index;
    };
    std::vector<Write> writes;
    std::vector<VkDescriptorBufferInfo> buffers;
    std::vector<VkDescriptorImageInfo> images;
    PushData push{};
    u32 buffer_index = 0; // Shader::PushData's buffer counter, across stages
    // Images to upload before the run: the entry and its linear contents (null: the mirror).
    std::vector<std::pair<ImageCache::Entry*, const std::vector<u8>*>> uploads;
    // Window ranges copied into written buffers' own copies before the run.
    struct Copy {
        VkBuffer source;
        u64 offset;
        VkBuffer destination;
        u64 size;
    };
    std::vector<Copy> copies;
    struct WrittenBuffer {
        size_t output;
        vk::HostBuffer buffer;
        u64 adjust;
    };
    std::vector<WrittenBuffer> written;
    struct WrittenImage {
        size_t output;
        ImageCache::Entry* entry;
        vk::HostBuffer before, after;
    };
    std::vector<WrittenImage> written_images;
    std::vector<vk::HostBuffer> temporary; // freed after the run
    std::vector<VkImageView> temporary_views;
    // Continuous recording (RecordDispatch, RecordDraw): small data goes to the batch's ring,
    // written buffers are bound in place (the mirror is the native renderer's memory), written
    // images are not read back, and images are uploaded once.
    Batch* batch = nullptr;
    std::vector<u32> tail; // BindStage's scratch: BDA slots, then bindless image indices
    // What decides whether a draw may join the open render pass (no barrier before it): it
    // writes memory (a buffer, a storage image, the GDS), or samples one of these images.
    bool writes_memory = false;
    std::vector<const void*> sampled;

    // Empties it for the next item, keeping the vectors' storage (continuous recording reuses
    // one binder: no allocation per item).
    void Reset(Batch* for_batch) {
        layout.clear();
        writes.clear();
        buffers.clear();
        images.clear();
        push = {};
        buffer_index = 0;
        uploads.clear();
        writes_memory = false;
        sampled.clear();
        copies.clear();
        written.clear();
        written_images.clear();
        temporary.clear();
        temporary_views.clear();
        batch = for_batch;
    }

    void Add(VkDescriptorType type, VkShaderStageFlags stage, size_t index) {
        layout.push_back({static_cast<u32>(layout.size()), type, 1, stage, nullptr});
        writes.push_back({type, index});
    }
};

Executor::Executor(vk::Device& device_, MemoryMirror& mirror_, ImageCache& images_)
    : device{device_}, mirror{mirror_}, images{images_}, record_binder{std::make_unique<Binder>()} {}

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
    // A storage view and a sampled one differ in usage (`written`).
    const ViewKey key{entry_pointer,
                      {u32{b.written}, b.view_type, b.view_format, b.swizzle[0], b.swizzle[1],
                       b.swizzle[2], b.swizzle[3], b.view_base_level, b.view_levels,
                       b.view_base_layer, b.view_layers, std::bit_cast<u32>(b.view_min_lod)}};
    if (const auto it = views.find(key); it != views.end()) {
        return it->second;
    }
    // The view's own usage: the image may store or render in other formats than this view's.
    const VkImageViewUsageCreateInfo usage{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
        .usage = b.written ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT,
    };
    const VkImageViewMinLodCreateInfoEXT min_lod{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT,
        .pNext = &usage,
        .minLod = b.view_min_lod,
    };
    const VkImageViewCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = b.view_min_lod != 0 && device.HasMinLod() ? static_cast<const void*>(&min_lod)
                                                           : &usage,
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
    views.emplace(key, view);
    return view;
}

VkSampler Executor::Sampler(const translate::SamplerBinding& b) {
    SamplerKey key{};
    std::memcpy(key.data(), &b, sizeof(b));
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
    samplers.emplace(key, sampler);
    return sampler;
}


VkShaderModule Executor::Module(const translate::TranslatedProgram& program, u64 permutation,
                                std::string& error) {
    if (const auto it = modules.find(permutation); it != modules.end()) {
        return it->second;
    }
    std::vector<u32> spirv;
    if (!gpu::LoadLayerSpirv(program.hash, permutation, spirv)) {
        error = "SPIR-V not in the layer's shader cache";
        return VK_NULL_HANDLE;
    }
    const VkShaderModuleCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spirv.size() * 4,
        .pCode = spirv.data(),
    };
    VkShaderModule module = VK_NULL_HANDLE;
    if (device.api().vkCreateShaderModule(device.handle(), &info, nullptr, &module) !=
        VK_SUCCESS) {
        error = "could not create the shader module";
        return VK_NULL_HANDLE;
    }
    modules.emplace(permutation, module);
    return module;
}

bool Executor::Allocate(Binder& binder, u64 size, VkDescriptorBufferInfo& info, u8*& data) {
    if (binder.batch) {
        // From the batch's ring (storage buffer offsets aligned).
        Batch& batch = *binder.batch;
        const u64 alignment = std::max<u64>(device.StorageAlignment(), 16);
        const u64 offset = (batch.ring_head + alignment - 1) & ~(alignment - 1);
        if (offset + size > batch.ring.size) {
            return false;
        }
        batch.ring_head = offset + size;
        info = {batch.ring.buffer, offset, size};
        data = batch.ring.data + offset;
        return true;
    }
    vk::HostBuffer buffer;
    if (!device.CreateHostBuffer(size, buffer)) {
        return false;
    }
    binder.temporary.push_back(buffer);
    info = {buffer.buffer, 0, size};
    data = buffer.data;
    return true;
}

std::string Executor::BindStage(Binder& binder, const Stage& stage, VkShaderStageFlags stage_bit,
                                u64 lds_bytes, std::vector<Output>& outputs) {
    const auto& program = *stage.program;
    const u64 alignment = device.StorageAlignment();
    std::vector<u32>& tail = binder.tail;
    tail.clear();
    size_t flatbuf = ~size_t{0};

    // --- buffers (Rasterizer::BindBuffers) ----------------------------------------------------
    for (const auto& b : program.buffers) {
        const u32 push_index = binder.buffer_index++;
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
        binder.writes_memory |= b.written;
        switch (b.kind) {
        case translate::BufferKind::Guest: {
            if (!b.address || !b.size) {
                binder.buffers.push_back({VK_NULL_HANDLE, 0, VK_WHOLE_SIZE});
                break;
            }
            const u64 size = b.written ? b.size : std::min(b.size, UnboundedWindow);
            const u64 aligned = b.address & ~(alignment - 1);
            const u64 adjust = b.address - aligned;
            VkBuffer window;
            u64 offset;
            if (size + adjust > MemoryMirror::MaxRange ||
                !mirror.Locate(aligned, size + adjust, window, offset)) {
                return std::format("skip: buffer {:#x}+{:#x} not in the mirror", b.address, size);
            }
            binder.push.buf_offsets[push_index] = static_cast<u8>(adjust);
            if (b.written && !binder.batch) {
                // A copy of its own: the run's result is read back; the mirror keeps game memory.
                vk::HostBuffer copy;
                if (!device.CreateHostBuffer(size + adjust, copy)) {
                    return "error: no buffer for a written range";
                }
                binder.temporary.push_back(copy);
                binder.copies.push_back({window, offset, copy.buffer, size + adjust});
                outputs.push_back({.address = b.address, .size = size});
                binder.written.push_back({outputs.size() - 1, copy, adjust});
                binder.buffers.push_back({copy.buffer, 0, size + adjust});
            } else {
                binder.buffers.push_back({window, offset, size + adjust});
            }
            break;
        }
        case translate::BufferKind::Flatbuf:
            flatbuf = binder.buffers.size();
            binder.buffers.push_back({}); // below, once the tail is known
            break;
        case translate::BufferKind::PageTable:
            binder.buffers.push_back({page_table.buffer, 0, page_table.size});
            break;
        case translate::BufferKind::FaultBuffer:
            binder.buffers.push_back({fault_buffer.buffer, 0, fault_buffer.size});
            break;
        case translate::BufferKind::SharedMemory: {
            const u64 size = std::max<u64>(lds_bytes, 4);
            VkDescriptorBufferInfo info{};
            u8* data = nullptr;
            if (!Allocate(binder, size, info, data)) {
                return "error: no shared memory buffer";
            }
            std::memset(data, 0, size);
            binder.buffers.push_back(info);
            break;
        }
        case translate::BufferKind::Inline: // user clip planes: a null descriptor, as the layer
                                            // binds when none are enabled
            binder.buffers.push_back({VK_NULL_HANDLE, 0, VK_WHOLE_SIZE});
            break;
        default:
            if (std::string_view{b.name} == "gds" && EnsureGds()) {
                binder.writes_memory = true; // the GDS is for counters
                binder.buffers.push_back({gds.buffer, 0, gds.size});
                break;
            }
            return std::format("skip: special buffer {}", b.name);
        }
        binder.Add(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage_bit, binder.buffers.size() - 1);
    }

    // --- images (Rasterizer::BindTextures) ----------------------------------------------------
    for (size_t j = 0; j < program.image_bindings.size(); ++j) {
        const auto& b = program.image_bindings[j];
        const VkDescriptorType type =
            b.written ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        if (!b.address) {
            if (b.bindless) {
                tail.push_back(0); // the table's null image
            } else {
                binder.images.push_back({VK_NULL_HANDLE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL});
                binder.Add(type, stage_bit, binder.images.size() - 1);
            }
            continue;
        }
        if (b.per_mip_descriptors) {
            return "skip: per-mip image descriptors";
        }
        if (b.written && (b.block || b.depth_image)) {
            return "skip: storage image of a compressed or depth format";
        }
        ImageCache::Entry* entry = images.Get(b);
        if (!entry) {
            return "skip: image could not be made";
        }
        binder.writes_memory |= b.written;
        binder.sampled.push_back(entry);
        const bool from_layer = j < stage.layer_images.size() && !stage.layer_images[j].empty();
        if (!binder.batch || !entry->uploaded) {
            binder.uploads.emplace_back(entry, from_layer ? &stage.layer_images[j] : nullptr);
        }
        const VkImageView view = View(entry, b);
        if (!view) {
            return "error: could not make an image view";
        }
        if (b.bindless) {
            tail.push_back(TableIndex(view));
        } else {
            binder.images.push_back({VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL});
            binder.Add(type, stage_bit, binder.images.size() - 1);
        }
        if (b.written && !binder.batch) {
            // Read back before and after the run.
            vk::HostBuffer before, after;
            if (!device.CreateHostBuffer(b.guest_size, before) ||
                !device.CreateHostBuffer(b.guest_size, after)) {
                return "error: no image readback buffer";
            }
            std::memset(before.data, 0, b.guest_size);
            std::memset(after.data, 0, b.guest_size);
            binder.temporary.push_back(before);
            binder.temporary.push_back(after);
            outputs.push_back({.address = b.address, .size = b.guest_size, .image = true,
                               .binding = b});
            binder.written_images.push_back({outputs.size() - 1, entry, before, after});
        }
    }
    for (const auto& b : program.sampler_bindings) {
        const VkSampler sampler = Sampler(b);
        if (!sampler) {
            return "error: could not make a sampler";
        }
        binder.images.push_back({sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED});
        binder.Add(VK_DESCRIPTOR_TYPE_SAMPLER, stage_bit, binder.images.size() - 1);
    }

    // --- the flatbuf: the flattened user data, the BDA slots, the bindless indices -------------
    if (flatbuf != ~size_t{0}) {
        const u64 size = std::max<u64>((program.flatbuf.size() + tail.size()) * 4, 4);
        u8* data = nullptr;
        if (!Allocate(binder, size, binder.buffers[flatbuf], data)) {
            return "error: no flatbuf";
        }
        std::memcpy(data, program.flatbuf.data(), program.flatbuf.size() * 4);
        std::memcpy(data + program.flatbuf.size() * 4, tail.data(), tail.size() * 4);
    }
    return "";
}

bool Executor::MakeSet(Binder& binder, VkDescriptorSetLayout& layout, VkDescriptorPool& pool,
                       VkDescriptorSet& set) {
    const auto& api = device.api();
    const VkDevice handle = device.handle();
    const VkDescriptorSetLayoutCreateInfo layout_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = static_cast<u32>(binder.layout.size()),
        .pBindings = binder.layout.data(),
    };
    if (api.vkCreateDescriptorSetLayout(handle, &layout_info, nullptr, &layout) != VK_SUCCESS) {
        return false;
    }
    const u32 count = std::max<u32>(static_cast<u32>(binder.layout.size()), 1);
    const VkDescriptorPoolSize sizes[4] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, count},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, count},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, count},
        {VK_DESCRIPTOR_TYPE_SAMPLER, count},
    };
    const VkDescriptorPoolCreateInfo pool_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 4,
        .pPoolSizes = sizes,
    };
    if (api.vkCreateDescriptorPool(handle, &pool_info, nullptr, &pool) != VK_SUCCESS) {
        return false;
    }
    const VkDescriptorSetAllocateInfo allocate{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &layout,
    };
    if (api.vkAllocateDescriptorSets(handle, &allocate, &set) != VK_SUCCESS) {
        return false;
    }
    WriteSet(binder, set);
    return true;
}

void Executor::WriteSet(Binder& binder, VkDescriptorSet set) {
    thread_local std::vector<VkWriteDescriptorSet> writes;
    writes.clear();
    for (u32 i = 0; i < binder.writes.size(); ++i) {
        const auto& w = binder.writes[i];
        VkWriteDescriptorSet write{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set,
            .dstBinding = i,
            .descriptorCount = 1,
            .descriptorType = w.type,
        };
        if (w.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
            write.pBufferInfo = &binder.buffers[w.index];
        } else {
            write.pImageInfo = &binder.images[w.index];
        }
        writes.push_back(write);
    }
    device.api().vkUpdateDescriptorSets(device.handle(), static_cast<u32>(writes.size()),
                                        writes.data(), 0, nullptr);
}

bool Executor::MakeLayout(VkDescriptorSetLayout set_layout, VkShaderStageFlags push_stages,
                          VkPipelineLayout& layout) {
    const VkDescriptorSetLayout sets[2] = {set_layout, table_layout};
    const VkPushConstantRange push{push_stages, 0, sizeof(PushData)};
    const VkPipelineLayoutCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 2,
        .pSetLayouts = sets,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &push,
    };
    return device.api().vkCreatePipelineLayout(device.handle(), &info, nullptr, &layout) ==
           VK_SUCCESS;
}

namespace {

// Records the uploads and the "before" readbacks of what a binder gathered, ready for the work.
template <typename Binder>
bool RecordInputs(const vk::Api& api, VkCommandBuffer cmd, ImageCache& images, Binder& binder) {
    bool uploaded = true;
    for (const auto& [entry, linear] : binder.uploads) {
        uploaded &= linear ? images.RecordUploadLinear(cmd, *entry, *linear)
                           : images.RecordUpload(cmd, *entry);
    }
    for (const auto& copy : binder.copies) {
        const VkBufferCopy region{copy.offset, 0, copy.size};
        api.vkCmdCopyBuffer(cmd, copy.source, copy.destination, 1, &region);
    }
    const VkMemoryBarrier uploaded_barrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                         VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                         VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT,
    };
    api.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &uploaded_barrier, 0,
                             nullptr, 0, nullptr);
    for (const auto& w : binder.written_images) {
        images.RecordReadback(cmd, *w.entry, w.before);
    }
    if (!binder.written_images.empty()) {
        api.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 0,
                                 nullptr);
    }
    return uploaded;
}

// Records the readbacks after the work: written images, then everything visible to the host.
template <typename Binder>
void RecordOutputs(const vk::Api& api, VkCommandBuffer cmd, ImageCache& images, Binder& binder) {
    const VkMemoryBarrier written{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT,
    };
    api.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                             &written, 0, nullptr, 0, nullptr);
    for (const auto& w : binder.written_images) {
        images.RecordReadback(cmd, *w.entry, w.after);
    }
    const VkMemoryBarrier host{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    api.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                             1, &host, 0, nullptr, 0, nullptr);
}

} // namespace

std::string Executor::Run(const Dispatch& d, std::vector<Output>& outputs) {
    outputs.clear();
    const auto& api = device.api();
    const VkDevice handle = device.handle();
    if (!EnsureTable() || !EnsurePageTable()) {
        return "error: could not make the image table or the page table";
    }
    Binder binder;
    const auto cleanup = [&] {
        for (auto& buffer : binder.temporary) {
            device.Destroy(buffer);
        }
        images.Release();
    };
    const u64 lds = u64{d.lds_bytes} * d.groups[0] * d.groups[1] * d.groups[2];
    if (std::string result = BindStage(binder, d.stage, VK_SHADER_STAGE_COMPUTE_BIT, lds, outputs);
        !result.empty()) {
        cleanup();
        return result;
    }
    // The pipeline, kept by permutation (its layout follows from the program).
    std::string error;
    Pipeline* pipeline = nullptr;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (!MakeSet(binder, set_layout, pool, set)) {
        cleanup();
        return "error: could not make set 0";
    }
    if (const auto it = pipelines.find(d.stage.permutation); it != pipelines.end()) {
        pipeline = &it->second;
        api.vkDestroyDescriptorSetLayout(handle, set_layout, nullptr); // the kept one matches
    } else {
        const VkShaderModule module = Module(*d.stage.program, d.stage.permutation, error);
        Pipeline p;
        p.set_layout = set_layout;
        if (!module || !MakeLayout(set_layout, VK_SHADER_STAGE_COMPUTE_BIT, p.layout)) {
            api.vkDestroyDescriptorPool(handle, pool, nullptr);
            cleanup();
            return "error: " + (error.empty() ? std::string{"no pipeline layout"} : error);
        }
        // The GCN code assumes 64-wide waves.
        const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
            .requiredSubgroupSize = 64,
        };
        const VkComputePipelineCreateInfo info{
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
        if (api.vkCreateComputePipelines(handle, VK_NULL_HANDLE, 1, &info, nullptr,
                                         &p.pipeline) != VK_SUCCESS) {
            api.vkDestroyDescriptorPool(handle, pool, nullptr);
            cleanup();
            return "error: could not create the compute pipeline";
        }
        pipeline = &pipelines.emplace(d.stage.permutation, p).first->second;
    }

    bool uploaded = true;
    const bool ran = device.Run([&](VkCommandBuffer cmd) {
        uploaded = RecordInputs(api, cmd, images, binder);
        api.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->pipeline);
        const VkDescriptorSet sets[2] = {set, table};
        api.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->layout, 0, 2,
                                    sets, 0, nullptr);
        api.vkCmdPushConstants(cmd, pipeline->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               sizeof(binder.push), &binder.push);
        api.vkCmdDispatch(cmd, d.groups[0], d.groups[1], d.groups[2]);
        RecordOutputs(api, cmd, images, binder);
    });
    api.vkDestroyDescriptorPool(handle, pool, nullptr);
    if (!ran || !uploaded) {
        cleanup();
        return ran ? "skip: an image could not be uploaded" : "error: the run failed";
    }
    for (const auto& w : binder.written) {
        auto& output = outputs[w.output];
        output.bytes.assign(w.buffer.data + w.adjust, w.buffer.data + w.adjust + output.size);
    }
    for (const auto& w : binder.written_images) {
        auto& output = outputs[w.output];
        output.before.assign(w.before.data, w.before.data + output.size);
        output.bytes.assign(w.after.data, w.after.data + output.size);
    }
    cleanup();
    return "";
}


// The draw's dynamic state (GraphicsPipeline's dynamic list): viewport and scissor (inside the
// render area), blend constants, depth bias and bounds, stencil masks and references, and the
// color write masks when they are dynamic.
static void SetDynamicState(const vk::Api& api, VkCommandBuffer cmd,
                            const translate::TranslatedDraw& draw, bool write_masks) {
    const s32 x0 = std::clamp<s32>(draw.scissor_offset[0], 0, s32(draw.width));
    const s32 y0 = std::clamp<s32>(draw.scissor_offset[1], 0, s32(draw.height));
    const s32 x1 = std::clamp<s32>(draw.scissor_offset[0] + s32(draw.scissor_extent[0]), x0,
                                   s32(draw.width));
    const s32 y1 = std::clamp<s32>(draw.scissor_offset[1] + s32(draw.scissor_extent[1]), y0,
                                   s32(draw.height));
    const VkViewport viewport{draw.viewport[0], draw.viewport[1], draw.viewport[2],
                              draw.viewport[3], draw.viewport[4], draw.viewport[5]};
    const VkRect2D scissor{{x0, y0}, {u32(x1 - x0), u32(y1 - y0)}};
    api.vkCmdSetViewport(cmd, 0, 1, &viewport);
    api.vkCmdSetScissor(cmd, 0, 1, &scissor);
    api.vkCmdSetBlendConstants(cmd, draw.blend_constants.data());
    api.vkCmdSetDepthBias(cmd, draw.bias_constant, draw.bias_clamp, draw.bias_slope);
    api.vkCmdSetDepthBounds(cmd, draw.depth.bounds_min, draw.depth.bounds_max);
    api.vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_BIT, draw.depth.front.compare_mask);
    api.vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_BACK_BIT, draw.depth.back.compare_mask);
    api.vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_BIT, draw.depth.front.write_mask);
    api.vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_BACK_BIT, draw.depth.back.write_mask);
    api.vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_BIT, draw.depth.front.reference);
    api.vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_BACK_BIT, draw.depth.back.reference);
    if (write_masks) {
        std::vector<VkColorComponentFlags> masks;
        for (const auto& color : draw.colors) {
            masks.push_back(color.used ? color.write_mask : 0);
        }
        api.vkCmdSetColorWriteMaskEXT(cmd, 0, static_cast<u32>(masks.size()), masks.data());
    }
}

VkPipeline Executor::GraphicsPipeline(const translate::TranslatedDraw& draw, const Draw& d,
                                      VkPipelineLayout layout, std::span<const VkFormat> formats,
                                      std::span<const VkPipelineColorBlendAttachmentState> blends,
                                      VkFormat depth_format, bool stencil,
                                      std::vector<VkShaderModule>& aux_modules,
                                      std::string& error) {
    const auto& api = device.api();
    const VkDevice handle = device.handle();
    const VkShaderModule vs = Module(*d.vertex.program, d.vertex.permutation, error);
    const VkShaderModule ps =
        d.fragment.program ? Module(*d.fragment.program, d.fragment.permutation, error)
                           : VK_NULL_HANDLE;
    if (!vs || (d.fragment.program && !ps)) {
        return VK_NULL_HANDLE;
    }
    const auto aux = [&](const std::vector<u32>& spirv) {
        const VkShaderModuleCreateInfo info{
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = spirv.size() * 4,
            .pCode = spirv.data(),
        };
        VkShaderModule module = VK_NULL_HANDLE;
        if (api.vkCreateShaderModule(handle, &info, nullptr, &module) == VK_SUCCESS) {
            aux_modules.push_back(module);
        }
        return module;
    };
    const VkShaderModule tcs = draw.patch_points ? aux(draw.tcs_spirv) : VK_NULL_HANDLE;
    const VkShaderModule tes = draw.patch_points ? aux(draw.tes_spirv) : VK_NULL_HANDLE;
    if (draw.patch_points && (!tcs || !tes)) {
        error = "could not make the rectangle list's tessellation shaders";
        return VK_NULL_HANDLE;
    }
    const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = 64,
    };
    std::vector<VkPipelineShaderStageCreateInfo> stages;
    const auto add_stage = [&](VkShaderStageFlagBits stage, VkShaderModule module) {
        stages.push_back({
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = &subgroup,
            .stage = stage,
            .module = module,
            .pName = "main",
        });
    };
    add_stage(VK_SHADER_STAGE_VERTEX_BIT, vs);
    if (draw.patch_points) {
        add_stage(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, tcs);
        add_stage(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, tes);
    }
    if (ps) {
        add_stage(VK_SHADER_STAGE_FRAGMENT_BIT, ps);
    }
    // One binding per attribute (GraphicsPipeline::GetVertexInputs).
    std::vector<VkVertexInputBindingDescription> vertex_bindings;
    std::vector<VkVertexInputAttributeDescription> vertex_attributes;
    for (u32 i = 0; i < draw.vertex_inputs.size(); ++i) {
        const auto& input = draw.vertex_inputs[i];
        vertex_bindings.push_back({i, input.stride,
                                   input.per_instance ? VK_VERTEX_INPUT_RATE_INSTANCE
                                                      : VK_VERTEX_INPUT_RATE_VERTEX});
        vertex_attributes.push_back({i, i, static_cast<VkFormat>(input.vk_format), 0});
    }
    const VkPipelineVertexInputStateCreateInfo vertex_input{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = static_cast<u32>(vertex_bindings.size()),
        .pVertexBindingDescriptions = vertex_bindings.data(),
        .vertexAttributeDescriptionCount = static_cast<u32>(vertex_attributes.size()),
        .pVertexAttributeDescriptions = vertex_attributes.data(),
    };
    const VkPipelineInputAssemblyStateCreateInfo input_assembly{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = static_cast<VkPrimitiveTopology>(draw.topology),
        .primitiveRestartEnable = draw.primitive_restart,
    };
    const VkPipelineTessellationStateCreateInfo tessellation{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
        .patchControlPoints = draw.patch_points,
    };
    // The scissor stays inside the render area.
    const s32 x0 = std::clamp<s32>(draw.scissor_offset[0], 0, s32(draw.width));
    const s32 y0 = std::clamp<s32>(draw.scissor_offset[1], 0, s32(draw.height));
    const s32 x1 = std::clamp<s32>(draw.scissor_offset[0] + s32(draw.scissor_extent[0]), x0,
                                   s32(draw.width));
    const s32 y1 = std::clamp<s32>(draw.scissor_offset[1] + s32(draw.scissor_extent[1]), y0,
                                   s32(draw.height));
    const VkViewport viewport{draw.viewport[0], draw.viewport[1], draw.viewport[2],
                              draw.viewport[3], draw.viewport[4], draw.viewport[5]};
    const VkRect2D scissor{{x0, y0}, {u32(x1 - x0), u32(y1 - y0)}};
    const VkPipelineViewportDepthClipControlCreateInfoEXT clip_control{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT,
        .negativeOneToOne = draw.negative_one_to_one,
    };
    const VkPipelineViewportStateCreateInfo viewport_state{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .pNext = &clip_control,
        .viewportCount = 1,
        .pViewports = &viewport,
        .scissorCount = 1,
        .pScissors = &scissor,
    };
    const VkPipelineRasterizationDepthClipStateCreateInfoEXT depth_clip{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT,
        .depthClipEnable = draw.depth_clip,
    };
    const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT provoking{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT,
        .pNext = &depth_clip,
        .provokingVertexMode = draw.provoking_last ? VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT
                                                   : VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT,
    };
    const VkPipelineRasterizationStateCreateInfo rasterization{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .pNext = &provoking,
        .depthClampEnable = draw.depth_clamp,
        .rasterizerDiscardEnable = draw.rasterizer_discard,
        .polygonMode = static_cast<VkPolygonMode>(draw.polygon_mode),
        .cullMode = draw.cull_mode,
        .frontFace = static_cast<VkFrontFace>(draw.front_face),
        .depthBiasEnable = draw.depth_bias,
        .depthBiasConstantFactor = draw.bias_constant,
        .depthBiasClamp = draw.bias_clamp,
        .depthBiasSlopeFactor = draw.bias_slope,
        .lineWidth = 1.0f,
    };
    const VkPipelineMultisampleStateCreateInfo multisample{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    const auto stencil_state = [](const translate::StencilFace& face) {
        return VkStencilOpState{
            .failOp = static_cast<VkStencilOp>(face.fail_op),
            .passOp = static_cast<VkStencilOp>(face.pass_op),
            .depthFailOp = static_cast<VkStencilOp>(face.depth_fail_op),
            .compareOp = static_cast<VkCompareOp>(face.compare_op),
            .compareMask = face.compare_mask,
            .writeMask = face.write_mask,
            .reference = face.reference,
        };
    };
    const VkPipelineDepthStencilStateCreateInfo depth_stencil{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = draw.depth.test,
        .depthWriteEnable = draw.depth.write,
        .depthCompareOp = static_cast<VkCompareOp>(draw.depth.compare_op),
        .depthBoundsTestEnable = draw.depth.bounds,
        .stencilTestEnable = stencil,
        .front = stencil_state(draw.depth.front),
        .back = stencil_state(draw.depth.back),
        .minDepthBounds = draw.depth.bounds_min,
        .maxDepthBounds = draw.depth.bounds_max,
    };
    VkPipelineColorBlendStateCreateInfo color_blend{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .logicOpEnable = draw.logic_op_enable,
        .logicOp = static_cast<VkLogicOp>(draw.logic_op),
        .attachmentCount = static_cast<u32>(blends.size()),
        .pAttachments = blends.data(),
    };
    std::memcpy(color_blend.blendConstants, draw.blend_constants.data(), 16);
    const VkPipelineRenderingCreateInfo rendering_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = static_cast<u32>(formats.size()),
        .pColorAttachmentFormats = formats.data(),
        .depthAttachmentFormat = depth_format,
        .stencilAttachmentFormat = stencil ? depth_format : VK_FORMAT_UNDEFINED,
    };
    // The color write masks as dynamic state, as the GPU layer sets them (it decides how RADV
    // exports the colors, and so their rounding).
    // What changes from draw to draw without changing the pipeline is dynamic (SetDynamicState):
    // the viewport and scissor, blend constants, depth bias and bounds, stencil masks and
    // references; and the color write masks, as the GPU layer sets them.
    const bool dynamic_mask = device.HasDynamicWriteMask() && !formats.empty();
    std::vector<VkDynamicState> dynamic_states = {
        VK_DYNAMIC_STATE_VIEWPORT,           VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_BLEND_CONSTANTS,    VK_DYNAMIC_STATE_DEPTH_BIAS,
        VK_DYNAMIC_STATE_DEPTH_BOUNDS,       VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
        VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE,
    };
    if (dynamic_mask) {
        dynamic_states.push_back(VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT);
    }
    const VkPipelineDynamicStateCreateInfo dynamic_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = static_cast<u32>(dynamic_states.size()),
        .pDynamicStates = dynamic_states.data(),
    };
    const VkGraphicsPipelineCreateInfo pipeline_info{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &rendering_info,
        .stageCount = static_cast<u32>(stages.size()),
        .pStages = stages.data(),
        .pVertexInputState = &vertex_input,
        .pInputAssemblyState = &input_assembly,
        .pTessellationState = draw.patch_points ? &tessellation : nullptr,
        .pViewportState = &viewport_state,
        .pRasterizationState = &rasterization,
        .pMultisampleState = &multisample,
        .pDepthStencilState = &depth_stencil,
        .pColorBlendState = &color_blend,
        .pDynamicState = &dynamic_info,
        .layout = layout,
    };
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (api.vkCreateGraphicsPipelines(handle, VK_NULL_HANDLE, 1, &pipeline_info, nullptr,
                                      &pipeline) != VK_SUCCESS) {
        error = "could not create the graphics pipeline";
        return VK_NULL_HANDLE;
    }
    return pipeline;

}

std::string Executor::RunDraw(const Draw& d, std::vector<Output>& outputs) {
    outputs.clear();
    const auto& api = device.api();
    const VkDevice handle = device.handle();
    const translate::TranslatedDraw& draw = *d.state;
    if (!EnsureTable() || !EnsurePageTable()) {
        return "error: could not make the image table or the page table";
    }
    const bool stencil = draw.depth.used && draw.depth.stencil;
    if (stencil && d.stencil.size() != draw.depth.image.StencilBytes()) {
        return "skip: stencil plane not known";
    }
    for (const auto& input : draw.vertex_inputs) {
        if (input.per_instance && input.divisor != 1) {
            return "skip: instance step rate";
        }
    }
    Binder binder;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    std::vector<VkShaderModule> aux_modules;
    const auto cleanup = [&] {
        if (pipeline) {
            api.vkDestroyPipeline(handle, pipeline, nullptr);
        }
        if (layout) {
            api.vkDestroyPipelineLayout(handle, layout, nullptr);
        }
        if (set_layout) {
            api.vkDestroyDescriptorSetLayout(handle, set_layout, nullptr);
        }
        if (pool) {
            api.vkDestroyDescriptorPool(handle, pool, nullptr);
        }
        for (VkShaderModule module : aux_modules) {
            api.vkDestroyShaderModule(handle, module, nullptr);
        }
        for (VkImageView view : binder.temporary_views) {
            api.vkDestroyImageView(handle, view, nullptr);
        }
        for (auto& buffer : binder.temporary) {
            device.Destroy(buffer);
        }
        images.Release();
    };
    const auto fail = [&](std::string why) {
        cleanup();
        return why;
    };

    // --- the stages' resources: the pixel shader's first, as the layer's GraphicsPipeline -----
    if (d.fragment.program) {
        if (auto r = BindStage(binder, d.fragment, VK_SHADER_STAGE_FRAGMENT_BIT, 0, outputs);
            !r.empty()) {
            return fail(r);
        }
    }
    if (auto r = BindStage(binder, d.vertex, VK_SHADER_STAGE_VERTEX_BIT, 0, outputs); !r.empty()) {
        return fail(r);
    }
    for (auto& binding : binder.layout) {
        binding.stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS; // as AllGraphicsStageBits would allow
    }
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (!MakeSet(binder, set_layout, pool, set) ||
        !MakeLayout(set_layout, VK_SHADER_STAGE_ALL_GRAPHICS, layout)) {
        return fail("error: could not make set 0");
    }
    binder.push.viewport = draw.push_viewport;

    // --- vertex and index data: straight from the mirror's windows ---------------------------
    std::vector<VkBuffer> vertex_buffers;
    std::vector<VkDeviceSize> vertex_offsets;
    for (const auto& input : draw.vertex_inputs) {
        VkBuffer window = VK_NULL_HANDLE;
        u64 offset = 0;
        const u64 size = std::min(input.size, UnboundedWindow);
        if (input.address && size && !mirror.Locate(input.address, size, window, offset)) {
            return fail("skip: vertex buffer not in the mirror");
        }
        if (!window) {
            // No data: a small zeroed buffer (reads give 0).
            vk::HostBuffer zeros;
            if (!device.CreateHostBuffer(256, zeros)) {
                return fail("error: no vertex buffer");
            }
            std::memset(zeros.data, 0, 256);
            binder.temporary.push_back(zeros);
            window = zeros.buffer;
        }
        vertex_buffers.push_back(window);
        vertex_offsets.push_back(offset);
    }
    VkBuffer index_window = VK_NULL_HANDLE;
    u64 index_offset = 0;
    if (draw.indexed &&
        !mirror.Locate(draw.index_address, u64{draw.count} * (draw.index32 ? 4 : 2),
                       index_window, index_offset)) {
        return fail("skip: index buffer not in the mirror");
    }

    // --- targets: their contents before the draw (from the layer, or cleared), read back after --
    std::vector<VkRenderingAttachmentInfo> attachments(draw.colors.size());
    std::vector<VkFormat> formats(draw.colors.size(), VK_FORMAT_UNDEFINED);
    std::vector<VkPipelineColorBlendAttachmentState> blends(draw.colors.size());
    u32 layers = 1;
    const auto add_target = [&](const translate::ImageBinding& binding,
                                const std::vector<u8>* linear) -> ImageCache::Entry* {
        ImageCache::Entry* entry = images.Get(binding);
        if (!entry) {
            return nullptr;
        }
        binder.uploads.emplace_back(entry, linear && !linear->empty() ? linear : nullptr);
        vk::HostBuffer before, after;
        if (!device.CreateHostBuffer(binding.guest_size, before) ||
            !device.CreateHostBuffer(binding.guest_size, after)) {
            return nullptr;
        }
        std::memset(before.data, 0, binding.guest_size);
        std::memset(after.data, 0, binding.guest_size);
        binder.temporary.push_back(before);
        binder.temporary.push_back(after);
        outputs.push_back({.address = binding.address, .size = binding.guest_size,
                           .image = true, .binding = binding});
        binder.written_images.push_back({outputs.size() - 1, entry, before, after});
        return entry;
    };
    for (size_t i = 0; i < draw.colors.size(); ++i) {
        const translate::ColorTarget& target = draw.colors[i];
        attachments[i] = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        blends[i] = {};
        if (!target.used) {
            continue;
        }
        ImageCache::Entry* entry =
            add_target(target.image, i < d.colors.size() ? &d.colors[i] : nullptr);
        if (!entry) {
            return fail("skip: color target could not be made");
        }
        const VkImageViewCreateInfo view_info{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = entry->image.image,
            .viewType =
                target.view_layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
            .format = static_cast<VkFormat>(target.view_format),
            .components = {static_cast<VkComponentSwizzle>(target.swizzle[0]),
                           static_cast<VkComponentSwizzle>(target.swizzle[1]),
                           static_cast<VkComponentSwizzle>(target.swizzle[2]),
                           static_cast<VkComponentSwizzle>(target.swizzle[3])},
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, target.view_level, 1,
                                 target.view_layer, target.view_layers},
        };
        VkImageView view = VK_NULL_HANDLE;
        if (api.vkCreateImageView(handle, &view_info, nullptr, &view) != VK_SUCCESS) {
            return fail("error: could not make a color target view");
        }
        binder.temporary_views.push_back(view);
        layers = target.view_layers;
        const bool clear = i < d.color_cleared.size() && d.color_cleared[i];
        attachments[i].imageView = view;
        attachments[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        attachments[i].loadOp = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        attachments[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        std::memcpy(attachments[i].clearValue.color.uint32, target.clear_value.data(), 16);
        formats[i] = static_cast<VkFormat>(target.view_format);
        blends[i] = {
            .blendEnable = target.blend,
            .srcColorBlendFactor = static_cast<VkBlendFactor>(target.src_color),
            .dstColorBlendFactor = static_cast<VkBlendFactor>(target.dst_color),
            .colorBlendOp = static_cast<VkBlendOp>(target.color_op),
            .srcAlphaBlendFactor = static_cast<VkBlendFactor>(target.src_alpha),
            .dstAlphaBlendFactor = static_cast<VkBlendFactor>(target.dst_alpha),
            .alphaBlendOp = static_cast<VkBlendOp>(target.alpha_op),
            .colorWriteMask = target.write_mask,
        };
    }
    VkRenderingAttachmentInfo depth_attachment{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    VkRenderingAttachmentInfo stencil_attachment = depth_attachment;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    ImageCache::Entry* depth_entry = nullptr;
    vk::HostBuffer stencil_in, stencil_out;
    VkBufferImageCopy stencil_copy{};
    if (draw.depth.used) {
        const translate::DepthTarget& depth = draw.depth;
        ImageCache::Entry* entry = add_target(depth.image, &d.depth);
        if (!entry) {
            return fail("skip: depth target could not be made");
        }
        depth_entry = entry;
        if (stencil) {
            // The stencil plane goes in and comes out as a byte per texel of mip 0, every layer
            // (render::PreparedImage's StencilCopy).
            const u64 bytes = depth.image.StencilBytes();
            if (!device.CreateHostBuffer(bytes, stencil_in) ||
                !device.CreateHostBuffer(bytes, stencil_out)) {
                return fail("error: no stencil buffers");
            }
            binder.temporary.push_back(stencil_in);
            binder.temporary.push_back(stencil_out);
            std::memcpy(stencil_in.data, d.stencil.data(), bytes);
            std::memset(stencil_out.data, 0, bytes);
            stencil_copy = {
                .bufferOffset = 0,
                .bufferRowLength = depth.image.extent[0],
                .bufferImageHeight = depth.image.extent[1],
                .imageSubresource = {VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0, entry->layers},
                .imageOffset = {0, 0, 0},
                .imageExtent = {depth.image.extent[0], depth.image.extent[1], 1},
            };
            outputs.push_back({.address = depth.image.address, .size = bytes, .image = true,
                               .binding = depth.image, .before = d.stencil, .stencil = true});
        }
        depth_format = static_cast<VkFormat>(depth.image.vk_format);
        const VkImageViewCreateInfo view_info{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = entry->image.image,
            .viewType = depth.view_layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
            .format = depth_format,
            .subresourceRange = {entry->all_aspects, 0, 1, depth.view_layer, depth.view_layers},
        };
        VkImageView view = VK_NULL_HANDLE;
        if (api.vkCreateImageView(handle, &view_info, nullptr, &view) != VK_SUCCESS) {
            return fail("error: could not make the depth target view");
        }
        binder.temporary_views.push_back(view);
        layers = std::min(layers, depth.view_layers);
        const bool clear = depth.clear_pass || d.depth_cleared;
        depth_attachment.imageView = view;
        depth_attachment.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        depth_attachment.loadOp = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        depth_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depth_attachment.clearValue.depthStencil = {depth.clear_value, 0};
        if (stencil) {
            stencil_attachment = depth_attachment;
            stencil_attachment.loadOp =
                depth.stencil_clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
            stencil_attachment.clearValue.depthStencil = {0, depth.stencil_clear_value};
        }
    }

    // --- the pipeline (the draw's state baked in, as the validation bench does) --------------
    std::string error;
    pipeline = GraphicsPipeline(draw, d, layout, formats, blends, depth_format, stencil,
                                aux_modules, error);
    if (!pipeline) {
        return fail("error: " + error);
    }
    const bool dynamic_mask = device.HasDynamicWriteMask() && !formats.empty();

    // --- run ---------------------------------------------------------------------------------
    const VkRenderingInfo rendering{
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, {draw.width, draw.height}},
        .layerCount = layers,
        .colorAttachmentCount = static_cast<u32>(attachments.size()),
        .pColorAttachments = attachments.data(),
        .pDepthAttachment = draw.depth.used ? &depth_attachment : nullptr,
        .pStencilAttachment = stencil ? &stencil_attachment : nullptr,
    };
    bool uploaded = true;
    const bool ran = device.Run([&](VkCommandBuffer cmd) {
        uploaded = RecordInputs(api, cmd, images, binder);
        if (stencil) {
            api.vkCmdCopyBufferToImage(cmd, stencil_in.buffer, depth_entry->image.image,
                                       VK_IMAGE_LAYOUT_GENERAL, 1, &stencil_copy);
            const VkMemoryBarrier copied{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            };
            api.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT, 0, 1, &copied, 0,
                                     nullptr, 0, nullptr);
        }
        api.vkCmdBeginRendering(cmd, &rendering);
        api.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        SetDynamicState(api, cmd, draw, dynamic_mask);
        const VkDescriptorSet sets[2] = {set, table};
        api.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 2, sets, 0,
                                    nullptr);
        api.vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_ALL_GRAPHICS, 0, sizeof(binder.push),
                               &binder.push);
        if (!vertex_buffers.empty()) {
            api.vkCmdBindVertexBuffers(cmd, 0, static_cast<u32>(vertex_buffers.size()),
                                       vertex_buffers.data(), vertex_offsets.data());
        }
        if (draw.indexed) {
            api.vkCmdBindIndexBuffer(cmd, index_window, index_offset,
                                     draw.index32 ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16);
            api.vkCmdDrawIndexed(cmd, draw.count, draw.instances, 0, s32(draw.vertex_offset),
                                 draw.instance_offset);
        } else {
            api.vkCmdDraw(cmd, draw.count, draw.instances, draw.vertex_offset,
                          draw.instance_offset);
        }
        api.vkCmdEndRendering(cmd);
        RecordOutputs(api, cmd, images, binder);
        if (stencil) {
            api.vkCmdCopyImageToBuffer(cmd, depth_entry->image.image, VK_IMAGE_LAYOUT_GENERAL,
                                       stencil_out.buffer, 1, &stencil_copy);
            const VkMemoryBarrier host{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
            };
            api.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, nullptr, 0,
                                     nullptr);
        }
    });
    if (!ran || !uploaded) {
        return fail(ran ? "skip: an image could not be uploaded" : "error: the draw failed");
    }
    for (const auto& w : binder.written) {
        auto& output = outputs[w.output];
        output.bytes.assign(w.buffer.data + w.adjust, w.buffer.data + w.adjust + output.size);
    }
    for (const auto& w : binder.written_images) {
        auto& output = outputs[w.output];
        output.before.assign(w.before.data, w.before.data + output.size);
        output.bytes.assign(w.after.data, w.after.data + output.size);
    }
    for (auto& output : outputs) {
        if (output.stencil) {
            output.bytes.assign(stencil_out.data, stencil_out.data + output.size);
        }
    }
    cleanup();
    return "";
}


// --- continuous recording (N4d) -------------------------------------------------------------

Executor::Batch* Executor::CurrentBatch() {
    if (lost) {
        return nullptr; // nothing runs on a lost device
    }
    Batch& batch = batches[batch_index];
    if (batch.recording) {
        return &batch;
    }
    const auto& api = device.api();
    const VkDevice handle = device.handle();
    if (!batch.pool) {
        const VkCommandPoolCreateInfo pool_info{
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .queueFamilyIndex = device.QueueFamily(),
        };
        const VkFenceCreateInfo fence_info{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        // Room for a few thousand items' sets.
        const VkDescriptorPoolSize sizes[4] = {
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 65536},
            {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 16384},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 16384},
            {VK_DESCRIPTOR_TYPE_SAMPLER, 16384},
        };
        const VkDescriptorPoolCreateInfo descriptor_info{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 16384,
            .poolSizeCount = 4,
            .pPoolSizes = sizes,
        };
        if (api.vkCreateCommandPool(handle, &pool_info, nullptr, &batch.pool) != VK_SUCCESS ||
            api.vkCreateFence(handle, &fence_info, nullptr, &batch.fence) != VK_SUCCESS ||
            api.vkCreateDescriptorPool(handle, &descriptor_info, nullptr, &batch.descriptors) !=
                VK_SUCCESS ||
            !device.CreateMappedVramBuffer(64ull << 20, batch.ring)) {
            return nullptr;
        }
        const VkCommandBufferAllocateInfo allocate{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = batch.pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        api.vkAllocateCommandBuffers(handle, &allocate, &batch.cmd);
    }
    if (batch.in_flight) {
        // The GPU must be done with this batch's ring, sets and uploads before they are reused.
        if (api.vkGetFenceStatus(handle, batch.fence) != VK_SUCCESS) {
            ++counters.waits;
            if (api.vkWaitForFences(handle, 1, &batch.fence, VK_TRUE, ~0ull) != VK_SUCCESS) {
                ReportLost();
                return nullptr;
            }
        }
        batch.in_flight = false;
        for (auto& buffer : batch.temporary) {
            device.Destroy(buffer);
        }
        batch.temporary.clear();
        for (VkDescriptorPool pool : batch.temporary_pools) {
            api.vkDestroyDescriptorPool(handle, pool, nullptr);
        }
        batch.temporary_pools.clear();
    }
    api.vkResetCommandPool(handle, batch.pool, 0);
    api.vkResetDescriptorPool(handle, batch.descriptors, 0);
    batch.ring_head = 0;
    batch.items = 0;
    const VkCommandBufferBeginInfo begin{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    api.vkBeginCommandBuffer(batch.cmd, &begin);
    batch.recording = true;
    return &batch;
}

VkDescriptorSet Executor::BatchSet(Batch& batch, VkDescriptorSetLayout layout) {
    const VkDescriptorSetAllocateInfo allocate{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = batch.descriptors,
        .descriptorSetCount = 1,
        .pSetLayouts = &layout,
    };
    VkDescriptorSet set = VK_NULL_HANDLE;
    return device.api().vkAllocateDescriptorSets(device.handle(), &allocate, &set) == VK_SUCCESS
               ? set
               : VK_NULL_HANDLE;
}

void Executor::Mark(VkCommandBuffer cmd, const ItemNote& note) {
    if (!marker.buffer) {
        if (!device.CreateHostBuffer(64, marker)) {
            return;
        }
        std::memset(marker.data, 0, 64);
    }
    ItemNote& slot = notes[note.serial % notes.size()];
    slot = note;
    device.api().vkCmdWriteBufferMarkerAMD(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                           marker.buffer, 0, static_cast<u32>(note.serial));
}

void Executor::ReportLost() {
    if (lost || !marker.data) {
        return;
    }
    lost = true;
    u32 done = 0;
    std::memcpy(&done, marker.data, sizeof(done));
    LOG_ERROR("Native", "executor: the device was lost; the GPU finished item {} of {}", done,
              serial);
    for (u64 s = done + 1; s <= std::min<u64>(serial, done + 4); ++s) {
        const ItemNote& n = notes[s % notes.size()];
        if (n.serial != s) {
            continue;
        }
        LOG_ERROR("Native", "executor:   item {}: {} {:#018x} count {} instances {} {}{:#x}", s,
                  n.draw ? "draw" : "dispatch", n.hash, n.count, n.instances,
                  n.indirect ? "indirect args at " : "", n.address);
    }
}

void Executor::EndPass() {
    if (!pass.open) {
        return;
    }
    device.api().vkCmdEndRendering(batches[batch_index].cmd);
    pass = {};
}

void Executor::SubmitBatch() {
    Batch& batch = batches[batch_index];
    if (!batch.recording) {
        return;
    }
    const auto& api = device.api();
    EndPass();
    api.vkEndCommandBuffer(batch.cmd);
    api.vkResetFences(device.handle(), 1, &batch.fence);
    images.TakeTemporaries(batch.temporary, batch.temporary_pools);
    if (record_only) {
        // Nothing runs: the batch is free again at once (its uploads are dropped unrun, so the
        // images they were for count as not uploaded).
        batch.recording = false;
        for (auto& buffer : batch.temporary) {
            device.Destroy(buffer);
        }
        batch.temporary.clear();
        for (VkDescriptorPool pool : batch.temporary_pools) {
            api.vkDestroyDescriptorPool(device.handle(), pool, nullptr);
        }
        batch.temporary_pools.clear();
        ++counters.batches;
        return;
    }
    if (before_submit) {
        before_submit();
    }
    if (!device.Submit(batch.cmd, batch.fence)) {
        ReportLost();
    } else if (synchronous &&
               api.vkWaitForFences(device.handle(), 1, &batch.fence, VK_TRUE, ~0ull) !=
                   VK_SUCCESS) {
        ReportLost();
    }
    batch.recording = false;
    batch.in_flight = true;
    ++counters.batches;
    batch_index = (batch_index + 1) % batches.size();
}

namespace {

// Between two pieces of continuously recorded work, everything waits for everything (a first
// version: the barriers will follow what each piece reads and writes).
void FullBarrier(const vk::Api& api, VkCommandBuffer cmd) {
    const VkMemoryBarrier barrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
    };
    api.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier, 0, nullptr, 0,
                             nullptr);
}

} // namespace

std::string Executor::RecordDispatch(const Dispatch& d) {
    const auto& api = device.api();
    const VkDevice handle = device.handle();
    if (!EnsureTable() || !EnsurePageTable()) {
        return "error: could not make the image table or the page table";
    }
    Batch* batch = CurrentBatch();
    if (!batch) {
        return "error: no batch";
    }
    Binder& binder = *record_binder;
    binder.Reset(batch);
    std::vector<Output> unused; // stays empty: continuous recording reads nothing back
    VkBuffer args_window = VK_NULL_HANDLE;
    u64 args_offset = 0;
    if (d.indirect_args && !mirror.Locate(d.indirect_args, 12, args_window, args_offset)) {
        return "skip: indirect arguments not in the mirror";
    }
    // Shared memory for an indirect dispatch: its workgroup counts are only known on the GPU;
    // room for the largest the ring allows a single item.
    const u64 lds = d.indirect_args
                        ? std::min<u64>(u64{d.lds_bytes} * 65536, 16ull << 20)
                        : u64{d.lds_bytes} * d.groups[0] * d.groups[1] * d.groups[2];
    if (std::string result = BindStage(binder, d.stage, VK_SHADER_STAGE_COMPUTE_BIT, lds, unused);
        !result.empty()) {
        if (result.starts_with("error: no flatbuf") || result.starts_with("error: no shared")) {
            SubmitBatch(); // the ring is full: the next item starts a new batch
        }
        return result;
    }
    Pipeline* pipeline = nullptr;
    if (const auto it = pipelines.find(d.stage.permutation); it != pipelines.end()) {
        pipeline = &it->second;
    } else {
        std::string error;
        Pipeline p;
        const VkDescriptorSetLayoutCreateInfo layout_info{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = static_cast<u32>(binder.layout.size()),
            .pBindings = binder.layout.data(),
        };
        const VkShaderModule module = Module(*d.stage.program, d.stage.permutation, error);
        if (!module ||
            api.vkCreateDescriptorSetLayout(handle, &layout_info, nullptr, &p.set_layout) !=
                VK_SUCCESS ||
            !MakeLayout(p.set_layout, VK_SHADER_STAGE_COMPUTE_BIT, p.layout)) {
            return "error: " + (error.empty() ? std::string{"no pipeline layout"} : error);
        }
        const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
            .requiredSubgroupSize = 64,
        };
        const VkComputePipelineCreateInfo info{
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
        if (api.vkCreateComputePipelines(handle, VK_NULL_HANDLE, 1, &info, nullptr,
                                         &p.pipeline) != VK_SUCCESS) {
            return "error: could not create the compute pipeline";
        }
        ++counters.pipelines_made;
        pipeline = &pipelines.emplace(d.stage.permutation, p).first->second;
    }
    const VkDescriptorSet set = BatchSet(*batch, pipeline->set_layout);
    if (!set) {
        SubmitBatch();
        return "error: the batch's descriptor pool is full";
    }
    WriteSet(binder, set);
    EndPass(); // dispatches are recorded outside render passes
    const VkCommandBuffer cmd = batch->cmd;
    for (const auto& [entry, linear] : binder.uploads) {
        images.RecordUpload(cmd, *entry);
        ++counters.uploads;
    }
    FullBarrier(api, cmd);
    api.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->pipeline);
    const VkDescriptorSet sets[2] = {set, table};
    api.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->layout, 0, 2, sets,
                                0, nullptr);
    api.vkCmdPushConstants(cmd, pipeline->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(binder.push), &binder.push);
    if (d.indirect_args) {
        // The workgroup counts the native compute wrote, in the mirror.
        api.vkCmdDispatchIndirect(cmd, args_window, args_offset);
    } else {
        api.vkCmdDispatch(cmd, d.groups[0], d.groups[1], d.groups[2]);
    }
    Mark(cmd, {.serial = ++serial, .hash = d.stage.program->hash, .address = d.indirect_args,
               .count = d.groups[0], .instances = d.groups[1] * d.groups[2],
               .indirect = d.indirect_args != 0});
    ++counters.items;
    if (++batch->items >= (synchronous ? 32u : 2048u)) {
        SubmitBatch();
    }
    return "";
}


std::string Executor::RecordDraw(const Draw& d, u64 state_key, u64 indirect_args) {
    const auto& api = device.api();
    const VkDevice handle = device.handle();
    const translate::TranslatedDraw& draw = *d.state;
    if (!EnsureTable() || !EnsurePageTable()) {
        return "error: could not make the image table or the page table";
    }
    for (const auto& input : draw.vertex_inputs) {
        if (input.per_instance && input.divisor != 1) {
            return "skip: instance step rate";
        }
    }
    Batch* batch = CurrentBatch();
    if (!batch) {
        return "error: no batch";
    }
    Binder& binder = *record_binder;
    binder.Reset(batch);
    std::vector<Output> unused; // stays empty: continuous recording reads nothing back
    const auto ring_full = [&](const std::string& result) {
        if (result.starts_with("error: no flatbuf")) {
            SubmitBatch();
        }
        return result;
    };
    if (d.fragment.program) {
        if (auto r = BindStage(binder, d.fragment, VK_SHADER_STAGE_FRAGMENT_BIT, 0, unused);
            !r.empty()) {
            return ring_full(r);
        }
    }
    if (auto r = BindStage(binder, d.vertex, VK_SHADER_STAGE_VERTEX_BIT, 0, unused); !r.empty()) {
        return ring_full(r);
    }
    for (auto& binding : binder.layout) {
        binding.stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS;
    }

    // --- targets: the image cache's own images, persistent; uploaded from the mirror once ---
    const bool stencil = draw.depth.used && draw.depth.stencil;
    // Per item scratch, kept (no allocation per item).
    thread_local std::vector<VkRenderingAttachmentInfo> attachments;
    thread_local std::vector<VkFormat> formats;
    thread_local std::vector<VkPipelineColorBlendAttachmentState> blends;
    thread_local std::vector<ImageCache::Entry*> targets;
    thread_local std::vector<VkBuffer> vertex_buffers;
    thread_local std::vector<VkDeviceSize> vertex_offsets;
    attachments.assign(draw.colors.size(), {});
    formats.assign(draw.colors.size(), VK_FORMAT_UNDEFINED);
    blends.assign(draw.colors.size(), {});
    targets.clear();
    vertex_buffers.clear();
    vertex_offsets.clear();
    u32 layers = 1;
    const auto target_view = [&](ImageCache::Entry* entry, VkImageViewType type, VkFormat format,
                                 const std::array<u32, 4>& swizzle,
                                 const VkImageSubresourceRange& range) {
        const ViewKey key{entry,
                          {u32(type), u32(format), swizzle[0], swizzle[1], swizzle[2], swizzle[3],
                           range.aspectMask, range.baseMipLevel, range.baseArrayLayer,
                           range.layerCount}};
        if (const auto it = target_views.find(key); it != target_views.end()) {
            return it->second;
        }
        const VkImageViewUsageCreateInfo usage{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = (range.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT)
                         ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                         : VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        };
        const VkImageViewCreateInfo info{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .pNext = &usage,
            .image = entry->image.image,
            .viewType = type,
            .format = format,
            .components = {static_cast<VkComponentSwizzle>(swizzle[0]),
                           static_cast<VkComponentSwizzle>(swizzle[1]),
                           static_cast<VkComponentSwizzle>(swizzle[2]),
                           static_cast<VkComponentSwizzle>(swizzle[3])},
            .subresourceRange = range,
        };
        VkImageView view = VK_NULL_HANDLE;
        if (api.vkCreateImageView(handle, &info, nullptr, &view) == VK_SUCCESS) {
            target_views.emplace(key, view);
        }
        return view;
    };
    for (size_t i = 0; i < draw.colors.size(); ++i) {
        const translate::ColorTarget& target = draw.colors[i];
        attachments[i] = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        blends[i] = {};
        if (!target.used) {
            continue;
        }
        ImageCache::Entry* entry = images.Get(target.image);
        if (!entry) {
            return "skip: color target could not be made";
        }
        targets.push_back(entry);
        const VkImageView view = target_view(
            entry, target.view_layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
            static_cast<VkFormat>(target.view_format), target.swizzle,
            {VK_IMAGE_ASPECT_COLOR_BIT, target.view_level, 1, target.view_layer,
             target.view_layers});
        if (!view) {
            return "error: could not make a color target view";
        }
        layers = target.view_layers;
        attachments[i].imageView = view;
        attachments[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        attachments[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        attachments[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        formats[i] = static_cast<VkFormat>(target.view_format);
        blends[i] = {
            .blendEnable = target.blend,
            .srcColorBlendFactor = static_cast<VkBlendFactor>(target.src_color),
            .dstColorBlendFactor = static_cast<VkBlendFactor>(target.dst_color),
            .colorBlendOp = static_cast<VkBlendOp>(target.color_op),
            .srcAlphaBlendFactor = static_cast<VkBlendFactor>(target.src_alpha),
            .dstAlphaBlendFactor = static_cast<VkBlendFactor>(target.dst_alpha),
            .alphaBlendOp = static_cast<VkBlendOp>(target.alpha_op),
            .colorWriteMask = target.write_mask,
        };
    }
    VkRenderingAttachmentInfo depth_attachment{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    VkRenderingAttachmentInfo stencil_attachment = depth_attachment;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    if (draw.depth.used) {
        const translate::DepthTarget& depth = draw.depth;
        ImageCache::Entry* entry = images.Get(depth.image);
        if (!entry) {
            return "skip: depth target could not be made";
        }
        targets.push_back(entry);
        depth_format = static_cast<VkFormat>(depth.image.vk_format);
        const VkImageView view = target_view(
            entry, depth.view_layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
            depth_format, {}, {entry->all_aspects, 0, 1, depth.view_layer, depth.view_layers});
        if (!view) {
            return "error: could not make the depth target view";
        }
        layers = std::min(layers, depth.view_layers);
        depth_attachment.imageView = view;
        depth_attachment.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        depth_attachment.loadOp =
            depth.clear_pass ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        depth_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depth_attachment.clearValue.depthStencil = {depth.clear_value, 0};
        if (stencil) {
            stencil_attachment = depth_attachment;
            stencil_attachment.loadOp =
                depth.stencil_clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
            stencil_attachment.clearValue.depthStencil = {0, depth.stencil_clear_value};
        }
    }

    // --- the pipeline, kept by the state's key --------------------------------------------------
    const u64 key = state_key ^ (d.vertex.permutation * 0x9E3779B97F4A7C15ull) ^
                    (d.fragment.permutation * 0xC2B2AE3D27D4EB4Full);
    GraphicsEntry* entry = nullptr;
    if (const auto it = graphics_pipelines.find(key); it != graphics_pipelines.end()) {
        entry = &it->second;
    } else {
        GraphicsEntry made;
        const VkDescriptorSetLayoutCreateInfo layout_info{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = static_cast<u32>(binder.layout.size()),
            .pBindings = binder.layout.data(),
        };
        if (api.vkCreateDescriptorSetLayout(handle, &layout_info, nullptr, &made.set_layout) !=
                VK_SUCCESS ||
            !MakeLayout(made.set_layout, VK_SHADER_STAGE_ALL_GRAPHICS, made.layout)) {
            return "error: could not make the pipeline layout";
        }
        std::string error;
        made.pipeline = GraphicsPipeline(draw, d, made.layout, formats, blends, depth_format,
                                         stencil, made.aux_modules, error);
        if (!made.pipeline) {
            return "error: " + error;
        }
        ++counters.pipelines_made;
        entry = &graphics_pipelines.emplace(key, std::move(made)).first->second;
    }
    const VkDescriptorSet set = BatchSet(*batch, entry->set_layout);
    if (!set) {
        SubmitBatch();
        return "error: the batch's descriptor pool is full";
    }
    WriteSet(binder, set);
    binder.push.viewport = draw.push_viewport;

    // --- vertex, index and indirect data: the mirror's windows -------------------------------
    for (const auto& input : draw.vertex_inputs) {
        VkBuffer window = VK_NULL_HANDLE;
        u64 offset = 0;
        const u64 size = std::min(input.size, UnboundedWindow);
        if (!input.address || !size || !mirror.Locate(input.address, size, window, offset)) {
            window = page_table.buffer; // something valid to read (zeros mostly): an empty input
            offset = 0;
        }
        vertex_buffers.push_back(window);
        vertex_offsets.push_back(offset);
    }
    VkBuffer index_window = VK_NULL_HANDLE;
    u64 index_offset = 0;
    if (draw.indexed) {
        const u64 address = indirect_args ? draw.index_address : draw.index_address;
        const u64 size = indirect_args ? UnboundedWindow : u64{draw.count} * (draw.index32 ? 4 : 2);
        if (!mirror.Locate(address, size, index_window, index_offset)) {
            return "skip: index buffer not in the mirror";
        }
    }
    VkBuffer args_window = VK_NULL_HANDLE;
    u64 args_offset = 0;
    if (indirect_args && !mirror.Locate(indirect_args, 20, args_window, args_offset)) {
        return "skip: indirect arguments not in the mirror";
    }

    // --- record ----------------------------------------------------------------------------------
    const VkCommandBuffer cmd = batch->cmd;
    // The pass this draw renders into: the open one when the targets are the same and nothing
    // has to happen outside a pass first (uploads, clears).
    OpenPass wanted{.open = true,
                    .color_count = static_cast<u32>(attachments.size()),
                    .depth = draw.depth.used ? depth_attachment.imageView : VK_NULL_HANDLE,
                    .stencil = stencil,
                    .width = draw.width,
                    .height = draw.height,
                    .layers = layers};
    for (size_t i = 0; i < attachments.size() && i < wanted.colors.size(); ++i) {
        wanted.colors[i] = attachments[i].imageView;
    }
    bool uploads = !binder.uploads.empty();
    for (ImageCache::Entry* target : targets) {
        uploads |= !target->uploaded;
    }
    const bool clears = depth_attachment.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ||
                        (stencil && stencil_attachment.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
    // The open pass's targets this draw samples: what earlier draws in it rendered is only
    // visible after a barrier.
    bool samples_target = false;
    for (const void* image : binder.sampled) {
        samples_target |= std::find(targets.begin(), targets.end(), image) != targets.end();
    }
    const bool joins = merge_passes && pass == wanted && !uploads && !clears &&
                       attachments.size() <= wanted.colors.size() && !samples_target &&
                       !binder.writes_memory && !pass.wrote_memory;
    if (!joins) {
        EndPass();
        for (const auto& [image, linear] : binder.uploads) {
            images.RecordUpload(cmd, *image);
            ++counters.uploads;
        }
        for (ImageCache::Entry* target : targets) {
            if (!target->uploaded) {
                images.RecordUpload(cmd, *target);
                ++counters.uploads;
            }
        }
        FullBarrier(api, cmd);
        const VkRenderingInfo rendering{
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, {draw.width, draw.height}},
            .layerCount = layers,
            .colorAttachmentCount = static_cast<u32>(attachments.size()),
            .pColorAttachments = attachments.data(),
            .pDepthAttachment = draw.depth.used ? &depth_attachment : nullptr,
            .pStencilAttachment = stencil ? &stencil_attachment : nullptr,
        };
        api.vkCmdBeginRendering(cmd, &rendering);
        pass = wanted;
        ++counters.passes;
    }
    // A draw that writes memory gets a pass of its own: the next draw starts another one, after
    // a barrier.
    pass.wrote_memory = binder.writes_memory;
    if (pass.pipeline != entry->pipeline) {
        api.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, entry->pipeline);
        pass.pipeline = entry->pipeline;
    }
    SetDynamicState(api, cmd, draw, device.HasDynamicWriteMask() && !formats.empty());
    const VkDescriptorSet sets[2] = {set, table};
    api.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, entry->layout, 0, 2, sets, 0,
                                nullptr);
    api.vkCmdPushConstants(cmd, entry->layout, VK_SHADER_STAGE_ALL_GRAPHICS, 0,
                           sizeof(binder.push), &binder.push);
    if (!vertex_buffers.empty()) {
        api.vkCmdBindVertexBuffers(cmd, 0, static_cast<u32>(vertex_buffers.size()),
                                   vertex_buffers.data(), vertex_offsets.data());
    }
    if (draw.indexed) {
        api.vkCmdBindIndexBuffer(cmd, index_window, index_offset,
                                 draw.index32 ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16);
    }
    if (indirect_args) {
        // The arguments the native compute wrote, in the mirror (the GPU's culling).
        if (draw.indexed) {
            api.vkCmdDrawIndexedIndirect(cmd, args_window, args_offset, 1, 20);
        } else {
            api.vkCmdDrawIndirect(cmd, args_window, args_offset, 1, 16);
        }
    } else if (draw.indexed) {
        api.vkCmdDrawIndexed(cmd, draw.count, draw.instances, 0, s32(draw.vertex_offset),
                             draw.instance_offset);
    } else {
        api.vkCmdDraw(cmd, draw.count, draw.instances, draw.vertex_offset, draw.instance_offset);
    }
    // The pass stays open for the next draw (EndPass).
    Mark(cmd, {.serial = ++serial,
               .hash = (d.vertex.program->hash << 32) ^
                       (d.fragment.program ? d.fragment.program->hash : 0),
               .address = indirect_args,
               .count = draw.count,
               .instances = draw.instances,
               .draw = true,
               .indirect = indirect_args != 0});
    ++counters.items;
    if (++batch->items >= (synchronous ? 32u : 2048u)) {
        SubmitBatch();
    }
    return "";
}


// --- the command processor's memory writes ----------------------------------------------------

bool Executor::EnsureGds() {
    if (gds.buffer) {
        return true;
    }
    if (!device.CreateMappedVramBuffer(64 * 1024, gds)) {
        return false;
    }
    std::memset(gds.data, 0, 64 * 1024);
    return true;
}

bool Executor::Range(u64 address, u64 size, bool in_gds, VkBuffer& buffer, u64& offset) {
    if (in_gds) {
        if (!EnsureGds() || address + size > gds.size) {
            return false;
        }
        buffer = gds.buffer;
        offset = address;
        return true;
    }
    return mirror.Locate(address, size, buffer, offset);
}

namespace {

// Orders a command processor write with the work around it (everything before is done, what
// comes after sees it): the same full barrier as between items.
void TransferBarrier(const vk::Api& api, VkCommandBuffer cmd) {
    const VkMemoryBarrier barrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
    };
    api.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier, 0, nullptr, 0,
                             nullptr);
}

} // namespace

bool Executor::RecordFill(u64 address, u64 size, u32 value, bool in_gds) {
    Batch* batch = CurrentBatch();
    VkBuffer buffer;
    u64 offset;
    // vkCmdFillBuffer works in whole dwords at dword offsets (the game's fills are).
    if (!batch || size == 0 || (address & 3) || (size & 3) ||
        !Range(address, size, in_gds, buffer, offset)) {
        return false;
    }
    EndPass(); // transfers are recorded outside render passes
    TransferBarrier(device.api(), batch->cmd);
    device.api().vkCmdFillBuffer(batch->cmd, buffer, offset, size, value);
    ++counters.memory_ops;
    return true;
}

bool Executor::RecordCopy(u64 destination, bool destination_gds, u64 source, bool source_gds,
                          u64 size) {
    Batch* batch = CurrentBatch();
    VkBuffer dst, src;
    u64 dst_offset, src_offset;
    if (!batch || size == 0 || !Range(destination, size, destination_gds, dst, dst_offset) ||
        !Range(source, size, source_gds, src, src_offset)) {
        return false;
    }
    EndPass(); // transfers are recorded outside render passes
    TransferBarrier(device.api(), batch->cmd);
    const VkBufferCopy region{src_offset, dst_offset, size};
    device.api().vkCmdCopyBuffer(batch->cmd, src, dst, 1, &region);
    ++counters.memory_ops;
    return true;
}

bool Executor::RecordWrite(u64 address, const u32* data, u32 dwords) {
    Batch* batch = CurrentBatch();
    VkBuffer buffer;
    u64 offset;
    if (!batch || dwords == 0 || dwords > 16384 || (address & 3) ||
        !Range(address, u64{dwords} * 4, false, buffer, offset)) {
        return false;
    }
    EndPass(); // transfers are recorded outside render passes
    TransferBarrier(device.api(), batch->cmd);
    device.api().vkCmdUpdateBuffer(batch->cmd, buffer, offset, u64{dwords} * 4, data);
    ++counters.memory_ops;
    return true;
}

} // namespace render::native
