#include "render/native/image_cache.h"

#include <algorithm>
#include <cstring>

#include "common/log.h"
#include "render/native/memory_mirror.h"

namespace render::native {

namespace {

bool IsDepth(VkFormat format) {
    switch (format) {
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_X8_D24_UNORM_PACK32:
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D16_UNORM_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return true;
    default:
        return false;
    }
}

bool HasStencil(VkFormat format) {
    return format == VK_FORMAT_D16_UNORM_S8_UINT || format == VK_FORMAT_D24_UNORM_S8_UINT ||
           format == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

// The copies between the image and its linear bytes, one per mip, all layers at once
// (TextureCache::RefreshImage; render::PreparedImage::Copies).
std::vector<VkBufferImageCopy> Copies(const ImageCache::Entry& entry, u64 base) {
    std::vector<VkBufferImageCopy> copies;
    const auto& b = entry.binding;
    for (u32 m = 0; m < b.copies.size(); m++) {
        const auto& c = b.copies[m];
        copies.push_back({
            .bufferOffset = base + c.buffer_offset,
            .bufferRowLength = c.row_length,
            .bufferImageHeight = c.image_height,
            .imageSubresource = {entry.aspect, m, 0, entry.layers},
            .imageOffset = {0, 0, 0},
            .imageExtent = {c.width, c.height, c.depth},
        });
    }
    return copies;
}

} // namespace

ImageCache::~ImageCache() {
    Release();
    const auto& api = device.api();
    for (auto& [identity, entry] : entries) {
        device.Destroy(entry->image);
    }
    for (auto& [key, pipeline] : detilers) {
        api.vkDestroyPipeline(device.handle(), pipeline, nullptr);
    }
    for (VkShaderModule module : modules) {
        api.vkDestroyShaderModule(device.handle(), module, nullptr);
    }
    if (detile_layout) {
        api.vkDestroyPipelineLayout(device.handle(), detile_layout, nullptr);
        api.vkDestroyDescriptorSetLayout(device.handle(), detile_set_layout, nullptr);
    }
}

ImageCache::Entry* ImageCache::Get(const translate::ImageBinding& b) {
    const Identity identity{b.address, b.guest_size, b.vk_format, b.extent,
                            b.levels,  b.layers,     b.tile_mode};
    if (const auto it = entries.find(identity); it != entries.end()) {
        return it->second.get();
    }
    auto entry = std::make_unique<Entry>();
    entry->binding = b;
    const auto format = static_cast<VkFormat>(b.vk_format);
    if (IsDepth(format)) {
        entry->aspect = VK_IMAGE_ASPECT_DEPTH_BIT; // a stencil plane is not uploaded
        entry->all_aspects =
            VK_IMAGE_ASPECT_DEPTH_BIT | (HasStencil(format) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0u);
    }
    entry->layers = b.volume ? 1 : b.layers;
    const bool depth = IsDepth(format);
    const VkImageCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        // Views may use another format (sRGB, storage): mutable, with extended usage.
        .flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT,
        .imageType = b.volume ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = {b.extent[0], b.extent[1], b.volume ? b.extent[2] : 1u},
        .mipLevels = b.levels,
        .arrayLayers = entry->layers,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        // Storage and color attachment too (compute and draws write images), except where no
        // view could be one: compressed blocks and depth.
        .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                 (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                        : (b.block ? 0u
                                   : VK_IMAGE_USAGE_STORAGE_BIT |
                                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)),
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    bool created = device.CreateImage(info, entry->image);
    if (!created) {
        // A format no view can store into or render to: sampled only.
        VkImageCreateInfo plain = info;
        plain.usage &= ~(VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
        created = device.CreateImage(plain, entry->image);
    }
    if (!created) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            LOG_WARNING("Native", "image cache: could not create an image ({}x{}x{} format {})",
                        b.extent[0], b.extent[1], b.extent[2], b.vk_format);
        }
        return nullptr;
    }
    bytes += b.guest_size;
    return entries.emplace(identity, std::move(entry)).first->second.get();
}

bool ImageCache::EnsureDetileLayout() {
    if (detile_layout) {
        return true;
    }
    const auto& api = device.api();
    const VkDescriptorSetLayoutBinding bindings[3] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    const VkDescriptorSetLayoutCreateInfo set_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = bindings,
    };
    if (api.vkCreateDescriptorSetLayout(device.handle(), &set_info, nullptr,
                                        &detile_set_layout) != VK_SUCCESS) {
        return false;
    }
    const VkPipelineLayoutCreateInfo layout_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &detile_set_layout,
    };
    return api.vkCreatePipelineLayout(device.handle(), &layout_info, nullptr, &detile_layout) ==
           VK_SUCCESS;
}

VkPipeline ImageCache::DetilePipeline(const translate::ImageBinding& b) {
    if (!EnsureDetileLayout()) {
        return VK_NULL_HANDLE;
    }
    std::vector<u32> key;
    const u64 spirv = reinterpret_cast<u64>(b.tiling_spirv);
    key.push_back(static_cast<u32>(spirv));
    key.push_back(static_cast<u32>(spirv >> 32));
    key.insert(key.end(), b.tiling_spec.begin(), b.tiling_spec.begin() + b.tiling_spec_count);
    if (const auto it = detilers.find(key); it != detilers.end()) {
        return it->second;
    }
    const auto& api = device.api();
    const VkShaderModuleCreateInfo module_info{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = b.tiling_spirv_words * 4,
        .pCode = b.tiling_spirv,
    };
    VkShaderModule module = VK_NULL_HANDLE;
    if (api.vkCreateShaderModule(device.handle(), &module_info, nullptr, &module) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    modules.push_back(module);
    std::array<VkSpecializationMapEntry, 12> map{};
    for (u32 e = 0; e < map.size(); e++) {
        map[e] = {e, e * 4, 4};
    }
    const VkSpecializationInfo specialization{
        .mapEntryCount = b.tiling_spec_count,
        .pMapEntries = map.data(),
        .dataSize = b.tiling_spec_count * 4,
        .pData = b.tiling_spec.data(),
    };
    const VkComputePipelineCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage =
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = module,
                .pName = "main",
                .pSpecializationInfo = &specialization,
            },
        .layout = detile_layout,
    };
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (api.vkCreateComputePipelines(device.handle(), VK_NULL_HANDLE, 1, &info, nullptr,
                                     &pipeline) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    detilers.emplace(std::move(key), pipeline);
    return pipeline;
}

bool ImageCache::RecordUpload(VkCommandBuffer cmd, Entry& entry) {
    const auto& api = device.api();
    const VkDevice handle = device.handle();
    const translate::ImageBinding& b = entry.binding;
    VkBuffer tiled = VK_NULL_HANDLE;
    u64 tiled_offset = 0;
    if (!mirror.Locate(b.address, b.guest_size, tiled, tiled_offset)) {
        // Across mirror blocks: gathered into a buffer of its own first.
        std::vector<MemoryMirror::Piece> pieces;
        vk::HostBuffer gathered;
        if (!mirror.Pieces(b.address, b.guest_size, pieces)) {
            last_failure = "not mirrored";
            return false;
        }
        if (!device.CreateHostBuffer(b.guest_size, gathered)) {
            last_failure = "no gathering buffer";
            return false;
        }
        temporary.push_back(gathered);
        std::memset(gathered.data, 0, b.guest_size); // holes read as 0, as the GPU layer's do
        u64 at = 0;
        for (const auto& piece : pieces) {
            if (piece.buffer) {
                const VkBufferCopy copy{piece.offset, at, piece.size};
                api.vkCmdCopyBuffer(cmd, piece.buffer, gathered.buffer, 1, &copy);
            }
            at += piece.size;
        }
        const VkMemoryBarrier copied{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
        };
        api.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 1, &copied, 0, nullptr, 0, nullptr);
        tiled = gathered.buffer;
        tiled_offset = 0;
    }
    VkBuffer source = tiled;
    u64 source_offset = tiled_offset;
    if (b.tiled) {
        const VkPipeline detile = DetilePipeline(b);
        vk::HostBuffer linear, params;
        if (!detile || !device.CreateHostBuffer(b.guest_size, linear)) {
            last_failure = detile ? "no linear buffer" : "no detiler";
            return false;
        }
        temporary.push_back(linear);
        if (!device.CreateHostBuffer(std::max<u64>(b.tiling_info.size(), 16), params)) {
            return false;
        }
        temporary.push_back(params);
        std::memcpy(params.data, b.tiling_info.data(), b.tiling_info.size());
        // A pool per upload, freed with the temporary buffers.
        const VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
                                               {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}};
        const VkDescriptorPoolCreateInfo pool_info{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 1,
            .poolSizeCount = 2,
            .pPoolSizes = sizes,
        };
        VkDescriptorPool pool = VK_NULL_HANDLE;
        if (api.vkCreateDescriptorPool(handle, &pool_info, nullptr, &pool) != VK_SUCCESS) {
            return false;
        }
        pools.push_back(pool);
        const VkDescriptorSetAllocateInfo allocate{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = pool,
            .descriptorSetCount = 1,
            .pSetLayouts = &detile_set_layout,
        };
        VkDescriptorSet set = VK_NULL_HANDLE;
        if (api.vkAllocateDescriptorSets(handle, &allocate, &set) != VK_SUCCESS) {
            return false;
        }
        const VkDescriptorBufferInfo infos[3] = {
            {tiled, tiled_offset, b.guest_size},
            {linear.buffer, 0, b.guest_size},
            {params.buffer, 0, b.tiling_info.size()},
        };
        VkWriteDescriptorSet writes[3];
        for (u32 w = 0; w < 3; w++) {
            writes[w] = {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = set,
                .dstBinding = w,
                .descriptorCount = 1,
                .descriptorType =
                    w == 2 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .pBufferInfo = &infos[w],
            };
        }
        api.vkUpdateDescriptorSets(handle, 3, writes, 0, nullptr);
        api.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, detile);
        api.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, detile_layout, 0, 1,
                                    &set, 0, nullptr);
        api.vkCmdDispatch(cmd, std::max(b.tiling_groups, 1u), 1, 1);
        const VkMemoryBarrier detiled{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        };
        api.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &detiled, 0, nullptr, 0,
                                 nullptr);
        source = linear.buffer;
        source_offset = 0;
    }
    RecordCopyIn(cmd, entry, source, source_offset);
    return true;
}

void ImageCache::RecordCopyIn(VkCommandBuffer cmd, Entry& entry, VkBuffer source,
                              u64 source_offset) {
    const auto& api = device.api();
    const translate::ImageBinding& b = entry.binding;
    const VkImageSubresourceRange whole{entry.all_aspects, 0, b.levels, 0, entry.layers};
    VkImageMemoryBarrier to_transfer{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = entry.image.image,
        .subresourceRange = whole,
    };
    api.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                             &to_transfer);
    const auto copies = Copies(entry, source_offset);
    api.vkCmdCopyBufferToImage(cmd, source, entry.image.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               static_cast<u32>(copies.size()), copies.data());
    VkImageMemoryBarrier to_general = to_transfer;
    to_general.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    to_general.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    to_general.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    to_general.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    api.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1,
                             &to_general);
    entry.uploaded = true;
}

bool ImageCache::RecordUploadLinear(VkCommandBuffer cmd, Entry& entry, std::span<const u8> linear) {
    vk::HostBuffer staging;
    if (!device.CreateHostBuffer(linear.size(), staging)) {
        last_failure = "no staging buffer";
        return false;
    }
    temporary.push_back(staging);
    std::memcpy(staging.data, linear.data(), linear.size());
    RecordCopyIn(cmd, entry, staging.buffer, 0);
    return true;
}

void ImageCache::RecordReadback(VkCommandBuffer cmd, const Entry& entry,
                                const vk::HostBuffer& out) {
    const auto copies = Copies(entry, 0);
    device.api().vkCmdCopyImageToBuffer(cmd, entry.image.image, VK_IMAGE_LAYOUT_GENERAL,
                                        out.buffer, static_cast<u32>(copies.size()),
                                        copies.data());
}

void ImageCache::Release() {
    for (auto& buffer : temporary) {
        device.Destroy(buffer);
    }
    temporary.clear();
    for (VkDescriptorPool pool : pools) {
        device.api().vkDestroyDescriptorPool(device.handle(), pool, nullptr);
    }
    pools.clear();
}

} // namespace render::native
