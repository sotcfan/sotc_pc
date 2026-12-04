#pragma once

#include <array>
#include <map>
#include <memory>
#include <span>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <xxhash.h>

#include "common/types.h"
#include "render/shader_translate.h"
#include "render/vulkan/device.h"

// The native renderer's images (N3c, ESCOPO_ATUAL.md): one VkImage per distinct image of the
// game (its address, size, format, extent, mips, layers and tiling), made on the native device and
// filled from the memory mirror (memory_mirror.h) — the tiled bytes are read straight from the
// mirror's video memory by the GPU layer's own detiling shader (tiling.comp), then copied into the
// image mip by mip, as TextureCache::RefreshImage does. No CPU copy of the texels.
//
// Not yet: invalidation when the CPU writes an image's memory (re-upload), images the GPU writes
// (render targets, storage), views and the bindless table. In shadow mode (SOTC_NATIVE=shadow) a
// sample of the images is read back and compared with the GPU layer's own copy.

namespace render::native {

class MemoryMirror;

class ImageCache {
public:
    ImageCache(vk::Device& device, MemoryMirror& mirror) : device{device}, mirror{mirror} {}
    ~ImageCache();

    struct Entry {
        translate::ImageBinding binding;
        vk::Image image;
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        VkImageAspectFlags all_aspects = VK_IMAGE_ASPECT_COLOR_BIT;
        u32 layers = 1;
        bool uploaded = false;
    };

    // The image a binding describes, made if new (not uploaded). Null if it cannot be made
    // (logged once per kind).
    Entry* Get(const translate::ImageBinding& binding);

    // Records the upload of `entry` from the mirror (the mirror must be flushed first), leaving
    // the image in GENERAL layout. Temporary buffers live until Release. False when the image's
    // memory is not in one mirror block (not handled yet).
    bool RecordUpload(VkCommandBuffer cmd, Entry& entry);
    // Records the upload of `entry` from linear bytes the caller gives (the layout of the
    // binding's copies: what gpu::ReadLayerImage reads), leaving it in GENERAL layout.
    bool RecordUploadLinear(VkCommandBuffer cmd, Entry& entry, std::span<const u8> linear);
    // Records a copy of the image into `out` (linear, the layout of the binding's copies).
    void RecordReadback(VkCommandBuffer cmd, const Entry& entry, const vk::HostBuffer& out);
    // Frees the temporary objects of the uploads recorded so far (after their work finished).
    void Release();
    // Hands them to the caller instead (continuous recording frees them with its batch).
    void TakeTemporaries(std::vector<vk::HostBuffer>& buffers, std::vector<VkDescriptorPool>& pools) {
        buffers.insert(buffers.end(), temporary.begin(), temporary.end());
        pools.insert(pools.end(), this->pools.begin(), this->pools.end());
        temporary.clear();
        this->pools.clear();
    }

    u64 Images() const {
        return entries.size();
    }
    u64 Bytes() const {
        return bytes;
    }
    const char* last_failure = ""; // why the last RecordUpload returned false

private:
    struct Identity {
        u64 address;
        u32 guest_size, vk_format;
        std::array<u32, 3> extent;
        u32 levels, layers, tiling;
        bool operator==(const Identity&) const = default;
    };
    static_assert(sizeof(Identity) == 40); // no padding: hashed whole
    struct IdentityHash {
        size_t operator()(const Identity& identity) const {
            return XXH3_64bits(&identity, sizeof(identity));
        }
    };
    VkPipeline DetilePipeline(const translate::ImageBinding& binding);
    void RecordCopyIn(VkCommandBuffer cmd, Entry& entry, VkBuffer source, u64 source_offset);
    bool EnsureDetileLayout();

    vk::Device& device;
    MemoryMirror& mirror;
    // Looked up for every image of every item: hashed.
    std::unordered_map<Identity, std::unique_ptr<Entry>, IdentityHash> entries;
    u64 bytes = 0;
    // The detiling shader (tiling.comp): binding 0 the tiled bytes, 1 the linear output, 2 the
    // TilingInfo uniform block; one pipeline per variant and specialization.
    VkDescriptorSetLayout detile_set_layout = VK_NULL_HANDLE;
    VkPipelineLayout detile_layout = VK_NULL_HANDLE;
    std::map<std::vector<u32>, VkPipeline> detilers; // by {spirv pointer, spec constants...}
    std::vector<VkShaderModule> modules;
    // Temporary objects of the recorded uploads (Release).
    std::vector<vk::HostBuffer> temporary;
    std::vector<VkDescriptorPool> pools;
};

} // namespace render::native
