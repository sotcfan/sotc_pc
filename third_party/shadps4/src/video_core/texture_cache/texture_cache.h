// SPDX-FileCopyrightText: Copyright 2025 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <mutex>
#include <absl/container/flat_hash_map.h>
#include <absl/container/flat_hash_set.h>

#include "common/lru_cache.h"
#include "common/multi_level_page_table.h"
#include "common/slot_vector.h"
#include "shader_recompiler/resource.h"
#include "video_core/texture_cache/blit_helper.h"
#include "video_core/texture_cache/image.h"
#include "video_core/texture_cache/image_view.h"
#include "video_core/texture_cache/sampler.h"
#include "video_core/texture_cache/tile_manager.h"

namespace AmdGpu {
struct Liverpool;
}

namespace Vulkan {
class Runtime;
}

namespace VideoCore {

class BufferCache;
class PageManager;

class TextureCache {
    static constexpr s64 DEFAULT_PRESSURE_GC_MEMORY = 1_GB + 512_MB;
    static constexpr s64 DEFAULT_CRITICAL_GC_MEMORY = 3_GB;
    static constexpr s64 TARGET_GC_THRESHOLD = 8_GB;

    struct BucketEntry {
        u32 key;
        u32 size;
        ImageId id;

        bool Overlaps(VAddr addr, size_t size) const noexcept {
            const VAddr base = Address();
            return base < (addr + size) && addr < (base + this->size);
        }

        VAddr Address() const noexcept {
            return VAddr(key) << 8;
        }
    };

    struct alignas(64) Bucket {
        SmallVector<BucketEntry, 4, u32> entries;
    };
    static_assert(sizeof(Bucket) == 64);

    struct Traits {
        using Entry = Bucket;
        static constexpr size_t ADDRESS_SPACE_BITS = 40;
        static constexpr size_t L1_BITS = 10;
        static constexpr size_t PAGE_BITS = 18;
        static constexpr bool NULL_CHECK = true;
    };
    using PageTable = Common::MultiLevelPageTable<Traits>;

public:
    enum class BindingType : u32 {
        Texture,
        Storage,
        RenderTarget,
        DepthTarget,
        VideoOut,
    };

    struct ImageDesc {
        ImageInfo info;
        ImageViewInfo view_info;
        BindingType type{BindingType::Texture};

        ImageDesc() = default;
        ImageDesc(const AmdGpu::Image& image, const Shader::ImageResource& desc)
            : info{image, desc}, view_info{image, desc},
              type{desc.is_written ? BindingType::Storage : BindingType::Texture} {}
        ImageDesc(const AmdGpu::ColorBuffer& buffer, AmdGpu::CbDbExtent hint)
            : info{buffer, hint}, view_info{buffer}, type{BindingType::RenderTarget} {}
        ImageDesc(const AmdGpu::DepthBuffer& buffer, AmdGpu::DepthView view,
                  AmdGpu::DepthControl ctl, VAddr htile_address, AmdGpu::CbDbExtent hint,
                  bool write_buffer = false)
            : info{buffer, view.NumSlices(), htile_address, hint, write_buffer},
              view_info{buffer, view, ctl}, type{BindingType::DepthTarget} {}
        ImageDesc(const Libraries::VideoOut::BufferAttributeGroup& group, VAddr cpu_address)
            : info{group, cpu_address}, type{BindingType::VideoOut} {}
    };
    static_assert(std::is_trivially_destructible_v<ImageDesc>);

public:
    TextureCache(const Vulkan::Instance& instance, Vulkan::Scheduler& scheduler,
                 Vulkan::Runtime& runtime, AmdGpu::Liverpool* liverpool, BufferCache& buffer_cache,
                 PageManager& tracker);
    ~TextureCache();

    TileManager& GetTileManager() noexcept {
        return tile_manager;
    }

    /// Invalidates any image in the logical page range.
    void InvalidateMemory(VAddr addr, size_t size);

    /// Marks an image as dirty if it exists at the provided address.
    void InvalidateMemoryFromGPU(VAddr address, size_t max_size);

    /// Evicts any images that overlap the unmapped range.
    void UnmapMemory(VAddr cpu_addr, size_t size);

    /// Schedules a copy of pending images for download back to CPU memory.
    void ProcessDownloadImages();

    /// Retrieves the image handle of the image with the provided attributes.
    [[nodiscard]] ImageId FindImage(ImageDesc& desc, bool exact_fmt = false);

    /// sotcport: changes whenever an image is registered or unregistered. With the same registry,
    /// FindImage gives the same image (and view) for the same description when its last call
    /// changed nothing on the way (LastFindWasDirect: no image expanded, converted, copied or
    /// freed): callers can keep that result (see UseFoundImage).
    [[nodiscard]] u64 RegistryGeneration() const noexcept {
        return registry_generation;
    }
    /// sotcport: the registry, seen from one range of memory: changes whenever an image
    /// overlapping (the 2 MiB regions of) the range is registered or unregistered. FindImage
    /// for a description inside the range finds the same image while it is the same. The game
    /// registers or frees some image almost every frame (~90 times a second in the forest), so
    /// the global generation alone made kept results expire every frame.
    [[nodiscard]] u64 RangeSignature(VAddr address, u64 size) const noexcept {
        u64 sum = 0;
        const u64 last = (address + std::max<u64>(size, 1) - 1) >> RegionBits;
        for (u64 region = address >> RegionBits; region <= last; ++region) {
            sum += region_generations[RegionSlot(region)];
        }
        return sum;
    }
    [[nodiscard]] bool LastFindWasDirect() const noexcept {
        return last_find_direct;
    }
    /// sotcport: what FindImage does to the image it returns, for a kept result.
    void UseFoundImage(ImageId image_id) {
        Image& image = slot_images[image_id];
        image.tick_accessed_last = scheduler.CurrentTick();
        TouchImage(image);
    }

    /// sotcport (diagnostics): whether some image covers the page at `address`.
    [[nodiscard]] bool IsImageAt(VAddr address) {
        bool found = false;
        ForEachImageInRegion(address & ~VAddr{0xFFF}, 0x1000, [&](ImageId, Image&) { found = true; });
        return found;
    }

    /// Retrieves image whose address matches provided
    [[nodiscard]] ImageId FindImageFromRange(VAddr address, size_t size, bool ensure_valid = true);

    /// Retrieves an image view with the properties of the specified image id.
    [[nodiscard]] ImageView& FindTexture(ImageId image_id, const ImageDesc& desc);

    /// Retrieves the render target with specified properties
    [[nodiscard]] ImageView& FindRenderTarget(ImageId image_id, const ImageDesc& desc);

    /// Retrieves the depth target with specified properties
    [[nodiscard]] ImageView& FindDepthTarget(ImageId image_id, const ImageDesc& desc);

    /// sotcport (SOTC_VERIFY_IMAGES=1, diagnostics): for every 64th call, whether the guest
    /// memory of an image the GPU is about to use (clean, uploaded from guest memory) still
    /// holds what its last upload read; logs the ones that changed without an invalidation
    /// (stale textures). Stage B (or the GPU command thread).
    void VerifyImage(ImageId image_id);

    /// Updates image contents if it was modified by CPU.
    void UpdateImage(ImageId image_id) {
        Image& image = slot_images[image_id];
        TouchImage(image);
        // sotcport: the invalidation count is taken before the image is tracked, not after
        // (RefreshImage's own snapshot): a game write landing between TrackImage and that
        // snapshot untracked the image without counting as new, the upload then left it clean,
        // and once tracked again it kept old contents for good.
        const u64 invalidations_before = image.invalidations.load(std::memory_order_acquire);
        TrackImage(image_id);
        RefreshImage(image, invalidations_before);
    }

    /// Resolves overlap between existing cache image and pending merged image
    [[nodiscard]] std::tuple<ImageId, int, int> ResolveOverlap(const ImageInfo& info,
                                                               BindingType binding,
                                                               ImageId cache_img_id,
                                                               ImageId merged_image_id);

    /// Resolves depth overlap and either re-creates the image or returns existing one
    /// sotcport: levels a new texture leaves out (Image::skip_levels, SOTC_TEXTURE_REDUCE).
    u32 TextureSkipLevels(const ImageInfo& info) const;

    [[nodiscard]] ImageId ResolveDepthOverlap(const ImageInfo& requested_info, BindingType binding,
                                              ImageId cache_img_id);

    /// Creates a new image with provided image info and copies subresources from image_id
    [[nodiscard]] ImageId ExpandImage(const ImageInfo& info, ImageId image_id);

    /// Reuploads image contents.
    /// sotcport: `invalidations_before`: Image::invalidations as the caller saw it before
    /// tracking the image (see UpdateImage); by default, read when the upload starts.
    void RefreshImage(Image& image, u64 invalidations_before = ~u64{0});

    /// Retrieves the sampler that matches the provided S# descriptor.
    [[nodiscard]] vk::Sampler GetSampler(const AmdGpu::Sampler& sampler,
                                         AmdGpu::BorderColorBuffer border_color_base,
                                         bool is_depth);

    /// sotcport (draw lanes): the image without touching it (the LRU list is stage B's).
    [[nodiscard]] Image& PeekImage(ImageId id) {
        return slot_images[id];
    }
    /// sotcport (draw lanes): GetSampler's result when the sampler exists already, changing
    /// nothing (its LRU touch is left to TouchSampler on stage B); null otherwise.
    [[nodiscard]] Sampler* PeekSampler(const AmdGpu::Sampler& sampler, bool is_depth);
    void TouchSampler(Sampler& sampler);

    /// Retrieves the image with the specified id.
    [[nodiscard]] Image& GetImage(ImageId id) {
        auto& image = slot_images[id];
        TouchImage(image);
        return image;
    }

    /// Retrieves the image view with the specified id.
    [[nodiscard]] ImageView& GetImageView(ImageId id) {
        return slot_image_views[id];
    }

    /// sotcport: whether `view` is one of the views of the image's current backing. A view kept
    /// by pointer (the T# cache, vk_rasterizer_internal.h) is only good while it is: an image
    /// freed and another one made in the same slot has its backing at the same address (the
    /// backings live inside the Image), so comparing backings alone took the freed image's view,
    /// whose slot (and bindless index) may already belong to another image (2026-11-30: the
    /// foliage atlas drawn over the screen in tiles with SOTC_LEAN_DRAWS).
    [[nodiscard]] bool OwnsView(const Image& image, const ImageView* view) const {
        for (const ImageViewId view_id : image.backing->image_view_ids) {
            if (&slot_image_views[view_id] == view) {
                return true;
            }
        }
        return false;
    }

    /// Get the associated depth stencil image if it is still valid.
    ImageId GetAssociatedDepth(Image& image) {
        if (!image.depth_id) {
            return {};
        }
        if (slot_images.IsAllocated(image.depth_id)) {
            auto& depth_image = slot_images[image.depth_id];
            if (depth_image.image_uid == image.depth_uid &&
                depth_image.flags & ImageFlagBits::Registered) {
                return image.depth_id;
            }
        }
        // The linked depth image is no longer valid, disassociate it.
        image.DisassociateDepth();
        return {};
    }

    enum class MetaType {
        CMask,
        FMask,
        HTile,
    };

    /// Returns meta type if the specified address is a metadata surface.
    std::optional<MetaType> IsMeta(VAddr address) const {
        auto it = surface_metas.find(address);
        if (it != surface_metas.end()) {
            return it->second.type;
        }
        return std::nullopt;
    }

    /// Returns true if a slice of the specified metadata surface has been cleared.
    bool IsMetaCleared(VAddr address, u32 slice) const {
        const auto& it = surface_metas.find(address);
        if (it != surface_metas.end()) {
            return it->second.clear_mask & (1u << slice);
        }
        return false;
    }

    /// Clears all slices of the specified metadata surface.
    bool ClearMeta(VAddr address) {
        auto it = surface_metas.find(address);
        if (it != surface_metas.end()) {
            it->second.clear_mask = u32(-1);
            return true;
        }
        return false;
    }

    /// Updates the state of a slice of the specified metadata surface.
    bool TouchMeta(VAddr address, u32 slice, bool is_clear) {
        auto it = surface_metas.find(address);
        if (it != surface_metas.end()) {
            if (is_clear) {
                it->second.clear_mask |= 1u << slice;
            } else {
                it->second.clear_mask &= ~(1u << slice);
            }
            return true;
        }
        return false;
    }

    /// Runs the garbage collector.
    void RunGarbageCollector();

    template <typename Func>
    void ForEachImageInRegion(VAddr cpu_addr, size_t size, Func&& func) {
        using FuncReturn = typename std::invoke_result<Func, ImageId, Image&>::type;
        static constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
        const u64 first_page = cpu_addr >> Traits::PAGE_BITS;
        ForEachPage(cpu_addr, size, [this, first_page, cpu_addr, size, func](u64 page) {
            const auto it = page_table.find(page);
            if (it == nullptr) {
                if constexpr (BOOL_BREAK) {
                    return false;
                } else {
                    return;
                }
            }
            for (const auto& entry : it->entries) {
                const u64 base_page = entry.Address() >> Traits::PAGE_BITS;
                if (page != std::max(first_page, base_page)) {
                    continue;
                }
                if (!entry.Overlaps(cpu_addr, size)) {
                    continue;
                }
                Image& image = slot_images[entry.id];
                if constexpr (BOOL_BREAK) {
                    if (func(entry.id, image)) {
                        return true;
                    }
                } else {
                    func(entry.id, image);
                }
            }
            if constexpr (BOOL_BREAK) {
                return false;
            }
        });
    }

    template <typename Func>
    void ForEachImageWithAddress(VAddr cpu_addr, Func&& func) {
        const auto it = page_table.find(cpu_addr >> Traits::PAGE_BITS);
        if (it == nullptr) {
            return;
        }
        const u32 key = u32(cpu_addr >> 8);
        for (const auto& entry : it->entries) {
            if (entry.key == key) {
                func(entry.id, slot_images[entry.id]);
            }
        }
    }

private:
    /// Iterate over all page indices in a range
    template <typename Func>
    static void ForEachPage(PAddr addr, size_t size, Func&& func) {
        static constexpr bool RETURNS_BOOL = std::is_same_v<std::invoke_result<Func, u64>, bool>;
        const u64 page_end = (addr + size - 1) >> Traits::PAGE_BITS;
        for (u64 page = addr >> Traits::PAGE_BITS; page <= page_end; ++page) {
            if constexpr (RETURNS_BOOL) {
                if (func(page)) {
                    break;
                }
            } else {
                func(page);
            }
        }
    }

    /// Copies image memory back to CPU.
    void DownloadImageMemory(ImageId image_id, bool sync = false);

    /// Register image in the page table
    void RegisterImage(ImageId image);

    /// Unregister image from the page table
    void UnregisterImage(ImageId image);

    /// Track CPU reads and writes for image
    void TrackImage(ImageId image_id);

    /// Stop tracking CPU reads and writes for image
    void UntrackImage(ImageId image_id);
    void UntrackImageHead(ImageId image_id);
    void UntrackImageTail(ImageId image_id);

    void MarkAsMaybeDirty(ImageId image_id, Image& image);

    /// Removes the image and any views/surface metas that reference it.
    void DeleteImage(ImageId image_id);

    /// Touch the image in the LRU cache.
    void TouchImage(Image& image) {
        image_lru_cache.Touch(image, gc_tick);
    }

    u64 registry_generation = 0; ///< sotcport: see RegistryGeneration
    /// sotcport: see RangeSignature. Counters per 2 MiB region, in a hashed table (regions
    /// sharing a slot only expire each other's results more often).
    static constexpr u32 RegionBits = 21;
    static constexpr u64 RegionSlot(u64 region) noexcept {
        return (region ^ (region >> 16)) & 0xffff;
    }
    std::array<u32, 1u << 16> region_generations{};
    void BumpRegions(VAddr address, u64 size) noexcept {
        const u64 last = (address + std::max<u64>(size, 1) - 1) >> RegionBits;
        for (u64 region = address >> RegionBits; region <= last; ++region) {
            ++region_generations[RegionSlot(region)];
        }
    }
    bool last_find_direct = false; ///< sotcport: see LastFindWasDirect

    /// Removes image from the cache and schedules it for deletion.
    void FreeImage(ImageId image_id) {
        {
            std::scoped_lock lk{slot_images[image_id].mutex};
            UntrackImage(image_id);
        }
        UnregisterImage(image_id);
        DeleteImage(image_id);
    }

    void GarbageCollectImages();
    void GarbageCollectSamplers();

private:
    const Vulkan::Instance& instance;
    Vulkan::Scheduler& scheduler;
    Vulkan::Runtime& runtime;
    AmdGpu::Liverpool* liverpool;
    BufferCache& buffer_cache;
    PageManager& tracker;
    PageTable page_table;
    Common::SlotVector<Image> slot_images;
    Common::SlotVector<ImageView> slot_image_views;
    Common::SlotVector<Sampler> slot_samplers;
    BlitHelper blit_helper;
    TileManager tile_manager;
    absl::flat_hash_map<u64, SamplerId> samplers;
    absl::flat_hash_set<ImageId> download_images;
    u64 total_used_memory = 0;
    u64 trigger_gc_memory = 0;
    u64 pressure_gc_memory = 0;
    u64 critical_gc_memory = 0;
    u64 total_used_samplers = 0;
    u64 trigger_gc_samplers = 0;
    u64 pressure_gc_samplers = 0;
    u64 critical_gc_samplers = 0;
    u64 gc_tick = 0;
    Common::LRUCache<Image> image_lru_cache;
    Common::LRUCache<Sampler> sampler_lru_cache;
    const bool readback_linear_images;
    std::mutex download_images_mutex;
    struct MetaDataInfo {
        MetaType type;
        s32 clear_mask = -1;
    };
    absl::flat_hash_map<VAddr, MetaDataInfo> surface_metas;
};

} // namespace VideoCore
