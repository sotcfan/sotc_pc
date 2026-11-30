// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
// sotcport: pieces of the rasterizer shared by vk_rasterizer.cpp and vk_draw_lanes.cpp (the
// draw lanes record parts of stage B's work on other threads and read the same packets).

#pragma once

#include <array>
#include <cstdlib>
#include <utility>

#include "shader_recompiler/info.h"
#include "shader_recompiler/runtime_info.h"
#include "video_core/amdgpu/regs.h"
#include "video_core/texture_cache/texture_cache.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/amdgpu/liverpool.h"
#include "shader_recompiler/frontend/fetch_shader.h"

namespace Vulkan {

/// sotcport (two-stage draw pipeline): the GPU state a draw sees on stage B (or a draw lane).
struct Rasterizer::StageState {
    AmdGpu::Regs regs;
    std::array<AmdGpu::CbDbExtent, AmdGpu::NUM_COLOR_BUFFERS> cb_extent;
    AmdGpu::CbDbExtent db_extent;
    AmdGpu::ComputeProgram cs_program;
};

inline Shader::PushData MakeUserData(const AmdGpu::Regs& regs) {
    // TODO(roamic): Add support for multiple viewports and geometry shaders when ViewportIndex
    // is encountered and implemented in the recompiler.
    Shader::PushData push_data{};
    push_data.xoffset = regs.viewport_control.xoffset_enable ? regs.viewports[0].xoffset : 0.f;
    push_data.xscale = regs.viewport_control.xscale_enable ? regs.viewports[0].xscale : 1.f;
    push_data.yoffset = regs.viewport_control.yoffset_enable ? regs.viewports[0].yoffset : 0.f;
    push_data.yscale = regs.viewport_control.yscale_enable ? regs.viewports[0].yscale : 1.f;
    return push_data;
}

inline std::pair<u32, u32> GetDrawOffsets(const AmdGpu::Regs& regs, const Shader::Info& info,
                                          const Shader::Gcn::FetchShaderData& fetch_shader) {
    u32 vertex_offset = regs.index_offset;
    u32 instance_offset = 0;
    if (!fetch_shader.Empty()) {
        if (vertex_offset == 0 && fetch_shader.vertex_offset_sgpr != -1) {
            vertex_offset = info.UserData()[fetch_shader.vertex_offset_sgpr];
        }
        if (fetch_shader.instance_offset_sgpr != -1) {
            instance_offset = info.UserData()[fetch_shader.instance_offset_sgpr];
        }
    }
    return {vertex_offset, instance_offset};
}

// ---- sotcport: two-stage draw pipeline (vk_draw_pipe.h) packets: layout in vk_rasterizer.cpp ----

struct PacketHeader {
    u32 kind;
    u8 is_indexed;
    u8 regs_reset;  ///< ClearState since the last packet: defaults before the blocks
    u8 full_regs;   ///< the whole register file follows the header (first packet)
    u8 verify;      ///< the live register file is appended for comparison
    u8 shadowed;    ///< sotcport: a dispatch whose writes the CPU computed (ShadowCopyShader)
    u8 game_sync;   ///< sotcport: the game synchronized since the last packet (GuestWritesPending)
    const void* pipeline;
    u32 index_offset;
    u16 num_blocks;
    u16 num_stages;
    std::array<AmdGpu::CbDbExtent, AmdGpu::NUM_COLOR_BUFFERS> cb_extent;
    AmdGpu::CbDbExtent db_extent;
};

/// A PacketKind::Task packet: the header, then the payload (copied).
struct TaskHeader {
    u32 kind;
    u32 payload_size;
    void* run; ///< Rasterizer::TaskFn
};

struct PacketStage {
    const Shader::Info* info;
    VAddr pgm_base;
    u32 ud_size;
    u32 flat_size;
    u32 num_patches; ///< sotcport: Shader::Info::SrtPatch entries after the user data
    u32 pad;
};

constexpr u32 AlignPacket(u32 size) {
    return (size + 7) & ~7u;
}

inline u32 PipeVerifyInterval() {
    static const u32 interval = [] {
        const char* env = std::getenv("SOTC_PIPE_VERIFY");
        return env ? static_cast<u32>(std::strtoul(env, nullptr, 10)) : 0u;
    }();
    return interval;
}


namespace detail {

using ImageDesc = VideoCore::TextureCache::ImageDesc;

struct ImageDescEntry {
    AmdGpu::Image sharp;
    u8 flags;
    bool valid;
    ImageDesc desc;
    u64 found_generation = ~u64{0};
    /// sotcport: TextureCache::RangeSignature of found_desc's memory when found: with another
    /// registry generation the result still holds while the signature is the same (the game
    /// registers or frees some image almost every frame, and every kept result expired then).
    u64 found_signature = 0;
    VideoCore::ImageId found_image{};
    ImageDesc found_desc; ///< desc as FindImage left it (overlaps adjust the view)
    /// sotcport: the view FindTexture gave for found_image and found_desc, while that image has
    /// the backing it had then (a new backing has views of its own). Cleared whenever found_image
    /// is found again, and checked with TextureCache::OwnsView before use: an image freed and
    /// another made in the same slot keeps the id and the backing's address, not the views.
    VideoCore::ImageView* found_view = nullptr;
    const void* view_backing = nullptr;
};

/// sotcport: the T# cache (see CachedImageEntry in vk_rasterizer.cpp).
extern std::array<ImageDescEntry, 4096> g_image_desc_cache;
/// sotcport (draw lanes): the T# cache's entry for this T#, if there is one, changing nothing.
const ImageDescEntry* PeekImageEntry(const AmdGpu::Image& sharp,
                                     const Shader::ImageResource& resource);
/// sotcport (draw lanes): whether the entry's image is still what FindImage would give.
bool EntryCurrentPeek(const ImageDescEntry& entry, const VideoCore::TextureCache& texture_cache);

} // namespace detail

} // namespace Vulkan
