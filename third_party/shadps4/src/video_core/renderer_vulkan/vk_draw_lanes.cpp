// SPDX-License-Identifier: GPL-2.0-or-later
// sotcport: draw lanes (see vk_draw_lanes.h). The lean draw path below mirrors the parts of
// Rasterizer::DrawRecord / DrawIndirectRecord (PrepareRenderState, BindResources, BindBuffers,
// BindTextures, BindVertexBuffers, ObtainIndexBuffer, TryChainIndirectDraw) that a read-only
// draw in a known render pass goes through: keep the two in step.

#include <algorithm>
#include <bit>
#include <cstring>

#include <magic_enum/magic_enum.hpp>
#include <x86intrin.h>

#include "common/alignment.h"
#include "common/logging/log.h"
#include "common/thread.h"
#include "core/memory.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/renderer_vulkan/vk_draw_lanes.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_rasterizer_internal.h"
#include "video_core/renderer_vulkan/vk_runtime.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/texture_cache/image_view.h"
#include "video_core/texture_cache/texture_cache.h"

namespace Vulkan {

namespace {

/// Most packets one run takes (the ring holds far more).
constexpr u32 MaxRunPackets = 4096;

u32 EnvU32(const char* name, u32 fallback) {
    const char* value = std::getenv(name);
    return value ? static_cast<u32>(std::strtoul(value, nullptr, 0)) : fallback;
}

/// Why a chunk stopped before its end (statistics).
enum Reason : u32 {
    ReasonTargets,     ///< other target registers (or no longer the render pass of the run)
    ReasonPatches,     ///< SRT dwords the GPU writes (copied on the GPU, outside rendering)
    ReasonClipPlanes,  ///< user clip planes (copied from registers)
    ReasonBuffer,      ///< a buffer not resident yet, or a texel buffer that may lie on an image
    ReasonBarrier,     ///< a buffer something wrote since the last barrier
    ReasonImageEntry,  ///< a T# not in the T# cache with its image and view
    ReasonImageState,  ///< an image to upload, a stencil view, a texture that is also a target
    ReasonImageLayout, ///< an image not in the layout a texture is sampled in
    ReasonBindless,    ///< no global image table entry yet for the view in that layout
    ReasonSampler,     ///< a sampler not made yet
    ReasonVertex,      ///< a vertex buffer not resident
    ReasonIndex,       ///< the index buffer not resident
    ReasonArgs,        ///< indirect arguments or count not resident
    ReasonStream,      ///< the run's stream buffer room ran out
    ReasonTexel,       ///< a texel buffer not known to lie on no image
    ReasonOther,
    ReasonCancelled,   ///< an earlier chunk stopped: this one is not used
};
constexpr const char* ReasonNames[] = {
    "targets", "srt patches", "clip planes", "buffer",  "barrier", "image entry",
    "image",   "layout",      "bindless",    "sampler", "vertex",  "index",
    "args",    "stream",      "texel",       "other",   "cancelled",
};

/// Whether Runtime::Transit of a texture to `layout` for shader reads would record no barrier
/// (Image::GetBarriers, in the host image's levels).
bool SampledTransitIsNoOp(const VideoCore::Image& image, vk::ImageLayout layout,
                          const VideoCore::SubresourceRange& guest_range) {
    constexpr auto mask = vk::AccessFlagBits2::eShaderRead;
    constexpr auto write_mask = vk::AccessFlagBits2::eTransferWrite |
                                vk::AccessFlagBits2::eShaderWrite |
                                vk::AccessFlagBits2::eMemoryWrite;
    const auto matches = [&](const VideoCore::Image::State& state) {
        return state.layout == layout && state.access_mask == mask &&
               !(state.access_mask & write_mask);
    };
    const auto& states = image.backing->subresource_states;
    if (states.empty()) {
        // A part of the image would get per-subresource states copied from this one first.
        return matches(image.backing->state);
    }
    const auto range = image.HostRange(guest_range);
    const u32 layers = image.info.resources.layers;
    const VideoCore::SubresourceExtent host{static_cast<u16>(image.HostLevels()),
                                            static_cast<u16>(layers)};
    const bool partial = range.base != VideoCore::SubresourceBase{} || range.extent != host;
    const u32 start_mip = partial ? range.base.level : 0;
    const u32 end_mip = partial ? range.base.level + range.extent.levels : image.HostLevels();
    const u32 start_layer = partial ? range.base.layer : 0;
    const u32 end_layer = partial ? range.base.layer + range.extent.layers : layers;
    for (u32 mip = start_mip; mip < end_mip; ++mip) {
        for (u32 layer = start_layer; layer < end_layer; ++layer) {
            const u32 index = mip * layers + layer;
            if (index >= states.size() || !matches(states[index])) {
                return false;
            }
        }
    }
    return true;
}

void FetchMin(std::atomic<u32>& value, u32 candidate) {
    u32 current = value.load(std::memory_order_relaxed);
    while (candidate < current &&
           !value.compare_exchange_weak(current, candidate, std::memory_order_acq_rel)) {
    }
}

} // namespace

/// A piece of a run, recorded by one lane: its commands and what its draws would have done to
/// shared state, applied by stage B when the piece is used (Merge).
struct DrawLanes::Chunk {
    u32 first = 0; ///< index of its first packet in the run
    u32 count = 0;
    u32 done = 0;  ///< packets recorded (the rest is left to stage B)
    u32 reason = ReasonOther;
    LaneStream stream;
    std::array<u32, 256> lod{}; ///< see Rasterizer::NoteLodStatsBind
    bool any_lod = false;
    std::vector<VideoCore::ImageId> images;   ///< textures to touch (TextureCache::UseFoundImage)
    /// Textures' transitions to their sampled layout: no barrier, but the image's tracked state
    /// changes as Runtime::Transit leaves it (Merge does them again).
    struct Transition {
        VideoCore::ImageId image;
        vk::ImageLayout layout;
        VideoCore::SubresourceRange range;
    };
    std::vector<Transition> transitions;
    std::vector<VideoCore::Sampler*> samplers; ///< samplers to touch
    std::vector<Access> accesses;             ///< fixed-function reads (Runtime::AccessBuffer)
    bool guest_reads = false;                 ///< game shaders read buffers
    // Its part of the run's stream buffer room.
    u8* data = nullptr;
    u64 offset = 0;
    u64 left = 0;
    bool direct = false; ///< inline on stage B: flattened user data from the stream buffer

    void Reset(u32 first_, u32 count_) {
        first = first_;
        count = count_;
        done = 0;
        reason = ReasonOther;
        if (any_lod) {
            lod.fill(0);
            any_lod = false;
        }
        images.clear();
        transitions.clear();
        samplers.clear();
        accesses.clear();
        guest_reads = false;
        data = nullptr;
        offset = 0;
        left = 0;
    }

    void NoteAccess(const VideoCore::Buffer* buffer, u64 buffer_offset, u64 size,
                    vk::AccessFlags2 access) {
        // The same index and argument buffers come draw after draw: once is enough.
        if (!accesses.empty()) {
            const auto& last = accesses.back();
            if (last.buffer == buffer && last.offset == buffer_offset && last.size == size &&
                last.access == access) {
                return;
            }
        }
        accesses.push_back({buffer, buffer_offset, size, access});
    }
};

/// One thread's state: its copy of the registers and the scratch space of a draw.
struct DrawLanes::Lane {
    u32 index = 0;
    std::unique_ptr<Rasterizer::StageState> state = std::make_unique<Rasterizer::StageState>();
    u32 applied = 0; ///< packets of the run applied to `state`
    Rasterizer::BlockSet written; ///< register blocks the run's packets wrote in `state`
    u64 copy_cycles = 0, draw_cycles = 0; ///< statistics, this run
    u64 chained = 0; ///< statistics: draws chained onto the one before
    u32 chunks_run = 0;
    std::vector<u32> signature;
    Pipeline::DescriptorWrites set_writes;
    boost::container::static_vector<vk::DescriptorBufferInfo, Shader::NUM_BUFFERS> buffer_infos;
    boost::container::static_vector<vk::DescriptorImageInfo, Shader::NUM_IMAGES> image_infos;
    boost::container::small_vector<u32, 64> tail; ///< a stage's flatbuf tail (see BindBuffers)
    boost::container::small_vector<u8, 16> lod_banks; ///< counter banks of the draw's textures
    // Textures and samplers touched in the current chunk (direct-mapped filters).
    struct SeenImage {
        u32 key;
        VideoCore::SubresourceRange range;
    };
    std::array<SeenImage, 64> seen_images{};
    std::array<const void*, 32> seen_samplers{};
    /// The indirect draw chain (as Rasterizer::IndirectChain, within one chunk).
    struct Chain {
        bool valid = false;
        const GraphicsPipeline* pipeline = nullptr;
        bool is_indexed = false;
        u32 stride = 0;
        VAddr args_end = 0;
        u64 serial = 0; ///< the lane stream's serial right after its last draw
        std::vector<u64> words; ///< every stage's program, user data and flattened user data
    } chain;

    // The last target signature check that passed (see DrawOne).
    bool signature_ok = false;
    const GraphicsPipeline* signature_pipeline = nullptr;
    u64 signature_version = ~u64{0};

    void NewChunk() {
        chain.valid = false;
        signature_ok = false;
        seen_images.fill({});
        seen_samplers.fill(nullptr);
    }
    void TouchImage(Chunk& chunk, VideoCore::ImageId id, vk::ImageLayout layout,
                    const VideoCore::SubresourceRange& range) {
        const u32 key = id.index + 1;
        auto& slot = seen_images[(key * 0x9E3779B1u) >> 26];
        if (slot.key != key || !(slot.range == range)) {
            if (slot.key != key) {
                chunk.images.push_back(id);
            }
            slot = {key, range};
            chunk.transitions.push_back({id, layout, range});
        }
    }
    void TouchSampler(Chunk& chunk, VideoCore::Sampler* sampler) {
        auto& slot = seen_samplers[(reinterpret_cast<uintptr_t>(sampler) >> 4) % 32];
        if (slot != sampler) {
            slot = sampler;
            chunk.samplers.push_back(sampler);
        }
    }
};

DrawLanes::DrawLanes(Rasterizer& rasterizer_, u32 num_threads)
    : rasterizer{rasterizer_}, num_lanes{num_threads + 1} {
    min_run = std::max(EnvU32("SOTC_DRAW_LANES_MIN", 64), 2u);
    chunk_size = std::max(EnvU32("SOTC_DRAW_LANES_CHUNK", 48), 1u);
    bytes_per_draw = Common::AlignUp(u64{std::max(EnvU32("SOTC_DRAW_LANES_BYTES", 2048), 256u)},
                                     u64{256});
    report_stats = std::getenv("SOTC_DRAW_LANES_STATS") != nullptr;
    {
        const char* env = std::getenv("SOTC_LEAN_DRAWS");
        lean_draws = env && env[0] == '1';
    }
    inline_lane = std::make_unique<Lane>();
    inline_chunk = std::make_unique<Chunk>();
    run.reserve(MaxRunPackets * 2);
    for (u32 i = 0; i < num_lanes; ++i) {
        lanes.push_back(std::make_unique<Lane>());
        lanes.back()->index = i;
    }
    for (u32 i = 1; i < num_lanes; ++i) {
        threads.emplace_back([this, i](std::stop_token stop) { WorkerLoop(stop, i); });
    }
    LOG_INFO(Render_Vulkan, "draw lanes on: {} threads besides stage B, runs of {}+ draws, "
                            "chunks of {}",
             num_threads, min_run, chunk_size);
}

bool DrawLanes::PipelineEligible(const GraphicsPipeline* pipeline) {
    const auto [it, inserted] = eligible.try_emplace(pipeline, false);
    if (inserted) {
        it->second = IsLanePipeline(*pipeline);
    }
    return it->second;
}

bool DrawLanes::TryInline(const GraphicsPipeline* pipeline, bool is_indexed, u32 index_offset,
                          const Rasterizer::IndirectDraw* indirect, bool regs_changed) {
    if (!PipelineEligible(pipeline) || !CanFork()) {
        return false;
    }
    auto& r = rasterizer;
    Lane& lane = *inline_lane;
    Chunk& chunk = *inline_chunk;
    chunk.Reset(0, 1);
    chunk.direct = true;
    const LeanDraw draw{pipeline, r.pipe_state.get(), indirect, index_offset, is_indexed,
                        regs_changed};
    if (!DrawOne(lane, chunk, draw)) {
        ++inline_misses;
        ++inline_reasons[std::min<u32>(chunk.reason, inline_reasons.size() - 1)];
        lane.chain.valid = false;
        if (report_stats) {
            Report();
        }
        return false;
    }
    Merge(chunk);
    // The bindings stage B keeps for its next draw are not this draw's.
    r.bind_memo.packet = ~u64{0};
    r.indirect_chain.packet = ~u64{0};
    ++inline_draws;
    r.scheduler.KickRecording();
    if (report_stats) {
        Report();
    }
    return true;
}

DrawLanes::~DrawLanes() {
    for (auto& thread : threads) {
        thread.request_stop();
    }
    generation.fetch_add(1, std::memory_order_release);
    generation.notify_all();
    threads.clear();
    for (auto& chunk : chunks) {
        rasterizer.scheduler.DiscardLane(chunk->stream);
    }
}

void DrawLanes::TargetSignature(const AmdGpu::Regs& regs,
                                const std::array<AmdGpu::CbDbExtent, AmdGpu::NUM_COLOR_BUFFERS>& cb,
                                const AmdGpu::CbDbExtent& db, const GraphicsPipeline& pipeline,
                                std::vector<u32>& out) {
    // Everything PrepareRenderState and BeginRendering read from the registers and the pipeline
    // key: the target descriptions (and the extents they are found with), the color and depth
    // controls (which slots are bound, the depth layout), and the clear values.
    out.clear();
    const auto add = [&](const auto& value) {
        const size_t at = out.size();
        out.resize(at + (sizeof(value) + 3) / 4, 0u);
        std::memcpy(out.data() + at, &value, sizeof(value));
    };
    const auto& key = pipeline.GetGraphicsKey();
    add(key.mrt_mask);
    add(key.color_samples);
    add(regs.color_control);
    add(regs.color_target_mask);
    for (s32 i = 0; i < std::bit_width(key.mrt_mask); ++i) {
        add(regs.color_buffers[i]);
        add(cb[i]);
    }
    add(regs.depth_control);
    add(regs.depth_buffer);
    add(regs.depth_view);
    add(regs.depth_htile_data_base);
    add(db);
    add(regs.depth_render_control);
    add(regs.depth_clear);
    add(regs.stencil_clear);
}

bool DrawLanes::IsLanePipeline(const GraphicsPipeline& pipeline) {
    // What the lean path binds (see DrawOne): buffers through their address (M3) and the fixed
    // special buffers, images from the global image table (M4), nothing written.
    for (const auto* stage : pipeline.GetStages()) {
        if (!stage) {
            continue;
        }
        if (stage->uses_dma) {
            return false;
        }
        for (const auto& desc : stage->buffers) {
            if (desc.is_written) {
                return false;
            }
            if (desc.is_bda) {
                continue;
            }
            if (!desc.IsSpecial()) {
                return false;
            }
            const auto type = desc.buffer_type;
            if (type != Shader::BufferType::Flatbuf && type != Shader::BufferType::BdaPagetable &&
                type != Shader::BufferType::FaultBuffer && type != Shader::BufferType::ClipPlanes) {
                return false;
            }
        }
        for (const auto& desc : stage->images) {
            if (!desc.is_bindless || desc.is_written ||
                desc.mip_fallback_mode != Shader::MipStorageFallbackMode::None) {
                return false;
            }
        }
    }
    return true;
}

u64 DrawLanes::Batch(void* context, DrawPipe& pipe, u64 at, u64 available) {
    auto& rasterizer = *static_cast<Rasterizer*>(context);
    return rasterizer.draw_lanes->TryRun(pipe, at, available);
}

bool DrawLanes::Classify(const u8* data) {
    // TaskHeader::kind sits where PacketHeader::kind does.
    const auto& header = *reinterpret_cast<const PacketHeader*>(data);
    const auto kind = static_cast<Rasterizer::PacketKind>(header.kind);
    if (kind != Rasterizer::PacketKind::Draw && kind != Rasterizer::PacketKind::DrawIndirect) {
        return false;
    }
    // A full register file, a point where the game synchronized (a barrier may go there, see
    // RunPacket) or a verification copy: stage B's.
    if (header.full_regs || header.game_sync || header.verify) {
        return false;
    }
    return PipelineEligible(static_cast<const GraphicsPipeline*>(header.pipeline));
}

bool DrawLanes::CanFork() const {
    // The lanes record into the render pass stage B's last draw left open, which they take
    // from the target registers being the same (TargetSignature) and the texture cache's
    // registry too (the same descriptions find the same images).
    const auto& r = rasterizer;
    const auto& targets = r.lane_targets;
    return targets.valid && targets.generation == r.texture_cache.RegistryGeneration() &&
           r.scheduler.IsRendering() && r.scheduler.GetRenderState() == targets.state &&
           !r.attachment_feedback_loop && !r.fsr_display_target;
}

u64 DrawLanes::TryRun(DrawPipe& pipe, u64 at, u64 available) {
    // The list of eligible packets ahead goes on from where stage B is (it ran the ones before
    // `at` itself), or starts over.
    while (run_head < run.size() && run[run_head].at < at) {
        ++run_head;
    }
    const bool continuing =
        run_head < run.size() ? run[run_head].at == at : (scan_end == at);
    if (!continuing) {
        run.clear();
        run_head = 0;
        scan_end = at;
        scan_broken = false;
    } else if (run_head == run.size()) {
        run.clear();
        run_head = 0;
    }
    if (!scan_broken) {
        while (scan_end < available && run.size() - run_head < MaxRunPackets) {
            const auto view = pipe.PacketAt(scan_end);
            if (view.at >= available) {
                break; // past a wrap marker, the next packet is not published yet
            }
            if (!Classify(view.data)) {
                scan_broken = true;
                break;
            }
            run.push_back({view.at, view});
            scan_end = view.next;
        }
    }
    const size_t ahead = run.size() - run_head;
    if (ahead < min_run || at < no_fork_before) {
        return at;
    }
    if (skip_packets) {
        --skip_packets;
        return at;
    }
    if (!CanFork()) {
        ++stats.declined;
        return at;
    }
    const u32 count = static_cast<u32>(std::min<size_t>(ahead, MaxRunPackets));
    job = run.data() + run_head;
    Scheduler::pipe_busy.store(&rasterizer.scheduler, std::memory_order_relaxed); // TEMP
    const u32 handled = RunChunks(count);
    Scheduler::pipe_busy.store(nullptr, std::memory_order_relaxed); // TEMP
    job = nullptr;
    if (handled < count) {
        // Stage B runs the draw a chunk stopped at; trying the same draw again would stop there.
        no_fork_before = run[run_head + handled].view.next;
    }
    // A run that stopped early cost more than it saved: let more packets pass each time before
    // trying again, until one goes far.
    if (handled < min_run) {
        backoff = std::min(std::max(backoff * 2, 16u), 1024u);
        skip_packets = backoff;
    } else {
        backoff = 0;
    }
    if (report_stats) {
        Report();
    }
    if (handled == 0) {
        return at;
    }
    const u64 next = run[run_head + handled - 1].view.next;
    run_head += handled;
    return next;
}

u32 DrawLanes::RunChunks(u32 count) {
    auto& r = rasterizer;
    // The lanes append to the scheduler's deferred stream (KickRecording ends direct recording).
    r.scheduler.KickRecording();
    // Room in the stream buffer for the flattened user data of every draw, in pieces the
    // chunks take as they need.
    job_count = count;
    job_chunks = (count + chunk_size - 1) / chunk_size;
    auto& stream = r.buffer_cache.GetStreamBuffer();
    const u64 alignment = r.instance.StorageMinAlignment();
    region_size = Common::AlignUp(u64{job_chunks} * chunk_size * bytes_per_draw * 5 / 4, alignment);
    const auto [data, offset] = stream.Map(region_size, alignment);
    if (!data) {
        return 0;
    }
    region_data = data;
    region_offset = offset;
    region_used.store(0, std::memory_order_relaxed);

    while (chunks.size() < job_chunks) {
        chunks.push_back(std::make_unique<Chunk>());
    }
    for (u32 c = 0; c < job_chunks; ++c) {
        chunks[c]->Reset(c * chunk_size, std::min(chunk_size, count - c * chunk_size));
    }
    next_chunk.store(0, std::memory_order_relaxed);
    stop_chunk.store(job_chunks, std::memory_order_relaxed);
    pending.store(static_cast<u32>(threads.size()), std::memory_order_relaxed);
    const u64 t0 = __rdtsc();
    generation.fetch_add(1, std::memory_order_release);
    generation.notify_all();
    RunLane(*lanes[0]);
    const u64 t1 = __rdtsc();
    while (pending.load(std::memory_order_acquire) != 0) {
        _mm_pause();
    }
    const u64 t2 = __rdtsc();
    stream.Commit();
    Shader::Info::num_ud_snapshots = 0;
    // Every lane has taken its copy: from now on what may differ is what the run wrote (and
    // what stage B writes before the next one).
    dirty.reset();
    for (const auto& lane : lanes) {
        dirty |= lane->written;
    }
    lanes_synced = true;

    // The chunks go after stage B's commands in order, up to the first one that stopped.
    u32 handled = 0;
    bool stopped = false;
    for (u32 c = 0; c < job_chunks; ++c) {
        Chunk& chunk = *chunks[c];
        if (!stopped && chunk.done > 0) {
            r.scheduler.AppendLane(chunk.stream);
            Merge(chunk);
            handled += chunk.done;
        } else {
            r.scheduler.DiscardLane(chunk.stream);
        }
        if (!stopped && chunk.done < chunk.count) {
            stopped = true;
            ++stats.stopped;
            ++stats.reasons[std::min<u32>(chunk.reason, stats.reasons.size() - 1)];
        }
    }
    ++stats.runs;
    stats.draws += handled;
    stats.chunks += job_chunks;

    // Stage B's registers after the last recorded packet: a lane's copy that has applied no
    // packet past it (but the one a chunk stopped at, which stage B applies again: the same),
    // brought up to it.
    const u32 usable = handled + (stopped ? 1 : 0);
    Lane* best = nullptr;
    for (auto& lane : lanes) {
        if (lane->applied <= usable && (!best || lane->applied > best->applied)) {
            best = lane.get();
        }
    }
    u32 from = 0;
    if (best && best->applied > 0) {
        std::swap(r.pipe_state, best->state);
        from = best->applied;
    }
    for (u32 p = from; p < handled; ++p) {
        Rasterizer::ApplyPacket(*r.pipe_state, job[p].view.data, job[p].view.size);
    }
    Shader::Info::num_ud_snapshots = 0;
    Rasterizer::stage_state = r.pipe_state.get();

    // What the draws stage B did not record itself would have left behind.
    r.bind_memo.packet = ~u64{0};
    r.indirect_chain.packet = ~u64{0};
    r.bind_packet += handled;
    r.work_since_flush += handled;
    r.scheduler.KickRecording();
    const u64 t3 = __rdtsc();
    stats.own_cycles += t1 - t0;
    stats.wait_cycles += t2 - t1;
    stats.stitch_cycles += t3 - t2;
    for (const auto& lane : lanes) {
        stats.lane_chunks[std::min<size_t>(lane->index, stats.lane_chunks.size() - 1)] +=
            lane->chunks_run;
        stats.copy_cycles += lane->copy_cycles;
        stats.draw_cycles += lane->draw_cycles;
    }
    return handled;
}

void DrawLanes::Merge(Chunk& chunk) {
    auto& r = rasterizer;
    if (chunk.any_lod) {
        for (size_t i = 0; i < chunk.lod.size(); ++i) {
            r.lod_stats_binds[i] += chunk.lod[i];
        }
    }
    for (const auto id : chunk.images) {
        r.texture_cache.UseFoundImage(id);
    }
    for (const auto& transition : chunk.transitions) {
        auto& image = r.texture_cache.PeekImage(transition.image);
        if (r.runtime.Transit(&image, transition.layout, vk::PipelineStageFlagBits2::eAllCommands,
                              vk::AccessFlagBits2::eShaderRead, transition.range)) {
            // The lane found it needed none: a mistake in SampledTransitIsNoOp.
            static bool reported = false;
            if (!std::exchange(reported, true)) {
                LOG_ERROR(Render_Vulkan, "draw lanes: a texture needed a barrier after all");
            }
        }
    }
    for (auto* sampler : chunk.samplers) {
        r.texture_cache.TouchSampler(*sampler);
    }
    for (const auto& access : chunk.accesses) {
        r.runtime.AccessBuffer(access.buffer, access.offset, access.size,
                               vk::PipelineStageFlagBits2::eAllGraphics, access.access, false);
    }
    if (chunk.guest_reads) {
        r.runtime.NoteUntrackedGuestReads(vk::PipelineStageFlagBits2::eAllGraphics);
    }
}

void DrawLanes::WorkerLoop(std::stop_token stop, u32 index) {
    Common::SetCurrentThreadName(fmt::format("sotc:DrawLane{}", index).c_str());
    u32 seen = 0;
    while (true) {
        // Runs follow each other within a frame: spin a little before sleeping.
        // SOTC_DRAW_LANES_SPIN_US (default 300): how long a thread waits awake for the next run.
        static const u64 spin_cycles = [] {
            const u64 start = __rdtsc();
            const auto t0 = std::chrono::steady_clock::now();
            while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(2)) {
            }
            const u64 per_us = (__rdtsc() - start) / 2000;
            return per_us * EnvU32("SOTC_DRAW_LANES_SPIN_US", 300);
        }();
        u32 current = generation.load(std::memory_order_acquire);
        const u64 spin_until = __rdtsc() + spin_cycles;
        for (u32 spins = 0; current == seen; ++spins) {
            if (stop.stop_requested()) {
                return;
            }
            if ((spins & 63) || __rdtsc() < spin_until) {
                _mm_pause();
            } else {
                generation.wait(seen, std::memory_order_acquire);
            }
            current = generation.load(std::memory_order_acquire);
        }
        if (stop.stop_requested()) {
            return;
        }
        seen = current;
        RunLane(*lanes[index]);
        pending.fetch_sub(1, std::memory_order_acq_rel);
    }
}

void DrawLanes::RunLane(Lane& lane) {
    auto& r = rasterizer;
    // The registers as stage B has them before the run (nobody changes them until the run ends).
    const u64 c0 = __rdtsc();
    // Only the register blocks that may differ (see `dirty`), from stage B's copy.
    const auto& source = *r.pipe_state;
    auto& target = *lane.state;
    if (!lanes_synced) {
        std::memcpy(&target, &source, sizeof(Rasterizer::StageState));
    } else {
        constexpr u32 block_bytes = AmdGpu::RegDirty::BlockWords * sizeof(u32);
        for (size_t block = dirty._Find_first(); block < dirty.size();
             block = dirty._Find_next(block)) {
            const size_t word = block * AmdGpu::RegDirty::BlockWords;
            std::memcpy(target.regs.reg_array.data() + word, source.regs.reg_array.data() + word,
                        block_bytes);
        }
        target.cb_extent = source.cb_extent;
        target.db_extent = source.db_extent;
        target.cs_program = source.cs_program;
    }
    lane.written.reset();
    lane.copy_cycles = __rdtsc() - c0;
    lane.draw_cycles = 0;
    lane.chunks_run = 0;
    lane.applied = 0;
    Rasterizer::stage_state = lane.state.get();
    while (true) {
        const u32 c = next_chunk.fetch_add(1, std::memory_order_relaxed);
        if (c >= job_chunks || c > stop_chunk.load(std::memory_order_acquire)) {
            break;
        }
        Chunk& chunk = *chunks[c];
        // The register writes of the packets before the chunk (other lanes record those).
        for (; lane.applied < chunk.first; ++lane.applied) {
            Rasterizer::ApplyPacket(*lane.state, job[lane.applied].view.data,
                                    job[lane.applied].view.size, &lane.written);
        }
        const u64 d0 = __rdtsc();
        ++lane.chunks_run;
        r.scheduler.BeginLane(chunk.stream);
        lane.NewChunk();
        for (u32 i = 0; i < chunk.count; ++i) {
            if (stop_chunk.load(std::memory_order_relaxed) < c) {
                chunk.reason = ReasonCancelled;
                break;
            }
            const auto& packet = job[chunk.first + i];
            const auto applied = Rasterizer::ApplyPacket(*lane.state, packet.view.data,
                                                         packet.view.size, &lane.written);
            lane.applied = chunk.first + i + 1;
            const auto& header = *reinterpret_cast<const PacketHeader*>(packet.view.data);
            const LeanDraw draw{static_cast<const GraphicsPipeline*>(header.pipeline),
                                lane.state.get(),
                                applied.indirect,
                                header.index_offset,
                                header.is_indexed != 0,
                                applied.regs_changed};
            if (!DrawOne(lane, chunk, draw)) {
                break;
            }
            ++chunk.done;
        }
        r.scheduler.EndLane();
        lane.draw_cycles += __rdtsc() - d0;
        if (chunk.done < chunk.count) {
            FetchMin(stop_chunk, c);
        }
    }
    Shader::Info::num_ud_snapshots = 0;
    Rasterizer::stage_state = nullptr;
}

bool DrawLanes::DrawOne(Lane& lane, Chunk& chunk, const LeanDraw& draw) {
    auto& r = rasterizer;
    const auto* pipeline = draw.pipeline;
    const auto& state = *draw.state;
    const auto& regs = state.regs;
    const bool is_indexed = draw.is_indexed;
    const bool indirect = draw.indirect != nullptr;
    // What the rest reads as the packet's (see Rasterizer::AppliedPacket).
    struct {
        const Rasterizer::IndirectDraw* indirect;
        bool regs_changed;
    } const applied{draw.indirect, draw.regs_changed};
    struct {
        u32 index_offset;
    } const header{draw.index_offset};
    auto& scheduler = r.scheduler;
    const auto fail = [&](u32 reason) {
        chunk.reason = reason;
        return false;
    };
    // Room for a piece of the flattened user data in the run's part of the stream buffer.
    const auto allocate = [&](u64 size, u64 alignment, u8*& out, u64& out_offset) {
        if (chunk.direct) {
            // Inline on stage B (TryInline): straight from the stream buffer.
            auto& stream = r.buffer_cache.GetStreamBuffer();
            const auto [data, offset] = stream.Map(size, alignment);
            if (!data) {
                return false;
            }
            stream.Commit();
            out = data;
            out_offset = offset;
            return true;
        }
        size = Common::AlignUp(size, alignment);
        if (size > chunk.left) {
            const u64 piece = Common::AlignUp(std::max(u64{chunk_size} * bytes_per_draw, size),
                                              alignment);
            const u64 at = region_used.fetch_add(piece, std::memory_order_relaxed);
            if (at + piece > region_size) {
                return false;
            }
            chunk.data = region_data + at;
            chunk.offset = region_offset + at;
            chunk.left = piece;
        }
        out = chunk.data;
        out_offset = chunk.offset;
        chunk.data += size;
        chunk.offset += size;
        chunk.left -= size;
        return true;
    };
    // A buffer a fixed-function stage reads (vertices, indices, arguments), as ObtainBuffer and
    // IsBufferAccessed would find it.
    const auto fixed_read = [&](VAddr address, u64 size, vk::AccessFlags2 access,
                                const VideoCore::Buffer*& buffer, u64& offset) {
        const auto found = r.buffer_cache.TryObtainResidentRead(
            address, static_cast<u32>(std::max<u64>(size, 1)), false);
        if (!found) {
            return ReasonBuffer;
        }
        std::tie(buffer, offset) = *found;
        if (r.runtime.PeekBufferAccessed(buffer, offset, size, false)) {
            return ReasonBarrier;
        }
        chunk.NoteAccess(buffer, offset, size, access);
        return ReasonOther; // fine
    };

    // The render pass of the run (else the targets would be looked up and maybe transitioned).
    // Not built again while no register changed, for the same pipeline and the same targets.
    const auto& targets_now = r.lane_targets;
    if (draw.regs_changed || !lane.signature_ok || lane.signature_pipeline != pipeline ||
        lane.signature_version != targets_now.version) {
        lane.signature_ok = false;
        DrawLanes::TargetSignature(regs, state.cb_extent, state.db_extent, *pipeline,
                                   lane.signature);
        if (lane.signature != targets_now.signature) {
            return fail(ReasonTargets);
        }
        lane.signature_ok = true;
        lane.signature_pipeline = pipeline;
        lane.signature_version = targets_now.version;
    }

    const VAddr args = indirect ? applied.indirect->arg_address + applied.indirect->offset : 0;
    const u32 args_size = indirect ? applied.indirect->stride * applied.indirect->max_count : 0;

    // An indirect draw chained onto the one before it (see Rasterizer::TryChainIndirectDraw):
    // nothing changed, its arguments follow those of the one before.
    if (indirect && lane.chain.valid && !applied.regs_changed && lane.chain.pipeline == pipeline &&
        lane.chain.is_indexed == is_indexed && applied.indirect->count_address == 0 &&
        applied.indirect->stride == lane.chain.stride && args == lane.chain.args_end &&
        lane.chain.serial == scheduler.RecordSerial()) {
        bool same = true;
        size_t at = 0;
        const auto& words = lane.chain.words;
        for (u32 i = 0; i < Shader::Info::num_ud_snapshots && same; ++i) {
            const auto& snapshot = Shader::Info::ud_snapshots[i];
            const size_t size = 3 + snapshot.user_data.size() + snapshot.flat.size();
            if (!snapshot.patches.empty() || at + size > words.size() ||
                words[at] != snapshot.pgm_base || words[at + 1] != snapshot.user_data.size() ||
                words[at + 2] != snapshot.flat.size()) {
                same = false;
                break;
            }
            at += 3;
            for (const u32 word : snapshot.user_data) {
                same &= words[at++] == word;
            }
            for (const u32 word : snapshot.flat) {
                same &= words[at++] == word;
            }
        }
        same &= at == words.size();
        const VideoCore::Buffer* buffer = nullptr;
        u64 base = 0;
        if (same && fixed_read(args, args_size, vk::AccessFlagBits2::eIndirectCommandRead,
                               buffer, base) == ReasonOther) {
            for (const u8 bank : lane.lod_banks) {
                ++chunk.lod[bank];
                chunk.any_lod = true;
            }
            scheduler.Record([is_indexed, handle = buffer->Handle(), base,
                              max_count = applied.indirect->max_count,
                              stride = applied.indirect->stride](vk::CommandBuffer cmdbuf) {
                if (is_indexed) {
                    cmdbuf.drawIndexedIndirect(handle, base, max_count, stride);
                } else {
                    cmdbuf.drawIndirect(handle, base, max_count, stride);
                }
            });
            lane.chain.args_end = args + args_size;
            lane.chain.serial = scheduler.RecordSerial();
            ++lane.chained;
            return true;
        }
    }
    lane.chain.valid = false;

    // ---- The bindings (Rasterizer::BindResources, BindBuffers, BindTextures, FinishFlatbuf).
    lane.set_writes.clear();
    lane.buffer_infos.clear();
    lane.image_infos.clear();
    lane.lod_banks.clear();
    Shader::Backend::Bindings binding{};
    const Shader::PushData push_data = MakeUserData(regs);
    const u64 alignment = r.instance.StorageMinAlignment();
    auto& stream = r.buffer_cache.GetStreamBuffer();
    const auto& targets = r.lane_targets;
    const auto add_write = [&](vk::DescriptorType type, const vk::DescriptorBufferInfo* buffer_info,
                               const vk::DescriptorImageInfo* image_info) {
        lane.set_writes.push_back(vk::WriteDescriptorSet{
            .dstSet = VK_NULL_HANDLE,
            .dstBinding = binding.unified++,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = type,
            .pImageInfo = image_info,
            .pBufferInfo = buffer_info,
        });
    };
    for (const auto* stage : pipeline->GetStages()) {
        if (!stage) {
            continue;
        }
        if (!stage->SrtPatches().empty()) {
            return fail(ReasonPatches);
        }
        // Buffers read through their address: {address low, address high, size, 0} each.
        lane.tail.clear();
        for (const auto& desc : stage->buffers) {
            if (!desc.is_bda) {
                continue;
            }
            const auto vsharp = desc.GetSharp(*stage);
            u64 address = r.buffer_cache.GetBdaPageTableBuffer()->BufferDeviceAddress();
            u32 size = 0;
            if (vsharp.base_address != 0 && vsharp.GetSize() != 0) {
                const u64 bind_size = r.BindSize(vsharp.base_address, vsharp.GetSize(), false);
                const auto found = r.buffer_cache.TryObtainResidentRead(
                    vsharp.base_address, static_cast<u32>(bind_size), desc.is_formatted);
                if (!found) {
                    const bool resident = desc.is_formatted &&
                                          r.buffer_cache.TryObtainResidentRead(
                                              vsharp.base_address, static_cast<u32>(bind_size),
                                              false);
                    return fail(resident ? ReasonTexel : ReasonBuffer);
                }
                const auto [buffer, offset] = *found;
                size = static_cast<u32>(std::min<u64>(bind_size, 0xffffffffu));
                if (r.runtime.PeekBufferAccessed(buffer, offset, size, true)) {
                    return fail(ReasonBarrier);
                }
                address = buffer->BufferDeviceAddress() + offset;
                chunk.guest_reads = true;
            }
            lane.tail.push_back(static_cast<u32>(address));
            lane.tail.push_back(static_cast<u32>(address >> 32));
            lane.tail.push_back(size);
            lane.tail.push_back(0);
        }
        // The special buffers' descriptors.
        std::optional<std::pair<u32, u32>> flatbuf;
        for (const auto& desc : stage->buffers) {
            if (desc.is_bda) {
                ++binding.buffer;
                continue;
            }
            switch (desc.buffer_type) {
            case Shader::BufferType::Flatbuf: {
                const u32 flat_size = static_cast<u32>(stage->FlatUserData().size_bytes());
                const u32 tail_dwords =
                    static_cast<u32>(lane.tail.size()) + stage->NumBindlessImages();
                const u32 ubo_size = flat_size + tail_dwords * static_cast<u32>(sizeof(u32));
                lane.buffer_infos.emplace_back(stream.Handle(), 0, ubo_size);
                flatbuf = {static_cast<u32>(lane.buffer_infos.size() - 1), ubo_size};
                break;
            }
            case Shader::BufferType::ClipPlanes:
                if (regs.clipper_control.user_clip_plane_enable != 0) {
                    return fail(ReasonClipPlanes);
                }
                lane.buffer_infos.emplace_back(VK_NULL_HANDLE, 0, VK_WHOLE_SIZE);
                break;
            case Shader::BufferType::BdaPagetable: {
                const auto* bda_buffer = r.buffer_cache.GetBdaPageTableBuffer();
                lane.buffer_infos.emplace_back(bda_buffer->Handle(), 0, bda_buffer->SizeBytes());
                break;
            }
            case Shader::BufferType::FaultBuffer: {
                const auto* fault_buffer = r.buffer_cache.GetFaultBuffer();
                lane.buffer_infos.emplace_back(fault_buffer->Handle(), 0,
                                               fault_buffer->SizeBytes());
                break;
            }
            default:
                return fail(ReasonOther);
            }
            add_write(vk::DescriptorType::eStorageBuffer, &lane.buffer_infos.back(), nullptr);
            ++binding.buffer;
        }
        // Images from the global image table: one index each in the flatbuf tail.
        for (const auto& image_desc : stage->images) {
            const auto tsharp = image_desc.GetSharp(*stage);
            if (tsharp.lod_hw_cnt_en) {
                const u8 bank = static_cast<u8>(tsharp.counter_bank_id);
                ++chunk.lod[bank];
                chunk.any_lod = true;
                lane.lod_banks.push_back(bank);
            }
            const auto data_fmt = tsharp.GetDataFmt();
            const auto num_fmt = tsharp.GetNumberFmt();
            if (tsharp.Address() == 0 || data_fmt == AmdGpu::DataFormat::FormatInvalid ||
                !r.memory->IsValidGpuMapping(tsharp.Address(), 0) ||
                !magic_enum::enum_contains(data_fmt) || !magic_enum::enum_contains(num_fmt)) {
                lane.tail.push_back(0); // the table's null image, as stage B binds it
                continue;
            }
            const auto* entry = detail::PeekImageEntry(tsharp, image_desc);
            if (!entry || !detail::EntryCurrentPeek(*entry, r.texture_cache)) {
                return fail(ReasonImageEntry);
            }
            const VideoCore::ImageId image_id = entry->found_image;
            auto& image = r.texture_cache.PeekImage(image_id);
            if (image.depth_id || image.binding.needs_rebind) {
                return fail(ReasonImageState);
            }
            if (image_id == targets.depth ||
                std::ranges::find(targets.color, image_id) != targets.color.end()) {
                return fail(ReasonImageState); // a feedback loop: stage B's
            }
            if (!entry->found_view || entry->view_backing != image.backing ||
                !r.texture_cache.OwnsView(image, entry->found_view)) {
                return fail(ReasonImageEntry);
            }
            // UpdateImage would do nothing: tracked over its whole range and not dirty.
            const VAddr guest_end = image.info.guest_address + image.info.guest_size;
            if (False(image.flags & VideoCore::ImageFlagBits::Registered) ||
                image.track_addr != image.info.guest_address || image.track_addr_end != guest_end ||
                (True(image.flags & VideoCore::ImageFlagBits::Dirty) &&
                 image.info.num_samples <= 1) ||
                !image.usage.texture) {
                return fail(ReasonImageState);
            }
            // Transit to the sampled layout would do nothing (Image::GetBarriers' early out).
            const auto layout = image.info.props.is_depth
                                    ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
                                    : vk::ImageLayout::eShaderReadOnlyOptimal;
            const auto& range = entry->found_desc.view_info.range;
            if (!SampledTransitIsNoOp(image, layout, range)) {
                return fail(ReasonImageLayout);
            }
            const u32 index = entry->found_view->bindless.Peek(layout);
            if (index == ~0u) {
                return fail(ReasonBindless);
            }
            lane.tail.push_back(index);
            lane.TouchImage(chunk, image_id, layout, range);
        }
        for (const auto& sampler : stage->samplers) {
            auto ssharp = sampler.GetSharp(*stage);
            if (!ssharp.Valid() ||
                (ssharp.border_color_type.Value() == AmdGpu::BorderColor::Custom &&
                 regs.ta_bc_base.Address() == 0)) {
                ssharp = AmdGpu::Sampler{};
            }
            auto* found = r.texture_cache.PeekSampler(ssharp, sampler.is_depth);
            if (!found) {
                return fail(ReasonSampler);
            }
            lane.image_infos.emplace_back(found->Handle(), VK_NULL_HANDLE,
                                          vk::ImageLayout::eGeneral);
            add_write(vk::DescriptorType::eSampler, nullptr, &lane.image_infos.back());
            lane.TouchSampler(chunk, found);
        }
        if (flatbuf) {
            const auto flat = stage->FlatUserData();
            const u64 size = flat.size_bytes() + lane.tail.size() * sizeof(u32);
            if (size != flatbuf->second) {
                return fail(ReasonOther);
            }
            u8* out;
            u64 out_offset;
            if (!allocate(size, alignment, out, out_offset)) {
                return fail(ReasonStream);
            }
            std::memcpy(out, flat.data(), flat.size_bytes());
            std::memcpy(out + flat.size_bytes(), lane.tail.data(), lane.tail.size() * sizeof(u32));
            lane.buffer_infos[flatbuf->first].offset = out_offset;
        }
    }

    // ---- Vertex buffers (Rasterizer::BindVertexBuffers).
    VertexInputs<vk::VertexInputAttributeDescription2EXT> attributes;
    VertexInputs<vk::VertexInputBindingDescription2EXT> bindings;
    VertexInputs<vk::VertexInputBindingDivisorDescriptionEXT> divisors;
    VertexInputs<AmdGpu::Buffer> guest_buffers;
    pipeline->GetVertexInputs(attributes, bindings, divisors, guest_buffers,
                              regs.vgt_instance_step_rate_0, regs.vgt_instance_step_rate_1);
    VertexInputs<vk::Buffer> host_buffers;
    VertexInputs<vk::DeviceSize> host_offsets;
    VertexInputs<vk::DeviceSize> host_sizes;
    VertexInputs<vk::DeviceSize> host_strides;
    if (!bindings.empty()) {
        struct BufferRange {
            VAddr base_address;
            VAddr end_address;
            const VideoCore::Buffer* buffer;
            u64 offset;
        };
        VertexInputs<BufferRange> ranges;
        for (const auto& buffer : guest_buffers) {
            if (buffer.base_address != 0 && buffer.GetSize() > 0) {
                ranges.push_back({buffer.base_address, buffer.base_address + buffer.GetSize(),
                                  nullptr, 0});
            }
        }
        VertexInputs<BufferRange> merged;
        if (!ranges.empty()) {
            std::ranges::sort(ranges, [](const BufferRange& a, const BufferRange& b) {
                return a.base_address < b.base_address;
            });
            merged.push_back(ranges[0]);
            for (const auto& range : ranges) {
                auto& prev = merged.back();
                if (prev.end_address < range.base_address) {
                    merged.push_back(range);
                } else {
                    prev.end_address = std::max(prev.end_address, range.end_address);
                }
            }
        }
        for (auto& range : merged) {
            const u64 size =
                r.memory->ClampRangeSize(range.base_address, range.end_address - range.base_address);
            const u32 result = fixed_read(range.base_address, size,
                                          vk::AccessFlagBits2::eVertexAttributeRead, range.buffer,
                                          range.offset);
            if (result != ReasonOther) {
                return fail(result == ReasonBuffer ? ReasonVertex : result);
            }
        }
        for (const auto& buffer : guest_buffers) {
            if (buffer.base_address != 0 && buffer.GetSize() > 0) {
                const auto it = std::ranges::find_if(merged, [&](const BufferRange& range) {
                    return buffer.base_address >= range.base_address &&
                           buffer.base_address < range.end_address;
                });
                ASSERT(it != merged.end());
                host_buffers.push_back(it->buffer->Handle());
                host_offsets.push_back(it->offset + buffer.base_address - it->base_address);
            } else {
                host_buffers.push_back(VK_NULL_HANDLE);
                host_offsets.push_back(0);
            }
            host_sizes.push_back(buffer.GetSize());
            host_strides.push_back(buffer.GetStride());
        }
    }

    // ---- The index buffer (Rasterizer::ObtainIndexBuffer).
    const VideoCore::Buffer* index_buffer = nullptr;
    u64 index_offset = 0;
    vk::IndexType index_type{};
    if (is_indexed) {
        const bool is_index16 = regs.index_buffer_type.index_type == AmdGpu::IndexType::Index16;
        index_type = is_index16 ? vk::IndexType::eUint16 : vk::IndexType::eUint32;
        const u32 index_size = is_index16 ? sizeof(u16) : sizeof(u32);
        const u32 first = indirect ? 0 : header.index_offset;
        const VAddr address = regs.index_base_address.Address<VAddr>() + first * index_size;
        const u32 result = fixed_read(address, regs.num_indices * index_size,
                                      vk::AccessFlagBits2::eIndexRead, index_buffer, index_offset);
        if (result != ReasonOther) {
            return fail(result == ReasonBuffer ? ReasonIndex : result);
        }
    }

    // ---- Indirect arguments and count.
    const VideoCore::Buffer* args_buffer = nullptr;
    u64 args_offset = 0;
    const VideoCore::Buffer* count_buffer = nullptr;
    u64 count_offset = 0;
    if (indirect) {
        if (is_indexed ? applied.indirect->stride != sizeof(VkDrawIndexedIndirectCommand)
                       : applied.indirect->stride != sizeof(VkDrawIndirectCommand)) {
            return fail(ReasonOther);
        }
        u32 result = fixed_read(args, args_size, vk::AccessFlagBits2::eIndirectCommandRead,
                                args_buffer, args_offset);
        if (result == ReasonOther && applied.indirect->count_address != 0) {
            result = fixed_read(applied.indirect->count_address, 4,
                                vk::AccessFlagBits2::eIndirectCommandRead, count_buffer,
                                count_offset);
        }
        if (result != ReasonOther) {
            return fail(result == ReasonBuffer ? ReasonArgs : result);
        }
    }

    // ---- Record (nothing below can fail).
    if (r.instance.IsVertexInputDynamicState()) {
        scheduler.Record([bindings, attributes](vk::CommandBuffer cmdbuf) {
            cmdbuf.setVertexInputEXT(bindings, attributes);
        });
    }
    if (!bindings.empty()) {
        const u32 num_buffers = static_cast<u32>(guest_buffers.size());
        scheduler.Record([dynamic = r.instance.IsVertexInputDynamicState(), num_buffers,
                          host_buffers, host_offsets, host_sizes,
                          host_strides](vk::CommandBuffer cmdbuf) {
            if (dynamic) {
                cmdbuf.bindVertexBuffers(0, num_buffers, host_buffers.data(), host_offsets.data());
            } else {
                cmdbuf.bindVertexBuffers2(0, num_buffers, host_buffers.data(), host_offsets.data(),
                                          host_sizes.data(), host_strides.data());
            }
        });
    }
    if (is_indexed) {
        scheduler.Record([buffer = index_buffer->Handle(), index_offset,
                          index_type](vk::CommandBuffer cmdbuf) {
            cmdbuf.bindIndexBuffer(buffer, index_offset, index_type);
        });
    }
    pipeline->BindResources(lane.set_writes, push_data);
    r.UpdateDynamicState(pipeline, is_indexed);
    if (indirect) {
        const vk::Buffer counts = count_buffer ? count_buffer->Handle() : vk::Buffer{};
        scheduler.Record([handle = pipeline->Handle(), is_indexed, args = args_buffer->Handle(),
                          args_offset, counts, count_offset,
                          max_count = applied.indirect->max_count,
                          stride = applied.indirect->stride](vk::CommandBuffer cmdbuf) {
            cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, handle);
            if (is_indexed) {
                if (counts) {
                    cmdbuf.drawIndexedIndirectCount(args, args_offset, counts, count_offset,
                                                    max_count, stride);
                } else {
                    cmdbuf.drawIndexedIndirect(args, args_offset, max_count, stride);
                }
            } else if (counts) {
                cmdbuf.drawIndirectCount(args, args_offset, counts, count_offset, max_count,
                                         stride);
            } else {
                cmdbuf.drawIndirect(args, args_offset, max_count, stride);
            }
        });
        // A chain may start here (as Rasterizer::StartIndirectChain).
        if (!count_buffer) {
            auto& chain = lane.chain;
            chain.words.clear();
            for (u32 i = 0; i < Shader::Info::num_ud_snapshots; ++i) {
                const auto& snapshot = Shader::Info::ud_snapshots[i];
                chain.words.push_back(snapshot.pgm_base);
                chain.words.push_back(snapshot.user_data.size());
                chain.words.push_back(snapshot.flat.size());
                chain.words.insert(chain.words.end(), snapshot.user_data.begin(),
                                   snapshot.user_data.end());
                chain.words.insert(chain.words.end(), snapshot.flat.begin(), snapshot.flat.end());
            }
            chain.valid = true;
            chain.pipeline = pipeline;
            chain.is_indexed = is_indexed;
            chain.stride = applied.indirect->stride;
            chain.args_end = args + args_size;
            chain.serial = scheduler.RecordSerial();
        }
    } else {
        const auto& vs_info = pipeline->GetStage(Shader::SwStage::Vertex);
        const auto [vertex_offset, instance_offset] =
            GetDrawOffsets(regs, vs_info, pipeline->GetFetchShader());
        scheduler.Record([handle = pipeline->Handle(), is_indexed, count = regs.num_indices,
                          instances = regs.num_instances.NumInstances(), vertex_offset,
                          instance_offset](vk::CommandBuffer cmdbuf) {
            cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, handle);
            if (is_indexed) {
                cmdbuf.drawIndexed(count, instances, 0, s32(vertex_offset), instance_offset);
            } else {
                cmdbuf.draw(count, instances, vertex_offset, instance_offset);
            }
        });
    }
    return true;
}

void DrawLanes::Report() {
    const auto now = std::chrono::steady_clock::now();
    if (now - stats.last < std::chrono::seconds(5)) {
        return;
    }
    const double seconds = std::chrono::duration<double>(now - stats.last).count();
    std::string reasons;
    for (size_t i = 0; i < stats.reasons.size(); ++i) {
        if (stats.reasons[i]) {
            reasons += fmt::format(" {} {:.0f}/s", i < std::size(ReasonNames) ? ReasonNames[i] : "?",
                                   stats.reasons[i] / seconds);
        }
    }
    LOG_INFO(Render_Vulkan,
             "draw lanes: {:.0f} runs/s, {:.0f} draws/s ({:.0f} per run), {:.0f} chunks/s, "
             "{:.0f} declined/s, {:.0f} stopped/s:{}",
             stats.runs / seconds, stats.draws / seconds,
             stats.runs ? double(stats.draws) / stats.runs : 0.0, stats.chunks / seconds,
             stats.declined / seconds, stats.stopped / seconds, reasons);
    // TSC at ~the core clock: cycles per microsecond from the elapsed time.
    static u64 last_tsc = __rdtsc();
    const u64 tsc = __rdtsc();
    const double per_ms = (tsc - last_tsc) / (seconds * 1e3);
    last_tsc = tsc;
    std::string per_lane;
    for (size_t i = 0; i < std::min<size_t>(num_lanes, stats.lane_chunks.size()); ++i) {
        per_lane += fmt::format(" {:.0f}", stats.lane_chunks[i] / seconds);
    }
    LOG_INFO(Render_Vulkan,
             "draw lanes time (ms/s): stage B's own lane {:.1f}, waiting {:.1f}, stitching {:.1f}; "
             "all lanes: copying registers {:.1f}, chunks {:.1f} ({:.2f} us per draw); chunks "
             "per lane/s:{}",
             stats.own_cycles / per_ms / seconds, stats.wait_cycles / per_ms / seconds,
             stats.stitch_cycles / per_ms / seconds, stats.copy_cycles / per_ms / seconds,
             stats.draw_cycles / per_ms / seconds,
             stats.draws ? stats.draw_cycles / per_ms * 1e3 / stats.draws : 0.0, per_lane);
    const auto last = now;
    if (inline_draws || inline_misses) {
        std::string misses;
        for (size_t i = 0; i < inline_reasons.size(); ++i) {
            if (inline_reasons[i]) {
                misses += fmt::format(" {} {:.0f}/s",
                                      i < std::size(ReasonNames) ? ReasonNames[i] : "?",
                                      inline_reasons[i] / seconds);
            }
        }
        LOG_INFO(Render_Vulkan, "lean draws on stage B: {:.0f}/s ({:.0f}/s chained), {:.0f}/s took "
                                "the full path:{}",
                 inline_draws / seconds, inline_lane->chained / seconds, inline_misses / seconds,
                 misses);
        inline_lane->chained = 0;
        inline_draws = inline_misses = 0;
        inline_reasons.fill(0);
    }
    stats = {};
    stats.last = last;
}

} // namespace Vulkan
