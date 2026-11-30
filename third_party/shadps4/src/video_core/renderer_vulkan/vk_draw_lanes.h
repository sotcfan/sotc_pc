// SPDX-License-Identifier: GPL-2.0-or-later
// sotcport: draw lanes. Stage B of the two-stage draw pipeline (vk_draw_pipe.h) records every
// draw on one thread, and in the forest most of its time goes to binding the resources of draws
// that only read: ~91% of the ~4,700 draws a frame come in runs of 64 or more such draws that
// render to the same targets (2026-11-15). Stage B hands those runs to several threads instead:
//
//  - Stage B looks ahead in the ring for a run of draws whose shaders only read (buffers through
//    their address, images from the global image table, see IsLanePipeline) and that come
//    after a draw it recorded itself, still in that draw's render pass.
//  - The run is cut into chunks; the lane threads (stage B is one of them) take chunks in order,
//    each with its own copy of the registers, and record a chunk's draws into a stream of its
//    own (Scheduler::BeginLane) by a lean path that only reads the shared caches: anything that
//    path would have to change (a texture to upload, a buffer to make resident, a barrier, other
//    targets) stops the chunk there.
//  - Stage B appends the chunks' streams to its own in order (Scheduler::AppendLane), does what
//    the draws would have done to shared state (barrier tracking, LRU touches, LOD statistics),
//    and goes on from the first draw a chunk did not record, as usual.
//
// SOTC_DRAW_LANES=<threads> (with SOTC_DRAW_PIPE=1, SOTC_BATCH_SYNC=1, SOTC_BATCH_READS=1).

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <thread>
#include <unordered_map>
#include <vector>

#include "common/types.h"
#include "video_core/renderer_vulkan/vk_draw_pipe.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"

namespace Vulkan {

class DrawLanes {
public:
    /// `threads`: lane threads besides stage B.
    DrawLanes(Rasterizer& rasterizer, u32 threads);
    ~DrawLanes();

    /// Register blocks stage B wrote since the lanes last took a copy (see RunLane).
    Rasterizer::BlockSet& Dirty() noexcept {
        return dirty;
    }

    /// DrawPipe::BatchHandler (context: the Rasterizer).
    static u64 Batch(void* context, DrawPipe& pipe, u64 at, u64 available);

    /// What a draw's render pass depends on in the registers (see Rasterizer::PrepareRenderState
    /// and BeginRendering): with the same words and the same texture cache registry, the draw
    /// renders to the same images in the same state.
    static void TargetSignature(const AmdGpu::Regs& regs,
                                const std::array<AmdGpu::CbDbExtent, AmdGpu::NUM_COLOR_BUFFERS>& cb,
                                const AmdGpu::CbDbExtent& db, const GraphicsPipeline& pipeline,
                                std::vector<u32>& out);

    /// Whether the lanes may record draws of this pipeline at all (its shaders only read, and
    /// only through buffer addresses and the global image table).
    static bool IsLanePipeline(const GraphicsPipeline& pipeline);

    /// sotcport (SOTC_LEAN_DRAWS=1): stage B records a draw through the lean path itself, when
    /// it can (the same conditions as a lane's draw: read-only pipeline, the render pass the last
    /// fully bound draw left open, nothing to upload or transition): ~0.5 us instead of a full
    /// binding's ~1.6-2 us. False when stage B has to take the full path.
    bool TryInline(const GraphicsPipeline* pipeline, bool is_indexed, u32 index_offset,
                   const Rasterizer::IndirectDraw* indirect, bool regs_changed);
    [[nodiscard]] bool LeanDraws() const noexcept {
        return lean_draws;
    }

private:
    struct Chunk;
    struct Lane;
    struct Access {
        const VideoCore::Buffer* buffer;
        u64 offset;
        u64 size;
        vk::AccessFlags2 access;
    };

    u64 TryRun(DrawPipe& pipe, u64 at, u64 available);
    bool Classify(const u8* data);
    bool CanFork() const;
    u32 RunChunks(u32 count);
    void RunLane(Lane& lane);
    void WorkerLoop(std::stop_token stop, u32 index);
    /// A draw as the lean path takes it (from a packet on a lane, or stage B's own).
    struct LeanDraw {
        const GraphicsPipeline* pipeline;
        const Rasterizer::StageState* state;
        const Rasterizer::IndirectDraw* indirect; ///< null for a direct draw
        u32 index_offset;
        bool is_indexed;
        bool regs_changed; ///< since the packet before (the target check is kept otherwise)
    };
    bool DrawOne(Lane& lane, Chunk& chunk, const LeanDraw& draw);
    bool PipelineEligible(const GraphicsPipeline* pipeline);
    void Merge(Chunk& chunk);

    Rasterizer& rasterizer;
    u32 num_lanes;        ///< stage B and the threads
    bool lean_draws = false; ///< SOTC_LEAN_DRAWS: TryInline
    std::unique_ptr<Lane> inline_lane;   ///< TryInline's scratch
    std::unique_ptr<Chunk> inline_chunk; ///< TryInline's effects, merged after each draw
    u64 inline_draws = 0, inline_misses = 0; ///< statistics
    std::array<u64, 20> inline_reasons{};
    u32 min_run;          ///< SOTC_DRAW_LANES_MIN: fewer draws than this are left to stage B
    u32 chunk_size;       ///< SOTC_DRAW_LANES_CHUNK: draws a lane takes at a time
    u64 bytes_per_draw;   ///< stream buffer room per draw for the flattened user data
    std::vector<std::unique_ptr<Lane>> lanes;
    std::vector<std::unique_ptr<Chunk>> chunks;
    std::vector<std::jthread> threads;

    // The run being recorded (stage B writes it before starting the threads).
    struct RunPacket {
        u64 at;
        DrawPipe::PacketView view;
    };
    std::vector<RunPacket> run; ///< statically eligible packets found ahead, from `run_head`
    size_t run_head = 0;
    u64 scan_end = 0;           ///< ring position after the last packet looked at
    bool scan_broken = false;   ///< the packet at scan_end ends the run
    u64 no_fork_before = 0;     ///< after a chunk stopped at a draw: not again before it ran
    u32 backoff = 0;            ///< after runs that stopped early: packets to let pass, doubling
    u32 skip_packets = 0;       ///< packets still to let pass before trying again
    const RunPacket* job = nullptr;
    u32 job_count = 0;
    u32 job_chunks = 0;
    std::atomic<u32> next_chunk{0};
    std::atomic<u32> stop_chunk{0}; ///< the first chunk that stopped early (job_chunks: none)
    std::atomic<u32> generation{0}; ///< bumped to start the threads on a run
    std::atomic<u32> pending{0};    ///< threads still running the run
    // Stream buffer room for the run: lanes take pieces of it.
    u8* region_data = nullptr;
    u64 region_offset = 0;
    u64 region_size = 0;
    std::atomic<u64> region_used{0};

    std::unordered_map<const void*, bool> eligible; ///< IsLanePipeline, by pipeline
    /// Register blocks that may differ between stage B's registers and a lane's copy: written
    /// by stage B since the last run, or by any packet of the last run (each lane's copy stopped
    /// somewhere in it). All of them until the lanes have a first copy.
    Rasterizer::BlockSet dirty;
    bool lanes_synced = false;

    // Statistics (SOTC_DRAW_LANES_STATS=1).
    struct Stats {
        u64 runs = 0, draws = 0, stopped = 0, declined = 0, chunks = 0;
        std::array<u64, 20> reasons{};
        u64 own_cycles = 0, wait_cycles = 0, stitch_cycles = 0, copy_cycles = 0, draw_cycles = 0;
        std::array<u64, 8> lane_chunks{};
        std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
    } stats;
    bool report_stats = false;
    void Report();
};

} // namespace Vulkan
