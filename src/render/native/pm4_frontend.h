#pragma once

#include "common/types.h"

// The native renderer's frontend (N1 in the analysis notes, ESCOPO_ATUAL.md): it reads every
// submission's PM4 command buffers itself, when the game submits them, with a register file of
// its own, and turns them into the list of things the GPU has to do (draws, dispatches,
// synchronization, flips). It is the entry of the native renderer: the GPU layer's command
// processor (stages A and B of the shadPS4 layer) leaves the path once the native renderer runs
// the frame.
//
// For now it runs in shadow (SOTC_NATIVE=shadow), next to the layer, which keeps showing the
// game: at each draw and dispatch the layer executes, the registers the frontend computed for
// it are compared with the layer's (src/gpu/gpu.h: RegisterFile, ReadComputeRegister), and the
// differences are reported in the log every 5 s ("native frontend:" lines).
//
// The GPU layer's conventions are kept so that the comparison holds: SET_SH_REG to COMPUTE_*
// (0x200 on) goes to the running queue's compute registers, CLEAR_STATE loads the layer's
// defaults, draw packets leave their values where the layer keeps them (GetDrawRegisterIndices).

namespace render::native {

// Installs the frontend when SOTC_NATIVE is set (before the game starts).
void InstallFrontend();

} // namespace render::native
