// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <CL/cl.h>
#include <CL/cl_ext.h>

#include <cstddef>

// Simplified runtime interface for MEGAKERNEL POC.
namespace mk {

// Simple error codes.
using TErrorcode = int;

// Platform-specific parameters for the runtime(e.g., OpenCL context, device,
// etc.).
class IPlatformParams {};

// [NOTE]: Temporary here. It should be a part of the platform-specific implementation.
struct OCLPlatformParams : IPlatformParams {
  cl_device_id deviceId = nullptr;
  cl_context context = nullptr;
  cl_command_queue stream = nullptr;
};

// Interface for a MegaKernel runtime.
class IMegakernelRuntime {
 public:
  // Initialize the runtime with the package weights and platform-specific
  // parameters. This is where e.g. megakernel compilation and memory allocation
  // would happen. `weights` is the package's weights.bin uploaded to one USM
  // allocation that stays alive until the runtime is destroyed.
  virtual TErrorcode Init(const void* weights, size_t weightsSize,
                          const IPlatformParams* platform) = 0;

  // Execute(run inference) the runtime. `inputs`/`outputs` are USM pointers
  // ordered as in the package manifest.
  virtual TErrorcode Execute(void** inputs, size_t numInputs,
                             void** outputs, size_t numOutputs) = 0;

  // Destroy the runtime and release any allocated resources.
  virtual TErrorcode Destroy() = 0;

  virtual ~IMegakernelRuntime() = default;
};

}  // namespace mk

extern "C" mk::IMegakernelRuntime* CreateMegaKernelPOCRuntime();
extern "C" void DestroyMegaKernelPOCRuntime(mk::IMegakernelRuntime* runtime);