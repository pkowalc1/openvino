// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "iMegakernelRuntime.h"

namespace mk {
class TestRuntime : public IMegakernelRuntime {
public:
    ~TestRuntime() override;
    TErrorcode Init(const void* weights, size_t weightsSize, const IPlatformParams* platform) override;
    TErrorcode Execute(void** inputs, size_t numInputs, void** outputs, size_t numOutputs) override;
    TErrorcode Destroy() override;

private:
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
    cl_command_queue queue = nullptr;
    clSetKernelArgMemPointerINTEL_fn set_pointer = nullptr;
    const void* threshold = nullptr;
};
}