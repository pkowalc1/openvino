// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel.hpp"

#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "../primitive_ocl_base.hpp"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/primitives/megakernel.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "megakernel_inst.h"
#include "megakernel_interface/iMegakernelRuntime.h"
#include "ocl/ocl_engine.hpp"
#include "ocl/ocl_event.hpp"
#include "ocl/ocl_stream.hpp"

namespace ov::intel_gpu::ocl {

using cldnn::ocl::ocl_engine;
using cldnn::ocl::ocl_event;
using cldnn::ocl::ocl_stream;

namespace {

struct LibraryCloser {
    void operator()(void* library) const {
        dlclose(library);
    }
};

void* usm_pointer(const cldnn::memory& mem) {
    OPENVINO_ASSERT(cldnn::memory_capabilities::is_usm_type(mem.get_allocation_type()), "[MegaKernel] requires USM allocations");
    return mem.buffer_ptr();
}

// ---------------------------------------------------------------------------
// MegaKernelFastImpl
// ---------------------------------------------------------------------------

class MegaKernelFastImpl : public cldnn::primitive_impl {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::MegaKernelFastImpl)

    MegaKernelFastImpl() = default;
    explicit MegaKernelFastImpl(const cldnn::program_node&, const RuntimeParams&) {}
    // Copy constructor: copy the primitive_impl base subobject so metadata such
    // as m_manager and the dynamic flag are preserved (required by the impl
    // caches in ImplementationsFactory). The OpenCL/runtime members below keep
    // their default null/zero initializers so device state is re-created lazily.
    MegaKernelFastImpl(const MegaKernelFastImpl& other) : cldnn::primitive_impl(other) {}

    [[nodiscard]] std::unique_ptr<cldnn::primitive_impl> clone() const override {
        OPENVINO_ASSERT(megakernelRuntime_ == nullptr,
                        "[GPU] MegaKernelFastImpl::clone() should not be called if megakernel runtime is initialized; use create_impl() instead.");
        return std::make_unique<MegaKernelFastImpl>(*this);
    }
    bool is_cpu() const override {
        return false;
    }
    void save(BinaryOutputBuffer&) const override {}
    void load(BinaryInputBuffer&) override {}
    void init_kernels(const cldnn::kernels_cache&, const cldnn::kernel_impl_params&) override {}
    void set_arguments(cldnn::primitive_inst&) override {}
    void set_arguments(cldnn::primitive_inst&, cldnn::kernel_arguments_data&) override {}
    std::vector<cldnn::BufferDescriptor> get_internal_buffer_descs(const cldnn::kernel_impl_params&) const override {
        return {};
    }

    void ensure_ready(cldnn::primitive_inst& instance) {
        std::lock_guard<std::mutex> g(mu_);
        if (megakernelRuntime_ != nullptr) {
            return;
        }

        const auto& package_bytes = instance.get_typed_desc<cldnn::megakernel>()->attrs.params;
        const std::string package(package_bytes.begin(), package_bytes.end());

        const std::string library_path = package + "/libmegakernel.so";
        std::unique_ptr<void, LibraryCloser> library(dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL));
        OPENVINO_ASSERT(library, "[MegaKernel] cannot load ", library_path, ": ", dlerror());
        const auto create = reinterpret_cast<decltype(&CreateMegaKernelPOCRuntime)>(dlsym(library.get(), "CreateMegaKernelPOCRuntime"));
        const auto destroy = reinterpret_cast<decltype(&DestroyMegaKernelPOCRuntime)>(dlsym(library.get(), "DestroyMegaKernelPOCRuntime"));
        OPENVINO_ASSERT(create && destroy, "[MegaKernel] ", library_path, " does not export the runtime factory");

        auto& eng = cldnn::downcast<cldnn::ocl::ocl_engine>(instance.get_network().get_engine());
        auto& stream = cldnn::downcast<cldnn::ocl::ocl_stream>(instance.get_network().get_stream());

        const std::string weights_path = package + "/weights.bin";
        std::ifstream file(weights_path, std::ios::binary | std::ios::ate);
        OPENVINO_ASSERT(file, "[MegaKernel] cannot open ", weights_path);
        const auto file_size = static_cast<std::streamoff>(file.tellg());
        OPENVINO_ASSERT(file_size > 0, "[MegaKernel] ", weights_path, " is empty");
        std::vector<char> bytes(static_cast<size_t>(file_size));
        file.seekg(0);
        OPENVINO_ASSERT(file.read(bytes.data(), file_size), "[MegaKernel] cannot read ", weights_path);
        const cldnn::layout weights_layout{ov::PartialShape{static_cast<int64_t>(bytes.size())}, cldnn::data_types::u8, cldnn::format::bfyx};
        auto weights = eng.allocate_memory(weights_layout, cldnn::allocation_type::usm_device, false);
        weights->copy_from(stream, bytes.data(), true);

        // Specific to OpenCL platform, but will have to be generalized to any plaform supported by megakernel runtime.
        mk::OCLPlatformParams platformParams{};
        platformParams.context = eng.get_cl_context().get();
        platformParams.deviceId = eng.get_cl_device().get();
        platformParams.stream = stream.get_cl_queue().get();

        mk::IMegakernelRuntime* runtime = create();
        OPENVINO_ASSERT(runtime != nullptr, "[MegaKernel] ", library_path, " failed to create the runtime");
        const mk::TErrorcode rc = runtime->Init(weights->buffer_ptr(), bytes.size(), &platformParams);
        if (rc != 0) {
            destroy(runtime);
            OPENVINO_THROW("[MegaKernel] runtime Init failed: ", rc);
        }

        library_ = std::move(library);
        weights_ = std::move(weights);
        destroyRuntime_ = destroy;
        megakernelRuntime_ = runtime;
    }

    cldnn::event::ptr execute(const std::vector<cldnn::event::ptr>& events, cldnn::primitive_inst& instance) override {
        ensure_ready(instance);

        auto& strm = instance.get_network().get_stream();
        auto& ocls = downcast<ocl_stream>(strm);
        cl_command_queue q = ocls.get_cl_queue().get();

        for (auto& e : events)
            strm.wait_for_events({e});  // inputs ready before we read them

        std::vector<void*> inputs;
        for (size_t i = 0; i < instance.inputs_memory_count(); ++i)
            inputs.push_back(usm_pointer(instance.input_memory(i)));
        std::vector<void*> outputs;
        for (size_t i = 0; i < instance.outputs_memory_count(); ++i)
            outputs.push_back(usm_pointer(instance.output_memory(i)));
        mk::TErrorcode rc = megakernelRuntime_->Execute(inputs.data(), inputs.size(), outputs.data(), outputs.size());
        OPENVINO_ASSERT(rc == 0, "[MegaKernel] runtime Execute failed: ", rc);

        cl_event marker;
        clEnqueueMarkerWithWaitList(q, 0, nullptr, &marker);
        return std::make_shared<ocl_event>(cl::Event(marker, false), 0ULL);
    }

    ~MegaKernelFastImpl() override {
        if (megakernelRuntime_)
            destroyRuntime_(megakernelRuntime_);
        megakernelRuntime_ = nullptr;
    }

private:
    std::mutex mu_;
    std::unique_ptr<void, LibraryCloser> library_;
    cldnn::memory::ptr weights_;
    decltype(&DestroyMegaKernelPOCRuntime) destroyRuntime_ = nullptr;
    mk::IMegakernelRuntime* megakernelRuntime_ = nullptr;
};

}  // namespace

// ---------------------------------------------------------------------------
// Factory
// ---------------------------------------------------------------------------
std::unique_ptr<cldnn::primitive_impl> MegaKernelImpl::create_impl(const cldnn::program_node& node, const RuntimeParams& params) const {
    OPENVINO_ASSERT(node.is_type<cldnn::megakernel>());
    return std::make_unique<MegaKernelFastImpl>(node, params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::megakernel)
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::MegaKernelFastImpl)