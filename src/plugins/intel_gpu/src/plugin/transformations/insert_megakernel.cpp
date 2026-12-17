// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "insert_megakernel.hpp"

#ifdef OV_GPU_MEGAKERNEL_IMPL_LINKED
#    include <cstdlib>
#    include <fstream>
#    include <string>
#    include <unordered_map>
#    include <vector>

#    include "intel_gpu/op/megakernel.hpp"
#    include "intel_gpu/runtime/debug_configuration.hpp"
#    include "openvino/core/model.hpp"
#    include "rapidjson/document.h"
#    include "rapidjson/istreamwrapper.h"
#endif

namespace ov::intel_gpu {

#ifdef OV_GPU_MEGAKERNEL_IMPL_LINKED
namespace {

// An input binding names the consuming input port, an output binding names the producing output port.
struct Binding {
    std::string node;
    size_t port;
    ov::element::Type type;
    ov::Shape shape;
};

std::vector<Binding> read_bindings(const rapidjson::Document& manifest, const char* key) {
    OPENVINO_ASSERT(manifest.HasMember(key) && manifest[key].IsArray(), "[MegaKernel] manifest has no '", key, "' array");
    std::vector<Binding> bindings;
    for (const auto& item : manifest[key].GetArray()) {
        OPENVINO_ASSERT(item.IsObject() && item.HasMember("node") && item["node"].IsString() && item.HasMember("port") && item["port"].IsUint() &&
                            item.HasMember("type") && item["type"].IsString() && item.HasMember("shape") && item["shape"].IsArray(),
                        "[MegaKernel] malformed '",
                        key,
                        "' binding in manifest");
        ov::Shape shape;
        for (const auto& dim : item["shape"].GetArray()) {
            OPENVINO_ASSERT(dim.IsUint64(), "[MegaKernel] malformed '", key, "' shape in manifest");
            shape.push_back(dim.GetUint64());
        }
        bindings.push_back({item["node"].GetString(), item["port"].GetUint(), ov::element::Type(item["type"].GetString()), shape});
    }
    return bindings;
}

void check_binding(const Binding& binding, const ov::Output<ov::Node>& value) {
    OPENVINO_ASSERT(value.get_element_type() == binding.type && value.get_partial_shape() == ov::PartialShape(binding.shape),
                    "[MegaKernel] '",
                    binding.node,
                    "' port ",
                    binding.port,
                    " is ",
                    value.get_element_type(),
                    value.get_partial_shape(),
                    ", the package expects ",
                    binding.type,
                    binding.shape);
}

}  // namespace
#endif

bool InsertMegaKernel::run_on_model(const std::shared_ptr<ov::Model>& m) {
#ifdef OV_GPU_MEGAKERNEL_IMPL_LINKED
    if (const char* off = std::getenv("OV_MEGAKERNEL_DISABLE"); off && off[0] == '1') {
        return false;
    }
    const char* package_env = std::getenv("OV_MEGAKERNEL_PACKAGE");
    if (!package_env || !package_env[0]) {
        return false;
    }
    const std::string package = package_env;

    const std::string manifest_path = package + "/manifest.json";
    std::ifstream file(manifest_path);
    OPENVINO_ASSERT(file, "[MegaKernel] cannot open ", manifest_path);
    rapidjson::IStreamWrapper stream(file);
    rapidjson::Document manifest;
    manifest.ParseStream(stream);
    OPENVINO_ASSERT(!manifest.HasParseError() && manifest.IsObject(), "[MegaKernel] malformed ", manifest_path);
    const auto inputs = read_bindings(manifest, "inputs");
    const auto outputs = read_bindings(manifest, "outputs");

    std::unordered_map<std::string, std::shared_ptr<ov::Node>> nodes;
    for (const auto& node : m->get_ops()) {
        nodes.emplace(node->get_friendly_name(), node);
    }
    for (const auto* bindings : {&inputs, &outputs}) {
        for (const auto& binding : *bindings) {
            if (!nodes.count(binding.node)) {
                GPU_DEBUG_LOG << "[MegaKernel] node '" << binding.node << "' not found, package " << package << " is not applied" << std::endl;
                return false;
            }
        }
    }

    ov::OutputVector fused_inputs;
    for (const auto& binding : inputs) {
        const auto& node = nodes.at(binding.node);
        OPENVINO_ASSERT(binding.port < node->get_input_size(), "[MegaKernel] '", binding.node, "' has no input ", binding.port);
        fused_inputs.push_back(node->input_value(binding.port));
        check_binding(binding, fused_inputs.back());
    }

    op::MegaKernelAttrs attrs;
    attrs.params.assign(package.begin(), package.end());
    ov::OutputVector replaced;
    for (const auto& binding : outputs) {
        const auto& node = nodes.at(binding.node);
        OPENVINO_ASSERT(binding.port < node->get_output_size(), "[MegaKernel] '", binding.node, "' has no output ", binding.port);
        replaced.push_back(node->output(binding.port));
        check_binding(binding, replaced.back());
        op::MegaKernelOutput output{binding.type, {}};
        for (const auto dim : binding.shape) {
            output.shape.push_back(op::MegaKernelDim::constant(static_cast<int64_t>(dim)));
        }
        attrs.outputs.push_back(std::move(output));
    }

    auto fused = std::make_shared<op::MegaKernel>(fused_inputs, attrs);
    fused->set_friendly_name(outputs.front().node);
    for (size_t i = 0; i < replaced.size(); ++i) {
        fused->output(i).set_names(replaced[i].get_names());
        replaced[i].replace(fused->output(i));
    }
    return true;
#else
    return false;
#endif
}

}  // namespace ov::intel_gpu
