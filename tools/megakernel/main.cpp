// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "intel_gpu/op/megakernel.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/openvino.hpp"
#include "rapidjson/document.h"
#include "rapidjson/istreamwrapper.h"

namespace {

namespace mk_op = ov::intel_gpu::op;

// An input or output of the megakernel; `node` and `port` only name its tensor.
struct Binding {
    std::string node;
    size_t port;
    ov::element::Type type;
    ov::Shape shape;
};

std::vector<Binding> read_bindings(const rapidjson::Document& manifest, const char* key) {
    OPENVINO_ASSERT(manifest.HasMember(key) && manifest[key].IsArray(), "manifest has no '", key, "' array");
    std::vector<Binding> bindings;
    for (const auto& item : manifest[key].GetArray()) {
        OPENVINO_ASSERT(item.IsObject() && item.HasMember("node") && item["node"].IsString() &&
                            item.HasMember("port") && item["port"].IsUint() && item.HasMember("type") &&
                            item["type"].IsString() && item.HasMember("shape") && item["shape"].IsArray(),
                        "malformed '",
                        key,
                        "' binding in manifest");
        ov::Shape shape;
        for (const auto& dim : item["shape"].GetArray()) {
            OPENVINO_ASSERT(dim.IsUint64(), "malformed '", key, "' shape in manifest");
            shape.push_back(dim.GetUint64());
        }
        bindings.push_back(
            {item["node"].GetString(), item["port"].GetUint(), ov::element::Type(item["type"].GetString()), shape});
    }
    return bindings;
}

std::string tensor_name(const Binding& binding) {
    return binding.node + ":" + std::to_string(binding.port);
}

// The GPU plugin converts every other type, so the megakernel would not get the buffers its manifest declares.
void check_type(const Binding& binding) {
    const auto& type = binding.type;
    OPENVINO_ASSERT(type == ov::element::f32 || type == ov::element::f16 || type == ov::element::i32 ||
                        type == ov::element::i8 || type == ov::element::u8,
                    "'",
                    tensor_name(binding),
                    "' has type ",
                    type,
                    ", the GPU plugin keeps only f32, f16, i32, i8 and u8 as they are");
}

// Parameters -> MegaKernel -> Results. The MegaKernel carries libmegakernel.so, its last input is weights.bin.
std::shared_ptr<ov::Model> make_model(const std::filesystem::path& package) {
    const auto manifest_path = package / "manifest.json";
    std::ifstream file(manifest_path);
    OPENVINO_ASSERT(file, "cannot open ", manifest_path);
    rapidjson::IStreamWrapper stream(file);
    rapidjson::Document manifest;
    manifest.ParseStream(stream);
    OPENVINO_ASSERT(!manifest.HasParseError() && manifest.IsObject(), "malformed ", manifest_path);
    const auto input_bindings = read_bindings(manifest, "inputs");
    const auto output_bindings = read_bindings(manifest, "outputs");

    ov::ParameterVector parameters;
    ov::OutputVector inputs;
    for (const auto& binding : input_bindings) {
        check_type(binding);
        auto parameter = std::make_shared<ov::op::v0::Parameter>(binding.type, binding.shape);
        parameter->set_friendly_name(tensor_name(binding));
        parameter->output(0).set_names({tensor_name(binding)});
        parameters.push_back(parameter);
        inputs.push_back(parameter);
    }
    inputs.push_back(std::make_shared<ov::op::v0::Constant>(ov::read_tensor_data(package / "weights.bin")));

    mk_op::MegaKernelAttrs attrs;
    const auto library = ov::read_tensor_data(package / "libmegakernel.so");
    attrs.params.assign(library.data<uint8_t>(), library.data<uint8_t>() + library.get_byte_size());
    for (const auto& binding : output_bindings) {
        check_type(binding);
        mk_op::MegaKernelOutput output{binding.type, {}};
        for (const auto dim : binding.shape) {
            output.shape.push_back(mk_op::MegaKernelDim::constant(static_cast<int64_t>(dim)));
        }
        attrs.outputs.push_back(std::move(output));
    }

    auto megakernel = std::make_shared<mk_op::MegaKernel>(inputs, attrs);
    megakernel->set_friendly_name("megakernel");
    ov::ResultVector results;
    for (size_t i = 0; i < output_bindings.size(); ++i) {
        megakernel->output(i).set_names({tensor_name(output_bindings[i])});
        results.push_back(std::make_shared<ov::op::v0::Result>(megakernel->output(i)));
    }
    return std::make_shared<ov::Model>(results, parameters, "megakernel");
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <package_dir> <output_blob>\n"
                  << "Compiles the megakernel package in <package_dir> (manifest.json, weights.bin, libmegakernel.so)\n"
                  << "for GPU and exports the self-contained compiled model to <output_blob>, to be loaded with\n"
                  << "ov::Core::import_model.\n";
        return 1;
    }
    try {
        const std::filesystem::path package = argv[1];
        ov::Core core;
        // Keep the manifest types: the default would run f32 inputs and outputs as f16.
        const auto precision = ov::hint::inference_precision(ov::element::dynamic);
        auto compiled = core.compile_model(make_model(package), "GPU", precision);

        std::ofstream blob(argv[2], std::ios::binary);
        OPENVINO_ASSERT(blob, "cannot open ", argv[2]);
        compiled.export_model(blob);
        blob.close();
        OPENVINO_ASSERT(blob, "cannot write ", argv[2]);
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
    return 0;
}
