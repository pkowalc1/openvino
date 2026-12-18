// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "openvino/openvino.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/runtime/properties.hpp"

namespace {
// What the test runtime computes with a zero threshold.
std::shared_ptr<ov::Model> make_reference_model() {
    auto left = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 1, 32});
    auto right = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 1, 32});
    auto add = std::make_shared<ov::op::v1::Add>(left, right);
    auto relu = std::make_shared<ov::op::v0::Relu>(add);
    return std::make_shared<ov::Model>(ov::OutputVector{relu}, ov::ParameterVector{left, right});
}

// Compiles the test package with ov_megakernel_compiler and imports the blob.
// The test runtime clamps the sum from below with the single f32 stored in weights.bin.
ov::CompiledModel compile_package(ov::Core& core, float threshold) {
    const std::filesystem::path package_dir(MEGAKERNEL_TEST_PACKAGE_DIR);
    const auto test_packages_dir = package_dir.parent_path();
    const auto package = test_packages_dir / (package_dir.filename().string() + "_copy");
    const auto blob_path = package_dir / (package_dir.filename().string() + ".blob");
    std::filesystem::remove_all(package);
    std::filesystem::copy(MEGAKERNEL_TEST_PACKAGE_DIR, package);
    {
        std::ofstream weights(package / "weights.bin", std::ios::binary);
        weights.write(reinterpret_cast<const char*>(&threshold), sizeof(threshold));
    }
    const std::string command = std::string(MEGAKERNEL_COMPILER) + " \"" + package.string() + "\" \"" +
                                blob_path.string() + "\"";
    const int status = std::system(command.c_str());
    // The blob must not need the package it was compiled from.
    std::filesystem::remove_all(package);
    OPENVINO_ASSERT(status == 0, command, " failed");
    std::ifstream blob(blob_path, std::ios::binary);
    return core.import_model(blob, "GPU");
}

std::vector<float> infer(ov::CompiledModel& model, int iteration) {
    auto request = model.create_infer_request();
    auto left = request.get_input_tensor(0);
    auto right = request.get_input_tensor(1);
    for (size_t index = 0; index < left.get_size(); ++index) {
        left.data<float>()[index] = static_cast<float>(static_cast<int>(index) - 16 + iteration);
        right.data<float>()[index] = static_cast<float>(static_cast<int>(index % 5) - 2);
    }
    request.infer();
    auto output = request.get_output_tensor();
    return {output.data<float>(), output.data<float>() + output.get_size()};
}
}

TEST(MegaKernelIntegration, MatchesUnfusedGpuAndRunsBackend) {
    ov::Core core;
    auto baseline = core.compile_model(make_reference_model(), "GPU", ov::hint::inference_precision(ov::element::f32));
    auto fused = compile_package(core, 0.0f);
    for (int iteration = 0; iteration < 3; ++iteration) {
        auto expected = infer(baseline, iteration);
        auto actual = infer(fused, iteration);
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t index = 0; index < actual.size(); ++index) {
            EXPECT_FLOAT_EQ(actual[index], expected[index]) << "index " << index;
            const auto sum = static_cast<int>(index) - 16 + iteration + static_cast<int>(index % 5) - 2;
            EXPECT_FLOAT_EQ(actual[index], std::max(0.0f, static_cast<float>(sum)));
        }
    }
}

TEST(MegaKernelIntegration, UsesPackageWeights) {
    ov::Core core;
    auto fused = compile_package(core, 3.0f);
    const auto actual = infer(fused, 0);
    ASSERT_EQ(actual.size(), 32u);
    for (size_t index = 0; index < actual.size(); ++index) {
        const auto sum = static_cast<int>(index) - 16 + static_cast<int>(index % 5) - 2;
        EXPECT_FLOAT_EQ(actual[index], std::max(3.0f, static_cast<float>(sum))) << "index " << index;
    }
}

TEST(MegaKernelIntegration, HasManifestInputsAndOutputs) {
    ov::Core core;
    auto model = compile_package(core, 0.0f);
    ASSERT_EQ(model.inputs().size(), 2u);
    ASSERT_EQ(model.outputs().size(), 1u);
    EXPECT_EQ(model.input(0).get_any_name(), "test_megakernel_add:0");
    EXPECT_EQ(model.input(1).get_any_name(), "test_megakernel_add:1");
    EXPECT_EQ(model.output().get_any_name(), "test_megakernel_relu:0");
    for (const auto& port : {model.input(0), model.input(1), model.output()}) {
        EXPECT_EQ(port.get_element_type(), ov::element::f32);
        EXPECT_EQ(port.get_shape(), (ov::Shape{1, 1, 1, 32}));
    }
}