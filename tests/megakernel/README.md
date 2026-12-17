# GPU megakernel integration test

Configure a separate OpenVINO build with the test backend and Google Test enabled:

```sh
cmake -S . -B build-megakernel-test \
  -DENABLE_INTEL_GPU=ON -DGPU_RT_TYPE=OCL -DENABLE_TESTS=ON \
  -DOUTPUT_ROOT="$PWD/build-megakernel-test/output" \
  -DENABLE_GPU_MEGAKERNEL=ON
cmake --build build-megakernel-test --target ov_megakernel_integration_test --parallel
ctest --test-dir build-megakernel-test -R '^ov_megakernel_integration_test$' --output-on-failure
```

The build assembles a megakernel package next to the test executable, in `megakernel_test_packages/megakernel_test_lib`: `manifest.json` (which graph ports become the inputs and outputs of the fused op), `libmegakernel.so` (the runtime) and `weights.bin` (written by the test). The GPU plugin reads the package named by `OV_MEGAKERNEL_PACKAGE`, fuses the described subgraph into one MegaKernel op, loads the library with `dlopen` and uploads the weights to the GPU.

The test needs an Intel OpenCL GPU with USM support. It compares a fused Add/Relu against the same GPU graph with megakernel disabled and checks that the test runtime executed with the package weights.

The Ubuntu 24.04 GitHub Actions workflow builds this configuration separately and runs the integration test on an Intel GPU runner when GPU tests are affected.