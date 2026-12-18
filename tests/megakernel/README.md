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

The build assembles a megakernel package next to the test executable, in `megakernel_test_packages/megakernel_test_lib`: `manifest.json` (the inputs and outputs of the megakernel) and `libmegakernel.so` (the runtime). The test adds `weights.bin` to a copy of the package, compiles the copy into `megakernel_test_packages/megakernel_test_lib/megakernel_test_lib.blob` with `ov_megakernel_compiler` (`tools/megakernel`), deletes the copy and loads the blob with `ov::Core::import_model`. The blob holds one MegaKernel op that carries the library and the weights; the GPU plugin loads the library from memory (`memfd_create` and `dlopen`) and keeps the weights on the GPU.

The test needs an Intel OpenCL GPU with USM support. It compares the imported megakernel against an Add/Relu graph on the same GPU and checks that the test runtime executed with the package weights and that the model has the inputs and outputs of the manifest.

The Ubuntu 24.04 GitHub Actions workflow builds this configuration separately and runs the integration test on an Intel GPU runner when GPU tests are affected.