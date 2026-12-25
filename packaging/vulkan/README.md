# Building llama.cpp b13489 with the Vulkan patches

`build.sh` builds llama-server, llama-bench, llama-perplexity and test-backend-ops in a pinned Ubuntu 22.04 container (rootless podman, no GPU needed). The binaries run on the host with the host's Vulkan driver. This is a development build, not the release archive of the [architecture](../../docs/architecture.md#1-release-archive).

```bash
packaging/vulkan/build.sh --out out/stock --jobs 24
packaging/vulkan/build.sh --out out/prototype --patches patches/vulkan --jobs 24
GGML_VK_Q4K_WIDE16=1 out/prototype/llama-server \
  -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --spec-type draft-dflash --spec-draft-n-max 11 --ctx-size 16384 --parallel 1 --jinja \
  --host 127.0.0.1 --port 18080
```

`--patches` takes one directory and applies its `*.patch` files in name order. The first build took 2 minutes on Gorgon Halo with 24 jobs, one with changed patches 10 to 40 seconds. Keep `--work` between builds. `build-info.txt` in the output records source, patches, image and file hashes.

**Pinned:** base image by digest, Ubuntu packages by archive snapshot, compiler by version, Vulkan headers by hash, llama.cpp by commit. There is no `glslc`: b13489 links Shaderc and compiles its shaders when it runs. Its own CMake files pin those sources by hash, so the first build needs the network.

**Checked:** without patches, the build has the speed of the official b13489 release build within 0.7%, the same shader and Vulkan extension names, and reports the same device features ([results](../../results/2026-12-25-vulkan-prototype/README.md#setup)). The files are not bit-identical to the official ones.

**Differences from llama.cpp's release job:** tests are built, Ninja replaces Make, CMake comes from Ubuntu, and the web page and llama-connect are left out because both download prebuilt files.
