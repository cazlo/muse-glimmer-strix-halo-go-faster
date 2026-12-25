# Architecture

Status: plan, 2026-12-24. Only the documents exist. Two tracks are planned, Vulkan first and then HIP ([roadmap](roadmap.md)). Parts marked *with code* are needed only once a track ships its own code and not just settings for an upstream build.

## Principles

- llama.cpp stays the engine. This project adds as little as possible to it.
- Users need no converted weights, no boot parameters and no launcher.
- Anything that is not covered or not sure falls back to stock code and says so in the log.
- One person must be able to maintain it.

## Components

| Component | Purpose | When |
| --- | --- | --- |
| `bench/` | Fixed public prompts, a runner for any OpenAI-compatible server, result format, comparison report | M1 |
| `results/` | Raw results as JSON, one file per run | M1 |
| `profiles/` | Tested settings per backend and build, for `llama-server` and Lemonade | M1 |
| `patches/` | A short patch series on one pinned llama.cpp tag | *with code* |
| `reference/` | CPU code for unpacking and one matrix product, used by tests | *with code* |
| `packaging/` | Release archive, manifest, self-test, container image | *with code* |

## Boundary to llama.cpp and ggml

llama.cpp keeps the model loader, graphs, drafting, KV cache, slots, sampling, HTTP server, vision and tool calls. A patch may touch one ggml backend only: its matrix kernels, the choice between them, and the private layout of weights in GPU memory.

A fast path runs only if all of these hold, and is checked before the work is submitted:

- the GPU is one the code was tested on, at first only `gfx1151`;
- type, shape, row count, strides and alignment are supported;
- the tensor holds model weights that do not change, and every block passed the check for equal scales and offsets.

Otherwise the stock path runs. An environment variable switches the new code off, so one binary can compare both. The log reports how often each path ran. After a GPU error the request fails; it is not retried silently.

**Weights.** Input is Meta's GGUF, unchanged. If a kernel needs another order, the backend rearranges the weights while loading. The llama.cpp loader reads GGUF only; reading Meta's INT4 safetensors would be a project of its own.

**Two backends.** Each track has its own patch series, against the same llama.cpp tag, and either can be released without the other.

- *Vulkan* needs no ROCm install, and upstream is working on this very problem [[13]](references.md#r13). Improvements there also reach other models and other RDNA 3 chips.
- *HIP* gives direct control over instructions and local memory. The fastest published results we found for this model on this chip use it [[17]](references.md#r17).

They share the benchmark, the CPU reference, the correctness list and the release gate. llama.cpp also has an experimental AMD backend, [`ggml-hrx`](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-hrx), which Lemonade ships as `llamacpp-hrx`. It is not a track, but M1 may show that it deserves a look.

## Delivery

In this order. Each step starts only when the one before works.

### 1. Release asset

A complete Linux `llama-server` build, tied to one llama.cpp tag, one archive per backend: for example `<name>-v0.1.0-b13709-vulkan-linux-x64.tar.gz`. If an upstream Vulkan build is already fast enough, the first Vulkan release is only a profile that names that build; Lemonade can be told to use a given llama.cpp tag [[42]](references.md#r42).

- **Lemonade.** `llamacpp.rocm_bin` and `llamacpp.vulkan_bin` accept a folder [[42]](references.md#r42). Lemonade v2026.52.0 documents this, so no change to it is needed:

  ```bash
  # untested
  lemonade config set llamacpp.vulkan_bin=/opt/<name>   # or llamacpp.rocm_bin for the HIP build
  ```

  Install under `/opt`: the packaged system service cannot see `/home`. The path applies to every model that uses that backend; the choice of backend is per model.
- **Plain `llama-server`.** The same binary, started directly. llama-swap and any other tool that launches `llama-server` work the same way.

**HIP build and packaging: to be decided**, see the [roadmap](roadmap.md#h2-hip-release). One constraint is known: on its stable ROCm channel, Lemonade puts its own ROCm folders before ours in the library path, so a HIP build may run on a ROCm version we did not test [[43]](references.md#r43).

A risk for both backends, to be tested before the first release:

- Lemonade updates do not update this build, and may pass options that an older build does not know.

**We will not ship only `libggml-hip.so`.** The loader compares one version number, which has stayed at 3 while structures changed: [418f905a](https://github.com/ggml-org/llama.cpp/commit/418f905a4efe910d2a75636bbe65d48eca38790a), [ea722948](https://github.com/ggml-org/llama.cpp/commit/ea722948146befb23c9529c1ec7f59fb2f34911f). A mismatched library can load and then misbehave.

### 2. Container image

The same files as an image, pinned by digest. It matters most for HIP, on systems where a ROCm install is unwelcome, and it is the form Lemonade uses for contributed builds. The base image is part of the open HIP decision.

### 3. Lemonade backend

Lemonade accepts backends maintained by contributors as "guest" backends. It asks for an approved proposal with a hardware test plan and a maintenance plan; builds that are not an industry standard must be sandboxed [[45]](references.md#r45). The model to follow is the `halobox` container backend, another llama.cpp build for this chip [[46]](references.md#r46). The proposal must be written by a person [[47]](references.md#r47).

General improvements go to llama.cpp instead. Each one merged there makes this project smaller, which is the intention.

## Testing without the hardware

GitHub's hosted runners have no AMD GPU. They can check:

| Check | Catches |
| --- | --- |
| Patches apply to the pinned tag; build for `gfx1151` succeeds | Drift, compile errors |
| CPU round trip: pack, unpack, compare with ggml's own decoding | Layout errors |
| CPU simulation of tile and lane indexing against a plain matrix product | Off-by-one and tail errors |
| Refusal tests: wrong type, shape, alignment, uneven block | Missing fallbacks |
| Register count and spills in the compiled kernels | Slow or spilling code |
| Archive contents, licences, library paths | Packaging errors |
| Links, and a search for private details in the diff | Hygiene |

They cannot show that a kernel is correct on the GPU, or fast. No release may rest on these checks alone. No personal machine is attached as a runner for pull requests from others.

## Release gate

A release is published only if all of this passes on real hardware. Strix Halo and Gorgon Halo are claimed separately; an untested one is marked "untested".

1. The checks above.
2. The [correctness list](design/muse-glimmer-1.5-gfx1151.md#8-numerics-and-correctness) of the design.
3. Speed: at least 10% faster than the best stock setting of the same llama.cpp tag, as a paired median, on the same backend, with the 95% interval above zero and no prompt group more than 5% slower.
4. The same request through Lemonade and through plain `llama-server`, with the executable, version and options verified in both.
5. 15 minutes under load without errors, with clocks and package power recorded.

Each release contains the archive, `SHA256SUMS`, build provenance ([GitHub artifact attestations](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/use-artifact-attestations)), a manifest (llama.cpp commit, patch hashes, driver or ROCm version), all licences, and the test record as JSON. Provenance shows where a file was built, not that it works.

A self-test in the archive lets users check GPU, kernel version, loaded libraries, a few products against the CPU, and speed with the new code on and off. Its report contains no host name, user name or path.

## Out of scope for the first release

- Several GPUs, Windows, and GPUs other than `gfx1151`; other RDNA 3 chips may follow on Vulkan
- Other models, as a promise; they must keep working through stock code
- New weight files or a new GGUF type
- Draft trees, a new KV cache, sampling on the GPU
- Fast paths for vision or for several requests at once; both must work through stock code
- Changes to firmware, BIOS, boot parameters or the chat template
- LM Studio and Ollama: neither documents a setting for a custom `llama-server` [[49]](references.md#r49) [[50]](references.md#r50). vLLM and SGLang are separate engines.
