# Architecture

Status: plan of 2026-12-24, updated on 2026-12-25. A Vulkan prototype, its build script, benchmark scripts and a correctness harness exist. There is no release. The order of work is in the [roadmap](roadmap.md).

- llama.cpp stays the engine. This project adds as little as possible to it.
- Whatever is not covered, or not certain, runs through stock code and says so in the log.
- One person must be able to maintain it.

## Components

| Component | Purpose | When |
| --- | --- | --- |
| `results/` | Prompts, runner and raw results per session | now |
| `bench/` | Now: runners for `llama-server` and `test-backend-ops`, with tables and intervals. Planned: a runner for any OpenAI-compatible server | now, M1 |
| `profiles/` | Tested settings per backend and build | M1 |
| `patches/vulkan/`, `patches/hip/` | Two short patch series on one pinned llama.cpp tag | Vulkan now, as a prototype on b13489; HIP now as an experimental series of eight patches and a separate one of two, a tested one with H1 |
| `patches/server/` | Experiments with several slots, off by default | now, outside the [boundary](#boundary-to-llamacpp-and-ggml) below and not planned for a release |
| `reference/` | Now: the correctness harness for Vulkan, with a CPU reference for one matrix product. Planned: unpacking, and test vectors for both backends | now, V1 |
| `packaging/` | Now: a pinned development build for Vulkan. Planned: archive, manifest, self-test, later a container | now, V1 |

## Boundary to llama.cpp and ggml

llama.cpp keeps the model loader, graphs, drafting, KV cache, slots, sampling, HTTP server, vision and tool calls. A patch may touch one ggml backend: its matrix kernels, the choice between them, and a private copy of the weights in GPU memory. The one planned addition outside this boundary is the [supervision](#supervision) of the HIP build. The [server patches](../patches/server/README.md) change drafting, the drafter's KV cache and how a batch is split between slots, so they are outside too: they are experiments, not a part of either series.

**Two kinds of change.** A better tile size or choice of path works on ordinary `Q4_K` and needs no special checks beyond llama.cpp's own. The Vulkan prototype's shader is between the two: it uses uniform blocks for speed, but tests every block while it runs, has a full path for the others and keeps no copy of the weights. So the first and third point below do not apply to it. A specialised kernel that relies on this model's uniform blocks needs these:

- It accepts a tensor only after checking *every* block of it: equal scale and minimum codes in all eight sub-blocks, and type, shape, strides, alignment, GPU and operation. One bad block rejects the whole tensor, because a kernel cannot switch layout in the middle of a matrix.
- The original tensor stays available to everything else that reads it: other kernels, views, copies and reading back.
- A packed copy belongs to its allocation. It is dropped when the tensor is written, reused or freed. If there is no memory for it, the stock path runs.
- All checks happen before the work is submitted. After a GPU error the request fails and is not silently retried.
- If something the kernel depends on cannot be seen at the backend boundary, such as the number of slots, the kernel is off for that configuration.

An environment variable turns the new code on in a prototype and off in a release, so one binary can compare both. Counters report how often each path ran.

**Weights.** Input is Meta's GGUF, unchanged.

**Sharing between backends.** The layout description, CPU reference, test vectors, correctness list and benchmark are shared. Kernel code is not: no single source serves both well, and the tuning differs. llama.cpp also has an experimental AMD backend, [`ggml-hrx`](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-hrx), which Lemonade ships as `llamacpp-hrx`. It is not a track.

## Delivery

### 1. Release archive

A complete Linux `llama-server` build, tied to one llama.cpp tag, one archive per backend, for example `<name>-v0.1.0-b13709-vulkan-linux-x64.tar.gz`.

- **Plain `llama-server`:** start the binary. llama-swap and other launchers work the same way.
- **Lemonade:** `llamacpp.vulkan_bin` and `llamacpp.rocm_bin` accept an absolute folder [[47]](references.md#r47). This affects every model on that backend. **Untested:**

  Verify the checksum and attestation first, unpack, note the current value of the setting, then:

  ```bash
  lemonade config set llamacpp.vulkan_bin=/opt/glimmer-vulkan
  ```

  To go back, set the value you noted. That is `builtin` only if it was `builtin` before. The folder must be readable by the service; the packaged one cannot see `/home`.

Lemonade updates do not update this build and may pass options that an older build does not know.

We will not ship a lone `libggml-hip.so` or `libggml-vulkan.so`. The loader compares one version number, which stayed at 3 while structures changed ([418f905a](https://github.com/ggml-org/llama.cpp/commit/418f905a4efe910d2a75636bbe65d48eca38790a), [ea722948](https://github.com/ggml-org/llama.cpp/commit/ea722948146befb23c9529c1ec7f59fb2f34911f)). A mismatched library can load and then misbehave.

### 2. Container image, 3. Lemonade backend

The container holds the same files, pinned by digest. It follows the archive, and is the form Lemonade uses for contributed builds.

Lemonade accepts contributed "guest" backends after an approved proposal with a hardware test plan and a maintenance plan; most must be sandboxed [[50]](references.md#r50). The model is the `halobox` backend [[51]](references.md#r51). A person writes the proposal [[52]](references.md#r52).

## HIP build

A plan from published files and documentation. Nothing has been built yet.

| Decision | Reason |
| --- | --- |
| Compile only llama.cpp, for `gfx1151` only; take ROCm from AMD | ROCm from source brings nothing unless its runtime needs a patch. A comparable public build took 23 minutes on a GitHub runner [[43]](references.md#r43) |
| ROCm 10.2.0 from AMD's signed apt repository, exact versions and hashes pinned | It has separate `gfx1151` packages: 475 MiB for 16 packages, 3.8 GiB installed [[40]](references.md#r40), against 8.81 GiB (9,020 MiB) compressed for AMD's image for all GPUs [[41]](references.md#r41). AMD's matrix lists the Ryzen AI Max+ 395 and the PRO 495 [[42]](references.md#r42) |
| Builder: plain `ubuntu:22.04`, pinned by digest | Its older glibc lets one build run on Ubuntu 24.04 and Fedora 45 (expected, to be tested) |
| ROCm libraries beside `llama-server`, in AMD's own folder layout | No ROCm install for the user, and one tested version. The libraries find each other and their kernel files by relative paths |
| Set `RPATH`, not `RUNPATH`, on our files | On its stable ROCm channel Lemonade puts its own ROCm folders first in `LD_LIBRARY_PATH` [[48]](references.md#r48), which beats `RUNPATH`. AMD's HIP library uses `RPATH`. The self-test prints which libraries were loaded |
| Keep `libamd_comgr`, 161 MiB unpacked | The HIP runtime lists it as a required library, even with kernels compiled in advance |
| Keep hipBLAS, rocBLAS and their `gfx1151` data, including the `.kpack` files and hipBLASLt's kernel files | llama.cpp uses BLAS as its fallback for some operations and requires it at build time ([`CMakeLists.txt`](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-hip/CMakeLists.txt#L47-L48)). Lemonade uses one ROCm build for all models, so a build without it could break others. An operation known to use BLAS is tested directly and through Lemonade. Leaving BLAS out is a [later experiment](roadmap.md#later-experiments) |

**Licences.** The archive carries the notices of all ROCm parts. Two bundled libraries, libelf (from elfutils, LGPL-3.0+ or GPL-2.0+) and libnuma ([LGPL-2.1](https://github.com/numactl/numactl/blob/3bc85e37d5a30da6790cb7e8bb488bb8f679170f/libnuma.c#L1-L16)), need more. AMD [changes them](https://github.com/ROCm/TheRock/blob/dbdf1fa4dfab0db7cf5515e63b94c45fc5baf9d9/third-party/sysdeps/linux/elfutils/patch_source.sh) before building. We publish their corresponding source next to the binaries: the exact upstream source, AMD's changes and the build scripts. They stay separate shared files that a user can replace. Terms are checked file by file before a release.

**The queue stall.** An open report says that `gfx1151` compute queues can stop with work pending: no log entry, the GPU shows 100% busy, and the host waits forever [[44]](references.md#r44). Its reproducer runs 4-bit WMMA matrix products with short pauses and stalls about every 10 seconds. A second report shows the same symptom while reading a 128K prompt [[45]](references.md#r45). AMD had not answered the first by 2026-12-24, and no ROCm version is known to be free of it. The report also says that remapping a mostly healthy queue left it stopped in 2 of about 900 attempts, and that killing a stalled process can wedge the GPU.

### Supervision

**To be decided before H2 starts:** which component watches for lost progress, and what it may do. A kernel that hangs cannot report its own failure, and a blocked `llama-server` may not be able to answer. The candidates are a small process beside the server, a supported hook in llama.cpp, or Lemonade.

Fixed already: it may detect, log, report the server as unhealthy and fail the affected request. It may **not** remap queues or force a kill on its own.

### Soak test and injected stall

Two separate tests, both on real hardware and on the release file:

- **Soak:** eight hours of short generations with random pauses of 0 to 100 ms, and prompts of 100K tokens and more. Pass: zero real stalls, hangs, wrong answers or lost requests.
- **Injected loss of progress:** a test hook holds up the work. Pass: detection within a time fixed beforehand, a clear failure of the request, and a healthy service afterwards.

The report's reproducer is in an AGPL project. We write our own test.

## Testing without the hardware

GitHub's hosted runners have no AMD GPU. They can check that patches apply and compile, that packing and unpacking match ggml's own decoding, that tile indexing matches a plain matrix product, that unsuitable tensors are refused, register use and spills of the HIP kernels, archive contents, licences, links, and private details in the diff.

They cannot show that a kernel is correct on the GPU, or fast, or how the user's Vulkan driver compiles a shader. No release rests on them alone. No personal machine is attached as a runner for pull requests from others.

## Release gate

Everything below passes on real hardware, on the exact file that users download, for both backends. This also holds if that file is an unchanged upstream build. Strix Halo and Gorgon Halo are claimed separately; one that was not tested is marked "untested".

1. The hardware-free checks.
2. The [correctness list](design/muse-glimmer-1.5-gfx1151.md#8-numerics-and-correctness).
3. A gain of 10% over the control, without a regression, by the [roadmap's rules](roadmap.md#how-speed-is-judged). The report also gives the speed against b13489.
4. The same request through Lemonade and through plain `llama-server`, with executable, version, libraries and options verified; and a second model that runs through stock code.
5. 15 minutes under load without errors, with clocks and package power recorded. For HIP, also the BLAS fallback, the soak test and the injected stall above.

A release contains the archive (or a link to the upstream file with its digest), `SHA256SUMS`, [build provenance](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/use-artifact-attestations), a manifest with all versions and patch hashes, licences, and the test record as JSON. A self-test lets users check their GPU, libraries, a few products against the CPU, and the speed with the new code on and off. Its report holds no host name, user name or path.

## Out of scope for the first releases

- Windows, several GPUs, and GPUs other than `gfx1151`
- Promises about other models; they must keep working through stock code
- New weight files or GGUF types
- Draft trees, a new KV cache, sampling on the GPU
- Fast paths for vision or several requests at once; both must work through stock code
- Changes to firmware, BIOS, boot parameters or the chat template
- LM Studio and Ollama, whose documentation and code show no setting for a custom `llama-server` [[54]](references.md#r54) [[55]](references.md#r55); vLLM and SGLang, which are separate engines
