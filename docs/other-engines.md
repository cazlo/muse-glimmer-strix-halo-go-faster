# Other projects' reported numbers

Several projects already run Muse Glimmer 1.5 30B with their own `gfx1151` kernels. If you want speed today, try them first. **These are their published numbers, not ours.** Prompts, weights, power limits and output lengths differ, so the rows cannot be ranked against each other or against our measurements.

| Project | Their tok/s, one user, with drafter (reported) | Hardware | Licence |
| --- | --- | --- | --- |
| [Muse Glimmer extension for Gufo](https://github.com/franzmoca/muse-glimmer-gufo-extension) | 78.8 code, 82.6 maths, 25.5 prose; 15.4 without drafter; reads prompts at 793 [[17]](references.md#r17) | Ryzen AI Max+ 395 | MIT |
| [libosmos](https://github.com/mrsirg97-rgb/libosmos) | 95.3 in a coding session, 60.8 in a 2K-prompt test; 14.6 without drafter; reads prompts at 662 [[22]](references.md#r22) | Ryzen AI Max+ 395 | MIT |
| [libstrix](https://github.com/asf0/libstrix) | 44.6; reads prompts at 912 [[23]](references.md#r23) | Strix Halo | GPL-3.0 |
| [Loom package](https://huggingface.co/loom-fun/Muse-Glimmer-1.5-30B-UD-Q4_K_XL-loom), installs through Lemonade | 44.0 short prompt, 42.2 at 32K; reads prompts at 578 to 616; no image input [[25]](references.md#r25) | Strix Halo at 85 W | Package MIT, runtime Apache-2.0 with LLVM exceptions |
| [hipEngine](https://github.com/shisa-ai/hipEngine) | 36.8; 14.0 without drafter [[26]](references.md#r26) | `gfx1151` | AGPL-3.0 |
| [muse-inference](https://github.com/meta-models/muse-inference) (Meta) | 31 to 55 when drafting 15 [[27]](references.md#r27) | Ryzen AI Max+ 395 | Apache-2.0 |

Lemonade also offers two llama.cpp forks tuned for this chip, `llamacpp:halobox` (ROCm) and `llamacpp:nathanw` (Vulkan) [[28]](references.md#r28) [[29]](references.md#r29); we found no published figures from them for this model. [glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) (MIT) is a llama.cpp patch with the same aim for NVIDIA cards [[21]](references.md#r21).
