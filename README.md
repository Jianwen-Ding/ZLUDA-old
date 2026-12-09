ZLUDA is a drop-in replacement for CUDA on non-NVIDIA GPUs. ZLUDA allows running unmodified CUDA applications using non-NVIDIA GPUs with near-native performance

<div align="center">

<!-- 80x28 104.75x28  62x28-->
[<img src="https://img.shields.io/badge/quick start-green?style=for-the-badge&logo=readthedocs&logoColor=white" width="267.5" height="56">](https://zluda.readthedocs.io) [<img src="https://img.shields.io/badge/Discord-%235865F2.svg?style=for-the-badge&logo=discord&logoColor=white" width="209.5" height="56">](https://discord.gg/sg6BNzXuc7) [<img src="https://img.shields.io/badge/news-red?style=for-the-badge&logo=book&logoColor=white" width="124" height="56">](https://vosen.github.io/ZLUDA/)

<div/>

## Benchmarks: Apple M2 Max (Asahi Linux)

Unmodified CUDA applications running on the Apple M2 Max GPU (38 cores) through this fork's AGX backend,
compared with the same machine's CPU (12 cores) and with Mesa's native OpenCL driver. Measured 2026-12-08,
3 runs per configuration on AC power; the table shows medians.

**Blender 5.1 Cycles** (Blender Open Data method: Monster, Junkshop and Classroom scenes, native resolution,
warm-up, then a 30 s time-limited render; samples per minute, higher is better)

| Scene | CPU (12 cores) | CUDA via ZLUDA (GPU) | Speedup |
|---|---:|---:|---:|
| Monster | 94.7 | 367.0 | 3.9× |
| Junkshop | 77.6 | 267.4 | 3.4× |
| Classroom | 52.0 | 234.0 | 4.5× |
| **Total** | **224.3** | **868.4** | **3.9×** |

GPU results varied by less than 0.6% between runs, CPU results by about 1%. The Cycles CUDA kernels were compiled
from Blender's open source by clang (`ptx/tools/cycles_clang/build_kernel.sh`), not taken from Blender's prebuilt
nvcc kernels. GPU and CPU renders agree to 40–48 dB PSNR (images averaged 16× to remove sampling noise), and
repeated GPU renders are nearly identical to each other (78 dB or more). The GPU images are 0.5–2% brighter on average; they also contain 4–5×
more samples, and an equal-sample comparison has not been done yet.

**Geekbench 7.1 GPU compute** (Linux ARM preview; higher is better)

| API | Run 1 | Run 2 | Run 3 | Median |
|---|---:|---:|---:|---:|
| CUDA via ZLUDA | [69,598](https://browser.geekbench.com/v7/gpu/483093) | [70,357](https://browser.geekbench.com/v7/gpu/483105) | [71,368](https://browser.geekbench.com/v7/gpu/483120) | **70,357** |
| OpenCL (Mesa Rusticl 25.3.6) | [41,055](https://browser.geekbench.com/v7/gpu/483101) | [43,260](https://browser.geekbench.com/v7/gpu/483113) | [43,373](https://browser.geekbench.com/v7/gpu/483127) | **43,260** |

CUDA through ZLUDA scores 1.63× the native OpenCL driver. Note that some AGX backend passes were first developed
on Geekbench 7's kernels (see the next section), so this is not an independent measurement in the way the
Blender result is.

Setup: Fedora Asahi Remix 42, kernel 6.19.14-400.asahi, Mac14,6 (M2 Max, 64 GB). Driver `libnvcuda_agx.so` built
2026-11-07 from 4c705139 (according to the build notes), used with its `zoc` compiler:

```
08bf660b7441824e21e7180595a48475d1cf817652a1762f9a57caf2120f1bd2  libnvcuda_agx.so
c6466cb84a8f18fb00853f5c7d7d0c8740b15fdfb6335f9154c2dd1efeb672ec  zoc
```

Blender is the Flathub build (5.1). Metal on macOS was not compared.

## Development practices in this fork (Apple GPU / AGX work)

This fork adds an Apple GPU target (PTX -> AIR -> AGX, Asahi Linux, M2 Max) and develops it against real CUDA
applications: Blender Cycles, llama.cpp and Geekbench 7. Practices followed during that work, recorded for
transparency (2026-11-07):

* **Reading application PTX to find failures and performance problems.** This is what upstream ZLUDA's
  `zluda_trace` module dumps (`module_*.ptx`, see the troubleshooting docs) are for.
* **Generic optimizations motivated by what real applications' kernels do.** Optimizations are written for any
  program, not for one application: for example constant-memory specialization in `zluda_agx`, and AGX backend
  passes (load hoisting for all-pairs loops, base + offset threadgroup addresses with 16-byte loads, byte-to-float
  conversion, nested-guard flattening) that were first developed on Geekbench 7's kernels.
* **Timing named applications and tuning defaults on them.** Upstream does the same: its cuDNN tests use PyTorch's
  convolution shapes and its docs cover individual applications.
* **Extracting PTX from an application's files.** In October 2026 the PTX modules that Geekbench 7 ships in its
  workload data file (`geekbench-workload.plxr`) were extracted from that file directly to compile and study them,
  rather than only as the application loaded them through the driver API.

Since 2026-11-06 the project has a stricter rule: PTX produced by NVIDIA's proprietary compilers, and code derived
from it, is no longer inspected or analyzed; such applications are only run and timed. Code analysis uses PTX from
open-source compilers (for example Cycles built with clang), hand-written kernels and ZLUDA's own library kernels.
ZLUDA contains no application-specific code paths.
