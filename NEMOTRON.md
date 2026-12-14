# Local screen OCR on Linux

This branch builds on [NormCap main at acaccb7](https://github.com/dynobo/normcap/commit/acaccb7604d548a56d80a91209647026ec1a9165).
The Git remote `upstream` tracks dynobo's repository. Use `git fetch upstream`
and review `git log HEAD..upstream/main` before merging upstream changes.

**Validation status** — Both Nemotron networks ran on a physical XDNA 2
NPU using AMD Ryzen AI 1.9.0 and ONNX Runtime 1.30.0. The host used Debian 13,
Ryzen AI 9 HX PRO 370, XRT/amdxdna 2.21.0 and firmware 255.0.5.35. Debian is
outside AMD's documented Ubuntu configuration, so this Linux integration
remains experimental.

The detector report assigned 251 nodes to VAIML and one to CPU. The recognizer
report assigned all 132 nodes to VAIML. Both produced completed Vitis AI
kernel events. Full OCR matched the generated “NormCap 2026” sample. The
smaller runtime reopened the deployed models twice, and also ran with the
build environment, compiler cache and original CPU model directory temporarily
unavailable. Compiled files remained unchanged.

The detector needed a 272 MiB spill buffer. The dedicated NPU process now
requests a temporary 512 MiB locked-memory allowance. Parent and desktop
limits stayed at 8 MiB before and after real captures. Two on-demand workers
exited after returning text. A background worker served two captures, then
was terminated to verify cleanup. Its second capture took 537 ms.

The user also ran AMD's GEMM, latency and throughput diagnostics successfully
in Default power mode. Those hardware diagnostics are separate from the OCR
measurements below. The initial BF16 run made more errors than FP32 CPU. Correcting NPU box
ranking subsequently reduced errors from 39 to 28 on the same 1,277
characters, or 3.05% to 2.19%. CPU behavior was preserved at 24 errors (1.88%).
Tesseract remains the application's default engine.

The missing-deployment test reported an actionable error in strict mode.
With fallback enabled it recognized the sample on CPU in a new worker.
That CPU worker kept an 8 MiB limit, and both failed NPU workers exited.

## Install from this checkout

For Ubuntu, start with a working desktop screenshot backend and clipboard
owner. Install the appropriate language packs for Tesseract.

```sh
sudo apt install python3-venv tesseract-ocr tesseract-ocr-eng wl-clipboard xclip libxcb-cursor0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install Babel
pybabel compile --use-fuzzy --directory normcap/resources/locales
python -m pip install .
normcap --ocr-engine tesseract
```

The capture shortcut or desktop launcher should use the absolute path to
`.venv/bin/normcap`. Upstream PyPI and Flatpak releases lack the fork changes.
To build a local wheel after compiling translations, run
`python -m pip wheel --no-deps --wheel-dir dist .`.

### Validate Nemotron on CPU first

Review the [NVIDIA model terms](https://huggingface.co/nvidia/nemotron-ocr-v2/blob/0e83e83f17943524b90afa6c0fd82ac2bc1a40ca/LICENSE)
before downloading. The installer fetches about 196 MiB on explicit request.
It checks each file against its pinned SHA-256 and atomically replaces only
missing or damaged files. For offline installation copy the verified model
directory from a machine that has the same revision.

```sh
python -m pip install -r requirements-nemotron-cpu.txt
python -m normcap.detection.ocr.nemotron.models --install
python -m normcap.detection.ocr.nemotron.models
python -m normcap.detection.ocr.nemotron.prepare cpu
normcap --ocr-engine nemotron --execution-mode cpu --tray false
```

Models live under `${XDG_DATA_HOME:-$HOME/.local/share}/normcap/nemotron/<AMD revision>`.
Each CPU worker verifies the graph, external weights and vocabulary before loading.
A failed check stops OCR and gives a repair command. Normal capture never
downloads models. NormCap's existing optional update checker is off by default.

### Configure AMD Ryzen AI

AMD's [Linux installation guide](https://ryzenai.docs.amd.com/en/latest/linux.html)
for Ryzen AI 1.9 specifies Ubuntu 24.04 LTS, kernel 6.10 or newer, Python 3.12
and recommends 64 GB RAM. This fork targets Strix Point and Krackan Point
XDNA 2 devices with PCI ID `1022:17f0`. The reference example targets
Windows and Ryzen AI 1.9.1. The Linux 1.9.0 adaptation remains experimental.

Enable the NPU in firmware. Follow AMD's guide for matched XRT (2.26.89),
amdxdna and firmware. Check these **before** downloading the compiler.
Run from the same account and session that will launch NormCap.

```sh
ls -l /dev/accel/
cat /sys/class/accel/accel*/device/fw_version
ulimit -Sl
ulimit -Hl
/opt/xilinx/xrt/bin/xrt-smi examine
```

Check render group membership if access fails. Stop here if XRT cannot
enumerate the NPU. See the locked-memory section below. Debian 13 is outside
AMD's documented Linux configuration.

#### Build once in a separate environment

Review [AMD's EULA and third-party notices](https://ryzenai.docs.amd.com/en/latest/licenses.html).
If you agree, follow the **deb** installation section of AMD's guide.
Use `-p "$HOME/ryzen-ai-build"` for a **new**, disposable Python environment.
The installer can remove an existing environment there. Use
`-c "$HOME/ryzen-ai-runtime"` for a separate native runtime installation.
Keep the native installation outside the build environment. Run AMD's
installation test. From the NormCap checkout, using the wheel built above,
run the following commands. The source models must already pass CPU validation.

```sh
source "$HOME/ryzen-ai-build/bin/activate"
python -m pip install dist/normcap-0.6.0-py3-none-any.whl
python -c 'import cv2' || python -m pip install 'opencv-python-headless>=4.13,<5'
python -c 'import onnx, onnxruntime as o; print(o.__version__, o.get_available_providers())'
python -m normcap.detection.ocr.nemotron.hardware
python -m normcap.detection.ocr.nemotron.prepare build --jobs 2
python -m normcap.detection.ocr.nemotron.prepare verify
deactivate
```

Use AMD's own NumPy and Vitis AI build of ONNX Runtime here. Installing
the CPU requirements can replace the provider. The hardware command and
menu check availability only. The build first requires exact CPU recognition
of a generated text sample. It compiles both networks, checks for embedded
EP contexts, clears scratch files and requires the same result from NPU OCR
with per-network evidence. Only then does it switch the active model pair.
A failed rebuild preserves the previous pair.

The optional `--jobs 2` compiles the detector and recognizer in two separate
processes, each with its own working directory and log. AMD's compiler controls
parallelism within each network. Compilation logs and unfinished work remain
under the hardware-specific `vitisai/<target>/build/<network>/` cache across
retries. A completed context is reused only when its recorded hashes match.
The final pair still has to pass OCR and hardware execution checks before
activation. Compiling two networks can increase CPU and memory use.

#### Debian 13 installation notes

The local test used CPython 3.12.16, NumPy 2.5.3, OpenCV 4.14 and AMD's
`onnxruntime-vitisai` 1.30.0. The native runtime came from
[AMD's Linux 1.9.0 archive](https://download.amd.com/opendownload/RyzenAI/1.9.0/ryzen-ai-runtime_1.9.0-1_amd64.deb).
After accepting AMD's terms, the following extracts the libraries into
a user directory without registering packages, drivers or system services.
The digest pins the copy retrieved during development. It is not a vendor
signature.

```sh
echo '7928fef49241f301d04287b06872d6ee051afad45125206e9a9240c27b1e4622  ryzen-ai-runtime_1.9.0-1_amd64.deb' | sha256sum --check - &&
    dpkg-deb -x ryzen-ai-runtime_1.9.0-1_amd64.deb "$HOME/ryzen-ai-runtime"
```

On this host glibc 2.42 reported `cannot enable executable stack` during
import. The verified wheel's `onnxruntime_pybind11_state.so` requests an
executable stack. For this exact error, in the affected virtual environment,
check the stack marking and clear it on the isolated binding only. Use
patchelf 0.19.3 or another version with `--clear-execstack`. This modifies
the installed copy. Reinstalling the wheel restores the original binding.

```sh
binding="$VIRTUAL_ENV/lib/python3.12/site-packages/onnxruntime/capi/onnxruntime_pybind11_state.so"
patchelf --print-execstack "$binding"
# Only if the output is "execstack: X" on this specific binding
patchelf --clear-execstack "$binding"
patchelf --print-execstack "$binding"
python -c 'import onnxruntime as o; print(o.get_available_providers())'
```

Both Python environments imported successfully with a non-executable stack.
The native `libflexmlrt.so` also needs `libpython3.12.so.1.0` during session
creation. The launcher includes the base interpreter's `lib` directory in its
library search path. This was checked by loading the native libraries before
starting compilation.
The build environment also needs `onnx==1.22.0` for context inspection.
Use the same runtime libraries in both environments. Never disable stack
protection system-wide.

#### Test a smaller runtime before retiring the build tools

The following uses AMD's native deployment libraries and matching Python
binding. It was verified on the development host described above. AMD's
[application guide](https://ryzenai.docs.amd.com/en/latest/app_development.html)
recommends embedded contexts. The minimum set of individual native libraries has not been established.
Keep the native runtime installation, including its license files. Keep the
build environment until verification passes in a separate runtime process.
Use a fresh shell outside any activated virtual environment.

```sh
run="$HOME/normcap-runtime"
python3.12 -m venv "$run"
"$run/bin/python" -m pip install dist/normcap-0.6.0-py3-none-any.whl -r requirements-nemotron-ryzenai.txt
"$run/bin/python" -m pip install --no-deps --require-hashes -r requirements-vitisai.txt
"$run/bin/python" -m pip check
ln -s "$HOME/ryzen-ai-runtime/opt/amd/ryzenai/1.9.0" "$run/ryzenai"
install -m 755 bundle/scripts/normcap-ryzenai-python "$run/bin/"
launcher="$run/bin/normcap-ryzenai-python"
cd "$HOME"
"$launcher" -m normcap.detection.ocr.nemotron.hardware
"$launcher" -m normcap.detection.ocr.nemotron.prepare verify
"$launcher" -m normcap.detection.ocr.nemotron.prepare verify
"$launcher" -m normcap --ocr-engine nemotron --execution-mode npu --cpu-fallback false -v info
```

The AMD wheel declares `voe==1.9.0` as a dependency. The reduced setup uses
the native deployment libraries from the deb in place of the separate
2.8 GB VOE wheel, so `pip check` reports this missing Python distribution.
This is specific to this experiment. For AMD's full Python tooling use
the official installer. Investigate any additional missing dependencies.

The launcher clears inherited Python and library paths, loads XRT and points
to the deployed libraries. Use it with `-m normcap` for keyboard shortcuts.
Login startup uses it automatically when installed alongside the venv's Python.
If dependency checks fail, a shared library is missing or either verification
fails, keep the full environment and diagnose the named dependency there.
Do not mix versions or copy arbitrary shared libraries into system paths.

| Item | After the separate runtime passes |
| --- | --- |
| AMD installation archives | Can be removed. Retain license and notice files. |
| Dedicated build venv, ONNX parser, compiler tools | Can be set aside after confirming the runtime works with the build directory unavailable. Recreate for rebuilds. |
| XRT, driver, firmware, Ryzen AI native runtime, Vitis AI provider, Python app | Keep for NPU execution. Precompiling does not replace these. |
| Compiled model pair, reports, manifest and vocabulary | Keep together in the XDG data directory. |
| Source graphs and external weights | Keep for CPU mode, fallback and rebuilding. Only a verified strict NPU setup can operate without them. |

### Diagnose locked memory before installing the compiler

XRT opens the accelerator and allocates a device heap. The Ryzen AI compiler
converts ONNX graphs for the device. The Vitis AI execution provider runs
compiled partitions through XRT. Installing the compiler cannot repair a
locked-memory failure in XRT.

If `xrt-smi examine` reports `mmap` with `err=-11`, compare the requested
byte count with `ulimit -Sl` and `ulimit -Hl` (KiB). A 67,108,864-byte
locked mapping requires at least 65,536 KiB of allowance. Test the installed
XRT without modifying drivers or permanent settings. On the affected host
the following command grants only the probe a 128 MiB limit, dropping back
to the invoking account before XRT runs. Run it locally in a regular user
terminal if an administrator authorizes the change.

```sh
sudo /usr/bin/prlimit --memlock=134217728:134217728 -- /usr/bin/setpriv --reuid="$(id -u)" --regid="$(id -g)" --init-groups -- /opt/xilinx/xrt/bin/xrt-smi examine
```

The probe limit expires when the command exits. For a separate driver test,
repeat it with `validate` in place of `examine`. This runs XRT's own validation
workload. Inference may require more memory.

#### Keep the 8 MiB desktop limit

If the temporary probe succeeds, use the optional per-process setting below
from the build environment. For the second command use the runtime launcher
defined above. The same prefix works with `prepare verify`.

```sh
NORMCAP_XRT_MEMLOCK=1 python -m normcap.detection.ocr.nemotron.prepare build --jobs 2
NORMCAP_XRT_MEMLOCK=1 "$launcher" -m normcap --ocr-engine nemotron --execution-mode npu --cpu-fallback false
```

With this option the dedicated NPU process requests a 512 MiB allowance.
The detector's first real load needed a 272 MiB spill buffer and exceeded the
128 MiB probe allowance. Its compiler output survived that error, allowing
a retry through AMD's cache. The 512 MiB allowance applies only to this
process and its children. It does not reserve that much memory in advance.
If its hard limit is lower, the desktop may ask you to authorize
`/usr/bin/prlimit` via polkit. Only the resource limit utility runs with
administrator privileges. The worker, compiler and GUI run as your normal
account. Denying the request causes an NPU error and respects the configured
CPU fallback. The AMD runtime launcher enables this option so desktop and
login launches use the same behavior. Set `NORMCAP_XRT_MEMLOCK=0` to disable the request.
Other NormCap installations never ask for elevation without the option.

The worker's limit expires automatically with the process. The GUI,
clipboard helper, parent shell and desktop settings are unaffected. A retained
tray worker keeps its allowance until released. Choose **release** to end it
after each capture. New workers can require a new authorization. Run
`ulimit -Sl` and `ulimit -Hl` in the parent shell to check its unchanged
limits before and after capture. Do not run NormCap as root.

See the [AMD driver FAQ](https://github.com/amd/xdna-driver#faq) and
[Linux resource limits](https://man7.org/linux/man-pages/man2/getrlimit.2.html).

## Capture, retention and privacy

Select an engine under **Settings → Detection → OCR and background**.
As with upstream, CLI settings persist. The first running instance owns
settings and a second invocation requests another capture. Quit the tray
instance before switching Python environments or supplying new CLI settings.

| Setting | Behavior |
| --- | --- |
| `--ocr-engine tesseract` | Default. Uses the normal language packs, transformations and parsing. |
| `--ocr-engine nemotron` | AMD's English word model. Retains horizontal layout and classifies single URLs or email addresses when parsing is enabled. |
| `--execution-mode auto` | With fallback enabled, select CPU directly when no usable XDNA node exists. Otherwise try the NPU. |
| `--execution-mode npu` | Attempt the AMD path and log the reason for any fallback. |
| `--execution-mode cpu` | Use the CPU provider exclusively. |
| `--cpu-fallback true` | Default. Retry the entire selection once in a fresh CPU process on NPU failure. A retained fallback worker stays on CPU until released. Set false for strict hardware testing. |
| `--tray false` | Default. Select, recognize, release the worker, copy and exit after the brief upstream notification delay. |
| `--tray true` | Remain in the tray after capture. Use `--background-mode` to start minimized without taking a screenshot. |
| `--start-at-login true` | Off by default. Requires tray mode. Writes a per-user XDG autostart desktop entry with the current Python executable. Turning off tray mode clears it. |
| `--model-retention release`, `timeout`, `keep` | In tray mode, drop models after a capture, after inactivity (default), or at exit. |
| `--model-timeout 300` | Timeout in seconds. Choices are 30, 60, 300, 600 and 1800. |

A normal Linux on-demand capture hands clipboard ownership to `wl-copy` on
Wayland or `xsel`/`xclip` on X11. An explicitly forced Qt clipboard handler
can lose the selection at exit without a desktop clipboard manager. The
clipboard helper may remain until another app replaces the selection.
Use `--cli-mode` to write the text to stdout instead.

QR and barcode detection still runs first. A local worker starts only when
a selected region needs neural OCR. It receives RGB bytes over a pipe and
blocks between requests. Stopping it releases native model memory and device
handles. No screenshot history, telemetry, LLM, network recognition or idle
inference is involved. Tesseract uses a temporary directory during recognition.
Desktop notifications and clipboard managers can retain text independently.
Disable notifications with `--notification false` for sensitive selections.
Debug logs from upstream components can contain recognized text.

## Models and accuracy limits

The pinned [AMD example](https://github.com/amd/RyzenAI-SW/tree/74973357e2129fdb36bff769f21a698a4154f748/CNN-examples/Nemotron-OCR-V2)
supplies static ONNX graphs and BF16 configuration. The vocabulary comes from
[NVIDIA's matching English bundle](https://huggingface.co/nvidia/nemotron-ocr-v2/tree/0e83e83f17943524b90afa6c0fd82ac2bc1a40ca/v2_english).
The detector uses an RGB 1×3×1024×1024 tensor in [0, 1]. Overlapping tiles
retain native detail, with capped enlargement for small selections, inversion
for predominantly dark tiles, and centered white padding. The CPU decodes
rotated boxes, samples feature maps into 1×128×8×32 regions, and decodes
the recognizer's 32 positions. Long runs get a second detection pass with
splits at low-ink columns. Overlapping recognition windows provide another
way to read elongated boxes. Tile offsets and scale are inverted before
duplicate suppression and whitespace reconstruction.

The two networks run through the selected provider. Screen reading order
uses CPU geometry, skipping the optional relational network and its fixed
128-region batch. Multi-column pages, rotated or bidirectional text, blank
lines, very small punctuation and exact indentation remain difficult.
Verify code and URLs before use. The English model covers some accented
characters. Use Tesseract and its language packs for other scripts. NVIDIA's
separate multilingual checkpoint is outside this static AMD export.

## Prove execution and measure reuse

Compilation is explicit. The detector took about 33 minutes at optimization
level 3 on the development host. The recognizer compiled concurrently. A
retry after the memory allowance fix reused the saved compiler work and
completed in 5.83 seconds. Normal NPU captures
load the saved contexts directly. See [AMD's cache and report options](https://ryzenai.docs.amd.com/en/latest/modelrun.html).
The persistent deployment lives under
`${XDG_DATA_HOME:-$HOME/.local/share}/normcap/nemotron/compiled/<target>/current`.
Its target fingerprint includes the model revision, configuration, device,
firmware, XRT, driver, ORT version and provider build. Rebuild after changing
these or the compiler. Each worker checks the installed SHA-256 manifest.
Keep the directory private and local. The manifest detects corruption but
cannot authenticate files supplied by others.

For each network's first inference the worker requires positive NPU/DPU
assignment counts in the installed `<network>/vitisai_ep_report.json` and
a completed Vitis AI kernel event in the ORT profile. Validated traces live
under `${XDG_CACHE_HOME:-$HOME/.cache}/normcap/vitisai/<target>/profiles/`.
Clearing this cache leaves the deployed contexts intact. Unknown report schemas,
provider fallback or missing evidence fail the check. A blank selection may
exercise only the detector. Use `prepare verify` to exercise both networks.
An EP event alone cannot establish full offload. Inspect actual node
assignments, host partitions and hardware activity before reporting speedups.

From the checkout run the CPU benchmark in the CPU environment and Tesseract
with English data installed. Benchmark-only dependencies are Pillow, NumPy
and DejaVu fonts. For the NPU commands switch to the prepared AMD environment
and ensure Pillow is installed there too.

```sh
python -m pip install Pillow
python -m tests.benchmark_ocr cpu > /tmp/normcap-cpu.json
python -m tests.benchmark_ocr tesseract > /tmp/normcap-tesseract.json
# In the AMD environment, use the same fresh cache for two separate launches.
export XDG_CACHE_HOME="$(mktemp -d)"
python -m tests.benchmark_ocr npu --compare-cpu /tmp/normcap-cpu.json > /tmp/normcap-cold.json
python -m tests.benchmark_ocr npu --compare-cpu /tmp/normcap-cpu.json > /tmp/normcap-warm.json
find "$XDG_CACHE_HOME/normcap/vitisai" -type f
```

Compare per-sample edits against CPU and ground truth. Compare runtime logs
and verify that the compiled artifacts remain unchanged across launches. Timing alone cannot
prove cache reuse. No automatic CPU fallback is used by the NPU benchmark.

### Development measurements

The initial matched run, before the box-ranking correction, used 14 local examples with 1,277 reference characters,
including nine rendered selections and five upstream screenshots. Nemotron
used AMD ONNX Runtime 1.30.0, Python 3.12.16 and six CPU intra-op threads.
Tesseract 5.5.0 used upstream preprocessing and raw English recognition.
Character error rate counts Levenshtein edits including spaces, punctuation
and line breaks. The [per-sample reports](tests/benchmarks/strix-2026-12-14)
include recognized text and NPU differences against CPU.

| Engine | Edits | CER | Init | First including init | Warm median | Peak host RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nemotron BF16 NPU | 39 | 3.05% | 966 ms | 1.564 s | 572 ms | 1,813 MiB |
| Nemotron FP32 CPU | 24 | 1.88% | 247 ms | 2.285 s | 1.947 s | 2,185 MiB |
| Tesseract | 16 | 1.25% | 11 ms | 124 ms | 74.5 ms | 81 MiB |

The NPU warm median was 3.4 times faster than Nemotron CPU. It made more
recognition errors, so acceleration alone is insufficient for selecting an
engine. Both Nemotron modes recovered the full 255-character wide line.
The CPU recovered the unbroken 36-character identifier, while BF16 introduced
seven edits there. The NPU recovered the code example exactly. Verify code,
identifiers and URLs before using recognized text.

Timing covers OCR from an in-memory QImage, excluding interpreter startup,
selection UI, authorization, notifications and clipboard transfer. Tesseract
launches its binary per capture. OS page caches were not forcibly cleared.
The actual on-demand worker tests took 5.25–6.21 seconds, including startup,
per-process authorization and release. A retained worker's second capture
completed in 537 ms. These samples informed development and are not a
held-out accuracy estimate.

#### Confidence ranking correction

The isolated component comparison associated most extra NPU errors with
detector output. The original implementation used centerness-adjusted scores
both to filter peaks and to rank overlapping boxes. NVIDIA's
[pinned reference pipeline](https://huggingface.co/nvidia/nemotron-ocr-v2/blob/0e83e83f17943524b90afa6c0fd82ac2bc1a40ca/nemotron-ocr/src/nemotron_ocr/inference/pipeline_v2.py)
uses centerness for prefiltering and detection probability for box ranking.
The NPU path now follows that confidence ranking. The FP32 path retains its
established ordering because changing it worsened the additional validation
examples. Both neural networks continue to run on the NPU in strict NPU mode.

| Examples | Characters | CPU errors | NPU before | NPU after |
| --- | ---: | ---: | ---: | ---: |
| Original 14 images | 1,277 | 24 (1.88%) | 39 (3.05%) | 28 (2.19%) |
| Additional 12 images | 498 | 30 (6.02%) | 38 (7.63%) | 30 (6.02%) |

The additional cases were defined before evaluating the correction. They
cover different fonts, small print, a dark theme, URLs, identifiers, code
and punctuation. Some individual cases worsened, including a dark identifier
and one punctuation sample. The totals do not guarantee improvements on every
selection or establish general production accuracy.

The installed application reproduced these totals with actual NPU inference.
A fresh CPU run reproduced every original recognized string at 1.88% CER.
All 40 focused tests passed, including real CPU and NPU inference.
The [comparison](tests/benchmarks/strix-2026-12-14/confidence-comparison.json)
and [installed-pipeline results](tests/benchmarks/strix-2026-12-14/confidence-installed.json)
include each reference and output. Repeat the additional suite with
`python -m tests.benchmark_ocr cpu --validation` and
`python -m tests.benchmark_ocr npu --validation`. Use the same font files
and the prepared AMD environment described above.

Run the optional real-model tests after installation with
`NORMCAP_TEST_MODELS=1 python -m pytest -o addopts= tests/tests_detection/test_neural* tests/tests_gui/test_neural.py tests/integration/test_neural.py`.
Install pytest, pytest-qt, Pillow and the optional OCR requirements first.
The context format tests also use ONNX in the test environment. Set
`NORMCAP_TEST_NPU=1` only when testing a deployed pair with actual hardware.
For headless runs use Qt's offscreen platform. Real compositor, portal and
clipboard tests require an accessible desktop session.

## Distribution

NormCap's [GPL-3.0-or-later license](LICENSE) and attribution remain in place.
The AMD reference configuration carries its [MIT notice](normcap/detection/ocr/nemotron/AMD-LICENSE.txt).
The wheel includes neither model data nor AMD runtime binaries. NVIDIA lists
Apache-2.0 for source and the NVIDIA Open Model License for model binaries.
Before redistributing models or derivatives, review the linked agreement,
including its Section 3 copy and NOTICE requirements. Review the specific AMD
package terms and [AMD software license](https://www.amd.com/en/legal/eula/amd-software-eula.html)
before bundling any runtime. The example's source license does not grant
redistribution rights to the proprietary compiler or runtime.
