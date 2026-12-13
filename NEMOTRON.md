# Local screen OCR on Linux

This branch builds on [NormCap main at acaccb7](https://github.com/dynobo/normcap/commit/acaccb7604d548a56d80a91209647026ec1a9165).
The Git remote `upstream` tracks dynobo's repository. Use `git fetch upstream`
and review `git log HEAD..upstream/main` before merging upstream changes.

**Validation status** — Nemotron FP32 CPU and Tesseract ran on real inputs.
The BF16 path is experimental. On the Debian 13 development host, the AMD Ryzen AI 9
HX PRO 370 exposed an NPU Strix with firmware 255.0.5.35. The sandbox hid
the device. With host access, XRT 2.21 and a temporary XRT 2.26.89 userspace
probe both reached the device but failed to lock a 64 MiB mapping. The
session's soft and hard locked-memory limits were both 8 MiB. The host's
stock ONNX Runtime also lacks AMD's execution provider.
No NPU timing, cache hit, numerical equivalence or speedup has been verified.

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
normcap --ocr-engine nemotron --execution-mode cpu --tray false
```

Models live under `${XDG_DATA_HOME:-$HOME/.local/share}/normcap/nemotron/<AMD revision>`.
Each worker verifies the graph, external weights and vocabulary before loading.
A failed check stops OCR and gives a repair command. Normal capture never
downloads models. NormCap's existing optional update checker is off by default.

### Configure AMD Ryzen AI

AMD's [Linux installation guide](https://ryzenai.docs.amd.com/en/latest/linux.html)
for Ryzen AI 1.9 specifies Ubuntu 24.04 LTS, kernel 6.10 or newer, Python 3.12
and recommends 64 GB RAM. This fork targets Strix Point and Krackan Point
XDNA 2 devices with PCI ID `1022:17f0`. Enable the NPU in firmware.
Follow AMD's instructions for matched XRT, amdxdna, firmware and Ryzen AI
runtime packages. Run AMD's installation test first.

Use **a separate AMD-created virtual environment** with its compiler and
Vitis AI build of ONNX Runtime. The stock CPU wheel can overwrite the AMD
provider. Avoid installing the CPU requirements in this environment.
Use the runtime's NumPy/OpenCV versions if already present and compatible.

```sh
source "$HOME/ryzen-ai-venv/bin/activate"
xrt-smi examine
ls -l /dev/accel/
cat /sys/class/accel/accel*/device/fw_version
python -c 'import onnxruntime as o; print(o.__version__, o.get_available_providers())'
python -m pip install . -r requirements-nemotron.txt
python -m pip check
python -m normcap.detection.ocr.nemotron.hardware
python -m normcap.detection.ocr.nemotron.models
normcap --ocr-engine nemotron --execution-mode npu --cpu-fallback false -v info
```

Use the actual activation path chosen during setup. The same user can share
model files between environments. Check permissions on the accelerator node
and the system's render group policy if access fails. If XRT cannot enumerate
the device, resolve driver and firmware compatibility before testing ORT.
A missing `VitisAIExecutionProvider` usually indicates the wrong interpreter
or a CPU-only wheel. The hardware menu performs preflight only.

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

The probe limit expires when the command exits. Inference may require more.
If this resolves enumeration, arrange a sufficient per-user session limit
with the administrator, then sign in again and check the normal launcher
environment. See the [AMD driver FAQ](https://github.com/amd/xdna-driver#faq).
Do not run NormCap as root.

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

The first BF16 compilation can take several minutes. The worker uses the
[AMD Vitis AI cache and operator report options](https://ryzenai.docs.amd.com/en/latest/modelrun.html).
The cache under `${XDG_CACHE_HOME:-$HOME/.cache}/normcap/vitisai/` separates
models and incorporates the model revision, configuration, device, firmware,
XRT, driver, ORT version and provider build fingerprint. Closing NormCap
leaves it intact. After a compiler change, use a fresh cache for comparison.
Keep compiled artifacts local to the installation.

For each network's first inference the worker requires positive NPU/DPU
assignment counts in `vitisai_ep_report.json` and a completed Vitis AI
kernel event in the ORT profile. The last validated trace is saved as
`last-profile.json` alongside that model's report. Unknown report schemas,
provider fallback or missing evidence fail the check. A blank selection may
exercise only the detector. Use a text sample to exercise both networks.
An EP event alone cannot establish full offload. Inspect the actual node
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

Compare per-sample edits against CPU and ground truth. Verify compiler logs
and unchanged compiled artifacts on the second run. Timing alone cannot
prove cache reuse. No automatic CPU fallback is used by the NPU benchmark.

### Development measurements

A single run used 14 local examples with 1,277 reference characters,
including nine rendered selections and five upstream screenshots. CPU used
ONNX Runtime 1.23.2 and six intra-op threads. Tesseract 5.5.0 used upstream
preprocessing and raw English recognition. Character error rate counts
Levenshtein edits including spaces, punctuation and line breaks.

| Engine | Edits | CER | Init | First including init | Warm median | Peak host RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nemotron CPU | 24 | 1.88% | 305 ms | 2.398 s | 2.006 s | 2,213 MiB |
| Tesseract | 16 | 1.25% | 11 ms | 106 ms | 82 ms | 78 MiB |

Timing covers OCR from an in-memory QImage, excluding interpreter startup,
selection UI, notifications and clipboard transfer. Tesseract launches its
binary per capture. Its largest child RSS was about 78 MiB, measured separately.
The Nemotron CPU run recovered all 36 characters of the unbroken identifier and
the full 255-character wide line. It made errors in URLs, code punctuation
and small type. These samples informed development and are not a held-out
accuracy estimate.

Run the optional real-model tests after installation with
`NORMCAP_TEST_MODELS=1 python -m pytest -o addopts= tests/tests_detection/test_neural* tests/tests_gui/test_neural.py tests/integration/test_neural.py`.
Install pytest, pytest-qt, Pillow and the optional OCR requirements first.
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
