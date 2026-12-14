# Local screen OCR on Linux

This fork preserves [NormCap main at acaccb7](https://github.com/dynobo/normcap/commit/acaccb7604d548a56d80a91209647026ec1a9165)
and its Git history. The `upstream` remote tracks dynobo's repository.
Use `git fetch upstream` and review changes before merging `upstream/main`.

Tesseract remains the default. Nemotron supports FP32 CPU inference and
experimental BF16 inference on AMD XDNA 2. Both networks have run on a
physical Ryzen AI 9 HX PRO 370 with verified compilation reports and runtime
profiles. See [validation results and limitations](docs/nemotron-validation.md).

## Use the application

Launch NormCap and drag a rectangle around text. OCR copies the result and
exits by default. Linux clipboard helpers can retain ownership after exit.
A forced Qt clipboard handler may need a desktop clipboard manager.

To stay available, open the gear menu before selecting a region and enable
**Keep in system tray**. Reopen the menu and choose **OCR and background →
Model retention → Keep loaded** for repeated captures without reloading models.
The same submenu offers release after capture, release after inactivity and
an optional **Start at login** setting. Login startup is disabled by default
and requires tray mode. Exit from the tray to release the worker.

| Option | Behavior |
| --- | --- |
| `--ocr-engine tesseract` | Use installed Tesseract language packs. |
| `--ocr-engine nemotron` | Use AMD's static English Nemotron exports. |
| `--execution-mode auto` | Try the NPU when available. Use CPU when fallback is enabled and no usable device exists. |
| `--execution-mode npu` | Attempt NPU execution. |
| `--execution-mode cpu` | Use CPU exclusively. |
| `--cpu-fallback true` | Default. Retry once in a fresh CPU worker after an NPU failure. |
| `--tray false` | Default. Capture, recognize, copy and exit. |
| `--background-mode` | Start minimized in tray mode. |
| `--model-retention release`, `timeout`, `keep` | Release after capture, after inactivity or at exit. |
| `--model-timeout 300` | Inactivity timeout in seconds. |
| `--cli-mode` | Write text to stdout. |

CLI settings persist. Quit the running instance before changing Python
environments or passing startup settings. A second launch requests a capture
from the existing instance.

## Native installation

AMD documents Ubuntu 24.04 LTS, Python 3.12 and matched driver/runtime packages.
The development host used Debian 13, which remains experimental. Install the
normal screenshot backend, clipboard helper and Tesseract language packs.

```sh
sudo apt install python3-venv tesseract-ocr tesseract-ocr-eng wl-clipboard xclip libxcb-cursor0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install Babel
pybabel compile --use-fuzzy --directory normcap/resources/locales
python -m pip install .
normcap --ocr-engine tesseract
```

Use the absolute path to this environment's launcher for desktop shortcuts.
Upstream PyPI and Flatpak releases do not include these changes. A local wheel
can be built with `python -m pip wheel --no-deps --wheel-dir dist .`.

### Install and validate CPU models

Review the [NVIDIA model terms](https://huggingface.co/nvidia/nemotron-ocr-v2/blob/0e83e83f17943524b90afa6c0fd82ac2bc1a40ca/LICENSE)
before downloading. Installation fetches about 196 MiB and checks pinned
SHA-256 values. Normal OCR never downloads files.

```sh
python -m pip install -r requirements-nemotron-cpu.txt
python -m normcap.detection.ocr.nemotron.models --install
python -m normcap.detection.ocr.nemotron.prepare cpu
normcap --ocr-engine nemotron --execution-mode cpu
```

Models live under `${XDG_DATA_HOME:-$HOME/.local/share}/normcap/nemotron/<revision>`.
The CPU worker verifies the graphs, external weights and vocabulary before
loading. Offline installations can copy an already verified model directory.

### Prepare AMD Ryzen AI

Enable the NPU in firmware and follow AMD's
[Linux installation guide](https://ryzenai.docs.amd.com/en/latest/linux.html).
This implementation targets XDNA 2 Strix/Krackan devices with PCI ID
`1022:17f0`. AMD recommends XRT 2.26.89 for Ryzen AI 1.9.0. The tested host
used its existing XRT/amdxdna 2.21.0 installation. Check device access, render
group membership, firmware and `xrt-smi examine` before compilation.

Accept [AMD's EULA and third-party notices](https://ryzenai.docs.amd.com/en/latest/licenses.html)
before installing its software. Use a new, disposable build environment with
the installer’s `-p` option. An existing environment there can be overwritten.
Use `-c` to extract native libraries into a separate directory without changing
system drivers. Keep that native runtime outside the build environment.

Activate AMD's build environment and install this fork and OpenCV there.
Keep AMD's Vitis AI ONNX Runtime and NumPy versions. Installing the CPU
requirements in that environment can replace the provider. Compilation needs
ONNX; the tested version was 1.22.0.

```sh
python -m pip install .
python -c 'import cv2, onnx, onnxruntime as o; print(o.get_available_providers())'
python -m normcap.detection.ocr.nemotron.prepare cpu
NORMCAP_XRT_MEMLOCK=1 python -m normcap.detection.ocr.nemotron.prepare build --jobs 2
NORMCAP_XRT_MEMLOCK=1 python -m normcap.detection.ocr.nemotron.prepare verify
```

The build first validates CPU OCR, then compiles each network in an isolated
process. Logs and completed work persist under the hardware-specific compiler
cache across retries. An installed pair changes only after both contexts pass
OCR and execution checks. The first detector build can take about 33 minutes.

### Use a separate runtime

After compiling, create a fresh Python 3.12 environment. Keep the matching
native Ryzen AI installation, XRT, driver and firmware.

```sh
run="$HOME/normcap-runtime"
python3.12 -m venv "$run"
"$run/bin/python" -m pip install . -r requirements-nemotron-ryzenai.txt
"$run/bin/python" -m pip install --no-deps --require-hashes -r requirements-vitisai.txt
ln -s "$HOME/ryzen-ai-runtime/opt/amd/ryzenai/1.9.0" "$run/ryzenai"
install -m 755 bundle/scripts/normcap-ryzenai-python "$run/bin/"
launcher="$run/bin/normcap-ryzenai-python"
"$launcher" -m normcap.detection.ocr.nemotron.prepare verify
"$launcher" -m normcap.detection.ocr.nemotron.prepare verify
"$launcher" -m normcap --ocr-engine nemotron --execution-mode npu --cpu-fallback false
```

The launcher loads XRT and the matching deployment libraries. Desktop and
login launches use it when installed alongside the environment's Python.
The native deb provides libraries used in place of the separate VOE wheel.
Consequently, `pip check` reports the declared `voe==1.9.0` Python dependency
as missing in this reduced setup. Use AMD's full installer for its complete
Python tooling and investigate any other missing dependencies.

After verification in a separate process, the build environment and downloaded
installers can be removed. Keep runtime libraries, compiled contexts and
vocabulary. Keep original models for CPU fallback and future rebuilding.

### Debian binding compatibility

On glibc 2.42, AMD's Python binding requested an executable stack and failed
to import. The installed copy was repaired with patchelf 0.19.3. For that exact
error, clear the flag on the isolated binding and verify the result.

```sh
binding="$VIRTUAL_ENV/lib/python3.12/site-packages/onnxruntime/capi/onnxruntime_pybind11_state.so"
patchelf --print-execstack "$binding"
# If the output is "execstack: X" on this binding
patchelf --clear-execstack "$binding"
patchelf --print-execstack "$binding"
```

The launcher also includes the base interpreter's library directory so
`libflexmlrt.so` can locate `libpython3.12.so.1.0`. Reinstalling AMD's wheel
restores its original binding. System stack protection remains enabled.

## Diagnostics and cache locations

The hardware menu is a preflight check. Model initialization alone cannot
prove NPU execution. Each network's first inference requires positive NPU
assignment counts and a completed Vitis AI kernel event in an ORT profile.

- Compiled contexts and integrity manifests live under the XDG data directory
  in `normcap/nemotron/compiled/<target>/current`.
- Compiler work and runtime profiles live under the XDG cache directory
  in `normcap/vitisai/<target>/`.
- Targets incorporate model revision, configuration, device, firmware, XRT,
  driver, ORT and the provider build. Rebuild after changing these or the compiler.

Clearing compiler scratch files does not remove deployed models. The SHA-256
manifest detects corruption; install only trusted compiled models.

### Temporary memory allowance

XRT needs more than the desktop's default 8 MiB locked-memory limit. The
AMD launcher enables `NORMCAP_XRT_MEMLOCK=1`, letting the dedicated NPU process
request a temporary 512 MiB allowance through polkit. Only `prlimit` executes
with administrator privileges. Python and OCR run as the normal user.

The worker's allowance expires with the process. The GUI, clipboard helper
and parent shell retain their limits. Keeping a worker loaded avoids another
request until it is released. Set `NORMCAP_XRT_MEMLOCK=0` to disable requests.
No permanent permission grant or session-limit change is installed.

Inspect `ulimit -Sl`, `ulimit -Hl`, accelerator permissions and firmware when
preflight fails. The tested detector needed a 272 MiB spill buffer. See the
[AMD driver FAQ](https://github.com/amd/xdna-driver#faq).

## OCR limits and privacy

The static AMD export uses the English model. Use Tesseract language packs
for other scripts. Preprocessing preserves aspect ratio, pads static inputs,
inverts predominantly dark selections and tiles large selections with overlap.
CPU geometry maps boxes back to the screen and reconstructs text layout.

The recognizer has 32 positions. Long runs use splitting and overlapping
recognition windows, but identifiers, URLs, small punctuation, exact indentation,
blank lines, rotated/bidirectional text and multi-column reading order remain
difficult. Verify results before use. The relational network is not used.

A local worker starts lazily and blocks between captures. There is no screen
history, idle inference, cloud OCR, telemetry or LLM processing. NormCap's
optional update checker is off by default. Desktop notifications, debug logs
and clipboard managers can retain recognized text independently. Disable
notifications with `--notification false` for sensitive selections.

## Testing and licensing

See [validation and reproduction instructions](docs/nemotron-validation.md).
Focused regression tests cover model integrity, deployment publication, cache
reuse, preprocessing, layout, fallback and process lifecycle. Hardware tests
are opt-in and require actual deployed models.

NormCap retains its [GPL-3.0-or-later license](LICENSE) and upstream attribution.
The AMD reference configuration retains its
[MIT notice](normcap/detection/ocr/nemotron/AMD-LICENSE.txt).
NVIDIA licenses source under Apache-2.0 and model binaries under the NVIDIA
Open Model License. Review its copy/NOTICE requirements before redistribution.
Review the AMD package terms before distributing its runtime. The NormCap
wheel includes neither model weights nor AMD binaries.
