# NormCap NPU

A Linux fork of [NormCap](https://github.com/dynobo/normcap) with local
Nemotron OCR v2 and AMD Ryzen AI XDNA 2 NPU support.

Select a rectangle on your screen, recognize the text and copy it to the
clipboard. This fork keeps NormCap's interface and adds interchangeable OCR
engines, CPU fallback and configurable background operation.

## Features

- Nemotron OCR v2 with BF16 inference on compatible AMD XDNA 2 NPUs.
- Nemotron CPU inference and the existing Tesseract backend.
- Local processing, with no cloud OCR or continuous screen capture.
- Optional system tray mode and control over how long models stay loaded.
- Persistent compiled-model caching across launches.

## Installation

Follow the [Linux installation and setup guide](NEMOTRON.md) for dependencies,
model downloads, AMD runtime setup and model compilation.

NPU support requires compatible hardware, firmware, drivers and the AMD
runtime. Models must be prepared before the first NPU capture. The upstream
PyPI and Flatpak packages do not include this fork's changes.

## Basic use

1. Launch your installed copy of this fork.
2. Open the gear menu before selecting a region.
3. Under **OCR and background**, choose **Engine → Nemotron OCR v2 (English)**
   and **Nemotron execution → NPU** or **Automatic**.
4. Close the menu and drag a rectangle around the text.
5. Paste the copied result into another application.

Choose **CPU** to run Nemotron without NPU acceleration, or select
**Tesseract** to use its installed language packs. **Allow CPU fallback**
controls whether an NPU failure retries on CPU.

By default, NormCap exits after a capture and releases its OCR worker.

## Background mode

1. Open the gear menu and enable **Keep in system tray**.
2. Reopen the menu and select **OCR and background → Model retention**.
3. Choose **Keep loaded** for quicker repeated captures, or choose to release
   models after a capture or an inactivity timeout.

The background controls become available after tray mode is enabled. Click
the tray icon for another capture. Choose **Exit** from its menu to release
models and close NormCap. **Start at login** is optional and disabled by default.

NPU startup may ask for permission to temporarily raise the worker's
locked-memory allowance. The allowance ends when the worker exits. Keeping
a worker loaded avoids another request until that worker is released.

## Notes

- NPU execution has been verified on a Ryzen AI 9 HX PRO 370. The Linux
  integration remains experimental, especially outside AMD's supported setup.
- This Nemotron export is the English model. Use Tesseract language packs
  for other scripts.
- Recognition errors remain, particularly with small punctuation, URLs and
  long identifiers. Check the output before using it as code or a link.
- Models stay on disk for reuse. Captures are processed locally without
  screenshot history. Desktop notifications and clipboard managers can
  retain recognized text independently.

See the [validation results](docs/nemotron-validation.md) for hardware evidence,
accuracy comparisons, performance measurements and known limitations.

## Credits and license

Based on **NormCap** by [dynobo and contributors](https://github.com/dynobo/normcap).
Upstream history and attribution are preserved under [GPL-3.0-or-later](LICENSE).
Nemotron models and AMD runtime components have separate terms described in
[the setup guide](NEMOTRON.md#testing-and-licensing).
