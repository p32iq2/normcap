# Nemotron validation

The tests below ran on a physical AMD Ryzen AI 9 HX PRO 370 with an XDNA 2
Strix NPU. The host used Debian 13, XRT/amdxdna 2.21.0, firmware 255.0.5.35,
AMD Ryzen AI 1.9.0, ONNX Runtime 1.30.0 and Python 3.12.16. Debian is outside
AMD's documented Ubuntu configuration, so the integration remains experimental.

The [machine-readable summary](nemotron-validation.json) records the results.
Detailed exploratory outputs are preserved in Git history at `0376cdb`.

## NPU execution

| Network | NPU nodes | CPU nodes |
| --- | ---: | ---: |
| Detector | 251 | 1 |
| Recognizer | 132 | 0 |

Both networks produced completed Vitis AI kernel events in ORT profiles.
Full OCR matched the generated `NormCap 2026` sample. The runtime reopened
both saved contexts in separate processes, including a check with the build
environment, compiler cache and original CPU models temporarily unavailable.
Compiled files remained unchanged.

The user also ran AMD's GEMM, latency and throughput diagnostics successfully
in Default power mode. Their reported TOPS are separate from OCR performance.

## Accuracy

The original 14 cases contain 1,277 reference characters. They include
rendered websites, source code, terminals, small text, a wide line and upstream
screenshots. Twelve additional examples contain 498 characters and cover URLs,
identifiers, code and punctuation in different fonts and light/dark themes.

| Examples | CPU errors | NPU before correction | NPU after correction |
| --- | ---: | ---: | ---: |
| Original 14 | 24 (1.88%) | 39 (3.05%) | 28 (2.19%) |
| Additional 12 | 30 (6.02%) | 38 (7.63%) | 30 (6.02%) |

The NPU path uses centerness to filter candidates and detection probability
to rank overlapping boxes, following NVIDIA's
[pinned reference pipeline](https://huggingface.co/nvidia/nemotron-ocr-v2/blob/0e83e83f17943524b90afa6c0fd82ac2bc1a40ca/nemotron-ocr/src/nemotron_ocr/inference/pipeline_v2.py).
The CPU path retains its established ordering because changing it worsened
additional examples. A fresh CPU run reproduced every original output.
Both neural networks remain on the NPU after the correction.

These are small development sets. Some individual examples worsened,
including a dark identifier and one punctuation sample. The results do not
establish general production accuracy. Verify recognized code, URLs and
identifiers before use.

## Performance

The initial run, before the confidence correction, measured OCR from an
in-memory QImage. It excluded interpreter startup, selection UI, permission
prompts, notifications and clipboard transfer. OS page caches were not cleared.

| Engine | Init | First OCR including init | Warm median | Peak host RSS |
| --- | ---: | ---: | ---: | ---: |
| Nemotron BF16 NPU | 966 ms | 1.564 s | 572 ms | 1,813 MiB |
| Nemotron FP32 CPU | 247 ms | 2.285 s | 1.947 s | 2,185 MiB |
| Tesseract 5.5.0 | 11 ms | 124 ms | 74.5 ms | 81 MiB |

On-demand worker captures took 5.25–6.21 seconds including authorization,
startup and release. A retained worker's second capture took 537 ms.
The detector compiled at optimization level 3 in about 33 minutes while the
recognizer compiled concurrently. A retry reused completed compiler work in
5.83 seconds. Normal captures load saved contexts.

## Lifecycle and fallback

The NPU worker needed a 272 MiB spill buffer and used a temporary 512 MiB
locked-memory allowance. The parent kept an 8 MiB limit before and after
captures. On-demand workers exited, a retained worker was reused, and forced
termination released its resources. No permanent limit change was installed.

With a missing deployment, strict NPU mode reported a repair command.
Configured fallback retried in a fresh CPU worker with an 8 MiB limit.
Both failed NPU workers exited.

## Reproduce

Use the installation and model preparation steps in [the Linux guide](../NEMOTRON.md).
Install Pillow and DejaVu fonts for the benchmark and pytest/pytest-qt for tests.
The build environment also needs ONNX for context-format tests.

```sh
python -m tests.benchmark_ocr cpu > /tmp/normcap-cpu.json
python -m tests.benchmark_ocr npu --compare-cpu /tmp/normcap-cpu.json
python -m tests.benchmark_ocr tesseract
python -m tests.benchmark_ocr cpu --validation > /tmp/normcap-validation-cpu.json
python -m tests.benchmark_ocr npu --validation --compare-cpu /tmp/normcap-validation-cpu.json
NORMCAP_TEST_MODELS=1 python -m pytest -o addopts= tests/tests_detection/test_neural*
```

Use the appropriate CPU or AMD environment for each engine. Set
`NORMCAP_TEST_NPU=1` only when testing deployed contexts on actual hardware.
Real compositor and clipboard integration tests need an accessible desktop.
