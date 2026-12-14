These reports came from real CPU, NPU and Tesseract runs of
`python -m tests.benchmark_ocr`. They use the same 14 development cases and
1,277 reference characters. `npu.json` includes differences from the CPU
baseline as well as errors against the ground truth in `tests/benchmark_ocr.py`.

`validation.json` records the hardware and the separate deployment, fallback
and process cleanup checks. Timings in the benchmark reports exclude Python
startup, screen selection, authorization and clipboard transfer. The measured
worker lifecycle timings include authorization and process startup. The NPU
made more recognition errors than CPU on these cases. These are development
measurements from one host, and the samples were used during implementation.

The original `cpu.json`, `npu.json` and `tesseract.json` retain the initial
measurements. `confidence-comparison.json` contains the paired box-ranking
experiment on those images and twelve new examples. `confidence-installed.json`
verifies the selected NPU correction using the installed package. The selected
change preserves CPU ranking. `accuracy-components.json` records the separate
detector/recognizer comparison used to locate the error increase.

The extra images can be regenerated with `tests.validation_ocr.cases`. Run
`python -m tests.benchmark_ocr npu --validation` to benchmark them. The
confidence correction changed the original NPU CER from 3.05% to 2.19%, with
some individual regressions. It did not change model weights or compile new
NPU graphs.
