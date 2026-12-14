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
