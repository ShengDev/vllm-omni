# Review follow-up CUDA validation

Omni commit `dcd23cd80c6825f26858949a1f43f98239aa5a0b` ran on one NVIDIA L20X with vLLM 0.34.0, PyTorch 2.14.0+cu130 and driver 570.133.20. The checkpoint indices, request inputs, and inference settings match the original prefill run. Follow the [benchmark commands](../README.md#serve-and-measure) and the accompanying request records to reproduce this run. The generated PNGs are losslessly compressed.

| Workload | First request (s) | Warm P50 (s) | Measured outputs pixel-identical to `78c12ae10` |
| --- | ---: | ---: | ---: |
| Text-to-image | 7.309 | 5.800 | 3/3 |
| Single-reference editing | 6.994 | 6.093 | 3/3 |

Both workloads completed all five requests, including their first two warmup requests. Peak whole-device sampled memory was 8.97 GiB.
