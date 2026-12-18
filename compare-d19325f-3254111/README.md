# MiniMax-H3-Image on four Ascend 910B1 devices

[PR #11379](https://github.com/vllm-project/vllm-omni/pull/11379) · [All timings and peaks](results.txt) · [Offline verifier](verify.py) · [Regression checks](../d19325f/checks)

## Comparison

A is the upstream merge base `608da02ed0ddb6d28fb640fd4603034b8751bb87`. B is the [seven-change PR](https://github.com/ShengDev/vllm-omni/commit/d19325ff7e618270751cb671683049ed59e9b6d5). The only subsequent change for `6bbc2cd40230a8eb94c7a6e2ecf454a785429a8f` is the deployment guide. V is the local five-change comparison `3254111194ed40b734bb86ea38b6874cb60174aa`. Recreate its runnable package by applying [trim.patch](../six-919ef95/factorial/trim.patch) and then [V.patch](../six-919ef95/factorial/V.patch) to B. V removes the NZ weight layout and encoder residency together. All tracked files in each runtime package matched the corresponding Git blobs before launch.

We kept one scheduler allocation, the four devices, HCCL, Ulysses 4, four VAE streams, graph replay, BF16, six steps and concurrency one fixed. Each server handled one warm-up and nine measured HTTP requests per workload. Each version ran in each position once. Each cell below links to a server's records and shows the geometric mean of three HTTP medians in seconds.

| Round | Order | A · Base | B · Seven | V · Five | B reduction vs A | B reduction vs V |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | A B V | [4.96542](A122/results.json) | [4.78600](B122/results.json) | [4.80576](V122/results.json) | 3.61% | 0.41% |
| 2 | B V A | [5.06384](A222/results.json) | [4.77165](B222/results.json) | [4.67171](V222/results.json) | 5.77% | −2.14% |
| 3 | V A B | [4.88391](A322/results.json) | [4.79599](B322/results.json) | [4.88875](V322/results.json) | 1.80% | 1.90% |

## Pooled results

Pool all 27 timed requests per workload and version before taking the median. Aggregate latency is the geometric mean of the three medians. The verifier also reports the geometric mean of within-round ratios as a sensitivity check. These are different estimators.

| Metric | A · Base | B · Seven | V · Five | B reduction vs A | B reduction vs V |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4736 × 3552 generation HTTP P50 (s) | 11.10212 | 10.92879 | 10.98800 | 1.56% | 0.54% |
| 1024 × 1024 generation HTTP P50 (s) | 2.50366 | 2.33475 | 2.37287 | 6.75% | 1.61% |
| 2048 × 2048 editing HTTP P50 (s) | 4.34973 | 4.30350 | 4.22927 | 1.06% | −1.76% |
| HTTP aggregate (s) | 4.94479 | 4.78863 | 4.79534 | 3.16% | 0.14% |
| Engine aggregate (s) | 4.63670 | 4.42153 | 4.45615 | 4.64% | 0.78% |
| Diffusion execution aggregate (s) | 4.55624 | 4.35490 | 4.38381 | 4.42% | 0.66% |
| Peak per device (MiB) | 60,777 | 60,164 | 60,419 | 613 MiB | 255 MiB |
| Peak simultaneous sum (MiB) | 242,848 | 240,495 | 241,409 | 2,353 MiB | 914 MiB |
| Service peak on one device (MiB) | 57,259 | 56,667 | 56,901 | 592 MiB | 234 MiB |

Seven changes beat the merge base in all three rounds. Against five changes, the HTTP difference is small and changes sign. The seven-change version had lower per-device peaks and lower engine medians aggregated across workloads in all three rounds. The two extra changes cannot be individually credited from this experiment. See the [separate factorial comparison](../six-919ef95/README.md#factorial-comparison).

In the [earlier single-server comparison](../d19325f/README.md#results), five timed requests per workload gave a 7.73% HTTP reduction. For editing, the median per-request difference between HTTP and engine time went from 385.1 ms to 188.8 ms there. It went from 353.9 ms to 460.1 ms here. The residual includes transfer and response handling as well as other work outside the engine. It cannot identify a single cause. Three independent server starts per version still leave uncertainty.

All 270 images, including 27 warm-ups, matched the [archived model outputs](../d19325f/B3/) in RGB and PNG SHA-256. The host compared the decoded bytes to the first measured A image per workload. The archived images are generated samples for regression testing. The [pre-commit log](precommit.txt) covers the documentation-only follow-up.

The server counters in each `metrics.ndjson` are cumulative. With concurrency one, adjacent complete snapshots give per-request elapsed times. `verify.py` checks step and pixel counts against each request. The engine and diffusion counters measure overlapping portions of a request. They do not isolate VAE, HCCL or DiT time. Device memory is sampled from `npu-smi info` across startup through shutdown. Each `hbm_mib.csv` reports ranks in allocation order with relative time. The total peak is the largest sum within a single poll. The session files separate the service process tree and other device processes in the request window. Sampling may miss short peaks.

## Reproduce

Use the [pinned model](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/tree/57f313e135ccfdec4e7e6de9b7ba4579c2b7c663), including its examples. Generated images are parity artifacts only. The prompt for both generations is `Documentary photograph of a lighthouse keeper on a cliff at dawn, Kodak Portra 400` with seed 42. Use the checkpoint's `examples/reference1.png` and `examples/prompt.edit.txt` with seed 1234 for the edit. The [previous setup](../d19325f/README.md) includes input hashes and library details. Use the same vLLM 0.35.0+empty, vLLM Ascend 0.30.0.post2.dev232+ge1ee54b6c, torch 2.13.0+cpu, torch_npu 2.13.0.post1 and CANN 9.3.0.P253 environment across runs.

After sourcing CANN, set MODEL_PATH to the model snapshot and PORT to a free local port. Use the scheduler-provided device list. Launch from the selected checkout with the same libraries and default AdaLN staging on both sides.

```bash
export HCCL_DETERMINISTIC=true TASK_QUEUE_ENABLE=1 ASCEND_LAUNCH_BLOCKING=0
export HCCL_NPU_SOCKET_PORT_RANGE=auto OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True NPU_SHMEM_SYMMETRIC_SIZE=335544320
python -m vllm_omni.entrypoints.cli.main serve "$MODEL_PATH" --omni \
  --host 127.0.0.1 --port "$PORT" --served-model-name MiniMaxAI/MiniMax-H3-Image \
  --num-gpus 4 --tensor-parallel-size 1 --usp 4 --text-encoder-tp-size 4 \
  --diffusion-attention-backend TORCH_SDPA --init-timeout 1800 \
  --additional-config '{"npu_vae_tile_graph":true,"npu_vae_tile_streams":4,"npu_vae_encoder_precision":"fp32"}'
```

Run the [sampler](../d19325f/sample_hbm.sh) in parallel and use a fresh client output directory per run. From this evidence directory, use `python client9.py --url "http://127.0.0.1:$PORT" --model-path "$MODEL_PATH" --out "$OUT"`.

For the archived records use Python 3.10+ with assertions enabled. Run `python verify.py`. The actual RGB comparisons ran on the test machine. The scripts recheck the recorded hashes, request order and timing summaries.
