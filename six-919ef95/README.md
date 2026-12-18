# Six changes for MiniMax-H3-Image on Ascend

[PR #11379](https://github.com/vllm-project/vllm-omni/pull/11379) · [A/B verifier](verify.py) · [factorial data](factorial/results.txt) · [residency pairs](factorial/paired-results.txt)

## Final revision

A is the [upstream merge base](https://github.com/vllm-project/vllm-omni/commit/608da02ed0ddb6d28fb640fd4603034b8751bb87). B is the [six-change candidate](https://github.com/ShengDev/vllm-omni/commit/919ef95bfe8484a7e952006618165b6427996284). All tracked files in the runtime package matched their Git blobs before the run. This controls for unrelated changes on main. The previous seven-change result belongs to a different revision.

All four servers used the same allocation of four 64 GiB Ascend 910B1 devices. The order was [A1](A120/results.json), [B1](B120/results.json), [B2](B220/results.json), [A2](A220/results.json). The numbers in the directory labels identify runs. Each server handled one warm-up followed by nine timed requests for each case. The combined numbers pool 18 timed requests per revision and case. HTTP elapsed time runs from just before the single-client POST through receipt of the full response, including the reference upload on edits. It excludes startup, warm-up, client JSON parsing, decoding and file writes.

| Workload | Base HTTP P50 / max (s) | Six changes HTTP P50 / max (s) | P50 reduction |
| --- | ---: | ---: | ---: |
| 4736 × 3552 generation | 11.12907 / 11.28693 | 10.95343 / 11.38034 | 1.58% |
| 1024 × 1024 generation | 2.46338 / 2.57369 | 2.34634 / 2.42651 | 4.75% |
| 2048 × 2048 edit | 4.36923 / 4.51054 | 4.22377 / 4.46387 | 3.33% |
| Geometric mean of P50s | 4.92945 | 4.77032 | **3.23%** |

The maximum observed large-generation latency increased by 93 ms. These are sample maxima over 18 requests per workload and revision. The geometric mean of server-side engine medians decreased 4.21% and diffusion execution decreased 4.27%.

| Sampled memory (MiB) | Base | Six changes | Saved |
| --- | ---: | ---: | ---: |
| Highest per-device HBM | 60,784 | 60,158 | 626 |
| Highest simultaneous sum across four devices | 242,855 | 240,432 | 2,423 |
| Highest per-device service process memory in the request window | 57,259 | 56,631 | 628 |

All 54 timed candidate images and six candidate warm-ups matched the corresponding baseline exactly in decoded RGB and PNG SHA-256. All baseline repeats matched as well.

All 120 images, including warm-ups, match the following model-generated PNGs in both decoded RGB and PNG SHA-256. The files are identical to the earlier archive, so they are stored once. [Large generation](../d19325f/B3/t2i_4736x3552.png) · [1024² generation](../d19325f/B3/t2i_1024.png) · [Edit](../d19325f/B3/edit_2048.png). The test host performed the byte comparisons. See [recomputed measurements](results.txt) and [candidate file hashes](checks/sha256.txt).

The server counters in each `metrics.ndjson` are cumulative. With concurrency one, adjacent complete snapshots give per-request elapsed times. `verify.py` checks step and pixel counts against each request. The engine and diffusion counters measure overlapping portions of a request. They do not isolate VAE, HCCL or DiT time. Device memory is sampled from `npu-smi info` across startup through shutdown. Each `hbm_mib.csv` reports ranks in allocation order with relative time. The total peak is the largest sum within a single poll. The session files separate the service process tree and other device processes in the request window. Sampling may miss short peaks.

## Factorial comparison

This separate allocation used the same workload and launch configuration. T is the trimmed version of [d19325f](https://github.com/ShengDev/vllm-omni/commit/d19325ff7e618270751cb671683049ed59e9b6d5) after applying [trim.patch](factorial/trim.patch). For each arm, apply the indicated subset of [Z](factorial/Z.patch), [H](factorial/H.patch) and [V](factorial/V.patch) to a clean T checkout. Z prepares NZ weights, H keeps the encoder response on the NPU and V enables Triton tile assembly. Applying all three restores the previous PR code, labeled B **only in this experiment**. ZV matches the six-change runtime submitted in this revision. The [manifest](factorial/manifest.json) identifies each modified file and [candidate patch](factorial/candidate-vs-pr.patch) gives the net update from the old PR.

Order was T, B, Z, HV, H, ZV, V, ZH, B, T. Each server handled 3 warm-ups and 27 timed requests, split equally among cases. The two T runs and two B runs are pooled by case. For each optimization, four contrasts hold the other two settings fixed. Each saved percentage equals 100 × (off − on) / off. Each mean below is the arithmetic mean of those four percentages. Positive values favor enabling the change. Contrasts share samples.

| Added | Matched contrasts | HTTP saved | Engine saved | Diffusion execution saved | Device HBM saved (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Z | T→Z, H→ZH, V→ZV, HV→B | 0.15% | 0.92% | 0.96% | 79.75 |
| H | T→H, Z→ZH, V→HV, ZV→B | −0.15% | −0.07% | −0.03% | 48.25 |
| V | T→V, Z→ZV, H→HV, ZH→B | 0.26% | 0.00% | −0.14% | 493.75 |

The [full table](factorial/results.txt) shows per-case and per-run values. V saved 363, 585, 386 and 641 MiB on the device. Z saved 270 and 230 MiB of service memory with V, but added 30 and 34 MiB without V. ZV had a 4.8271 s HTTP geometric mean versus 4.7095 s with all three enabled. The two full-PR restarts measured 4.7770 and 4.6277 s. ZV peaked at 60,222 MiB device-wide versus 60,148 MiB with all three. During the request window the sampled device peaks were 60,145 and 60,148 MiB respectively. All 300 images matched the T reference in decoded RGB and encoded PNG hash.

## Encoder residency

A separate server used the [instrumented patch](factorial/arm17M.patch) on d19325f. It kept NZ preparation and Triton assembly enabled and alternated the full path (F) with the original CPU return path (H in this paired client). Here H means residency **disabled**, unlike the notation in the factorial table. No such controls ship in the PR. Both modes use the same process and read the selector once per request. Each case has one warm-up per mode followed by 20 pairs, with each mode first 10 times. Rank markers verify selection, SDPA dispatch, VAE assembly, text reuse and preprocessing overlap.

| Workload | Median paired HTTP saving with residency | Middle 50% | Faster |
| --- | ---: | ---: | ---: |
| 4736 × 3552 generation | −43.7 ms | −170.1 to 102.8 ms | 8/20 |
| 1024² generation | 30.2 ms | −12.6 to 42.6 ms | 12/20 |
| 2048² edit | −15.6 ms | −66.1 to 87.8 ms | 9/20 |

The [results](factorial/paired-results.txt) show geometric means of 4.81559 s with residency and 4.81620 s without. All 126 outputs matched the T reference. The allocator is shared, so this experiment does not identify per-mode memory. For the other four changes see the [previous paired experiment](../ablation-d19325f/README.md#same-server-pairs), which used the old PR with residency enabled.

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

Run the [sampler](../d19325f/sample_hbm.sh) in parallel and use a fresh client output directory per run. From this evidence directory, use `python client9.py --url "http://127.0.0.1:$PORT" --model-path "$MODEL_PATH" --out "$OUT"`. For the residency pairs only, export `H3_ABLATION_DIR="$(mktemp -d /dev/shm/h3bench.XXXXXXXXX)"` before starting the patched service. Use `factorial/pair19.py` with the same arguments from the same host and environment. Only one local client may issue requests during that run.

For the archived records use Python 3.10+ with assertions enabled. Run `python verify.py`, `python factorial/verify.py` and `python factorial/pairs.py`. The actual RGB comparisons ran on the test machine. The scripts recheck the recorded hashes, request order and timing summaries.

## Regression checks

The [CPU output](checks/cpu.txt) and [device output](checks/device.txt) used the ZV implementation. The only subsequent change to the candidate was the deployment guide. See [local pre-commit output](checks/precommit.txt). These commands ran from the source checkout.

```bash
python -m pytest -q --disable-warnings --tb=short -p no:cacheprovider \
  tests/diffusion/attention/test_ulysses_a2a_permute.py \
  tests/diffusion/models/minimax_h3/test_minimax_h3_image.py \
  tests/platforms/npu/test_minimax_h3_image_graphs.py \
  tests/diffusion/attention/test_sdpa.py
python -m pytest -q --disable-warnings --tb=short -p no:cacheprovider \
  tests/platforms/npu/test_minimax_h3_image_kernels.py \
  tests/platforms/npu/test_minimax_h3_tile_graph_lifetime.py \
  -m "core_model and npu and A2" --run-level core_model
```
