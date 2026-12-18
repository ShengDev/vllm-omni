# Five changes for MiniMax-H3-Image on Ascend

[PR #11379](https://github.com/vllm-project/vllm-omni/pull/11379) · [A/B verifier](verify.py)

## Final revision

A is the [upstream merge base](https://github.com/vllm-project/vllm-omni/commit/608da02ed0ddb6d28fb640fd4603034b8751bb87). B is the [five-change candidate](https://github.com/ShengDev/vllm-omni/commit/3254111194ed40b734bb86ea38b6874cb60174aa). All tracked files in the runtime package matched their Git blobs before the run. This controls for unrelated changes on main. The previous seven-change result belongs to a different revision.

All four servers used the same allocation of four 64 GiB Ascend 910B1 devices. The order was [A1](A121/results.json), [B1](B121/results.json), [B2](B221/results.json), [A2](A221/results.json). The numbers in the directory labels identify runs. Each server handled one warm-up followed by nine timed requests for each case. The combined numbers pool 18 timed requests per revision and case. HTTP elapsed time runs from just before the single-client POST through receipt of the full response, including the reference upload on edits. It excludes startup, warm-up, client JSON parsing, decoding and file writes.

| Workload | Base HTTP P50 / max (s) | Five changes HTTP P50 / max (s) | P50 reduction |
| --- | ---: | ---: | ---: |
| 4736 × 3552 generation | 11.11981 / 11.56385 | 11.21733 / 11.51985 | **−0.88%** |
| 1024 × 1024 generation | 2.46371 / 2.60805 | 2.36304 / 2.46939 | **4.09%** |
| 2048 × 2048 edit | 4.30068 / 4.60398 | 4.29610 / 4.60676 | 0.11% |
| Geometric mean of P50s | 4.90239 | 4.84705 | **1.13%** |

Large generation took 97.5 ms longer at P50. Editing was close to flat. The aggregate HTTP reduction was comparable to the spread between baseline server starts (4.93560 and 4.87373 s). The geometric mean of engine medians fell 2.62% and diffusion execution fell 3.41%. These counters overlap. Maxima cover 18 timed requests per workload and revision.

| Sampled memory (MiB) | Base | Five changes | Saved |
| --- | ---: | ---: | ---: |
| Highest per-device HBM | 60,783 | 60,426 | 357 |
| Highest simultaneous sum across four devices | 242,857 | 241,417 | 1,440 |
| Highest per-device service process memory in the request window | 57,259 | 56,901 | 358 |

All 120 images, including warm-ups, match the following model-generated PNGs in both decoded RGB and PNG SHA-256. The files are identical to the earlier archive, so they are stored once. [Large generation](../d19325f/B3/t2i_4736x3552.png) · [1024² generation](../d19325f/B3/t2i_1024.png) · [Edit](../d19325f/B3/edit_2048.png). The test host performed the byte comparisons. See [recomputed measurements](results.txt) and [candidate file hashes](checks/sha256.txt).

The server counters in each `metrics.ndjson` are cumulative. With concurrency one, adjacent complete snapshots give per-request elapsed times. `verify.py` checks step and pixel counts against each request. The engine and diffusion counters measure overlapping portions of a request. They do not isolate VAE, HCCL or DiT time. Device memory is sampled from `npu-smi info` across startup through shutdown. Each `hbm_mib.csv` reports ranks in allocation order with relative time. The total peak is the largest sum within a single poll. The session files separate the service process tree and other device processes in the request window. Sampling may miss short peaks.

## Previous per-change measurements

See [factorial contrasts and residency pairs](../six-919ef95/README.md#factorial-comparison) and [earlier within-server tests](../ablation-d19325f/README.md#same-server-pairs). The V arm in the factorial experiment has the same implementation as the five-change revision in this comparison. Its earlier samples are kept separate from the final A/B.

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

## Regression checks

The [CPU output](checks/cpu.txt) and [device output](checks/device.txt) used the V implementation. These tests passed on the same runtime and test sources as the five-change commit. The A2 tests ran during the earlier V experiment. The CPU tests ran again for this comparison. See [local pre-commit output](checks/precommit.txt). These commands ran from the source checkout.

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
