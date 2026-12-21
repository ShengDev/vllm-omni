# MiniMax-H3-Image on four Ascend 910B1 devices

[PR #11379](https://github.com/vllm-project/vllm-omni/pull/11379) · [Recomputed results](results.txt) · [Verifier](verify.py)

[A](A129/results.json) is the [upstream merge base](https://github.com/vllm-project/vllm-omni/commit/997f08881a5786baa3b78131c74e2c556378a72d). [B](B129/results.json) is the [measured implementation](https://github.com/ShengDev/vllm-omni/commit/b7270a0250d8a1f4775e97c9f15fe15a3d4945b0). Both runtime packages matched their Git blobs before launch. Both servers ran sequentially in one allocation, with default HCCL and four VAE streams on four 64 GiB Ascend 910B1 devices. Each server handled one warm-up and nine timed requests per case. HTTP time excludes startup, warm-up, client decoding and image checks. This single A/B pair measures the entire PR against its merge base.

| Warm HTTP | Before PR · `997f08881` | After PR · `b7270a025` | P50 reduction |
| --- | ---: | ---: | ---: |
| 4736 × 3552 generation | 11.15553 s | 10.93067 s | 2.02% |
| 1024² generation | 2.50835 s | 2.30234 s | 8.21% |
| 2048² edit | 4.47638 s | 4.20741 s | 6.01% |
| Geometric mean of P50s | 5.00343 s | 4.73090 s | **5.45%** |

Peak HBM per device fell from 60,773 to 60,169 MiB. Peak simultaneous sum fell from 242,844 to 240,410 MiB. The service peak per device during requests fell from 57,259 to 56,631 MiB. The geometric mean of engine medians fell 4.80% and diffusion execution fell 4.24%. The log field `ascend` counts ranks selecting Triton VAE assembly.

All 60 images including six warm-ups matched the [archived generated samples](../d19325f/B3/) in decoded RGB and PNG SHA-256. On the test machine, the first measured A response for each workload was the reference for byte comparisons. The generated images serve only as parity artifacts.

The server counters in each `metrics.ndjson` are cumulative. With concurrency one, adjacent complete snapshots give per-request elapsed times. `verify.py` checks step and pixel counts against each request. The engine and diffusion counters measure overlapping portions of a request. They do not isolate VAE, HCCL or DiT time. Device memory is sampled from `npu-smi info` across startup through shutdown. Each `hbm_mib.csv` reports ranks in allocation order with relative time. The total peak is the largest sum within a single poll. The session files separate the service process tree and other device processes in the request window. Sampling may miss short peaks.

## Reproduce

Use the [pinned model](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/tree/57f313e135ccfdec4e7e6de9b7ba4579c2b7c663), including its examples. Generated images are parity artifacts only. The prompt for both generations is `Documentary photograph of a lighthouse keeper on a cliff at dawn, Kodak Portra 400` with seed 42. Use the checkpoint's `examples/reference1.png` and `examples/prompt.edit.txt` with seed 1234 for the edit. The [previous setup](../d19325f/README.md) includes input hashes and library details. Use the same vLLM 0.35.0+empty, vLLM Ascend 0.30.0.post2.dev232+ge1ee54b6c, torch 2.13.0+cpu, torch_npu 2.13.0.post1 and CANN 9.3.0.P253 environment across runs.

After sourcing CANN, set MODEL_PATH to the model snapshot and PORT to a free local port. Use the scheduler-provided device list. Launch from the selected checkout with the same libraries and default AdaLN staging on both sides.

```bash
export HCCL_DETERMINISTIC=true TASK_QUEUE_ENABLE=1 ASCEND_LAUNCH_BLOCKING=0
export HCCL_NPU_SOCKET_PORT_RANGE=auto OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
python -m vllm_omni.entrypoints.cli.main serve "$MODEL_PATH" --omni \
  --host 127.0.0.1 --port "$PORT" --served-model-name MiniMaxAI/MiniMax-H3-Image \
  --num-gpus 4 --tensor-parallel-size 1 --usp 4 --text-encoder-tp-size 4 \
  --diffusion-attention-backend TORCH_SDPA --init-timeout 1800 \
  --additional-config '{"npu_vae_tile_graph":true,"npu_vae_tile_streams":4,"npu_vae_encoder_precision":"fp32"}'
```

Run the [sampler](../d19325f/sample_hbm.sh) in parallel and use a fresh client output directory per run. From this evidence directory, use `python client9.py --url "http://127.0.0.1:$PORT" --model-path "$MODEL_PATH" --out "$OUT"`.

For the archived records use Python 3.10+ with assertions enabled. Run `python verify.py`. The actual RGB comparisons ran on the test machine. The scripts recheck the recorded hashes, request order and timing summaries.

## Regression checks

[226 CPU tests](checks/cpu.txt) and [22 A2 tests](checks/device.txt) passed on the candidate. See [tested file hashes](checks/tested.sha256) and [local pre-commit output](checks/precommit.txt). The [PR file manifest](checks/pr.sha256) covers all changed files. The CPU tests include ordinary H3 attention and the image SDPA override, ENRC head partitions, and a mocked 310P device. The A2 tests verify that valid tile shapes including 256 × 256 never call the reference assembler. These commands ran from the source checkout.

```bash
python -m pytest -q --disable-warnings --tb=short -p no:cacheprovider \
  tests/diffusion/attention/test_ulysses_a2a_permute.py \
  tests/diffusion/models/minimax_h3/test_minimax_h3_image.py \
  tests/platforms/npu/test_minimax_h3_image_graphs.py \
  tests/diffusion/attention/test_sdpa.py \
  tests/diffusion/models/minimax_h3/test_enrc_ulysses.py \
  tests/diffusion/models/minimax_h3/test_minimax_h3_sla.py \
  tests/diffusion/models/minimax_h3/test_minimax_h3_quantization.py
python -m pytest -q --disable-warnings --tb=short -p no:cacheprovider \
  tests/platforms/npu/test_minimax_h3_image_kernels.py \
  tests/platforms/npu/test_minimax_h3_tile_graph_lifetime.py \
  -m "core_model and npu and A2" --run-level core_model
```

## Extra boundary checks

The [CPU dispatch matrix](checks/test_dispatch.py) exercised DP2, KV precision, BF16 and FP16, Diffusers weights, empty and component-specific quantization, and skipped KV steps. The nine cases check configuration and initialization with stubbed components. See [results](checks/dispatch.txt). These checks do not establish full-model parity for those settings.

The [one-device probe](checks/probe.py) ran separately on a fifth, scheduler-assigned 910B1 during baseline startup. For BF16 and FP32 it checked 256-column Triton output, widths of 257, 384 and 512, and invalid overlap fallback against the reference assembler at zero tolerance. It also exercised NZ conversion guards and format restoration after a simulated cast failure, plus concurrent edit failures and reuse of the text worker. See [results](checks/probe.txt). The missing format setting and LoRA wrapper were simulated. A two-reference edit probe repeated three times checked that CPU vision inputs were released before denoising and the BF16 NPU hidden tensor was released before VAE decode. It ran pipeline control flow with stubbed model stages and weak references. The full-service edit used one reference.

For the additional checks, place the linked scripts outside the source checkout and run them with the measured checkout on PYTHONPATH. Use `python -m pytest -q /path/to/test_dispatch.py` without any visible NPU and `python /path/to/probe.py` with one assigned NPU.
