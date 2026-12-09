# MiniMax-H3-Image CUDA Nightly comparison

The benchmark used a shared NVIDIA L20X machine with the 570.133.20 driver. Both engines used the same physical device set within each comparison. The single-GPU comparison used one L20X with zero resident layers in both DiT and the text encoder and online AdaLN precomputation. The four-GPU comparison used four L20X, resident DiT TP4 with USP1, and text encoder TP4. The one- and four-GPU results use the existing H100-tagged Nightly workloads.

- Omni source at `c2ff5ca3d17848e76e605097fe5e9700a7a0d84c` for the single-GPU pair. The four-GPU benchmark ran the same CUDA model path at `27271b990e10e0019053421df7066e5b27704ceb` with the final manifest's AdaLN cache setting applied. BF16 packing is disabled in the four-GPU case.
- vLLM 0.34.0, PyTorch 2.14.0 and Triton 3.8.0 for Omni. SGLang 1.0.0 and PyTorch 2.14.1 for the comparison.
- Model `MiniMaxAI/MiniMax-H3-Image`. Shared checkpoint fingerprints are `b3d478fb7d5fcb432d377cae77fd125b876eb4cbc9834c86e6fb8f5d2613af68` for model_index.json, `067f163d406bc30980a618e87318c2de1dc4bfa6fcbc26c420988c77074467fb` for the DiT weights index, and `06c952c569285870b811989b794b9766493e280fb77fbcb957fc4e5fcf25403a` for the text encoder weights index.
- 2048×2048 output, six steps, guidance 1, seed 42 and CPU RNG. The edit task receives one synthetic 1024×1024 reference. Two warmup requests precede 10 requests at concurrency 1 and 32 requests at concurrency 16.
- Image quality was checked separately with fixed prompts, seeds 42 and 43, and the synthetic reference in each topology directory. Original PNG samples are grouped by engine or Omni switch state. The PNGs and per-cell JSON files can be inspected individually.

## Reproduce the timed workloads

Run Omni through the repository's benchmark entry point. Use the card marker for the profile under test.

```bash
python -m pytest -sv tests/dfx/perf/scripts/run_benchmark.py \
  --test-config-file tests/dfx/perf/tests/test_minimax_h3_image_vllm_omni.json \
  --run-level full_model -m "full_model and diffusion and cuda and H100 and cards_1"
```

Use the same command with `cards_4` to select four resident GPUs. The measured runs pointed model and GPT-2 tokenizer identifiers at predownloaded copies.

SGLang single-GPU launch options.

```bash
sglang serve --model-type diffusion --backend sglang \
  --model-path MiniMaxAI/MiniMax-H3-Image --served-model-name MiniMaxAI/MiniMax-H3-Image \
  --num-gpus 1 --tp-size 1 --ulysses-degree 1 --ring-degree 1 \
  --enable-torch-compile false --enable-breakable-cuda-graph false \
  --disable-conditioning-cache --component-attention-backends.transformer fa \
  --minimax-h3-adaln-online true \
  --component-residency all=resident transformer=layerwise-offload text_encoder=layerwise-offload \
  --layerwise-resident-layers transformer=0,text_encoder=0
```

SGLang four-GPU launch options.

```bash
sglang serve --model-type diffusion --backend sglang \
  --model-path MiniMaxAI/MiniMax-H3-Image --served-model-name MiniMaxAI/MiniMax-H3-Image \
  --num-gpus 4 --tp-size 4 --ulysses-degree 1 --ring-degree 1 --encoder-parallel fold \
  --enable-torch-compile false --enable-breakable-cuda-graph false \
  --disable-conditioning-cache --component-attention-backends.transformer fa \
  --minimax-h3-adaln-online false --component-residency all=resident
```

Run the Omni benchmark client against each SGLang server, with its port and the appropriate dataset and concurrency.

```bash
python -m vllm_omni.entrypoints.cli.main bench serve --omni \
  --host 127.0.0.1 --port 30000 --endpoint /v1/images/generations \
  --model MiniMaxAI/MiniMax-H3-Image --tokenizer gpt2 --dataset-name random \
  --request-rate inf --num-prompts 10 --num-warmups 2 --max-concurrency 1 \
  --random-input-len 32 --random-output-len 1 --random-range-ratio 0.0 \
  --percentile-metrics e2el --save-result --save-detailed \
  --extra-body '{"size":"2048x2048","num_inference_steps":6,"seed":42,"generator_device":"cpu","quality":"lossless","output_format":"png"}'
```

Select concurrency 16 with 32 prompts. For editing use `/v1/images/edits`, `--dataset-name random-mm`, `--random-mm-base-items-per-request 1`, `--random-mm-num-mm-items-range-ratio 0`, `--random-mm-limit-mm-per-prompt '{"image":1}'`, and `--random-mm-bucket-config '{"(1024, 1024, 1)":1.0}'`.

## Four-GPU image comparisons

The four-GPU image comparisons used the same four devices, model weights,
prompts, and seed. Each reported case is a 2048×2048 PNG.

- `quality-off`, `quality-vae`, and `quality-vae-text` contain the samples
  taken after running the two concurrency-1 benchmarks. The two edit
  responses differed across process starts. Even with both switches off,
  the edit responses after the benchmarks and those from a fresh server
  differed at SSIM 0.965522 and 0.973315. The text-to-image outputs were exact.
  The paired control metrics are in `stock-repeat-comparison.json`.
- `cold-plain` and `cold-vae` contain the same requests run directly after
  startup. In these runs, the recorded initial noise, reference-image
  latents, text conditions, denoising velocities, and latents before VAE
  decoding all matched for the four seeded requests.
- The fixed-input probe runs both variants within a request using the same
  encoded text, reference latent, and noise. All four denoising results
  are bitwise equal with and without text reuse. The final PNG metrics
  compare the original per-tile CUDA graph decode with batched decode and
  fused assembly.

| Four-GPU fixed-input sample | Seed | SSIM | PSNR (dB) |
| --- | ---: | ---: | ---: |
| Text-to-image | 42 | 0.998960 | 56.40 |
| Text-to-image | 43 | 0.999319 | 56.57 |
| Image editing | 42 | 0.998623 | 57.86 |
| Image editing | 43 | 0.999120 | 56.31 |

## Final vLLM 0.35.0 runs

The final Nightly timings use Omni `dfe5be3f314c5415acf12a44ac2468455a38e3b7`, CUDA 13.2, PyTorch 2.14.0+cu132, cuDNN 9.25.1, and the official vLLM 0.35.0 build at `4cc0dd4cb`. Both sides use this version of the benchmark client. SGLang serves the model with version 1.0.0. Each one- or four-GPU pair used the same physical L20X device set. The profiles and workload commands above apply to these runs.

The two `vllm035` directories contain the exact localized Nightly configurations, raw per-request benchmark records, runtime identifiers and the paired comparison JSON. Per-request allocator memory is carried in the Omni JSON. The SGLang samples also include device-level NVML peaks. These are different measurement scopes.

For the final four-GPU quality comparison on 0.35, the benchmark completed before a separate server ran the fixed-input probe. The probe executes each request with one text and reference encoding. It runs both denoise and decode paths using this same conditioning. The `latents.log` file records bitwise equality of all four denoise outputs. The original and optimized PNGs and the exact score table are in `vllm035/4gpu/fixed-input-off` and `vllm035/4gpu/fixed-input-on`.

The temporary `fixed-input-probe.patch` is included to reproduce this measurement. Apply it on a separate source checkout at the reported candidate commit. Create `/tmp/h3-fixed-input-proof/fixed-input-off`, start the four-GPU case and submit the four 2048×2048 six-step quality requests with a CPU generator. The fixed reference PNG is in the same directory as the patch. The server records the original output and emits the optimized output through the normal HTTP response.

The fixed image prompts were:

| Sample | Prompt |
| --- | --- |
| Text-to-image seed 42 | A red bicycle on an empty sunlit city street at dawn, cinematic photography. |
| Text-to-image seed 43 | A ceramic cup of green tea on a wooden table beside a rainy window. |
| Editing seed 42 | Picture 1: transform the scene into warm golden sunset lighting with soft shadows. |
| Editing seed 43 | Picture 1: change the background to a misty pine forest while keeping the foreground. |
