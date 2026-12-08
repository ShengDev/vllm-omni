# H3-Image AdaLN step reuse validation

Omni `840ea72270e5a7b002f8386f1f8207692fff5465` was tested on one NVIDIA L20X with driver 570.133.20, vLLM 0.34.0, PyTorch 2.14.0+cu130, and Transformers 5.20.2. The checkpoint index hashes are in [after-checkpoint-index.sha256](after-checkpoint-index.sha256).

Both arms used one service and one loader with native BF16 weights, exact AdaLN caching, and rank-local layerwise offload. The validation launcher alternates the previous prefill and denoise preparation with the candidate's embedding and digest reuse. The projection arithmetic and serving settings are shared by both arms. The client generates a synthetic conditioning image, sends 2048×2048 requests at six steps and concurrency one, and records two warmups plus three measured requests per arm and workload. The output files are generated PNGs. The images were losslessly repacked for transfer and checked against the request RGB hashes.

- [Paired images and raw measurements](after/)
- [Conditioning image](after/reference.png)
- [Results and prompts](after/results.json)
- [Digest instrumentation and engine timings](after/server.log)
- [Verification report](report.txt)

With the candidate checkout on `PYTHONPATH` and the validated checkpoint available, run the following from this evidence directory.

```bash
mkdir -p replay/after
export H3_PLAN_MODE_PATH=$(mktemp)
printf '%s\n' after > "$H3_PLAN_MODE_PATH"
python serve_probe.py serve MiniMaxAI/MiniMax-H3-Image --omni --num-gpus 1 \
  --host 127.0.0.1 --port 8000 --stage-init-timeout 720 --init-timeout 960 --log-stats --host-weight-runtime-mode disabled \
  --diffusion-offload-config '{"mode":"layer","components":["dit","text_encoder"],"layer_options":{"dit":{"weight_transfer":"rank-local","resident_layers":1}}}' \
  --cache-config '{"minimax_h3_adaln_cache":true,"minimax_h3_adaln_offload":true}' \
  > replay/after/server.log 2>&1 &
```

After the server is ready, run the client and report calculation.

```bash
python client.py 8000 replay/after/results.json
python report.py replay
```

To recompute the checks from the captured files, run `python report.py .`.
