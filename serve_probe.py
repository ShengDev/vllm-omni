import functools
import os
import time
from pathlib import Path

from vllm_omni.diffusion.cache import exact_projection_cache as exact
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as model_module
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline
from vllm_omni.entrypoints.cli.main import main

mode_path = Path(os.environ["H3_PLAN_MODE_PATH"])
digest = exact.tensor_digest
optimized_prefill = model_module.MiniMaxH3DiTModel.prefill_adaln_projections
denoise = MiniMaxH3ImagePipeline._denoise
counts = {}


def measured_digest(embedding):
    key = f"{embedding.device.type}_hashes"
    counts[key] = counts.get(key, 0) + 1
    return digest(embedding)


def prefill(model, groups):
    start = time.perf_counter()
    if counts["mode"] == "after":
        steps = optimized_prefill(model, groups)
    else:
        embeddings = {}
        for timesteps in groups:
            embedding = model.time_embedder(timesteps)
            embeddings[measured_digest(embedding)] = embedding
        for layer in (*model.blocks, model.final_layer):
            model_module.check_request_cancellation()
            layer.adaln_proj.prefill_projections(embeddings)
        steps = ()
    counts["prepared"] = len(steps)
    counts["prefill_ms"] = (time.perf_counter() - start) * 1000
    return steps


@functools.wraps(denoise)
def request(pipe, *args, **kwargs):
    counts.clear()
    counts["mode"] = mode_path.read_text().strip()
    output = denoise(pipe, *args, **kwargs)
    print(
        f"[AdaLNPlanProbe] mode={counts['mode']} steps={counts.get('prepared', 0)} "
        f"device_hashes={counts.get('cuda_hashes', 0)} host_hashes={counts.get('cpu_hashes', 0)} "
        f"prefill_ms={counts.get('prefill_ms', 0):.3f}",
        flush=True,
    )
    return output


exact.tensor_digest = measured_digest
model_module.tensor_digest = measured_digest
model_module.MiniMaxH3DiTModel.prefill_adaln_projections = prefill
MiniMaxH3ImagePipeline._denoise = request

if __name__ == "__main__":
    main()
