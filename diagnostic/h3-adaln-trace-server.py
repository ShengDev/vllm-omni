import json
import os
from functools import wraps
from pathlib import Path

from vllm_omni.diffusion.cache.exact_projection_cache import tensor_digest
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3AdalnProj
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline
from vllm_omni.entrypoints.cli.main import main

trace_dir = Path(os.environ["H3_TRACE_DIR"])
trace = None


def trace_forward(function):
    @wraps(function)
    def forward(self, request):
        global trace
        config = json.loads((trace_dir / "mode.json").read_text())
        self._prefill_adaln = config["prefill"]
        self.transformer.adaln_cache.clear()
        if not config.get("capture", True):
            return function(self, request)
        trace = {"projections": {}}
        try:
            output = function(self, request)
            trace["pixels"] = tensor_digest(output.output)
            (trace_dir / f'{config["name"]}.json').write_text(json.dumps(trace, indent=2))
            return output
        finally:
            trace = None

    return forward


def trace_references(function):
    @wraps(function)
    def encode(self, *args, **kwargs):
        output = function(self, *args, **kwargs)
        if trace is not None:
            trace["references"] = [tensor_digest(item) for item in output]
        return output

    return encode


def trace_text(function):
    @wraps(function)
    def encode(self, *args, **kwargs):
        output = function(self, *args, **kwargs)
        if trace is not None:
            trace["text"] = [tensor_digest(item) for item in output]
        return output

    return encode


def trace_denoise(function):
    @wraps(function)
    def denoise(self, *args, **kwargs):
        if trace is not None:
            trace["denoise_inputs"] = {name: tensor_digest(kwargs[name]) for name in ("anchors", "target_noise")}
        output = function(self, *args, **kwargs)
        if trace is not None:
            trace["denoised"] = tensor_digest(output)
        return output

    return denoise


def trace_projection(function):
    @wraps(function)
    def project(self, embedding):
        output = function(self, embedding)
        if trace is not None:
            key = f"{self._cache_name}:{tensor_digest(embedding)}"
            trace["projections"][key] = tensor_digest(output)
        return output

    return project


MiniMaxH3ImagePipeline.forward = trace_forward(MiniMaxH3ImagePipeline.forward)
MiniMaxH3ImagePipeline._encode_references = trace_references(MiniMaxH3ImagePipeline._encode_references)
MiniMaxH3ImagePipeline._encode_text = trace_text(MiniMaxH3ImagePipeline._encode_text)
MiniMaxH3ImagePipeline._denoise = trace_denoise(MiniMaxH3ImagePipeline._denoise)
MiniMaxH3AdalnProj._project = trace_projection(MiniMaxH3AdalnProj._project)

if __name__ == "__main__":
    main()
