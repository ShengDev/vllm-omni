# SPDX-License-Identifier: Apache-2.0
"""Re-run the HTTP workload against a server launched with the documented options."""

import argparse
import base64
import hashlib
import io
import json
import statistics
import time
from pathlib import Path

import requests
from PIL import Image

MODEL_ID = "MiniMaxAI/MiniMax-H3-Image"
PROMPT = (
    "Documentary photograph of a lighthouse keeper on a cliff at dawn, Kodak Portra 400"
)


def run_case(session, base, model, case, destination):
    name, size, seed = case
    params = {
        "model": MODEL_ID,
        "prompt": PROMPT,
        "size": size,
        "seed": seed,
        "generator_device": "cpu",
        "num_inference_steps": 6,
        "response_format": "b64_json",
        "output_format": "png",
    }
    edit = name.startswith("edit")
    if edit:
        params["prompt"] = (model / "examples/prompt.edit.txt").read_text().strip()
        with (model / "examples/reference1.png").open("rb") as image:
            start = time.monotonic()
            response = session.post(
                f"{base}/v1/images/edits",
                data=params,
                files={"image": ("reference1.png", image, "image/png")},
                timeout=240,
            )
            latency = time.monotonic() - start
    else:
        start = time.monotonic()
        response = session.post(
            f"{base}/v1/images/generations", json=params, timeout=240
        )
        latency = time.monotonic() - start
    if not response.ok:
        raise RuntimeError(
            f"{name} HTTP {response.status_code}: {response.text[:1500]}"
        )
    outputs = response.json()["data"]
    assert len(outputs) == 1, name
    payload = base64.b64decode(outputs[0]["b64_json"], validate=True)
    with Image.open(io.BytesIO(payload)) as image:
        assert image.format == "PNG" and f"{image.width}x{image.height}" == size
        rgb = image.convert("RGB")
        assert any(low != high for low, high in rgb.getextrema())
        digest = hashlib.sha256(rgb.tobytes()).hexdigest()
    destination.write_bytes(payload)
    result = {
        "case": name,
        "size": size,
        "seed": seed,
        "latency_s": latency,
        "rgb_sha256": digest,
    }
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    data = {}
    with requests.Session() as session:
        session.trust_env = False
        for case in [
            ("t2i_4736x3552", "4736x3552", 42),
            ("t2i_1024", "1024x1024", 42),
            ("edit_2048", "2048x2048", 1234),
        ]:
            name = case[0]
            run_case(
                session,
                args.url.rstrip("/"),
                args.model_path,
                case,
                args.out / (name + ".warmup.png"),
            )
            data[name] = [
                run_case(
                    session,
                    args.url.rstrip("/"),
                    args.model_path,
                    case,
                    args.out / f"{name}.{i}.png",
                )
                for i in range(5)
            ]
    (args.out / "raw.json").write_text(json.dumps(data, indent=2) + "\n")
    print(
        "geomean of workload medians (s)",
        statistics.geometric_mean(
            statistics.median(row["latency_s"] for row in trials)
            for trials in data.values()
        ),
    )


if __name__ == "__main__":
    main()
