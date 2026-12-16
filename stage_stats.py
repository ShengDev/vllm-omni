# SPDX-License-Identifier: Apache-2.0
"""Recompute server and HTTP latency summaries for the four-arm replay."""

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CASES = ("t2i_4736x3552", "t2i_1024", "edit_2048")
FIELDS = ("diffusion_exec_s", "diffusion_postprocess_s", "stage_gen_time_s", "e2e_request_latency_s")


def increments(path):
    snapshots = {}
    for line in path.read_text().splitlines():
        sample = json.loads(line)
        assert all(k.startswith("vllm_omni:") and isinstance(v, (int, float)) for k, v in sample.items())
        keys = ("num_inference_steps", "image_pixels", *FIELDS)
        count = sample["vllm_omni:e2e_request_latency_s_count"]
        if count > 0 and all(sample.get(f"vllm_omni:{key}_count") == count for key in keys):
            snapshots[count] = {k: sample[f"vllm_omni:{k}_sum"] for k in keys}
    assert sorted(snapshots) == list(range(1, 19)), (path, sorted(snapshots))
    return [
        {k: v - snapshots.get(i - 1, {}).get(k, 0) for k, v in snapshots[i].items()} for i in range(1, 19)
    ]


def load_samples(path):
    data = json.loads(path.read_text())
    server = increments(path.parent / "metrics.ndjson")
    output = {}
    for i, name in enumerate(CASES):
        samples = data["trials"][name]["samples"]
        block = server[6 * i : 6 * (i + 1)]
        pixels = math.prod(map(int, samples[0]["size"].split("x")))
        assert len(samples) == 5
        assert all(row["num_inference_steps"] == 6 and row["image_pixels"] == pixels for row in block)
        for row, timing in zip(block[1:], samples, strict=True):
            row["http_s"] = timing["latency_s"]
            row["http_minus_engine_e2e_s"] = row["http_s"] - row["e2e_request_latency_s"]
        output[name] = block[1:]
    return output


def main():
    runs = {p.parent.name: load_samples(p) for p in sorted(ROOT.glob("[ABCD]*/results.json"))}
    assert runs
    print("| Workload | Metric | " + " | ".join(runs) + " |")
    print("|---|---|" + "---:|" * len(runs))
    for name in CASES:
        for key in (*FIELDS, "http_minus_engine_e2e_s", "http_s"):
            columns = []
            for run in runs.values():
                values = [r[key] for r in run[name]]
                columns.append(f"{statistics.median(values):.4f} / {max(values):.4f}")
            print(f"| {name} | `{key}` | " + " | ".join(columns) + " |")


if __name__ == "__main__":
    main()
