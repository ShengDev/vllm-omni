# SPDX-License-Identifier: Apache-2.0
"""Recompute 4x Ascend H3 Image HTTP, engine, memory and parity results offline."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import geometric_mean, median

from PIL import Image

ROOT = Path(__file__).resolve().parent
COMMITS = dict(
    A="608da02ed0ddb6d28fb640fd4603034b8751bb87",
    B="da57f962559a95c012a9da871ae4f869d6500ed2",
)
PIPE = dict(
    A="c1ae90d8b7b9cd6320b52d3447cd47b5b4ff414476f07df36ad6bf3b1c5a4bde",
    B="a6d3690cdfca653a185070e8e8605a22e47029d2a37621b270bafdab6a0c7f3a",
)
ORDER = "A123 B123".split()
CASES = ["t2i_4736x3552", "t2i_1024", "edit_2048"]
KEYS = (
    "image_pixels",
    "num_inference_steps",
    "e2e_request_latency_s",
    "diffusion_exec_s",
)
SIZES = ["4736x3552", "1024x1024", "2048x2048"]


def read(f):
    return json.loads(f.read_text())


def check(folder, ref):
    d = read(folder / "results.json")
    arm = folder.name[0]
    assert (
        d["exit"] == 0
        and d["base_head"] == COMMITS[arm]
        and d["pipeline_sha256"] == PIPE[arm]
    )
    assert (
        d["model"] == "MiniMaxAI/MiniMax-H3-Image" and d["hardware"] == ref["hardware"]
    )
    assert d["checkpoint"] == "57f313e135ccfdec4e7e6de9b7ba4579c2b7c663"
    cfg = dict(
        npu_vae_tile_graph=True,
        npu_vae_tile_streams=4,
        npu_vae_encoder_precision="fp32",
    )
    assert d["additional_config"] == cfg
    assert d["log_counts"] == dict(
        ascend=0 if arm == "A" else 4, sdpa=4, hccl=4, shmem=0, graph_disabled=0
    )
    with (folder / "hbm_mib.csv").open() as f:
        hbm = [[int(r[f"rank{i}"]) for i in range(4)] for r in csv.DictReader(f)]
    assert d["rank_peaks_mib"] == list(map(max, zip(*hbm)))
    assert d["peak_sum_mib"] == max(map(sum, hbm))
    with (folder / "session_mib.csv").open() as f:
        obs = list(csv.DictReader(f))
    assert len(obs) > 10
    for field in ("rank", "other"):
        d[field] = max(int(s[f"{field}{i}"]) for i in range(4) for s in obs)
    with (folder / "hbm_mib.csv").open() as f:
        d["request_device"] = max(
            int(row[f"rank{i}"])
            for row in csv.DictReader(f)
            if float(obs[0]["relative_second"])
            <= float(row["relative_second"])
            <= float(obs[-1]["relative_second"])
            for i in range(4)
        )
    samples = d["samples"]
    assert len(samples) == 30
    ctr = {0: dict.fromkeys(KEYS, 0)}
    for line in (folder / "metrics.ndjson").read_text().splitlines():
        m = json.loads(line)
        counts = {m.get(f"vllm_omni:{k}_count") for k in KEYS}
        if len(counts) == 1 and None not in counts:
            ctr[counts.pop()] = {k: m[f"vllm_omni:{k}_sum"] for k in KEYS}
    for i, s in enumerate(samples):
        case = i // 10
        gold = ref["samples"][case * 10 + 1]
        assert (
            s["case"] == CASES[case]
            and s["size"] == SIZES[case]
            and s["seed"] == [42, 42, 1234][case]
        )
        assert s["arm"] == arm and s["warmup"] == (i % 10 == 0) and s["latency_s"] > 0
        assert s["rgb_matches_base"] == (s["rgb_sha256"] == gold["rgb_sha256"])
        s["same_png"] = s["png_sha256"] == gold["png_sha256"]
        if i in ctr and i + 1 in ctr:
            timing = {k: ctr[i + 1][k] - ctr[i][k] for k in KEYS}
            assert (
                timing["image_pixels"] == math.prod(map(int, s["size"].split("x")))
                and timing["num_inference_steps"] == 6
            )
            s.update(timing)
    return d


def values(group, case, key):
    return [
        s[key]
        for d in group
        for s in d["samples"]
        if s["case"] == case and not s["warmup"] and key in s
    ]


def latencies(group, key="latency_s"):
    times = [median(values(group, c, key)) for c in CASES]
    return times + [geometric_mean(times)]


def load():
    ref = read(ROOT / ORDER[0] / "results.json")
    return {
        lab: check(ROOT / lab, ref)
        for lab in ORDER
        if (ROOT / lab / "results.json").is_file()
    }


def stats(runs):
    for name, d in runs.items():
        rows = d["samples"]
        assert all(r["rgb_matches_base"] and r["same_png"] for r in rows)
        print(
            name,
            *[f"{x:.5f}" for x in latencies([d])],
            max(d["rank_peaks_mib"]),
            d["rank"],
            d["other"],
            len(rows),
            sum("diffusion_exec_s" in r for r in rows),
        )
    a = [r for n, r in runs.items() if n[0] == "A"]
    b = [r for n, r in runs.items() if n[0] == "B"]
    if a and b:
        for k in ("latency_s", "e2e_request_latency_s", "diffusion_exec_s"):
            x, y = latencies(a, k), latencies(b, k)
            print(k)
            for u, v in zip(x, y):
                print(f"{u:.5f} | {v:.5f} | {100 * (1 - v / u):+.2f}%")
        for group in (a, b):
            print(
                "HBM",
                max(max(d["rank_peaks_mib"]) for d in group),
                max(d["peak_sum_mib"] for d in group),
                max(d["rank"] for d in group),
            )
            print(
                "Max HTTP",
                *[round(max(values(group, c, "latency_s")), 5) for c in CASES],
            )
    if len(runs) != len(ORDER):
        print("Incomplete", len(runs), "/", len(ORDER))


if __name__ == "__main__":
    stats(load())

    previous, current = read(ROOT / "checks" / "single.json")
    assert previous["revision"] == "6bbc2cd40230a8eb94c7a6e2ecf454a785429a8f"
    assert current["revision"] == COMMITS["B"]
    assert previous["flags"] == current["flags"] and current["flags"]["num-gpus"] == "1"
    assert previous["exit"] == current["exit"] == 0
    assert not previous["vae_triton_selected"] and current["vae_triton_selected"]
    for report in (previous, current):
        assert [s["case"] for s in report["requests"]] == CASES[1:]
    for x, y in zip(previous["requests"], current["requests"], strict=True):
        assert all(x[k] == y[k] for k in ("case", "size", "seed", "rgb_sha256", "png_sha256"))
        sample = ROOT / "checks" / (x["case"] + ".warmup.png")
        assert hashlib.sha256(sample.read_bytes()).hexdigest() == x["png_sha256"]
        with Image.open(sample) as im:
            assert im.format == "PNG" and im.mode == "RGB" and not im.info
            assert im.size == tuple(map(int, x["size"].split("x")))
            assert hashlib.sha256(im.tobytes()).hexdigest() == x["rgb_sha256"]
        print("One device", x["case"], "RGB and PNG match")
