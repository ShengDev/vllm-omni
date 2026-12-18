# SPDX-License-Identifier: Apache-2.0
"""Recompute 4x Ascend H3 Image HTTP, engine, memory and parity results offline."""

import csv
import json
import math
from pathlib import Path
from statistics import geometric_mean, median

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "manifest.json").read_text())
ORDER = "T119 B119 Z119 HV119 H119 ZV119 V119 ZH119 B219 T219".split()
ARMS = ("T", "Z", "H", "V", "ZH", "ZV", "HV", "B")
COMMITS = {
    a: "d19325ff7e618270751cb671683049ed59e9b6d5"
    if a == "B"
    else "1f7a70d104963f16d0ae24a6d77be20ed7696c3b"
    for a in ARMS
}
PIPE = {
    a: MANIFEST[a]["vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3_image.py"]
    for a in ARMS
}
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
    arm = folder.name[:-3]
    assert d["arm"] == arm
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
    assert d["log_counts"] == dict(ascend=4, sdpa=4, hccl=4, shmem=0, graph_disabled=0)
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
        assert s["rgb_matches_trim"] == (s["rgb_sha256"] == gold["rgb_sha256"])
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


def aggregate(runs):
    groups = {a: [r for r in runs.values() if r["arm"] == a] for a in ARMS}
    scores = {}
    for a, g in groups.items():
        if not g:
            continue
        row = dict(
            http=latencies(g),
            hbm=max(max(r["rank_peaks_mib"]) for r in g),
            session=max(r["rank"] for r in g),
        )
        for key, short in (
            ("e2e_request_latency_s", "engine"),
            ("diffusion_exec_s", "exec"),
        ):
            if all(values(g, c, key) for c in CASES):
                row[short] = latencies(g, key)
        scores[a] = row
    return scores


def comparisons(scores):
    pairs = {
        "Z": [("T", "Z"), ("H", "ZH"), ("V", "ZV"), ("HV", "B")],
        "H": [("T", "H"), ("Z", "ZH"), ("V", "HV"), ("ZV", "B")],
        "V": [("T", "V"), ("Z", "ZV"), ("H", "HV"), ("ZH", "B")],
    }
    for path, items in pairs.items():
        for off, on in items:
            if not {on, off}.issubset(scores):
                continue
            s, t = scores[off], scores[on]
            yield (
                path,
                off,
                on,
                *[100 * (1 - t[k][-1] / s[k][-1]) for k in ("http", "engine", "exec")],
                s["hbm"] - t["hbm"],
                s["session"] - t["session"],
            )


def load():
    ref = read(ROOT / ORDER[0] / "results.json")
    return {
        lab: check(ROOT / lab, ref)
        for lab in ORDER
        if (ROOT / lab / "results.json").is_file()
    }


def report(runs):
    scores = aggregate(runs)
    print("Run   HTTP medians and geomean   card/service/other MiB    RGB/PNG/metrics")
    for name, d in runs.items():
        rows = d["samples"]
        print(
            name,
            *[f"{x:.4f}" for x in latencies([d])],
            max(d["rank_peaks_mib"]),
            d["rank"],
            d["other"],
            sum(r["rgb_matches_trim"] for r in rows),
            sum(r["same_png"] for r in rows),
            sum("diffusion_exec_s" in r for r in rows),
        )
    print(
        "Arm   4K,1K,edit,geomean   savings vs T / B   engine / exec   peak / session MiB"
    )
    for a, r in scores.items():
        print(
            a,
            *[f"{x:.5f}" for x in r["http"]],
            *[
                f"{100 * (1 - r['http'][-1] / scores[b]['http'][-1]):+.2f}%"
                for b in ("T", "B")
                if b in scores
            ],
            *[f"{r[k][-1]:.4f}" for k in ("engine", "exec") if k in r],
            r["hbm"],
            r["session"],
        )
    print("Add   off   on     HTTP%   engine%   exec%   card/session MiB saved")
    rows = list(comparisons(scores))
    for path, off, on, *cols in rows:
        print(path, off, on, *[f"{x:+.2f}" for x in cols[:3]], *cols[3:])
    for path in "ZHV":
        effects = [row[3:] for row in rows if row[0] == path]
        if len(effects) == 4:
            print(
                "Mean savings",
                path,
                *(f"{sum(col) / 4:+.2f}" for col in zip(*effects)),
                "wins",
                *(sum(row[i] > 0 for row in effects) for i in range(5)),
            )
    if len(runs) != len(ORDER):
        print("Incomplete", len(runs), "/", len(ORDER))


if __name__ == "__main__":
    report(load())
