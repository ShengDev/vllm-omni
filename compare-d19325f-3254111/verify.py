# SPDX-License-Identifier: Apache-2.0
"""Recompute 4x Ascend H3 Image HTTP, engine, memory and parity results offline."""

import csv
import json
import math
from pathlib import Path
from statistics import geometric_mean, median

ROOT = Path(__file__).resolve().parent
COMMITS = dict(
    A="608da02ed0ddb6d28fb640fd4603034b8751bb87",
    B="d19325ff7e618270751cb671683049ed59e9b6d5",
    V="3254111194ed40b734bb86ea38b6874cb60174aa",
)
PIPE = dict(
    A="c1ae90d8b7b9cd6320b52d3447cd47b5b4ff414476f07df36ad6bf3b1c5a4bde",
    B="f1a58a469415a30d83d15a7e097b4fc38084a7f266d133375aeb2ff475af4288",
    V="0f15741753fbd47026d38ae5017070a6efa824314b181b9394c26bf0746c0ece",
)
ORDER = "A122 B122 V122 B222 V222 A222 V322 A322 B322".split()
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
            s["http_outside_engine"] = s["latency_s"] - s["e2e_request_latency_s"]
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


def fmt(row):
    return " ".join(f"{v:.5f}" for v in row)


def gain(baseline, measured):
    return " ".join(f"{100*(1-y/x):+.2f}%" for x, y in zip(baseline, measured))


def stats(runs):
    print("Run HTTP P50 large/small/edit/geomean, device/service/other MiB, RGB/PNG/metrics counts")
    for lab, d in runs.items():
        rows = d["samples"]
        assert all(r["rgb_matches_base"] and r["same_png"] for r in rows)
        print(lab, fmt(latencies([d])), max(d["rank_peaks_mib"]), d["rank"], d["other"],
              len(rows), len(rows), sum("diffusion_exec_s" in r for r in rows))
    for n in "123":
        group = {name[0]: d for name, d in runs.items() if name[1] == n}
        if len(group) == 3:
            a, b, v = [latencies([group[arm]]) for arm in "ABV"]
            print("Round", n, "B vs A", gain(a,b), "V vs A", gain(a,v), "B vs V", gain(v,b))
    if len(runs) != len(ORDER):
        print("Incomplete", len(runs), "/", len(ORDER))
        return
    by_arm = {arm: [d for lab, d in runs.items() if lab[0] == arm] for arm in "ABV"}
    for arm, g in by_arm.items():
        assert len(g) == 3
        print(arm, "HTTP minus engine P50", fmt([median(values(g, c, "http_outside_engine")) for c in CASES]))
        print(arm, "HTTP max", fmt([max(values(g, c, "latency_s")) for c in CASES]))
        print(arm, "peak MiB device/sum/service", max(max(d["rank_peaks_mib"]) for d in g),
              max(d["peak_sum_mib"] for d in g), max(d["rank"] for d in g))
    for key in ("latency_s", "e2e_request_latency_s", "diffusion_exec_s"):
        print(key, "pooled P50 large/small/edit/geomean")
        for arm, g in by_arm.items():
            print(arm, fmt(latencies(g, key)), "counts", *[len(values(g,c,key)) for c in CASES])
        a, b, v = [latencies(by_arm[arm],key) for arm in "ABV"]
        print("B vs A", gain(a,b), "V vs A", gain(a,v), "B vs V", gain(v,b))
    print("Geomean of within-round HTTP ratios")
    for baseline, candidate in ("AB","AV","VB"):
        ratios = [latencies([b])[-1] / latencies([a])[-1]
                  for a,b in zip(by_arm[baseline], by_arm[candidate])]
        print(candidate, "vs", baseline, f"{100*(1-geometric_mean(ratios)):+.2f}%", "wins", sum(x<1 for x in ratios))


if __name__ == "__main__":
    stats(load())
