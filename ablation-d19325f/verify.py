# SPDX-License-Identifier: Apache-2.0
"""Check the samples and reproduce the tables. Requires Python 3.10+ and Pillow."""

import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import median, quantiles

from PIL import Image

from paired import schedule

ROOT = Path(__file__).resolve().parent
REF = ROOT.parent / "d19325f" / "B3"
BASE = json.loads((REF / "results.json").read_text())
CASES = ("t2i_4736x3552", "t2i_1024", "edit_2048")
FIELDS = ("num_inference_steps", "image_pixels", "diffusion_exec_s", "e2e_request_latency_s")
PIPE_HASHES = {
    "F": "f1a58a469415a30d83d15a7e097b4fc38084a7f266d133375aeb2ff475af4288",
    "H": "715f76d5e8e7254f0cc0541dc9873a46d4878529562276386f414acd1aabf128",
    "O": "78408ff70e42a7957794f18767652df9d2e722c5d1c353a513c0678b827f09a7",
    "Z": "8cbe96a29633b166ba7ceb62cb5efed08c77bb3c47b2acc38642b3bc2967bd82",
    "M": "2ab8cff85af6af0b59e7face1c3687ff0c384e7b600ed93c568af96a13cef9e7",
}
NAMES = {"Z": "NZ preparation", "H": "Device text", "O": "Edit overlap", "R": "Refiner reuse",
         "D": "Packed SDPA", "V": "Tile assembly", "P": "Resize and packing"}
RUNS = "FZHORL"
HTTP = "latency_s"
EXEC = "diffusion_exec_s"
ENGINE = "e2e_request_latency_s"


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def metrics(folder, n):
    snapshots = {0: dict.fromkeys(FIELDS, 0)}
    for sample in records(folder / "metrics.ndjson"):
        counts = {sample.get(f"vllm_omni:{field}_count") for field in FIELDS}
        if None not in counts and len(counts) == 1:
            count = counts.pop()
            snapshots[count] = {f: sample[f"vllm_omni:{f}_sum"] for f in FIELDS}
    missing = set(range(n + 1)) - snapshots.keys()
    assert not missing, (folder, missing)
    return [{k: snapshots[i][k] - snapshots[i - 1][k] for k in FIELDS} for i in range(1, n + 1)]


def reference(name):
    ref = BASE["trials"][name]["samples"][0]
    png = REF / ref["file"]
    assert hashlib.sha256(png.read_bytes()).hexdigest() == ref["png_sha256"]
    with Image.open(png) as image:
        assert image.mode == "RGB"
        assert hashlib.sha256(image.tobytes()).hexdigest() == ref["rgb_sha256"]
    return ref


def plan(label):
    for case in CASES:
        orders = schedule(case.startswith("edit")) if label == "M" else [label] * 10
        for group, order in enumerate(orders):
            for arm in order:
                yield case, group, arm


def read_run(label, refs):
    folder = ROOT / (label + "17")
    result = json.loads((folder / "results.json").read_text())
    assert result["exit"] == 0 and result["base_head"] == BASE["code"]
    assert result["pipeline_sha256"] == PIPE_HASHES.get(label, PIPE_HASHES["F"])
    assert all(result[k] == BASE[k] for k in ("hardware", "model", "checkpoint"))
    cfg = BASE["additional_config"].copy()
    if label == "R":
        cfg["minimax_h3_reuse_refined_text"] = False
    assert result["additional_config"] == cfg
    assert result["log_counts"] == dict(ascend=4, sdpa=4, hccl=4, shmem=0, graph_disabled=0)
    with (folder / "hbm_mib.csv").open() as f:
        hbm = [[int(r[f"rank{i}"]) for i in range(4)] for r in csv.DictReader(f)]
    peaks = list(map(max, zip(*hbm)))
    assert peaks == result["rank_peaks_mib"]
    assert max(map(sum, hbm)) == result["peak_sum_mib"]
    with (folder / "session_mib.csv").open() as f:
        obs = list(csv.DictReader(f))
    assert len(obs) >= 10
    t = [float(r["relative_second"]) for r in obs]
    assert all(a < b for a, b in zip(t, t[1:]))
    result["session"] = [max(int(row[f"rank{i}"]) for row in obs) for i in range(4)]
    result["other"] = [max(int(row[f"other{i}"]) for row in obs) for i in range(4)]
    result["gaps"] = max(b - a for a, b in zip(t, t[1:]))
    samples = result["samples"]
    server = metrics(folder, len(samples))
    traces = []
    if label == "M":
        traces = [records(folder / f"{i}.ndjson") for i in range(4)]
        assert all(len(t) == len(samples) for t in traces)
    for i, (row, stage, (name, group, arm)) in enumerate(zip(samples, server, plan(label), strict=True)):
        assert (row["case"], row["arm"], row["warmup"]) == (name, arm, group == 0)
        assert row["rgb_matches_F"] and row[HTTP] > 0 and stage[EXEC] > 0
        assert all(row[k] == refs[name][k] for k in ("size", "seed", "rgb_sha256", "png_sha256"))
        assert stage["num_inference_steps"] == 6
        assert stage["image_pixels"] == math.prod(map(int, row["size"].split("x")))
        row.update(stage, group=group)
        for rank in traces:
            t = rank[i]
            assert t["step"] == str(i) and t["arm"] == arm
            assert t["overlap"] == (name == "edit_2048" and arm != "O")
            assert t["refiner"] == int(arm != "R")
            assert t["fused"] == (0 if arm == "D" else t["eligible"])
            assert t["triton"] <= t["assembly"]
            if arm == "V":
                assert t["triton"] == 0
            assert t["eligible"] == traces[0][i]["eligible"]
        if traces:
            row["rank0"] = traces[0][i]
    return result


def table(header):
    print("\n| " + " | ".join(header) + " |")
    print("| --- |" + " ---: |" * (len(header) - 1))


def line(*cells):
    print("| " + " | ".join(map(str, cells)) + " |")


def value(x):
    return f"{x * 1000:+.1f}"


def summary(runs):
    table(["Run", "Timed / all", "Sampled peak by rank (MiB)", "Peak total (MiB)"])
    for label, report in runs.items():
        rows = report["samples"]
        line(label + "17", f"{sum(not t['warmup'] for t in rows)} / {len(rows)}",
             " / ".join(map(str, report["rank_peaks_mib"])), report["peak_sum_mib"])
    table(["Run", "Service by rank (MiB)", "Outside session by rank (MiB)", "Largest sample gap (s)"])
    for label, report in runs.items():
        line(label + "17", " / ".join(map(str, report["session"])), " / ".join(map(str, report["other"])),
             f"{report['gaps']:.2f}")


def standalone(runs):
    def series(arms, case, field):
        return [s[field] for arm in arms for s in runs[arm]["samples"] if s["case"] == case and not s["warmup"]]

    table(["Case", "Metric", *[a + "17" for a in RUNS], "F + L"])
    for case in CASES:
        for metric in (HTTP, ENGINE, EXEC):
            values = [series(a, case, metric) for a in [*RUNS, "FL"]]
            line(case, metric, *(f"{median(v):.4f} / {max(v):.4f}" for v in values))
    table(["Restored", "Case", "Off (s)", "On (s)", "HTTP saved (ms)", "HTTP saved (%)",
           "Engine saved (ms)", "Exec saved (ms)"])
    for arm in "ZHOR":
        for case in CASES:
            if arm == "O" and not case.startswith("edit"):
                continue
            off, on = [median(series(a, case, HTTP)) for a in (arm, "FL")]
            stage = [median(series(arm, case, k)) - median(series("FL", case, k)) for k in (ENGINE, EXEC)]
            line(NAMES[arm], case, f"{off:.4f}", f"{on:.4f}", value(off - on), f"{100*(off-on)/off:+.2f}",
                 *map(value, stage))


def paired_rows(rows):
    table(["Restored", "Case", "Off / on P50 (s)", "Paired HTTP saved (ms)", "Q1 to Q3 (ms)",
           "Paired saved (%)", "Faster", "Engine saved (ms)", "Exec saved (ms)"])
    for arm in "HORDVP":
        for name in CASES:
            blocks = {(r["group"], r["arm"]): r for r in rows if r["case"] == name and not r["warmup"]}
            pairs = [(v, blocks[g, "F"]) for (g, a), v in blocks.items() if a == arm]
            if not pairs:
                continue
            title = NAMES[arm]
            if arm == "D" and not any(on["rank0"]["eligible"] for _, on in pairs):
                title = "D (no-op control)"
            dt = [off[HTTP] - on[HTTP] for off, on in pairs]
            q1, _, q3 = quantiles(dt, n=4, method="inclusive")
            saved = median(100 * (off[HTTP] - on[HTTP]) / off[HTTP] for off, on in pairs)
            stage = [median(off[k] - on[k] for off, on in pairs) for k in (ENGINE, EXEC)]
            endpoints = [median(p[i][HTTP] for p in pairs) for i in range(2)]
            line(title, name, " / ".join(f"{x:.4f}" for x in endpoints), value(median(dt)),
                 f"{value(q1)} to {value(q3)}", f"{saved:+.2f}", f"{sum(t>0 for t in dt)}/{len(dt)}",
                 *map(value, stage))
    table(["Case", "Eligible SDPA calls", "Fused calls", "Tile assembly calls", "Triton calls", "Resize needed"])
    for case in CASES:
        markers = [r["rank0"] for r in rows if r["case"] == case and r["arm"] == "F" and not r["warmup"]]
        line(case, *[", ".join(map(str, sorted({m[k] for m in markers})))
                     for k in ("eligible", "fused", "assembly", "triton", "resize")])


if __name__ == "__main__":
    refs = {name: reference(name) for name in CASES}
    runs = {k: read_run(k, refs) for k in (sys.argv[1:] or RUNS + "M")}
    summary(runs)
    if set(RUNS).issubset(runs):
        standalone(runs)
    if "M" in runs:
        paired_rows(runs["M"]["samples"])
