# SPDX-License-Identifier: Apache-2.0
"""Validate the independent counterbalanced text-residency run on four devices."""

import json
from statistics import median, quantiles

from pair19 import schedule
from verify import CASES, KEYS, ROOT, SIZES, read, latencies


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def load_pairs():
    folder = ROOT / "M319"
    data = read(folder / "results.json")
    refs = read(ROOT / "T119" / "results.json")
    assert (
        data["pipeline_sha256"]
        == "2ab8cff85af6af0b59e7face1c3687ff0c384e7b600ed93c568af96a13cef9e7"
    )
    for f in (
        "hardware",
        "additional_config",
        "model",
        "checkpoint",
        "log_counts",
        "exit",
    ):
        assert data[f] == refs[f]
    assert data["exit"] == 0
    markers = [lines(folder / f"{r}.ndjson") for r in range(4)]
    assert all(len(rows) == 126 for rows in markers)
    ctr = {0: dict.fromkeys(KEYS, 0)}
    for row in lines(folder / "metrics.ndjson"):
        count = {row.get("vllm_omni:" + k + "_count") for k in KEYS}
        if len(count) == 1 and None not in count:
            ctr[count.pop()] = {k: row["vllm_omni:" + k + "_sum"] for k in KEYS}
    samples = data["samples"]
    assert len(samples) == 126
    for i, s in enumerate(samples):
        case = i // 42
        gold = refs["samples"][case * 10 + 1]
        name = CASES[case]
        seq = schedule(name.startswith("edit"))
        assert seq[1:].count("FH") == seq[1:].count("HF") == 10
        assert s["arm"] == seq[i % 42 // 2][i % 2]
        assert (
            s["case"] == name
            and s["size"] == SIZES[case]
            and s["warmup"] == (i % 42 < 2)
        )
        assert s["latency_s"] > 0 and s["rgb_matches_trim"]
        assert all(s[k] == gold[k] for k in ("png_sha256", "rgb_sha256", "seed"))
        for trace in markers:
            t = trace[i]
            assert t["arm"] == s["arm"] and int(t["step"]) == i
            assert t["overlap"] == (case == 2) and t["refiner"] == 1
            assert t["resize"] == (case == 1)
            assert t["eligible"] == t["fused"] == (0 if case == 0 else 300)
            assert t["assembly"] == t["triton"]
        if i in ctr and i + 1 in ctr:
            diff = {k: ctr[i + 1][k] - ctr[i][k] for k in KEYS}
            assert diff["num_inference_steps"] == 6
            assert diff["image_pixels"] == int(gold["size"].split("x")[0]) * int(
                gold["size"].split("x")[1]
            )
            s.update(diff)
    return [s for s in samples if not s["warmup"]]


def report():
    rows = load_pairs()
    print(
        "Positive savings favor keeping encoder states on the NPU. F = full, H = via CPU."
    )
    for metric in ("latency_s", "e2e_request_latency_s", "diffusion_exec_s"):
        print(metric)
        for mode in "FH":
            print(
                mode,
                *[
                    f"{x:.5f}"
                    for x in latencies(
                        [dict(samples=[s for s in rows if s["arm"] == mode])], metric
                    )
                ],
            )
        for case in CASES:
            trials = [s for s in rows if s["case"] == case]
            pairs = [
                {s["arm"]: s[metric] for s in trials[i : i + 2] if metric in s}
                for i in range(0, 40, 2)
            ]
            pairs = [p for p in pairs if len(p) == 2]
            ms = [1000 * (p["H"] - p["F"]) for p in pairs]
            percent = [100 * (1 - p["F"] / p["H"]) for p in pairs]
            q1, med, q3 = quantiles(ms, n=4, method="inclusive")
            print(
                case,
                f"{median(percent):+.2f}% {med:+.1f} ms [{q1:+.1f},{q3:+.1f}], wins {sum(x > 0 for x in ms)}/{len(ms)}",
            )


if __name__ == "__main__":
    report()
