# SPDX-License-Identifier: Apache-2.0
"""Recompute historical and same-allocation 4736x3552 latency from counters. Python 3.10+."""

from pathlib import Path
import csv
import json
import statistics as st

root = Path(__file__).resolve().parent
groups = {}
records = []
prior = {}
ref = None
for tag, sha in [
    ("A124", "608da02e"),
    ("B124", "b741cfe2"),
    ("A126", "608da02e"),
    ("B126", "ea07608e"),
    ("A127", "713cb691"),
    ("B127", "ea07608e"),
]:
    d = root / tag
    if not d.exists() and not tag.endswith("27"):
        d = (
            root.parent
            / ("hccl-b741cfe" if tag.endswith("24") else "hccl-ea07608")
            / tag
        )
    if not d.exists():
        raise FileNotFoundError(d)
    p = json.loads((d / "results.json").read_text())
    prior[tag] = p
    if not ref:
        ref = p
    assert p["exit"] == 0 and p["base_head"].startswith(sha)
    for key in ("hardware", "model", "checkpoint", "additional_config"):
        assert p[key] == ref[key]
    assert p["log_counts"] == dict(
        hccl=4, sdpa=4, ascend=0 if sha == "608da02e" else 4, graph_disabled=0, shmem=0
    )
    with (d / "hbm_mib.csv").open() as f:
        hbm = [[int(r[f"rank{k}"]) for k in range(4)] for r in csv.DictReader(f)]
    assert p["rank_peaks_mib"] == list(map(max, zip(*hbm)))
    assert max(map(sum, hbm)) == p["peak_sum_mib"]
    transfer = {}
    if tag.endswith("27"):
        assert (
            p["pipeline_sha256"]
            == prior["B124" if tag == "A127" else "B126"]["pipeline_sha256"]
        )
        with (d / "transfer.csv").open() as f:
            transfer = {int(r["index"]): r for r in csv.DictReader(f)}
        assert len(transfer) == 20
    keys = [
        "e2e_request_latency_s",
        "diffusion_exec_s",
        "diffusion_postprocess_s",
        "request_queue_wait_s",
        "num_inference_steps",
        "image_pixels",
    ]
    counters = {0: dict.fromkeys(keys, 0)}
    for line in (d / "metrics.ndjson").read_text().splitlines():
        m = json.loads(line)
        counts = {m.get(f"vllm_omni:{k}_count") for k in keys}
        if len(counts) == 1 and None not in counts:
            counters[int(counts.pop())] = {k: m[f"vllm_omni:{k}_sum"] for k in keys}
    samples = [s for s in p["samples"] if s["case"] == "t2i_4736x3552"]
    assert len(samples) == (20 if transfer else 10)
    group = []
    for i, s in enumerate(samples):
        assert s["size"] == "4736x3552" and s["seed"] == 42 and s["warmup"] == (i == 0)
        assert s["rgb_matches_base"] and all(
            s[k] == ref["samples"][1][k] for k in ("rgb_sha256", "png_sha256")
        )
        engine, execution, post, queue, steps, pixels = [
            counters[i + 1][k] - counters[i][k] for k in keys
        ]
        assert pixels == 4736 * 3552 and steps == 6
        h = s["latency_s"]
        row = dict(
            run=tag,
            commit=sha,
            index=i,
            warmup=int(i == 0),
            http=h,
            engine=engine,
            execution=execution,
            post=post,
            queue=queue,
            outside=h - engine,
            engine_other=engine - execution,
        )
        if transfer:
            t = transfer[i]
            assert float(t["http_s"]) == h
            header = float(t["headers_s"])
            row.update(
                before_headers=header - engine,
                after_headers=h - header,
                response_bytes=int(t["bytes"]),
            )
        records.append(row)
        if i:
            group.append(row)
    groups[tag] = group
    print(tag, "peak", max(p["rank_peaks_mib"]), "n", len(group))
    for kind in ("median", "mean"):
        print(
            kind,
            " ".join(
                f"{k}={getattr(st, kind)(s[k] for s in group) * 1000:.2f}"
                for k in (
                    "http",
                    "engine",
                    "execution",
                    "outside",
                    "before_headers",
                    "after_headers",
                    "post",
                    "queue",
                )
                if k in group[0]
            ),
        )
with (root / "requests.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[-1]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
for old, new in [("A124", "B124"), ("A126", "B126"), ("A127", "B127")]:
    if new not in groups:
        continue
    for n in [9, 19] if new == "B127" else [9]:
        print(old, new, n)
        for key in (
            "http",
            "engine",
            "execution",
            "outside",
            "before_headers",
            "after_headers",
        ):
            if key not in groups[old][0]:
                continue
            a, b = ([s[key] for s in groups[tag][:n]] for tag in (old, new))
            x, y = st.median(a), st.median(b)
            print(
                f"{key} {x:.5f} {y:.5f} {1000 * (x - y):+.1f}ms {100 * (1 - y / x):+.2f}% mean_delta={1000 * (st.mean(a) - st.mean(b)):+.1f}ms"
            )
        if n == 19:
            for k in old, new:
                for key in ("http", "engine", "execution"):
                    vals = [s[key] for s in groups[k]]
                    print(
                        k,
                        key,
                        "q1/q2/q3",
                        *[round(q, 5) for q in st.quantiles(vals, n=4)],
                        "first9 last10",
                        round(st.median(vals[:9]), 5),
                        round(st.median(vals[9:]), 5),
                    )
