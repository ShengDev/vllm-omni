# SPDX-License-Identifier: Apache-2.0
"""Verify recorded PNG and RGB hashes, check the timing summaries and recompute memory peaks."""

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
CASES = {
    "t2i_4736x3552": (4736, 3552, 42),
    "t2i_1024": (1024, 1024, 42),
    "edit_2048": (2048, 2048, 1234),
}


def read_rgb(path, width, height):
    with Image.open(path) as image:
        assert image.format == "PNG" and image.size == (width, height)
        result = image.convert("RGB")
        assert any(lo < hi for lo, hi in result.getextrema())
        return result.tobytes()


def main():
    files = sorted(ROOT.glob("[ABCD]*/results.json"))
    assert files and files[0].parent.name.startswith("A")
    references = {}
    baseline = None
    for file in files:
        root = file.parent
        arm = root.name[0]
        data = json.loads(file.read_text())
        run = json.loads((root / "run.json").read_text())
        logs = run["log_counts"]
        assert logs["dit_sdpa"] == 4 and logs["vae_graphs_disabled"] == 0
        assert logs["ascend_dispatch"] == (0 if arm == "A" else 4)
        assert logs["default_ulysses"] == (0 if arm == "D" else 4)
        assert (logs["npushmem_initialized"] > 0) == (arm == "D")
        assert data["code"] == (
            "608da02ed0ddb6d28fb640fd4603034b8751bb87"
            if arm == "A"
            else "d19325ff7e618270751cb671683049ed59e9b6d5"
        )
        assert data["checkpoint"] == "57f313e135ccfdec4e7e6de9b7ba4579c2b7c663"
        assert data["ranks"] == 4 and data["attention"] == "TORCH_SDPA"
        assert data["model"] == "MiniMaxAI/MiniMax-H3-Image"
        assert data["additional_config"]["npu_vae_tile_streams"] == (
            4 if arm in "AB" else 8
        )
        assert data["transport"] == ("copy_engine" if arm == "D" else "auto")
        latencies = []
        exact = 0
        for name, (w, h, seed) in CASES.items():
            row = data["trials"][name]
            assert len(row["samples"]) == 5
            warmup = run["warmups"][name]
            assert row["warmup_matches_reference"]
            assert warmup["case"] == name and warmup["seed"] == seed and warmup["latency_s"] > 0
            assert warmup["rgb_sha256"] == row["reference_rgb_sha256"]
            assert warmup["png_sha256"] == row["samples"][0]["png_sha256"]
            times = []
            matches = 0
            for s in row["samples"]:
                assert (
                    s["case"] == name and s["size"] == f"{w}x{h}" and s["seed"] == seed
                )
                path = root / s["file"]
                assert path.parent.resolve() == root.resolve()
                assert hashlib.sha256(path.read_bytes()).hexdigest() == s["png_sha256"]
                rgb = read_rgb(path, w, h)
                assert hashlib.sha256(rgb).hexdigest() == s["rgb_sha256"]
                ref = references.setdefault(name, rgb)
                assert hashlib.sha256(ref).hexdigest() == row["reference_rgb_sha256"]
                matches += int(rgb == ref)
                times.append(s["latency_s"])
            assert matches == row["same_as_reference"]
            assert all(t > 0 for t in times)
            assert (
                statistics.median(times) == row["p50_s"] and max(times) == row["p100_s"]
            )
            latencies.append(row["p50_s"])
            exact += matches
        mean = statistics.geometric_mean(latencies)
        assert math.isclose(mean, data["geomean_s"])
        with (root / "hbm_mib.csv").open() as f:
            values = [list(map(int, r[1:])) for r in list(csv.reader(f))[1:]]
        assert len(values) > 0 and all(len(r) == 4 for r in values)
        assert [max(col) for col in zip(*values)] == data["peak_by_rank_mib"]
        assert (
            max(map(max, values)) == data["peak_one_mib"]
            and max(map(sum, values)) == data["peak_sum_mib"]
        )
        if baseline is None:
            baseline = mean
        print(
            root.name,
            "geomean",
            round(mean, 5),
            "s, latency reduction",
            round((1 - mean / baseline) * 100, 2),
            "%, peak",
            data["peak_one_mib"],
            "MiB, RGB matches",
            exact,
            "/ 15",
        )
        assert exact == 15, f"RGB mismatch in {root.name}"


if __name__ == "__main__":
    main()
