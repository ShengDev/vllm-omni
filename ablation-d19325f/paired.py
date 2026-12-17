# SPDX-License-Identifier: Apache-2.0
"""Counterbalanced single-request client for a local benchmark-only service."""

import json
import random


def schedule(edit):
    # Balance order and first-order carryover (Williams design).
    arms = "FHRDVP" + ("O" if edit else "")
    n = len(arms)
    idx = [0] + [((j + 1) // 2 if j % 2 else -(j // 2)) for j in range(1, n)]
    rotations = ["".join(arms[(j + k) % n] for j in idx) for k in range(n)]
    rounds = rotations + [order[::-1] for order in rotations]
    random.Random(1729).shuffle(rounds)
    return [arms] + rounds


def paired(request, session, base, model, cases, output, trace):
    rows = []
    for case in cases:
        name = case[0]
        for block, order in enumerate(schedule(name.startswith("edit"))):
            for arm in order:
                step = str(len(rows))
                index = ("w" if not block else "") + step
                (trace / "next").write_text(f"{step} {arm}\n")
                (trace / "next").replace(trace / "selector")
                row = request(session, base, model, case, output / f"{name}.{index}.png")
                rows.append(dict(row, arm=arm, file_index=index))
                (output / "mixed.json").write_text(json.dumps(rows, indent=2) + "\n")
    for rank in range(4):
        name = f"{rank}.ndjson"
        (output / name).write_bytes((trace / name).read_bytes())


if __name__ == "__main__":
    import argparse
    import os
    import sys
    from pathlib import Path

    import requests

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "d19325f"))
    from client import run_case

    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cases = [
        ("t2i_4736x3552", "4736x3552", 42),
        ("t2i_1024", "1024x1024", 42),
        ("edit_2048", "2048x2048", 1234),
    ]
    with requests.Session() as session:
        session.trust_env = False
        paired(run_case, session, args.url.rstrip("/"), args.model_path, cases,
               args.out, Path(os.environ["H3_ABLATION_DIR"]))
