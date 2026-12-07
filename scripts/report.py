import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

root = Path(sys.argv[1])
modes = ("upstream", "lazy", "prefill")
workloads = ("t2i", "edit")
data = {mode: json.loads((root / mode / "results.json").read_text()) for mode in modes}
peaks = {}
for mode in modes:
    samples = (root / mode / "gpu-memory.csv").read_text().splitlines()
    peaks[mode] = max(int(row.split(",")[1]) for row in samples)

print("| Workload | Measurement | Upstream rank-local DLO | Candidate on-demand AdaLN | Candidate prefill |")
print("| --- | --- | ---: | ---: | ---: |")
for task, name in zip(workloads, ("Text-to-image", "Single-reference editing"), strict=True):
    for label, measured in (
        ("First request (s)", lambda result: result["first"]["seconds"]),
        ("Warm P50 (s)", lambda result: statistics.median(s["seconds"] for s in result["measured"])),
        ("Warm max (s)", lambda result: max(s["seconds"] for s in result["measured"])),
    ):
        values = [f"{measured(data[mode][task]):.3f}" for mode in modes]
        print(f"| {name} | {label} | {' | '.join(values)} |")

memories = [f"{peaks[mode] / 1024:.2f}" for mode in modes]
print(f"| Both | Peak sampled VRAM (GiB) | {' | '.join(memories)} |")

for task in workloads:
    for seed in (42, 43, 44):
        arrays = {}
        hashes = {}
        for mode in modes:
            recorded = data[mode][task]["measured"][seed - 42]
            file = root / mode / f"{task}-{seed}.png"
            with Image.open(file) as image:
                assert image.size == (2048, 2048), (file, image.size)
                arrays[mode] = np.asarray(image.convert("RGB"))
            digest = hashlib.sha256(arrays[mode].tobytes()).hexdigest()
            assert digest == recorded["rgb_sha256"], file
            hashes[mode] = digest

        if hashes["upstream"] == hashes["prefill"]:
            print(task, seed, "all arms pixel-identical")
        else:
            for source_mode in ("upstream", "lazy"):
                if hashes[source_mode] == hashes["prefill"]:
                    print(task, seed, f"{source_mode} and prefill pixel-identical")
                    continue
                source, target = arrays[source_mode], arrays["prefill"]
                ssim = structural_similarity(source, target, data_range=255, channel_axis=-1)
                psnr = peak_signal_noise_ratio(source, target, data_range=255)
                print(task, seed, f"{source_mode}-to-prefill SSIM={ssim:.6f} PSNR={psnr:.2f} dB")
