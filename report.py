from collections import Counter
import json
from pathlib import Path
import re
import statistics
import sys

root = Path(sys.argv[1])
results = json.loads((root / "after/results.json").read_text())
log = (root / "after/server.log").read_text()
probe = re.findall(
    r"\[AdaLNPlanProbe\] mode=(before|after) steps=(\d+) device_hashes=(\d+) host_hashes=(\d+) prefill_ms=([\d.]+)",
    log,
)
engine = [float(value) for value in re.findall(r"\[OmniTiming\] req=img_(?:gen|edit).*?engine=([\d.]+)s", log)]
assert len(probe) >= 20 and len(engine) == 20, (len(probe), len(engine))
# The server may run its own startup sample before the first HTTP request.
probe = probe[-20:]
fmt = (
    "| Workload | HTTP P50 before (s) | HTTP P50 after (s) | Paired median saving (ms) "
    "| Engine P50 before (s) | Engine P50 after (s) | Prefill P50 before (ms) | Prefill P50 after (ms) |"
)
print(fmt)
print("|---|---:|---:|---:|---:|---:|---:|---:|")
details = []
for workload, offset in (("t2i", 0), ("edit", 10)):
    pairs = results[workload]
    assert len(pairs) == 3
    times = {"before": {"http": [], "engine": [], "prefill": []}, "after": {"http": [], "engine": [], "prefill": []}}
    counts = Counter()
    for i, pair in enumerate(pairs):
        first, second = ("before", "after") if i % 2 == 0 else ("after", "before")
        assert pair["before"]["seed"] == pair["after"]["seed"]
        assert pair["before"]["prompt"] == pair["after"]["prompt"]
        for ord, mode in enumerate((first, second)):
            at = offset + 4 + 2 * i + ord
            actual, steps, device, host, prefill = probe[at]
            assert actual == mode
            if actual == "after":
                assert (steps, device, host) == ("6", "0", "6"), probe[at]
            else:
                assert (steps, device, host) == ("0", "12", "0"), probe[at]
            counts[mode, steps, device, host] += 1
            times[mode]["http"].append(pair[mode]["seconds"])
            times[mode]["engine"].append(engine[at])
            times[mode]["prefill"].append(float(prefill))
    before, after = times["before"], times["after"]
    paired = [(a-b)*1000 for a,b in zip(before["http"],after["http"],strict=True)]
    identical = sum(pair["before"]["rgb_sha256"] == pair["after"]["rgb_sha256"] for pair in pairs)
    print(f"| {workload} | {statistics.median(before['http']):.3f} | {statistics.median(after['http']):.3f} | "
          f"{statistics.median(paired):+.1f} | {statistics.median(before['engine']):.3f} | {statistics.median(after['engine']):.3f} | "
          f"{statistics.median(before['prefill']):.2f} | {statistics.median(after['prefill']):.2f} |")
    assert identical == 3, workload
    details.append(f"{workload}: {identical}/3 matched RGB hashes. After faster in {sum(x>0 for x in paired)}/3 pairs.")
    for (mode, steps, device, host), count in sorted(counts.items()):
        details.append(f"  {mode}: {steps} prepared steps / {device} GPU-tensor hashes / {host} CPU-tensor hashes for {count} requests.")
print()
print("\n".join(details))
