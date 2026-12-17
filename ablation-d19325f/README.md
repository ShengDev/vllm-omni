# MiniMax-H3-Image on Ascend 910B1 — one change at a time

[PR #11379](https://github.com/vllm-project/vllm-omni/pull/11379) · [candidate d19325f](https://github.com/ShengDev/vllm-omni/commit/d19325ff7e618270751cb671683049ed59e9b6d5) · [original four-arm comparison](../d19325f/README.md) · [recompute the tables](verify.py)

These experiments measure the marginal effect of restoring one optimization while keeping the rest of the PR enabled. The earlier comparison between the merge base and this PR measured the combined effect. The timings come from different runs. The individual changes interact, and medians do not add.

The clearest within-server HTTP reductions occurred on 1024² generation with NPU resize and packing (74.7 ms, 10/12 pairs faster) and packed SDPA (54.9 ms, 9/12). Overlapping preprocessing on edits saved 86.2 ms in the paired run (12/14), but reversed sign in the independent-server comparison. Host and server variability matter. The two full controls differed by 17.4, 23.1 and 77.2 ms respectively. On large images even the inactive attention control differed by 67.9 ms across pairs. The data do not establish a consistent HTTP gain from every optimization.

## Common setup

Each job used four allocator-selected Ascend 910B1 devices with 64 GiB HBM each, strict Ulysses 4, DiT TP1, Qwen TP4, resident BF16 weights with default AdaLN staging, HCCL, TORCH_SDPA, VAE graphs with four tile streams and FP32 VAE encoding. No SHMEM transport or explicit component offload. The BF16 collective preflight ran before each job. The [software, checkpoint and prompt details](../d19325f/README.md) are the same as in arm B. The suffix 17 labels this experiment.

One client issued one request at a time over loopback. The [client](../d19325f/client.py) requests six steps, CPU noise, a Base64 PNG response and fixed seeds (42 for generation, 1234 for the edit). HTTP elapsed time runs from just before POST through receipt of the response, including reference upload for edits and the encoded image download. Client-side JSON parsing, PNG decoding and file writes take place after the timer. Startup and warm-ups are excluded.

Each run folder contains per-request `results.json`, device and session memory samples and cumulative `metrics.ndjson` from the server. For concurrency one, the difference between two consecutive complete counter snapshots identifies one request. The verifier checks six steps and output pixel count for every request. Engine and execution timings use `vllm_omni:e2e_request_latency_s` and `vllm_omni:diffusion_exec_s`. Neither isolates individual kernels.

## Independent server runs

All six services ran sequentially on the same four allocated devices, in the order below. Each started fresh and ran the three cases in table order, with one warm-up and nine timed requests per case. The first and last controls bracket the four ablations.

| Run | Single difference from the complete PR |
| --- | --- |
| [F17](F17/results.json) | Full PR, first control |
| [Z17](Z17/results.json) | [Skip explicit NZ preparation of QKV, fc1 and fc2](arm17Z.patch). Other load-time behavior is unchanged. |
| [H17](H17/results.json) | [Return encoder output and broadcast result via host memory](arm17H.patch). Keep rank 0 broadcast. |
| [O17](O17/results.json) | [Prepare text and vision inputs after reference encoding](arm17O.patch). Both generation cases are negative controls. |
| [R17](R17/results.json) | Pass `"minimax_h3_reuse_refined_text": false` in the additional config. |
| [L17](L17/results.json) | Full PR, last control |

Each cell shows **P50 / maximum in seconds**. F + L pools the 18 timed samples for each case before taking the median.

| Case | Metric | F17 | Z17 | H17 | O17 | R17 | L17 | F + L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| t2i_4736x3552 | latency_s | 10.9015 / 10.9701 | 10.8867 / 10.9636 | 10.9075 / 11.0618 | 10.8599 / 10.9555 | 10.9269 / 11.0437 | 10.8841 / 11.0715 | 10.8954 / 11.0715 |
| t2i_4736x3552 | e2e_request_latency_s | 10.1566 / 10.2759 | 10.2161 / 10.2670 | 10.1684 / 10.2257 | 10.1823 / 10.2477 | 10.2001 / 10.2425 | 10.1791 / 10.2872 | 10.1629 / 10.2872 |
| t2i_4736x3552 | diffusion_exec_s | 9.9855 / 9.9967 | 10.0649 / 10.0896 | 9.9824 / 10.0208 | 10.0220 / 10.0511 | 10.0136 / 10.0454 | 9.9917 / 10.0199 | 9.9883 / 10.0199 |
| t2i_1024 | latency_s | 2.3313 / 2.3864 | 2.3413 / 2.3935 | 2.3424 / 2.3881 | 2.3454 / 2.3819 | 2.2870 / 2.3550 | 2.3082 / 2.3221 | 2.3096 / 2.3864 |
| t2i_1024 | e2e_request_latency_s | 2.2287 / 2.2825 | 2.2456 / 2.3248 | 2.2214 / 2.2917 | 2.2308 / 2.2673 | 2.2243 / 2.2824 | 2.2246 / 2.2610 | 2.2267 / 2.2825 |
| t2i_1024 | diffusion_exec_s | 2.1954 / 2.2125 | 2.2131 / 2.2216 | 2.1837 / 2.1981 | 2.1952 / 2.2091 | 2.2030 / 2.2193 | 2.1865 / 2.2101 | 2.1893 / 2.2125 |
| edit_2048 | latency_s | 4.2963 / 4.4619 | 4.1829 / 4.4735 | 4.2792 / 4.4120 | 4.2015 / 4.5144 | 4.3280 / 4.5567 | 4.2191 / 4.4765 | 4.2892 / 4.4765 |
| edit_2048 | e2e_request_latency_s | 3.8961 / 3.9389 | 3.8311 / 3.9483 | 3.8454 / 3.9594 | 3.8650 / 4.0017 | 3.8871 / 3.9043 | 3.8200 / 3.8949 | 3.8436 / 3.9389 |
| edit_2048 | diffusion_exec_s | 3.8192 / 3.9067 | 3.7659 / 3.8162 | 3.7764 / 3.8454 | 3.7907 / 3.9419 | 3.8184 / 3.8504 | 3.7661 / 3.8137 | 3.7989 / 3.9067 |

For each row, saved time is the off median minus the pooled full-PR median. The percentage divides this difference by the off median. Positive values favor the optimization. Compare the two full-PR controls before interpreting small differences. A different server process, execution order and host load can affect each arm.

| Restored | Case | Off (s) | On (s) | HTTP saved (ms) | HTTP saved (%) | Engine saved (ms) | Exec saved (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NZ preparation | t2i_4736x3552 | 10.8867 | 10.8954 | -8.7 | -0.08 | +53.2 | +76.7 |
| NZ preparation | t2i_1024 | 2.3413 | 2.3096 | +31.7 | +1.35 | +18.9 | +23.8 |
| NZ preparation | edit_2048 | 4.1829 | 4.2892 | -106.3 | -2.54 | -12.5 | -32.9 |
| Device text | t2i_4736x3552 | 10.9075 | 10.8954 | +12.1 | +0.11 | +5.5 | -5.8 |
| Device text | t2i_1024 | 2.3424 | 2.3096 | +32.8 | +1.40 | -5.2 | -5.6 |
| Device text | edit_2048 | 4.2792 | 4.2892 | -9.9 | -0.23 | +1.8 | -22.5 |
| Edit overlap | edit_2048 | 4.2015 | 4.2892 | -87.7 | -2.09 | +21.4 | -8.2 |
| Refiner reuse | t2i_4736x3552 | 10.9269 | 10.8954 | +31.5 | +0.29 | +37.2 | +25.3 |
| Refiner reuse | t2i_1024 | 2.2870 | 2.3096 | -22.6 | -0.99 | -2.4 | +13.6 |
| Refiner reuse | edit_2048 | 4.3280 | 4.2892 | +38.8 | +0.90 | +43.5 | +19.5 |

## Same-server pairs

A second four-device allocation ran [M17](M17/results.json) with a [benchmark-only patch](arm17M.patch). All modes use the same workers and loaded weights. A local selector chooses which path to disable before each request. It is written before timing starts. Reading it and recording path counters on every rank are inside the request for every mode. The selector applies only to this local single-client replay. No benchmark controls were added to the PR.

F keeps all paths enabled. H, O and R make the corresponding runtime changes above. D delegates eligible packed attention calls to the standard SDPA implementation. V calls the original VAE tile assembler. P restores host-side resize when needed and host-side HWC packing. Weight preparation happens during loading, so Z is only measured with independent servers.

The [client](paired.py) warms up each mode once per case, then schedules 12 rounds per generation size and 14 rounds for editing. Each round includes each applicable mode once, with balanced order and a fixed shuffle. O is skipped on generation. D serves as a negative control where no fused calls were eligible. All measured requests, including controls, are archived.

Within each round, subtract the full-PR latency from the ablated latency. The table shows the median of these paired savings and the middle 50% of the differences. The percentage is computed per pair as 100 × (off − on) / off and then summarized by its median. Separate off and on medians are shown for context. Subtracting them need not yield the median paired difference. The faster column counts pairs with lower full-PR HTTP latency. These descriptive summaries do not establish statistical significance.

| Restored | Case | Off / on P50 (s) | Paired HTTP saved (ms) | Q1 to Q3 (ms) | Paired saved (%) | Faster | Engine saved (ms) | Exec saved (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Device text | t2i_4736x3552 | 11.0311 / 10.9716 | -17.5 | -102.0 to +93.8 | -0.16 | 5/12 | +28.2 | +9.6 |
| Device text | t2i_1024 | 2.3755 / 2.3503 | -62.1 | -87.8 to +82.7 | -2.68 | 5/12 | +7.0 | +3.0 |
| Device text | edit_2048 | 4.3925 / 4.2762 | +74.9 | -60.9 to +164.8 | +1.75 | 9/14 | +50.4 | +51.6 |
| Edit overlap | edit_2048 | 4.4367 / 4.2762 | +86.2 | +42.7 to +155.1 | +1.95 | 12/14 | +86.7 | +56.8 |
| Refiner reuse | t2i_4736x3552 | 11.0952 / 10.9716 | +61.8 | -89.9 to +225.9 | +0.56 | 7/12 | +35.3 | +18.5 |
| Refiner reuse | t2i_1024 | 2.3932 / 2.3503 | +29.6 | -33.8 to +78.7 | +1.20 | 7/12 | +27.3 | +26.2 |
| Refiner reuse | edit_2048 | 4.4040 / 4.2762 | +91.8 | -15.8 to +172.6 | +2.11 | 10/14 | +47.5 | -1.7 |
| D (no-op control) | t2i_4736x3552 | 11.0576 / 10.9716 | +67.9 | -105.9 to +176.6 | +0.61 | 7/12 | +6.9 | -8.6 |
| Packed SDPA | t2i_1024 | 2.4191 / 2.3503 | +54.9 | +12.6 to +101.3 | +2.29 | 9/12 | +53.2 | +33.2 |
| Packed SDPA | edit_2048 | 4.3632 / 4.2762 | +86.9 | -68.7 to +135.0 | +1.99 | 9/14 | +43.9 | +37.9 |
| Tile assembly | t2i_4736x3552 | 11.0541 / 10.9716 | +47.2 | -39.2 to +138.5 | +0.42 | 7/12 | +21.7 | +11.9 |
| Tile assembly | t2i_1024 | 2.3467 / 2.3503 | -20.1 | -59.5 to +25.5 | -0.85 | 5/12 | +6.6 | +3.1 |
| Tile assembly | edit_2048 | 4.3274 / 4.2762 | +26.5 | -54.4 to +154.0 | +0.62 | 9/14 | +3.1 | -31.5 |
| Resize and packing | t2i_4736x3552 | 11.0705 / 10.9716 | +95.5 | -43.4 to +237.4 | +0.87 | 7/12 | +57.9 | +66.6 |
| Resize and packing | t2i_1024 | 2.4564 / 2.3503 | +74.7 | +36.1 to +135.7 | +3.05 | 10/12 | +104.4 | +110.4 |
| Resize and packing | edit_2048 | 4.3925 / 4.2762 | +95.4 | -129.1 to +197.9 | +2.18 | 10/14 | +18.4 | +5.6 |

Path counts per timed F request on rank 0, taken from [worker markers](M17/0.ndjson). Each rank records the selected mode, whether a reuse object was created, preprocessing overlap, resize requirement, attention dispatch and tile assembly counts.

| Case | Eligible SDPA calls | Fused calls | Tile assembly calls | Triton calls | Resize needed |
| --- | ---: | ---: | ---: | ---: | ---: |
| t2i_4736x3552 | 0 | 0 | 1 | 1 | False |
| t2i_1024 | 300 | 300 | 1 | 1 | True |
| edit_2048 | 300 | 300 | 2 | 2 | False |

## Images and memory

All 441 PNGs (404 timed and 37 warm-ups) were decoded on the test host. Each RGB buffer exactly matched the corresponding first timed F17 buffer. Both encoded PNG and decoded RGB SHA-256 hashes for every request independently match the earlier arm B files. The identical [large generation](../d19325f/B3/t2i_4736x3552.png), [1024² generation](../d19325f/B3/t2i_1024.png) and [edit](../d19325f/B3/edit_2048.png) are stored once. The verifier recomputes both hashes from each archived PNG and checks all recorded samples. This covers three fixed inputs and seeds.

Device peaks from `hbm_mib.csv` span service launch through shutdown. The total is the maximum sum at one sample. The device sampler includes unrelated processes. In particular F17's rank 1 saw a transient external allocation during loading. Do not attribute its whole-card peak to the optimization.

| Run | Timed / all | Sampled peak by rank (MiB) | Peak total (MiB) |
| --- | ---: | ---: | ---: |
| F17 | 27 / 30 | 60154 / 65535 / 60110 / 60124 | 240516 |
| Z17 | 27 / 30 | 60242 / 60351 / 60339 / 60355 | 241286 |
| H17 | 27 / 30 | 60151 / 60100 / 60088 / 60086 | 240423 |
| O17 | 27 / 30 | 60229 / 60121 / 60109 / 60124 | 240507 |
| R17 | 27 / 30 | 60155 / 60122 / 60110 / 60128 | 240511 |
| L17 | 27 / 30 | 60157 / 60121 / 60109 / 60125 | 240507 |
| M17 | 242 / 261 | 60794 / 60761 / 60749 / 60764 | 243068 |

For the request window, `session_mib.csv` groups process memory from `npu-smi info` by the service process session ID and reports other processes separately. Samples start about five seconds before the first warm-up (estimated from first PNG write time minus HTTP duration) and stop one second after the final PNG write. These measurements omit device-wide overhead and can miss brief peaks. The mixed server shares a memory allocator across modes, so no per-mode HBM claim is made.

| Run | Service by rank (MiB) | Outside session by rank (MiB) | Largest sample gap (s) |
| --- | ---: | ---: | ---: |
| F17 | 56633 / 56651 / 56651 / 56667 | 71 / 0 / 0 / 0 | 2.35 |
| Z17 | 56721 / 56881 / 56881 / 56897 | 71 / 0 / 0 / 0 | 2.69 |
| H17 | 56631 / 56629 / 56629 / 56627 | 71 / 0 / 0 / 0 | 3.02 |
| O17 | 56633 / 56651 / 56651 / 56667 | 71 / 0 / 0 / 0 | 2.67 |
| R17 | 56631 / 56651 / 56651 / 56669 | 71 / 0 / 0 / 0 | 3.23 |
| L17 | 56633 / 56651 / 56651 / 56667 | 71 / 0 / 0 / 0 | 2.99 |
| M17 | 57273 / 57291 / 57291 / 57307 | 71 / 0 / 0 / 0 | 3.74 |

## Reproduce

1. Check out the exact candidate in a disposable checkout. Use the [arm B launch command](../d19325f/README.md#reproduce) with `ARM=B` and `STREAMS=4` throughout. Point `EVIDENCE` to this directory in the evidence branch. Use an allocator to choose the four visible devices.
2. Start a clean copy of the candidate for each service. Apply only the indicated patch with e.g. `git apply "$EVIDENCE/arm17H.patch"`. For R17 add the config entry to the same JSON object. F17 and L17 need no changes.
3. Reuse the published client with nine timed requests per case. Use a new output directory for each run.

```bash
sed 's/range(5)/range(9)/' "$EVIDENCE/../d19325f/client.py" > "$EVIDENCE/client9.py"
python "$EVIDENCE/client9.py" --url "http://127.0.0.1:$PORT" --model-path "$MODEL_PATH" --out "$OUT"
```

4. For M17 only, apply `arm17M.patch` to the clean candidate. Set `export H3_ABLATION_DIR="$(mktemp -d /dev/shm/h3bench.XXXXXXXXX)"` before starting the service. Share that directory with the one local client. Run `python "$EVIDENCE/paired.py" --url "http://127.0.0.1:$PORT" --model-path "$MODEL_PATH" --out "$OUT"` instead of the nine-request client.
5. From this evidence directory, run `python verify.py` with Python 3.10+ and Pillow to verify the archived results and regenerate the tables. Keep assertions enabled.
