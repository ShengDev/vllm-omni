# Direct comparison of the H3 Image guard changes

[PR #11379](https://github.com/vllm-project/vllm-omni/pull/11379) · [Request measurements](requests.csv) · [Summary](analysis.txt) · [Recompute](analyze.py)

Both servers used the same four Ascend 910B1 devices in one allocation, first [A127](A127/results.json) at `713cb691306d465d3ffabc42f6c332ab2d777e33` and then [B127](B127/results.json) at `ea07608e79b98e89a81ed5103a13e6cb879e3bbe`. The two historical comparisons used those same devices in separate allocations. Before launch we checked the source files against Git blobs. The earlier measured commit `b741cfe` differs from `713cb6913` only in documentation.

Use the [four-stream setup and client](../hccl-ea07608/README.md#reproduce). Limit requests to the 4736 × 3552 lighthouse image with seed 42, six steps and a CPU generator. Start a fresh server per revision and run one warm-up then 19 timed requests at concurrency one. Time the entire local HTTP POST including the Base64 response, excluding client decoding. Record `response.elapsed.total_seconds()` from Requests as the approximate time to response headers and `len(response.content)` for the response size. Time starts after the server reports ready. The HTTP response was 67,299,409–67,299,411 bytes. All 40 images including both warm-ups matched in decoded RGB bytes and PNG SHA-256. See the [identical image](../d19325f/B3/t2i_4736x3552.png).

| Metric | Before | After |
| --- | ---: | ---: |
| HTTP median | 11.19149 s | 11.16730 s |
| HTTP middle 50% | 11.151–11.245 s | 10.995–11.234 s |
| Engine median | 10.24499 s | 10.29492 s |
| Diffusion median | 10.04165 s | 10.06466 s |
| Outside engine median | 954.54 ms | 858.21 ms |
| Peak sampled HBM on any device | 60,142 MiB | 60,171 MiB |
| Peak service HBM on any device during requests | 56,589 MiB | 56,589 MiB |

The first nine timed requests alone yielded 11.21067 s vs 11.23398 s. For the last ten they were 11.17106 s vs 11.02199 s. With only one sequential run per version we cannot separate small code effects from host load and run order. Diffusion execution is included in the engine interval. It does not isolate tile assembly, attention or text refinement.

## Interpreting the counters

Run `python3 -B analyze.py` from this folder using Python 3.10+ with assertions enabled. This reads the historical records in [hccl-b741cfe](../hccl-b741cfe/) and [hccl-ea07608](../hccl-ea07608/), checks input, image and memory records, and pairs each HTTP duration with consecutive server metric deltas. It writes `requests.csv` and prints the aggregate metrics in `analysis.txt`. In the CSV, index zero is warm-up. Time columns use seconds, and `response_bytes` is in bytes. A positive time saving means the second revision was faster.

Outside-engine time is HTTP time minus engine time per request. For the direct comparison, `before_headers` is time to headers minus engine time and `after_headers` is HTTP time minus time to headers. These are estimates. Individual PNG, Base64, JSON and socket costs are not isolated. The historical records have no header timing. Medians of the pieces do not generally sum to the median of the total.

Using means to keep the decomposition additive, the direct comparison saved 43.0 ms in HTTP time. Engine time increased by 46.5 ms and time outside the engine fell by 89.5 ms. Of that decrease, 83.0 ms came before the headers and 6.5 ms after. For the historical comparisons, mean savings fell from 347.2 ms to 18.5 ms. The outside-engine contribution dropped from +209.5 ms to −41.8 ms and the engine contribution from +137.6 ms to +60.2 ms. The evidence supports substantial variation outside the engine without identifying a specific host-side cause.
