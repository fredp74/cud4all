# Cud4All Ignition - Cross-Machine Reproducibility V1

Validation date: 2026-12-03

## Validated configurations

| Component | GMKtec M7 | Gaming PC |
|---|---|---|
| CPU | Ryzen 7 PRO 6850H | Ryzen 7 5700X |
| GPU | Radeon 680M | Radeon RX 7600 |
| Architecture | RDNA2 | RDNA3 |
| Python | 3.13.14 | 3.12.10 |
| Operating system | Windows 11 | Windows 11 |
| CPU test suite | 714 PASS | 714 PASS |
| OpenCL-enabled suite | 736 PASS | 736 PASS |

Validated code revision: `5754db5`.

## Experimental scope

- 2 portable campaign bundles.
- 6 calibration campaigns.
- 24 workloads per campaign.
- 15 repetitions per workload and backend.
- 4,320 timed repetitions.
- 17,280 raw timing values.
- 96 cross-campaign metric records.
- 144 adaptive planning decisions.
- 3 planning policies: performance, balanced and latency.
- Minimum speedup threshold: 1.10.

## Methodology

Both machines analyzed identical portable campaign bundles.

Local hardware inspection was explicitly blocked during analysis.

Metric records were sorted by operation, size and backend.
Planning decisions were generated in policy and workload order.

Results were serialized as canonical JSON using sorted keys,
compact separators, ASCII encoding of non-ASCII characters,
and rejection of non-finite numbers.

SHA-256 digests were calculated over the UTF-8 serialized results.

## Reproducibility results

| Dataset | Output | Result |
|---|---|---|
| Radeon 680M | Statistical metrics | Exact match |
| Radeon 680M | Planning decisions | Exact match |
| Radeon RX 7600 | Statistical metrics | Exact match |
| Radeon RX 7600 | Planning decisions | Exact match |

Overall result: **4/4 PASS**.

## Reference SHA-256 digests

~~~text
1158d9538a6453ab8f6d9e5e5e364c559a432e5ea3651bc37e96a4ab1994650c  680m-metrics
7b0d96dccd3f462d8d643e7227265005a0c53399439b14f9dda8d71d5f86235c  680m-decisions
bbb5b569031b8d8c17c65e481d5117746b05a8988332de3fc7838478dde447d1  rx7600-metrics
4f16e07e0504c72b56fcba8b97b9023a6ced6633f1ef401896827ab39b0f4400  rx7600-decisions
~~~

## Source bundle SHA-256 digests

~~~text
e4310a530db1d03a18f83d4638fa2dcec07fb033e28af2dccdcfc4ea81a6df2c  680m-portable-v1.json
a0414f7f7beb8b14cb612e312ed24f5b1f8115478d92c878e22421d334597899  rx7600-portable-v1.json
~~~

## Conclusions

Cud4All Portable Campaign Analytics produced identical serialized
statistical results and adaptive planning decisions on both
validated configurations.

## Limitations

- Validation is limited to the tested datasets and environments.
- Physical GPU execution times are not expected to be identical.
- Universal numerical reproducibility is not established.
- SHA-256 digests establish matching outputs, not authenticity.
- Original portable bundles are retained separately.
- This experiment does not establish CUDA compatibility.