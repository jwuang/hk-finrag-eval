# GPU reranker comparison

v2 uses table-aware hybrid RRF. Both v3 variants rerank the same candidate pool.

Retrieval timings exclude query embedding. For v3, retrieval includes query expansion, pool retrieval and reranking. Rerank timings exclude model load and warmup.

## Retrieval quality

| scope | benchmark | category | variant | sample_count | doc_recall_at_3 | doc_recall_at_5 | doc_recall_at_10 | page_recall_at_3 | page_recall_at_5 | page_recall_at_10 | mrr_at_5 | ndcg_at_5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overall | combined | All | v2 | 140 | 1.000 | 1.000 | 1.000 | 0.520 | 0.649 | 0.798 | 0.489 | 0.495 |
| category | combined | Direct lookup | v2 | 46 | 1.000 | 1.000 | 1.000 | 0.630 | 0.804 | 0.913 | 0.487 | 0.566 |
| category | combined | Numerical reasoning | v2 | 54 | 1.000 | 1.000 | 1.000 | 0.509 | 0.602 | 0.759 | 0.469 | 0.473 |
| category | combined | Multi hop | v2 | 24 | 1.000 | 1.000 | 1.000 | 0.333 | 0.458 | 0.667 | 0.538 | 0.408 |
| category | combined | Unanswerable | v2 | 16 | 1.000 | 1.000 | 1.000 | N/A | N/A | N/A | N/A | N/A |
| overall | financebench | All | v2 | 60 | 1.000 | 1.000 | 1.000 | 0.492 | 0.650 | 0.783 | 0.476 | 0.491 |
| category | financebench | Direct lookup | v2 | 26 | 1.000 | 1.000 | 1.000 | 0.615 | 0.808 | 0.923 | 0.529 | 0.598 |
| category | financebench | Numerical reasoning | v2 | 30 | 1.000 | 1.000 | 1.000 | 0.417 | 0.550 | 0.717 | 0.466 | 0.433 |
| category | financebench | Multi hop | v2 | 4 | 1.000 | 1.000 | 1.000 | 0.250 | 0.375 | 0.375 | 0.208 | 0.233 |
| category | financebench | Unanswerable | v2 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| overall | hkex | All | v2 | 80 | 1.000 | 1.000 | 1.000 | 0.547 | 0.648 | 0.812 | 0.502 | 0.498 |
| category | hkex | Direct lookup | v2 | 20 | 1.000 | 1.000 | 1.000 | 0.650 | 0.800 | 0.900 | 0.432 | 0.524 |
| category | hkex | Numerical reasoning | v2 | 24 | 1.000 | 1.000 | 1.000 | 0.625 | 0.667 | 0.812 | 0.474 | 0.523 |
| category | hkex | Multi hop | v2 | 20 | 1.000 | 1.000 | 1.000 | 0.350 | 0.475 | 0.725 | 0.604 | 0.443 |
| category | hkex | Unanswerable | v2 | 16 | 1.000 | 1.000 | 1.000 | N/A | N/A | N/A | N/A | N/A |
| overall | combined | All | v3_base | 140 | 1.000 | 1.000 | 1.000 | 0.452 | 0.569 | 0.758 | 0.422 | 0.426 |
| category | combined | Direct lookup | v3_base | 46 | 1.000 | 1.000 | 1.000 | 0.652 | 0.783 | 0.913 | 0.499 | 0.569 |
| category | combined | Numerical reasoning | v3_base | 54 | 1.000 | 1.000 | 1.000 | 0.315 | 0.435 | 0.685 | 0.273 | 0.299 |
| category | combined | Multi hop | v3_base | 24 | 1.000 | 1.000 | 1.000 | 0.375 | 0.458 | 0.625 | 0.609 | 0.438 |
| category | combined | Unanswerable | v3_base | 16 | 1.000 | 1.000 | 1.000 | N/A | N/A | N/A | N/A | N/A |
| overall | financebench | All | v3_base | 60 | 1.000 | 1.000 | 1.000 | 0.417 | 0.575 | 0.775 | 0.377 | 0.411 |
| category | financebench | Direct lookup | v3_base | 26 | 1.000 | 1.000 | 1.000 | 0.654 | 0.769 | 0.923 | 0.538 | 0.595 |
| category | financebench | Numerical reasoning | v3_base | 30 | 1.000 | 1.000 | 1.000 | 0.267 | 0.450 | 0.700 | 0.272 | 0.289 |
| category | financebench | Multi hop | v3_base | 4 | 1.000 | 1.000 | 1.000 | 0.000 | 0.250 | 0.375 | 0.113 | 0.125 |
| category | financebench | Unanswerable | v3_base | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| overall | hkex | All | v3_base | 80 | 1.000 | 1.000 | 1.000 | 0.484 | 0.562 | 0.742 | 0.465 | 0.441 |
| category | hkex | Direct lookup | v3_base | 20 | 1.000 | 1.000 | 1.000 | 0.650 | 0.800 | 0.900 | 0.449 | 0.536 |
| category | hkex | Numerical reasoning | v3_base | 24 | 1.000 | 1.000 | 1.000 | 0.375 | 0.417 | 0.667 | 0.274 | 0.311 |
| category | hkex | Multi hop | v3_base | 20 | 1.000 | 1.000 | 1.000 | 0.450 | 0.500 | 0.675 | 0.708 | 0.501 |
| category | hkex | Unanswerable | v3_base | 16 | 1.000 | 1.000 | 1.000 | N/A | N/A | N/A | N/A | N/A |
| overall | combined | All | v3_m3 | 140 | 1.000 | 1.000 | 1.000 | 0.569 | 0.677 | 0.819 | 0.547 | 0.548 |
| category | combined | Direct lookup | v3_m3 | 46 | 1.000 | 1.000 | 1.000 | 0.717 | 0.804 | 0.935 | 0.662 | 0.698 |
| category | combined | Numerical reasoning | v3_m3 | 54 | 1.000 | 1.000 | 1.000 | 0.500 | 0.639 | 0.778 | 0.418 | 0.454 |
| category | combined | Multi hop | v3_m3 | 24 | 1.000 | 1.000 | 1.000 | 0.438 | 0.521 | 0.688 | 0.618 | 0.474 |
| category | combined | Unanswerable | v3_m3 | 16 | 1.000 | 1.000 | 1.000 | N/A | N/A | N/A | N/A | N/A |
| overall | financebench | All | v3_m3 | 60 | 1.000 | 1.000 | 1.000 | 0.592 | 0.733 | 0.842 | 0.522 | 0.558 |
| category | financebench | Direct lookup | v3_m3 | 26 | 1.000 | 1.000 | 1.000 | 0.808 | 0.808 | 0.923 | 0.731 | 0.751 |
| category | financebench | Numerical reasoning | v3_m3 | 30 | 1.000 | 1.000 | 1.000 | 0.467 | 0.717 | 0.833 | 0.392 | 0.438 |
| category | financebench | Multi hop | v3_m3 | 4 | 1.000 | 1.000 | 1.000 | 0.125 | 0.375 | 0.375 | 0.146 | 0.202 |
| category | financebench | Unanswerable | v3_m3 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| overall | hkex | All | v3_m3 | 80 | 1.000 | 1.000 | 1.000 | 0.547 | 0.625 | 0.797 | 0.571 | 0.540 |
| category | hkex | Direct lookup | v3_m3 | 20 | 1.000 | 1.000 | 1.000 | 0.600 | 0.800 | 0.950 | 0.573 | 0.629 |
| category | hkex | Numerical reasoning | v3_m3 | 24 | 1.000 | 1.000 | 1.000 | 0.542 | 0.542 | 0.708 | 0.451 | 0.475 |
| category | hkex | Multi hop | v3_m3 | 20 | 1.000 | 1.000 | 1.000 | 0.500 | 0.550 | 0.750 | 0.713 | 0.528 |
| category | hkex | Unanswerable | v3_m3 | 16 | 1.000 | 1.000 | 1.000 | N/A | N/A | N/A | N/A | N/A |

## Latency

| scope | benchmark | category | variant | model_name | device | batch_size | rerank_p50_ms | rerank_p95_ms | rerank_mean_ms | retrieval_p50_ms | retrieval_p95_ms | retrieval_mean_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overall | combined | All | v2 | none | cpu | N/A | N/A | N/A | N/A | 579.699 | 1,244.100 | 684.653 |
| category | combined | Direct lookup | v2 | none | cpu | N/A | N/A | N/A | N/A | 543.960 | 932.989 | 603.979 |
| category | combined | Numerical reasoning | v2 | none | cpu | N/A | N/A | N/A | N/A | 593.992 | 1,121.056 | 714.945 |
| category | combined | Multi hop | v2 | none | cpu | N/A | N/A | N/A | N/A | 608.280 | 1,116.905 | 688.518 |
| category | combined | Unanswerable | v2 | none | cpu | N/A | N/A | N/A | N/A | 581.025 | 1,502.285 | 808.555 |
| overall | financebench | All | v2 | none | cpu | N/A | N/A | N/A | N/A | 558.157 | 1,111.820 | 663.289 |
| category | financebench | Direct lookup | v2 | none | cpu | N/A | N/A | N/A | N/A | 490.339 | 753.162 | 560.142 |
| category | financebench | Numerical reasoning | v2 | none | cpu | N/A | N/A | N/A | N/A | 639.010 | 1,127.213 | 758.478 |
| category | financebench | Multi hop | v2 | none | cpu | N/A | N/A | N/A | N/A | 646.744 | 694.715 | 619.830 |
| category | financebench | Unanswerable | v2 | none | cpu | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| overall | hkex | All | v2 | none | cpu | N/A | N/A | N/A | N/A | 587.370 | 1,322.960 | 700.675 |
| category | hkex | Direct lookup | v2 | none | cpu | N/A | N/A | N/A | N/A | 577.800 | 992.392 | 660.967 |
| category | hkex | Numerical reasoning | v2 | none | cpu | N/A | N/A | N/A | N/A | 590.028 | 938.313 | 660.528 |
| category | hkex | Multi hop | v2 | none | cpu | N/A | N/A | N/A | N/A | 598.604 | 1,203.976 | 702.256 |
| category | hkex | Unanswerable | v2 | none | cpu | N/A | N/A | N/A | N/A | 581.025 | 1,502.285 | 808.555 |
| overall | combined | All | v3_base | BAAI/bge-reranker-base | cuda | 16 | 445.407 | 697.007 | 460.338 | 1,118.405 | 3,060.975 | 1,586.212 |
| category | combined | Direct lookup | v3_base | BAAI/bge-reranker-base | cuda | 16 | 436.793 | 709.978 | 467.596 | 1,041.859 | 2,454.035 | 1,266.331 |
| category | combined | Numerical reasoning | v3_base | BAAI/bge-reranker-base | cuda | 16 | 446.797 | 698.013 | 468.067 | 1,064.011 | 2,975.248 | 1,475.430 |
| category | combined | Multi hop | v3_base | BAAI/bge-reranker-base | cuda | 16 | 452.257 | 519.966 | 454.935 | 2,356.708 | 2,763.055 | 2,296.583 |
| category | combined | Unanswerable | v3_base | BAAI/bge-reranker-base | cuda | 16 | 432.108 | 490.284 | 421.492 | 1,192.350 | 3,535.838 | 1,814.209 |
| overall | financebench | All | v3_base | BAAI/bge-reranker-base | cuda | 16 | 450.362 | 727.811 | 498.623 | 1,122.022 | 2,934.128 | 1,570.012 |
| category | financebench | Direct lookup | v3_base | BAAI/bge-reranker-base | cuda | 16 | 450.610 | 723.737 | 496.477 | 1,056.390 | 2,640.122 | 1,425.180 |
| category | financebench | Numerical reasoning | v3_base | BAAI/bge-reranker-base | cuda | 16 | 450.362 | 724.049 | 502.878 | 1,202.872 | 3,111.430 | 1,715.348 |
| category | financebench | Multi hop | v3_base | BAAI/bge-reranker-base | cuda | 16 | 480.880 | 651.114 | 480.657 | 999.720 | 2,483.183 | 1,421.395 |
| category | financebench | Unanswerable | v3_base | BAAI/bge-reranker-base | cuda | 16 | N/A | N/A | N/A | N/A | N/A | N/A |
| overall | hkex | All | v3_base | BAAI/bge-reranker-base | cuda | 16 | 439.230 | 475.776 | 431.625 | 1,118.405 | 3,060.975 | 1,598.363 |
| category | hkex | Direct lookup | v3_base | BAAI/bge-reranker-base | cuda | 16 | 430.933 | 460.017 | 430.050 | 1,023.963 | 1,250.191 | 1,059.827 |
| category | hkex | Numerical reasoning | v3_base | BAAI/bge-reranker-base | cuda | 16 | 436.895 | 470.831 | 424.553 | 1,014.508 | 2,565.364 | 1,175.531 |
| category | hkex | Multi hop | v3_base | BAAI/bge-reranker-base | cuda | 16 | 452.257 | 478.920 | 449.791 | 2,384.633 | 2,895.250 | 2,471.620 |
| category | hkex | Unanswerable | v3_base | BAAI/bge-reranker-base | cuda | 16 | 432.108 | 490.284 | 421.492 | 1,192.350 | 3,535.838 | 1,814.209 |
| overall | combined | All | v3_m3 | BAAI/bge-reranker-v2-m3 | cuda | 16 | 2,120.714 | 2,693.781 | 1,990.983 | 2,868.908 | 4,799.476 | 3,116.857 |
| category | combined | Direct lookup | v3_m3 | BAAI/bge-reranker-v2-m3 | cuda | 16 | 2,094.809 | 2,651.016 | 1,928.454 | 2,776.736 | 3,980.548 | 2,727.189 |
| category | combined | Numerical reasoning | v3_m3 | BAAI/bge-reranker-v2-m3 | cuda | 16 | 2,189.251 | 2,845.932 | 2,119.847 | 2,833.552 | 5,051.438 | 3,127.209 |
| category | combined | Multi hop | v3_m3 | BAAI/bge-reranker-v2-m3 | cuda | 16 | 2,124.438 | 2,596.207 | 2,028.452 | 3,965.657 | 4,651.171 | 3,870.099 |
| category | combined | Unanswerable | v3_m3 | BAAI/bge-reranker-v2-m3 | cuda | 16 | 1,562.288 | 2,671.959 | 1,679.634 | 3,113.693 | 4,546.662 | 3,072.352 |
| overall | financebench | All | v3_m3 | BAAI/bge-reranker-v2-m3 | cuda | 16 | 2,205.135 | 2,830.874 | 2,034.638 | 2,862.975 | 4,829.179 | 3,106.027 |
| category | financebench | Direct lookup | v3_m3 | BAAI/bge-reranker-v2-m3 | cuda | 16 | 2,050.732 | 2,637.639 | 1,829.037 | 2,735.111 | 4,246.182 | 2,757.740 |
| category | financebench | Numerical reasoning | v3_m3 | BAAI/bge-reranker-v2-m3 | cuda | 16 | 2,240.498 | 3,148.461 | 2,275.872 | 2,996.483 | 5,352.362 | 3,488.342 |
| category | financebench | Multi hop | v3_m3 | BAAI/bge-reranker-v2-m3 | cuda | 16 | 1,586.671 | 2,156.394 | 1,561.793 | 2,489.465 | 3,345.359 | 2,502.532 |
| category | financebench | Unanswerable | v3_m3 | BAAI/bge-reranker-v2-m3 | cuda | 16 | N/A | N/A | N/A | N/A | N/A | N/A |
| overall | hkex | All | v3_m3 | BAAI/bge-reranker-v2-m3 | cuda | 16 | 2,038.859 | 2,635.103 | 1,958.241 | 2,887.598 | 4,604.450 | 3,124.980 |
| category | hkex | Direct lookup | v3_m3 | BAAI/bge-reranker-v2-m3 | cuda | 16 | 2,141.160 | 2,639.738 | 2,057.696 | 2,776.736 | 3,329.295 | 2,687.473 |
| category | hkex | Numerical reasoning | v3_m3 | BAAI/bge-reranker-v2-m3 | cuda | 16 | 2,047.609 | 2,594.084 | 1,924.815 | 2,669.392 | 3,840.262 | 2,675.793 |
| category | hkex | Multi hop | v3_m3 | BAAI/bge-reranker-v2-m3 | cuda | 16 | 2,152.932 | 2,605.198 | 2,121.783 | 4,086.302 | 4,770.198 | 4,143.613 |
| category | hkex | Unanswerable | v3_m3 | BAAI/bge-reranker-v2-m3 | cuda | 16 | 1,562.288 | 2,671.959 | 1,679.634 | 3,113.693 | 4,546.662 | 3,072.352 |

## Trace parity

v3_base top-5 trace parity against CPU v4: 140/140 exact matches

Mismatched sample IDs: none

Missing trace sample IDs: none
