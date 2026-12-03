# Ablation study

Scores range from 0 to 1. The tables cover completed trace rows on disk. Each applicable query carries equal weight. N/A marks an empty denominator or unknown cost.

Document recall measures recovery of the named filing. Page metrics require gold evidence pages. Retrieval uses up to ten ranked chunks. Generation and judging use the first five.

Numeric accuracy uses questions with a gold number. Refusal accuracy uses questions with no supported answer. False refusal rate uses answerable questions.

Cold queries bypass the semantic cache. Tokens and cost are incremental pipeline usage under the persistent OpenAI request cache. Judge calls are excluded. Warm rows carry the verified cold answer’s evidence and grade. Their latency covers routing, embedding lookup and semantic lookup.

Warm replays used fakeredis.

## Combined overall

### Retrieval

| Version | N | DOC R@3 | DOC R@5 | DOC R@10 | PAGE R@3 | PAGE R@5 | PAGE R@10 | MRR@5 | NDCG@5 |
|---|---|---|---|---|---|---|---|---|---|
| v1 | 140 | 0.979 | 0.986 | 0.993 | 0.508 | 0.569 | 0.698 | 0.477 | 0.476 |
| v2 | 140 | 1.000 | 1.000 | 1.000 | 0.520 | 0.649 | 0.798 | 0.489 | 0.495 |
| v3 | 140 | 1.000 | 1.000 | 1.000 | 0.452 | 0.569 | 0.758 | 0.422 | 0.426 |
| v4 | 140 | 1.000 | 1.000 | 1.000 | 0.452 | 0.569 | 0.758 | 0.422 | 0.426 |
| v4_warm | 140 | 1.000 | 1.000 | 1.000 | 0.452 | 0.569 | 0.758 | 0.422 | 0.426 |

### Answer quality

| Version | N | Numeric accuracy | Faithfulness | Answer correctness | Refusal accuracy | False refusal rate |
|---|---|---|---|---|---|---|
| v1 | 140 | 0.588 | 0.921 | 0.755 | 0.125 | 0.024 |
| v2 | 140 | 0.565 | 0.990 | 0.822 | 0.125 | 0.016 |
| v3 | 140 | 0.565 | 0.994 | 0.794 | 0.062 | 0.000 |
| v4 | 140 | 0.600 | 0.939 | 0.709 | 1.000 | 0.282 |
| v4_warm | 140 | 0.600 | 0.939 | 0.709 | 1.000 | 0.282 |

### Latency and usage

| Version | N | P50 ms | P95 ms | Mean ms | Prompt tokens/query | Completion tokens/query | USD/100 queries | Cache hit rate |
|---|---|---|---|---|---|---|---|---|
| v1 | 140 | 3,498.686 | 9,969.529 | 4,744.116 | 1,408.450 | 113.114 | 0.3891 | 0.000 |
| v2 | 140 | 3,662.273 | 9,319.027 | 4,223.030 | 1,831.671 | 126.521 | 0.4929 | 0.000 |
| v3 | 140 | 24,105.807 | 33,197.783 | 25,350.944 | 1,961.186 | 150.207 | 0.5424 | 0.000 |
| v4 | 140 | 25,030.590 | 32,802.532 | 25,339.236 | 3,289.600 | 200.243 | 0.8582 | 0.000 |
| v4_warm | 140 | 2.322 | 3.818 | 2.432 | 0.000 | 0.000 | 0.0000 | 1.000 |

## FinanceBench overall

### Retrieval

| Version | N | DOC R@3 | DOC R@5 | DOC R@10 | PAGE R@3 | PAGE R@5 | PAGE R@10 | MRR@5 | NDCG@5 |
|---|---|---|---|---|---|---|---|---|---|
| v1 | 60 | 0.950 | 0.967 | 0.983 | 0.575 | 0.608 | 0.742 | 0.505 | 0.520 |
| v2 | 60 | 1.000 | 1.000 | 1.000 | 0.492 | 0.650 | 0.783 | 0.476 | 0.491 |
| v3 | 60 | 1.000 | 1.000 | 1.000 | 0.417 | 0.575 | 0.775 | 0.377 | 0.411 |
| v4 | 60 | 1.000 | 1.000 | 1.000 | 0.417 | 0.575 | 0.775 | 0.377 | 0.411 |
| v4_warm | 60 | 1.000 | 1.000 | 1.000 | 0.417 | 0.575 | 0.775 | 0.377 | 0.411 |

### Answer quality

| Version | N | Numeric accuracy | Faithfulness | Answer correctness | Refusal accuracy | False refusal rate |
|---|---|---|---|---|---|---|
| v1 | 60 | 0.714 | 0.868 | 0.702 | N/A | 0.017 |
| v2 | 60 | 0.667 | 0.986 | 0.741 | N/A | 0.017 |
| v3 | 60 | 0.571 | 0.988 | 0.672 | N/A | 0.000 |
| v4 | 60 | 0.524 | 0.899 | 0.559 | N/A | 0.350 |
| v4_warm | 60 | 0.524 | 0.899 | 0.559 | N/A | 0.350 |

### Latency and usage

| Version | N | P50 ms | P95 ms | Mean ms | Prompt tokens/query | Completion tokens/query | USD/100 queries | Cache hit rate |
|---|---|---|---|---|---|---|---|---|
| v1 | 60 | 3,843.264 | 10,114.925 | 5,428.244 | 1,300.033 | 131.683 | 0.3861 | 0.000 |
| v2 | 60 | 4,026.965 | 9,848.998 | 4,917.725 | 1,854.283 | 161.983 | 0.5328 | 0.000 |
| v3 | 60 | 24,445.345 | 36,213.454 | 26,145.278 | 2,044.300 | 192.350 | 0.6012 | 0.000 |
| v4 | 60 | 25,046.112 | 34,917.602 | 25,905.148 | 3,280.617 | 226.917 | 0.8830 | 0.000 |
| v4_warm | 60 | 2.282 | 4.500 | 2.613 | 0.000 | 0.000 | 0.0000 | 1.000 |

## HKEX overall

### Retrieval

| Version | N | DOC R@3 | DOC R@5 | DOC R@10 | PAGE R@3 | PAGE R@5 | PAGE R@10 | MRR@5 | NDCG@5 |
|---|---|---|---|---|---|---|---|---|---|
| v1 | 80 | 1.000 | 1.000 | 1.000 | 0.445 | 0.531 | 0.656 | 0.452 | 0.434 |
| v2 | 80 | 1.000 | 1.000 | 1.000 | 0.547 | 0.648 | 0.812 | 0.502 | 0.498 |
| v3 | 80 | 1.000 | 1.000 | 1.000 | 0.484 | 0.562 | 0.742 | 0.465 | 0.441 |
| v4 | 80 | 1.000 | 1.000 | 1.000 | 0.484 | 0.562 | 0.742 | 0.465 | 0.441 |
| v4_warm | 80 | 1.000 | 1.000 | 1.000 | 0.484 | 0.562 | 0.742 | 0.465 | 0.441 |

### Answer quality

| Version | N | Numeric accuracy | Faithfulness | Answer correctness | Refusal accuracy | False refusal rate |
|---|---|---|---|---|---|---|
| v1 | 80 | 0.547 | 0.961 | 0.795 | 0.125 | 0.031 |
| v2 | 80 | 0.531 | 0.994 | 0.883 | 0.125 | 0.016 |
| v3 | 80 | 0.562 | 0.998 | 0.885 | 0.062 | 0.000 |
| v4 | 80 | 0.625 | 0.969 | 0.822 | 1.000 | 0.219 |
| v4_warm | 80 | 0.625 | 0.969 | 0.822 | 1.000 | 0.219 |

### Latency and usage

| Version | N | P50 ms | P95 ms | Mean ms | Prompt tokens/query | Completion tokens/query | USD/100 queries | Cache hit rate |
|---|---|---|---|---|---|---|---|---|
| v1 | 80 | 3,300.937 | 8,173.166 | 4,231.021 | 1,489.763 | 99.188 | 0.3914 | 0.000 |
| v2 | 80 | 3,462.413 | 5,541.206 | 3,702.008 | 1,814.713 | 99.925 | 0.4629 | 0.000 |
| v3 | 80 | 24,037.218 | 31,508.419 | 24,755.193 | 1,898.850 | 118.600 | 0.4984 | 0.000 |
| v4 | 80 | 25,006.052 | 31,155.809 | 24,914.802 | 3,296.338 | 180.238 | 0.8395 | 0.000 |
| v4_warm | 80 | 2.477 | 3.225 | 2.296 | 0.000 | 0.000 | 0.0000 | 1.000 |

## Category breakdown

### Combined

| Category | Version | N | Page R@5 | Numeric accuracy | Faithfulness | Answer correctness | Refusal accuracy | False refusal rate |
|---|---|---|---|---|---|---|---|---|
| Direct lookup | v1 | 46 | 0.652 | 0.381 | 0.948 | 0.715 | N/A | 0.022 |
| Direct lookup | v2 | 46 | 0.804 | 0.524 | 0.993 | 0.879 | N/A | 0.022 |
| Direct lookup | v3 | 46 | 0.783 | 0.571 | 0.988 | 0.858 | N/A | 0.000 |
| Direct lookup | v4 | 46 | 0.783 | 0.619 | 0.896 | 0.748 | N/A | 0.196 |
| Numerical reasoning | v1 | 54 | 0.556 | 0.705 | 0.881 | 0.709 | N/A | 0.037 |
| Numerical reasoning | v2 | 54 | 0.602 | 0.682 | 0.991 | 0.745 | N/A | 0.000 |
| Numerical reasoning | v3 | 54 | 0.435 | 0.659 | 0.997 | 0.700 | N/A | 0.000 |
| Numerical reasoning | v4 | 54 | 0.435 | 0.659 | 0.977 | 0.670 | N/A | 0.296 |
| Multi hop | v1 | 24 | 0.438 | 0.550 | 0.908 | 0.777 | N/A | 0.000 |
| Multi hop | v2 | 24 | 0.458 | 0.350 | 0.981 | 0.768 | N/A | 0.042 |
| Multi hop | v3 | 24 | 0.458 | 0.350 | 0.994 | 0.745 | N/A | 0.000 |
| Multi hop | v4 | 24 | 0.458 | 0.450 | 0.896 | 0.527 | N/A | 0.417 |
| Unanswerable | v1 | 16 | N/A | N/A | 1.000 | 0.994 | 0.125 | N/A |
| Unanswerable | v2 | 16 | N/A | N/A | 0.994 | 0.997 | 0.125 | N/A |
| Unanswerable | v3 | 16 | N/A | N/A | 1.000 | 1.000 | 0.062 | N/A |
| Unanswerable | v4 | 16 | N/A | N/A | 1.000 | 1.000 | 1.000 | N/A |

### FinanceBench

| Category | Version | N | Page R@5 | Numeric accuracy | Faithfulness | Answer correctness | Refusal accuracy | False refusal rate |
|---|---|---|---|---|---|---|---|---|
| Direct lookup | v1 | 26 | 0.654 | 1.000 | 0.908 | 0.727 | N/A | 0.000 |
| Direct lookup | v2 | 26 | 0.808 | 1.000 | 0.988 | 0.827 | N/A | 0.038 |
| Direct lookup | v3 | 26 | 0.769 | 1.000 | 0.979 | 0.751 | N/A | 0.000 |
| Direct lookup | v4 | 26 | 0.769 | 1.000 | 0.815 | 0.557 | N/A | 0.346 |
| Numerical reasoning | v1 | 30 | 0.600 | 0.700 | 0.818 | 0.676 | N/A | 0.033 |
| Numerical reasoning | v2 | 30 | 0.550 | 0.650 | 0.987 | 0.675 | N/A | 0.000 |
| Numerical reasoning | v3 | 30 | 0.450 | 0.550 | 0.995 | 0.600 | N/A | 0.000 |
| Numerical reasoning | v4 | 30 | 0.450 | 0.500 | 0.958 | 0.543 | N/A | 0.400 |
| Multi hop | v1 | 4 | 0.375 | N/A | 0.988 | 0.738 | N/A | 0.000 |
| Multi hop | v2 | 4 | 0.375 | N/A | 0.963 | 0.675 | N/A | 0.000 |
| Multi hop | v3 | 4 | 0.250 | N/A | 1.000 | 0.700 | N/A | 0.000 |
| Multi hop | v4 | 4 | 0.250 | N/A | 1.000 | 0.688 | N/A | 0.000 |
| Unanswerable | v1 | 0 | N/A | N/A | N/A | N/A | N/A | N/A |
| Unanswerable | v2 | 0 | N/A | N/A | N/A | N/A | N/A | N/A |
| Unanswerable | v3 | 0 | N/A | N/A | N/A | N/A | N/A | N/A |
| Unanswerable | v4 | 0 | N/A | N/A | N/A | N/A | N/A | N/A |

### HKEX

| Category | Version | N | Page R@5 | Numeric accuracy | Faithfulness | Answer correctness | Refusal accuracy | False refusal rate |
|---|---|---|---|---|---|---|---|---|
| Direct lookup | v1 | 20 | 0.650 | 0.350 | 1.000 | 0.700 | N/A | 0.050 |
| Direct lookup | v2 | 20 | 0.800 | 0.500 | 1.000 | 0.948 | N/A | 0.000 |
| Direct lookup | v3 | 20 | 0.800 | 0.550 | 1.000 | 0.997 | N/A | 0.000 |
| Direct lookup | v4 | 20 | 0.800 | 0.600 | 1.000 | 0.997 | N/A | 0.000 |
| Numerical reasoning | v1 | 24 | 0.500 | 0.708 | 0.959 | 0.750 | N/A | 0.042 |
| Numerical reasoning | v2 | 24 | 0.667 | 0.708 | 0.996 | 0.833 | N/A | 0.000 |
| Numerical reasoning | v3 | 24 | 0.417 | 0.750 | 1.000 | 0.825 | N/A | 0.000 |
| Numerical reasoning | v4 | 24 | 0.417 | 0.792 | 1.000 | 0.829 | N/A | 0.167 |
| Multi hop | v1 | 20 | 0.450 | 0.550 | 0.893 | 0.785 | N/A | 0.000 |
| Multi hop | v2 | 20 | 0.475 | 0.350 | 0.985 | 0.787 | N/A | 0.050 |
| Multi hop | v3 | 20 | 0.500 | 0.350 | 0.993 | 0.754 | N/A | 0.000 |
| Multi hop | v4 | 20 | 0.500 | 0.450 | 0.875 | 0.495 | N/A | 0.500 |
| Unanswerable | v1 | 16 | N/A | N/A | 1.000 | 0.994 | 0.125 | N/A |
| Unanswerable | v2 | 16 | N/A | N/A | 0.994 | 0.997 | 0.125 | N/A |
| Unanswerable | v3 | 16 | N/A | N/A | 1.000 | 1.000 | 0.062 | N/A |
| Unanswerable | v4 | 16 | N/A | N/A | 1.000 | 1.000 | 1.000 | N/A |
