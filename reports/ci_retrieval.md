# Retrieval ablation (FinanceBench open-source split)

Corpus: 84 filings, 12,013 pages. 150 questions with gold evidence pages.
A hit means a gold evidence page is among the top-k distinct pages returned. 95% CI by bootstrap.

Router: company resolved 98%, gold filing ranked first 88%, in top 2 95%.

| Configuration | Hit@1 | Hit@5 (95% CI) | Hit@10 | MRR@10 | p vs BM25 routed |
|---|---:|---:|---:|---:|---:|
| BM25 · shared store | 0.080 | 0.120 (0.07–0.17) | 0.147 | 0.100 | 0.999 |
| BM25 · routed | 0.087 | 0.180 (0.12–0.25) | 0.260 | 0.132 | 1.000 |
| TF-IDF · routed | 0.100 | 0.193 (0.13–0.26) | 0.267 | 0.140 | 0.360 |
| Hybrid RRF · routed | 0.087 | 0.187 (0.13–0.25) | 0.280 | 0.134 | 0.451 |
| BM25 + query rewrite · routed | 0.133 | 0.427 (0.35–0.51) | 0.567 | 0.252 | 0.000 |
| Hybrid + query rewrite · routed | 0.180 | 0.493 (0.41–0.57) | 0.600 | 0.310 | 0.000 |
| Hybrid + rewrite + numeric prior · routed | 0.240 | 0.600 (0.52–0.68) | 0.680 | 0.384 | 0.000 |
| Hybrid + rewrite + numeric prior · shared | 0.060 | 0.200 (0.14–0.27) | 0.267 | 0.121 | 0.328 |
| Hybrid + rewrite + numeric prior · oracle doc | 0.407 | 0.693 (0.62–0.77) | 0.807 | 0.530 | 0.000 |

Hit@5 by question type:

| Configuration | metrics | domain | novel |
|---|---:|---:|---:|
| BM25 · shared store | 0.000 | 0.120 | 0.240 |
| BM25 · routed | 0.080 | 0.200 | 0.260 |
| TF-IDF · routed | 0.200 | 0.120 | 0.260 |
| Hybrid RRF · routed | 0.160 | 0.140 | 0.260 |
| BM25 + query rewrite · routed | 0.580 | 0.320 | 0.380 |
| Hybrid + query rewrite · routed | 0.640 | 0.440 | 0.400 |
| Hybrid + rewrite + numeric prior · routed | 0.940 | 0.500 | 0.360 |
| Hybrid + rewrite + numeric prior · shared | 0.220 | 0.120 | 0.260 |
| Hybrid + rewrite + numeric prior · oracle doc | 0.980 | 0.560 | 0.540 |
