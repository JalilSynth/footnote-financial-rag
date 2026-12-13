# Retrieval ablation (FinanceBench open-source split)

Corpus: 360 filings, 53,399 pages. 150 questions with gold evidence pages.
A hit means a gold evidence page is among the top-k distinct pages returned. 95% CI by bootstrap.

Router: company resolved 98%, gold filing ranked first 85%, in top 2 91%.

| Configuration | Hit@1 | Hit@5 (95% CI) | Hit@10 | MRR@10 | p vs BM25 routed |
|---|---:|---:|---:|---:|---:|
| BM25 · shared store | 0.067 | 0.107 (0.06–0.16) | 0.127 | 0.084 | 1.000 |
| BM25 · routed | 0.073 | 0.187 (0.13–0.25) | 0.287 | 0.133 | 1.000 |
| TF-IDF · routed | 0.053 | 0.207 (0.15–0.27) | 0.287 | 0.120 | 0.307 |
| LSA-256 (dense, no model) · routed | 0.133 | 0.273 (0.21–0.35) | 0.313 | 0.192 | 0.004 |
| Hybrid RRF · routed | 0.087 | 0.200 (0.14–0.27) | 0.307 | 0.141 | 0.339 |
| BM25 + query rewrite · routed | 0.127 | 0.393 (0.31–0.47) | 0.553 | 0.250 | 0.000 |
| Hybrid + query rewrite · routed | 0.220 | 0.487 (0.41–0.57) | 0.600 | 0.337 | 0.000 |
| Hybrid + rewrite + numeric prior · routed | 0.213 | 0.587 (0.51–0.67) | 0.687 | 0.380 | 0.000 |
| Hybrid + rewrite + numeric prior · shared | 0.027 | 0.093 (0.05–0.14) | 0.133 | 0.055 | 0.999 |
| Hybrid + rewrite + numeric prior · oracle doc | 0.407 | 0.693 (0.62–0.77) | 0.793 | 0.528 | 0.000 |
| Windows 220w · Hybrid + rewrite + prior · routed | 0.240 | 0.533 (0.45–0.61) | 0.653 | 0.365 | 0.000 |

Hit@5 by question type:

| Configuration | metrics | domain | novel |
|---|---:|---:|---:|
| BM25 · shared store | 0.000 | 0.080 | 0.240 |
| BM25 · routed | 0.100 | 0.180 | 0.280 |
| TF-IDF · routed | 0.220 | 0.080 | 0.320 |
| LSA-256 (dense, no model) · routed | 0.240 | 0.220 | 0.360 |
| Hybrid RRF · routed | 0.200 | 0.100 | 0.300 |
| BM25 + query rewrite · routed | 0.520 | 0.280 | 0.380 |
| Hybrid + query rewrite · routed | 0.700 | 0.400 | 0.360 |
| Hybrid + rewrite + numeric prior · routed | 0.960 | 0.480 | 0.320 |
| Hybrid + rewrite + numeric prior · shared | 0.080 | 0.020 | 0.180 |
| Hybrid + rewrite + numeric prior · oracle doc | 0.980 | 0.560 | 0.540 |
| Windows 220w · Hybrid + rewrite + prior · routed | 0.880 | 0.360 | 0.360 |
