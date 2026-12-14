### Zero-shot baseline: `qwen3-vl:2b-instruct`

| slice | tools | tools_noimg |
|---|---|---|
| ALL | 86% (56/65) | 78% (51/65) |
| modality=chart | 77% (17/22) | 68% (15/22) |
| modality=cross | 50% (2/4) | 25% (1/4) |
| modality=table | 95% (35/37) | 89% (33/37) |
| modality=text | 100% (2/2) | 100% (2/2) |
| source=derived | 80% (16/20) | 75% (15/20) |
| source=estimate | 20% (1/5) | 0% (0/5) |
| source=printed_label | 92% (11/12) | 92% (11/12) |
| source=table | 100% (22/22) | 86% (19/22) |
| source=text | 100% (2/2) | 100% (2/2) |
| source=unanswerable | 100% (4/4) | 100% (4/4) |
| mean latency (s) | 3.71 | 2.94 |
