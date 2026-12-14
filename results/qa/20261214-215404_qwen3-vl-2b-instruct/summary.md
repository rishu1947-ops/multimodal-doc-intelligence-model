### Zero-shot baseline: `qwen3-vl:2b-instruct`

| slice | tools | tools_noimg |
|---|---|---|
| ALL | 94% (61/65) | 86% (56/65) |
| modality=chart | 96% (21/22) | 77% (17/22) |
| modality=cross | 100% (4/4) | 100% (4/4) |
| modality=table | 92% (34/37) | 89% (33/37) |
| modality=text | 100% (2/2) | 100% (2/2) |
| source=derived | 85% (17/20) | 90% (18/20) |
| source=estimate | 100% (5/5) | 60% (3/5) |
| source=printed_label | 92% (11/12) | 83% (10/12) |
| source=table | 100% (22/22) | 86% (19/22) |
| source=text | 100% (2/2) | 100% (2/2) |
| source=unanswerable | 100% (4/4) | 100% (4/4) |
| mean latency (s) | 3.73 | 3.26 |
