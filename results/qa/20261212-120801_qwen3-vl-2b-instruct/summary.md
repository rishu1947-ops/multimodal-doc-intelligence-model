### Zero-shot baseline: `qwen3-vl:2b-instruct`

| slice | tools | tools_noimg |
|---|---|---|
| ALL | 78% (51/65) | 68% (44/65) |
| modality=chart | 77% (17/22) | 68% (15/22) |
| modality=cross | 0% (0/4) | 0% (0/4) |
| modality=table | 92% (34/37) | 78% (29/37) |
| modality=text | 0% (0/2) | 0% (0/2) |
| source=derived | 65% (13/20) | 70% (14/20) |
| source=estimate | 20% (1/5) | 0% (0/5) |
| source=printed_label | 92% (11/12) | 92% (11/12) |
| source=table | 100% (22/22) | 68% (15/22) |
| source=text | 0% (0/2) | 0% (0/2) |
| source=unanswerable | 100% (4/4) | 100% (4/4) |
| mean latency (s) | 3.67 | 3.06 |
