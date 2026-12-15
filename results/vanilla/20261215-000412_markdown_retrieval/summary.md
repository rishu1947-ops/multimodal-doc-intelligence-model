### Vanilla end-to-end: retrieval only, mode=markdown, k_text=3, k_images=1

| slice | hit@1 | hit@k | all@k |
|---|---|---|---|
| ALL | 49% (32/65) | 78% (51/65) | 75% (49/65) |
| modality=chart | 55% (12/22) | 77% (17/22) | 77% (17/22) |
| modality=cross | 50% (2/4) | 75% (3/4) | 25% (1/4) |
| modality=table | 46% (17/37) | 81% (30/37) | 81% (30/37) |
| modality=text | 50% (1/2) | 50% (1/2) | 50% (1/2) |
| source=derived | 30% (6/20) | 60% (12/20) | 50% (10/20) |
| source=estimate | 100% (5/5) | 100% (5/5) | 100% (5/5) |
| source=printed_label | 42% (5/12) | 67% (8/12) | 67% (8/12) |
| source=table | 64% (14/22) | 100% (22/22) | 100% (22/22) |
| source=text | 50% (1/2) | 50% (1/2) | 50% (1/2) |
| source=unanswerable | 25% (1/4) | 75% (3/4) | 75% (3/4) |
