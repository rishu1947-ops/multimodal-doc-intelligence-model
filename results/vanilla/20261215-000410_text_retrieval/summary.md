### Vanilla end-to-end: retrieval only, mode=text, k_text=3, k_images=1

| slice | hit@1 | hit@k | all@k |
|---|---|---|---|
| ALL | 45% (29/65) | 74% (48/65) | 72% (47/65) |
| modality=chart | 55% (12/22) | 73% (16/22) | 73% (16/22) |
| modality=cross | 25% (1/4) | 50% (2/4) | 25% (1/4) |
| modality=table | 41% (15/37) | 78% (29/37) | 78% (29/37) |
| modality=text | 50% (1/2) | 50% (1/2) | 50% (1/2) |
| source=derived | 20% (4/20) | 55% (11/20) | 50% (10/20) |
| source=estimate | 100% (5/5) | 100% (5/5) | 100% (5/5) |
| source=printed_label | 42% (5/12) | 58% (7/12) | 58% (7/12) |
| source=table | 64% (14/22) | 95% (21/22) | 95% (21/22) |
| source=text | 50% (1/2) | 50% (1/2) | 50% (1/2) |
| source=unanswerable | 0% (0/4) | 75% (3/4) | 75% (3/4) |
