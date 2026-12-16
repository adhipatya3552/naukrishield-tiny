# NaukriShield-Tiny: held-out evaluation

Test set: `data/test/heldout.jsonl`, 80 job offers in 7 language groups, written separately from the training seeds. Training rows that overlap a test offer (char 5-gram Jaccard > 0.5) are removed.

| System | Verdict acc | Macro-F1 | Scam recall | False alarm on genuine (lower is better) | Red-flag F1 | Valid JSON | Same language | Unsafe advice (count) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0-qwen3.5-397b-zero-shot-reference | 0.925 | 0.902 | 1.0 | 0.0 | 0.87 | 1.0 | 0.988 | 0 |
| 1-rules-baseline | 0.8 | 0.791 | 0.775 | 0.105 | 0.695 | 1.0 | 0.637 | 0 |
| 2-base-qwen3.5-4b-zero-shot | 0.825 | 0.796 | 0.975 | 0.0 | 0.751 | 0.988 | 0.962 | 0 |
| 3-naukrishield-tiny | 0.938 | 0.978 | 0.875 | 0.0 | 0.807 | 0.938 | 1.0 | 0 |

## Verdict accuracy by language

| System | bn | en | hi | hinglish | mr | ta | te |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0-qwen3.5-397b-zero-shot-reference | 0.75 | 0.971 | 0.923 | 0.941 | 0.75 | 0.75 | 1.0 |
| 1-rules-baseline | 1.0 | 0.824 | 0.615 | 0.706 | 1.0 | 1.0 | 1.0 |
| 2-base-qwen3.5-4b-zero-shot | 0.75 | 0.882 | 0.615 | 0.882 | 1.0 | 0.75 | 0.75 |
| 3-naukrishield-tiny | 0.75 | 1.0 | 1.0 | 1.0 | 1.0 | 0.5 | 0.5 |
