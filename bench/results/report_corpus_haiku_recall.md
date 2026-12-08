Corpus: corpus · Reader: haiku · trials: 3 · query-aware: False · recall: True

| method | tokens | saved vs full | fact survival | QA accuracy | compress ms |
|---|---:|---:|---:|---:|---:|
| full | 89,268 | 0.0% | 100.0% | 99.1% (107/108) | 0 |
| ctxladder | 18,949 | 78.8% | 97.2% | 93.5% (101/108) | 153 |
| ctxladder@25% | 10,519 | 88.2% | 72.2% | 88.9% (96/108) | 152 |
| ctxladder@10% | 6,564 | 92.6% | 72.2% | 85.2% (92/108) | 152 |

Per-scenario tokens / QA correct:

| scenario | full | ctxladder | ctxladder@25% | ctxladder@10% |
|---|---:|---:|---:|---:|
| s1_tests | 1,627 · 6.0/6 | 1,499 · 6.0/6 | 415 · 6.0/6 | 305 · 6.0/6 |
| s2_incident | 32,488 · 6.0/6 | 1,078 · 6.0/6 | 1,078 · 6.0/6 | 1,078 · 6.0/6 |
| s3_repo | 22,410 · 6.0/6 | 8,547 · 4.7/6 | 4,190 · 4.0/6 | 1,907 · 4.7/6 |
| s4_data | 25,580 · 6.0/6 | 3,541 · 5.0/6 | 3,541 · 5.0/6 | 2,422 · 5.0/6 |
| s5_longchat | 4,970 · 6.0/6 | 3,425 · 6.0/6 | 702 · 6.0/6 | 657 · 6.0/6 |
| s6_config | 2,193 · 5.7/6 | 859 · 6.0/6 | 593 · 5.0/6 | 195 · 3.0/6 |
