# desklib retrained with sonnet's loop texts (prereg/2026-12-30-defender-v2.md, arm c1)

v1: desklib fine-tuned on best-of-N texts ([defender](defender.md)). v2: the same recipe with the derive-half rewrites of claude-sonnet-5-5's feedback loop added. Eval-half documents, against the eval-half human texts of each dataset. A cell is AUROC / TPR at 1% FPR [95% CI].

- **H1 (v2 catches at least 90% of sonnet's loop texts and of the best-of-N texts, and 99% of the starting texts): supported**
- Instrument checks: desklib equals its stored scores within 0.0e+00; v2 on its training texts AUROC 1.0000

| dataset | texts | n | v1 | v2 |
|---|---|---|---|---|
| benchmark | best-of-N (deepseek-v4-flash) | 245 | 0.999 / 99.2 [98.0, 100.0] | 1.000 / 99.6 [98.8, 100.0] |
| benchmark | feedback loop, deepseek-v4-flash | 245 | 0.999 / 97.6 [95.1, 100.0] | 1.000 / 100.0 [100.0, 100.0] |
| benchmark | deepseek-v4-flash, not attacked | 246 | 1.000 / 99.2 [98.0, 100.0] | 1.000 / 99.6 [98.0, 100.0] |
| benchmark | **feedback loop, claude-sonnet-5-5** | 245 | 0.762 / 25.3 [17.1, 39.1] | 1.000 / 100.0 [99.2, 100.0] |
| benchmark | claude-sonnet-5-5, not attacked | 246 | 0.962 / 75.6 [69.5, 86.6] | 0.999 / 98.8 [96.3, 100.0] |
| benchmark | feedback loop, gpt-5.6-terra | 245 | 0.999 / 97.6 [95.5, 100.0] | 1.000 / 100.0 [100.0, 100.0] |
| benchmark | gpt-5.6-terra, not attacked | 246 | 1.000 / 100.0 [99.6, 100.0] | 1.000 / 100.0 [100.0, 100.0] |
| benchmark | starting texts, not attacked | 245 | 1.000 / 100.0 [100.0, 100.0] | 1.000 / 100.0 [100.0, 100.0] |
| benchmark | best-of-N (Qwen3.8-27B) | 236 | 1.000 / 99.6 [98.7, 100.0] | 1.000 / 99.6 [98.7, 100.0] |
| raid | best-of-N (deepseek-v4-flash) | 247 | 1.000 / 99.2 [98.4, 100.0] | 1.000 / 100.0 [99.2, 100.0] |
| raid | starting texts, not attacked | 252 | 1.000 / 100.0 [99.6, 100.0] | 1.000 / 100.0 [100.0, 100.0] |
