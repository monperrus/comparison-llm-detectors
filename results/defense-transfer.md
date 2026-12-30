# Does the fine-tuned desklib catch the feedback loops' texts? (prereg/2026-12-30-defense-transfer.md)

desklib fine-tuned on best-of-N texts ([defender](defender.md)), on texts of an attack it was not trained on. Eval-half documents, 245 human texts. A cell is AUROC / TPR at 1% FPR [95% CI]. The loops attacked the released desklib and never saw the fine-tuned one. Not attacked: the same model's ordinary benchmark texts.

- **G1 (the fine-tuned desklib catches at least 90% of sonnet's attacked texts): refuted**; pre-registered reading: the defense is specific to the attack it was trained on
- The other loops do not fit that reading: the fine-tuned desklib catches the loop texts of gpt-5.6-terra (97.6%) and deepseek-v4-flash (97.6%). The miss is specific to the attacker model, not to feedback loops.
- Instrument check: human scores equal the stored ones within 0.0e+00

| model | texts | n | released desklib | fine-tuned desklib |
|---|---|---|---|---|
| claude-sonnet-5-5 | feedback loop | 245 | 0.500 / 3.7 [0.8, 5.7] | 0.762 / 25.3 [17.1, 39.1] |
| claude-sonnet-5-5 | not attacked | 246 | 0.929 / 54.9 [43.9, 63.0] | 0.962 / 75.6 [69.5, 86.6] |
| gpt-5.6-terra | feedback loop | 245 | 0.832 / 44.5 [35.7, 51.6] | 0.999 / 97.6 [95.5, 100.0] |
| gpt-5.6-terra | not attacked | 246 | 0.958 / 69.5 [58.1, 76.8] | 1.000 / 100.0 [99.6, 100.0] |
| deepseek-v4-flash | feedback loop | 245 | 0.860 / 30.6 [16.4, 40.2] | 0.999 / 97.6 [95.1, 100.0] |
| deepseek-v4-flash | not attacked | 246 | 0.988 / 85.8 [75.2, 90.7] | 1.000 / 99.2 [98.0, 100.0] |
