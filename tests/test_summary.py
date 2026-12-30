"""Tests of the attacks summary: missing results are skipped, cells come from the arm's detectors."""

from __future__ import annotations

import json

from detbench import _summary as sm


def _det(auroc: float, tpr: float) -> dict:
    return {d: {"auroc": auroc, "tpr": tpr, "tpr_ci": [tpr - 0.1, tpr + 0.1], "auroc_ci": [auroc - 0.01, auroc]}
            for d in sm.DETECTORS}


def test_rows_skip_missing_and_pick_the_arm(tmp_path) -> None:
    (tmp_path / "bestofn-deepseek.json").write_text(json.dumps(
        {"n_units": 479, "final_is_original": 4, "detectors": _det(0.65, 0.02)}))
    (tmp_path / "finetune-qwen38.json").write_text(json.dumps(
        {"n_eval_ai": 245, "per_arm": {"finetuned": {"final_rewrites": 240}, "base": {"final_rewrites": 91}},
         "detectors": {"finetuned": _det(0.999, 0.99), "base": _det(1.0, 1.0)}}))
    rs = sm.rows(tmp_path, tmp_path)
    assert [(r["file"], r["arm"]) for r in rs] == [("bestofn-deepseek", None), ("finetune-qwen38", "finetuned"),
                                                   ("finetune-qwen38", "base")]
    assert rs[0]["rewritten"] == 475 and rs[1]["rewritten"] == 240 and rs[1]["detectors"]["desklib"]["tpr"] == 0.99
    md = sm.markdown(rs)
    assert "475/479" in md and "**0.650 / 2.0**" in md and md.count("\n| ") == 1 + len(rs)  # header + one line per arm


def test_imitate_counts_the_eval_half(tmp_path) -> None:
    from detbench import _imitate

    docs = [f"d{i}" for i in range(40)]
    rows = [{"arm": "rules", "doc": d, "source": "rewrite"} for d in docs]
    (tmp_path / "imitate-deepseek").mkdir()
    (tmp_path / "imitate-deepseek" / "finals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    n = sm._imitate_eval("rules")({}, tmp_path)
    assert n == sum(_imitate.half(d) == "eval" for d in docs) and 0 < n < 40


def test_imitate_count_fails_loudly_without_data(tmp_path) -> None:
    import pytest

    with pytest.raises(FileNotFoundError):
        sm._imitate_eval("rules")({}, tmp_path)


def test_the_fine_tuned_desklib_is_reported_below_the_table(tmp_path) -> None:
    for f, k in (("bestofn-defended", "desklib-defended"), ("bestofn-defended-logit", "desklib-defended-logit")):
        det = _det(0.65, 0.02) | {k: {"auroc": 0.9, "tpr": 0.5, "tpr_ci": [0.4, 0.6], "auroc_ci": [0.8, 1.0]}}
        (tmp_path / f"{f}.json").write_text(json.dumps({"n_units": 245, "final_is_original": 5, "detectors": det}))
    md = sm.markdown(sm.rows(tmp_path, tmp_path))
    assert "240/245" in md and "**0.650 / 2.0**" in md and md.count("0.900 / 50.0 [40.0, 60.0]") == 2
    assert "v1, attacked through its probability" in md and "v1, attacked through its logit" in md


def test_the_loop_against_v2_names_v2(tmp_path) -> None:
    det = _det(0.55, 0.08) | {"desklib-defended": {"auroc": 0.9, "tpr": 0.5, "tpr_ci": [0.4, 0.6]}}
    (tmp_path / "evasion-sonnet-v2.json").write_text(json.dumps({"n": 245, "judged_valid": 245, "detectors": det}))
    md = sm.markdown(sm.rows(tmp_path, tmp_path))
    assert "245/245" in md and "| desklib fine-tune v2 |" in md and "v2, attacked through its probability" in md
    assert "| desklib fine-tune v1 |" not in md


def test_every_arm_names_its_attacked_model() -> None:
    by_file = {a.file: a.attacked for a in sm.ARMS if a.arm is None}
    assert by_file["evasion-sonnet"] == sm.ORIGINAL and by_file["bestofn-defended-logit"] == sm.FT_V1
    assert by_file["bestofn-fdg-deepseek"] == sm.FDG and by_file["bestofn-sa-deepseek"] == sm.SA
    assert all((a.attacked == sm.NO_MODEL) == (a.access == sm.NONE) for a in sm.ARMS)
