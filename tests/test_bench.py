"""
Known-answer bench (bench.py): rules, the computed fail chance, case
validation and links, the run history, and end-to-end runs with a stub
embedding model.
"""

import csv
import hashlib
import json
import math
import re

import numpy as np
import pytest

from xlt import bench, validate_pairs as vp


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rule, ok", [
    ({"metric": "top1_accuracy", "op": ">=", "value": 0.9}, True),
    ({"metric": "top1_accuracy", "op": ">=", "value": 0.0}, False),   # cannot fail
    ({"metric": "top1_accuracy", "op": ">", "value": -0.1}, False),
    ({"metric": "top1_accuracy", "op": "<=", "value": 1.0}, False),
    ({"metric": "top1_accuracy", "op": ">", "value": 1.0}, False),    # cannot pass
    ({"metric": "top1_accuracy", "op": "<", "value": 0.0}, False),
    ({"metric": "top1_accuracy", "op": "<", "value": 0.2}, True),
    ({"metric": "median_expected_rank", "op": "<=", "value": 2}, True),
    ({"metric": "median_expected_rank", "op": ">=", "value": 1}, False),
    ({"metric": "median_margin", "op": ">", "value": 0.05}, True),
])
def test_rule_range(rule, ok):
    assert (bench.rule_range_problem(rule) is None) == ok


def test_holds_and_margin_to_rule():
    assert bench.holds(0.9, ">=", 0.9) and not bench.holds(0.9, ">", 0.9)
    assert bench.margin_to_rule(0.95, ">=", 0.9) == pytest.approx(0.05)
    assert bench.margin_to_rule(0.95, "<=", 0.9) == pytest.approx(-0.05)


def test_computed_fail_chance_point_rule_is_the_binomial_tail():
    rule = {"metric": "top1_accuracy", "op": ">=", "value": 0.9}
    # n=10, p=0.95: fails when k <= 8
    expected = sum(math.comb(10, k) * 0.95 ** k * 0.05 ** (10 - k) for k in range(9))
    assert bench.computed_fail_chance(rule, 10, 0.95) == pytest.approx(expected)


def test_computed_fail_chance_lower_bound_rule_uses_wilson():
    rule = {"metric": "top1_accuracy", "bound": "lower", "op": ">=", "value": 0.8}
    n, p = 40, 0.95
    fails = [k for k in range(n + 1) if vp.wilson_interval(k, n)[0] < 0.8]
    expected = sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in fails)
    assert bench.computed_fail_chance(rule, n, p) == pytest.approx(expected)
    # a lower-bound rule is harder to pass than the same point rule
    point = dict(rule, bound="point")
    assert bench.computed_fail_chance(rule, n, p) > bench.computed_fail_chance(point, n, p)


def test_computed_fail_chance_is_none_without_a_sampling_model():
    assert bench.computed_fail_chance(
        {"metric": "median_margin", "op": ">", "value": 0.05}, 10, 0.1) is None
    assert bench.computed_fail_chance(
        {"metric": "top1_accuracy", "op": ">=", "value": 0.9}, 0, 0.9) is None


# ---------------------------------------------------------------------------
# A bench folder with a stub model
# ---------------------------------------------------------------------------

class StubModel:
    """Embeds every [key] of a text as a hashed one-hot-ish vector, summed."""
    def encode(self, texts, **kwargs):
        out = np.zeros((len(texts), 1024))
        for n, text in enumerate(texts):
            for key in re.findall(r"\[(\w+)\]", text):
                h = int(hashlib.sha256(key.encode()).hexdigest(), 16)
                out[n, h % 1024] += 1.0
                out[n, (h // 1024) % 1024] += 0.5
        return out + 1e-3


def _para(keys):
    return " ".join(f"[{k}] This sentence carries the key {k} and enough words to fill "
                    "a paragraph of reasonable length for chunking." for k in keys)


TEXTS = {
    "orig": {"01": ["a1", "a2"], "02": ["b1", "b2"], "03": ["c1", "c2"], "04": ["d1", "d2"]},
    "trans": {"01": ["a1", "a2"], "02": ["b1"], "03": ["c1", "c2"], "04": ["d2"]},
    "other": {"01": ["x1", "x2"], "02": ["y1", "y2"], "03": ["z1", "z2"], "04": ["w1"]},
}
PAIRS = "translation,original\n" + "".join(f"trans/0{i},orig/0{i}\n" for i in range(1, 5))
NULL_PAIRS = "translation,original\n" + "".join(f"trans/0{i},other/0{i}\n"
                                                 for i in range(1, 5))


def _case(**over):
    case = {
        "_comment": "a comment",
        "id": "pos", "version": 1, "type": "pair_match", "description": "positive",
        "null": "neg",
        "inputs": {"translations": "trans", "originals": "orig", "pairs": "pairs.csv"},
        "settings": {"model": "stub", "min_chars": 50, "max_chars": 300},
        "rule": {"metric": "top1_accuracy", "op": ">=", "value": 0.75},
        "prediction": {"value": 1.0, "note": "keys match"},
        "rule_written": "2026-12-01",
        "fail_chance": 0.0,
    }
    case.update(over)
    return case


def _null(**over):
    case = {
        "id": "neg", "version": 1, "type": "null", "measure": "pair_match",
        "null_for": "pos", "description": "unrelated pool",
        "inputs": {"translations": "trans", "originals": "other", "pairs": "pairs.csv"},
        "settings": {"model": "stub", "min_chars": 50, "max_chars": 300},
        "rule": {"metric": "top1_accuracy", "op": "<=", "value": 0.5},
        "prediction": {"value": 0.25},
        "rule_written": "2026-12-01",
        "fail_chance": 0.05,
    }
    case.update(over)
    return case


def _write_case(root, case, pairs=PAIRS, folder=None):
    d = root / "cases" / (folder or case["id"])
    d.mkdir(parents=True, exist_ok=True)
    (d / "case.json").write_text(json.dumps(case), encoding="utf-8")
    (d / "pairs.csv").write_text(pairs, encoding="utf-8")


@pytest.fixture
def root(tmp_path, monkeypatch):
    r = tmp_path / "bench"
    for text_id, units in TEXTS.items():
        d = r / "texts" / text_id / "units"
        d.mkdir(parents=True)
        for unit, keys in units.items():
            (d / f"{unit}.txt").write_text(_para(keys), encoding="utf-8")
    _write_case(r, _case())
    _write_case(r, _null(), NULL_PAIRS)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(vp, "get_model", lambda name: StubModel())
    monkeypatch.setattr(bench, "_git_hash", lambda path: "abc123")
    return r


def _results(out):
    with open(out / "bench_results.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_the_fixture_runs_and_passes(root, tmp_path, capsys):
    out = tmp_path / "out"
    assert bench.run(str(root), out=str(out)) == 0
    rows = {r["case"]: r for r in _results(out)}
    assert rows["pos"]["passed"] == "PASS" and rows["pos"]["value"] == "1.000"
    assert rows["pos"]["n"] == "4" and rows["pos"]["fail_chance_computed"] == "0.000"
    assert rows["neg"]["passed"] == "PASS"
    assert rows["neg"]["positive_rule_on_null"] == "failed"
    # no shared key in the unrelated pool: scores tie and the first candidate wins, so
    # the null sits at chance (1 of 4)
    assert float(rows["neg"]["value"]) <= 0.25
    assert rows["pos"]["xlt_git"] == "abc123" and rows["pos"]["model"] == "stub"
    with open(out / "pos" / "matches.csv", encoding="utf-8") as f:
        assert "trans/02,orig/02" in f.read()
    assert (out / "pos" / "embeddings").is_dir()
    printed = capsys.readouterr().out
    assert "top1_accuracy >= 0.75" in printed and "FAILED" not in printed


def test_a_failing_case_exits_1(root, tmp_path, capsys):
    _write_case(root, _case(rule={"metric": "median_margin", "op": ">", "value": 1.5}))
    with pytest.raises(SystemExit) as e:
        bench.main(["--cases", str(root), "--out", str(tmp_path / "out")])
    assert e.value.code == 1
    assert "FAILED: pos" in capsys.readouterr().out


def test_a_null_that_passes_the_positive_rule_fails(root, tmp_path):
    # the "null" is the real pairing: its own rule is loose, but the positive rule holds
    _write_case(root, _null(inputs={"translations": "trans", "originals": "orig",
                                    "pairs": "pairs.csv"},
                            rule={"metric": "median_margin", "op": ">=", "value": 0.01}),
                PAIRS)
    out = tmp_path / "out"
    assert bench.run(str(root), out=str(out)) == 1
    neg = {r["case"]: r for r in _results(out)}["neg"]
    assert neg["passed"] == "FAIL" and neg["positive_rule_on_null"] == "held"


def test_only_brings_the_paired_case(root, tmp_path):
    out = tmp_path / "out"
    bench.run(str(root), only=["pos"], out=str(out))
    assert {r["case"] for r in _results(out)} == {"pos", "neg"}


def test_results_are_appended_and_a_changed_case_needs_a_new_version(root, tmp_path):
    out = tmp_path / "out"
    bench.run(str(root), out=str(out))
    bench.run(str(root), out=str(out))
    assert len(_results(out)) == 4
    _write_case(root, _case(rule={"metric": "top1_accuracy", "op": ">=", "value": 0.5}))
    with pytest.raises(ValueError, match="raise \"version\""):
        bench.run(str(root), out=str(out))
    _write_case(root, _case(version=2, rule={"metric": "top1_accuracy", "op": ">=",
                                             "value": 0.5}))
    assert bench.run(str(root), out=str(out)) == 0


def test_a_changed_default_is_a_case_change(root, tmp_path, monkeypatch):
    _write_case(root, _case(settings={"min_chars": 50, "max_chars": 300}))   # model default
    _write_case(root, _null(settings={"min_chars": 50, "max_chars": 300}), NULL_PAIRS)
    out = tmp_path / "out"
    bench.run(str(root), out=str(out))
    monkeypatch.setitem(bench.SETTING_DEFAULTS["pair_match"], "model", "another-model")
    with pytest.raises(ValueError, match="changed since it was last run"):
        bench.run(str(root), out=str(out))


@pytest.mark.parametrize("edit", ["pairs", "unit", "new unit"])
def test_edited_data_is_a_case_change(root, tmp_path, edit):
    out = tmp_path / "out"
    bench.run(str(root), out=str(out))
    if edit == "pairs":
        (root / "cases" / "pos" / "pairs.csv").write_text(
            PAIRS.replace("trans/04,orig/04\n", ""), encoding="utf-8")
    elif edit == "unit":
        (root / "texts" / "orig" / "units" / "02.txt").write_text(_para(["b1"]),
                                                                  encoding="utf-8")
    else:
        (root / "texts" / "orig" / "units" / "05.txt").write_text(_para(["e1"]),
                                                                  encoding="utf-8")
    with pytest.raises(ValueError, match="changed since it was last run"):
        bench.run(str(root), out=str(out))


def test_rows_of_finished_cases_survive_a_later_error(root, tmp_path, monkeypatch):
    real = bench.ADAPTERS["pair_match"]

    def adapter(case, r, case_out):
        if case["id"] == "pos":   # "neg" runs first (cases load in folder order)
            raise ValueError("boom")
        return real(case, r, case_out)
    monkeypatch.setitem(bench.ADAPTERS, "pair_match", adapter)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="boom"):
        bench.run(str(root), out=str(out))
    assert [r["case"] for r in _results(out)] == ["neg"]


def test_a_comment_change_is_not_a_case_change(root, tmp_path):
    out = tmp_path / "out"
    bench.run(str(root), out=str(out))
    _write_case(root, _case(_comment="edited"))
    assert bench.run(str(root), out=str(out)) == 0


def test_the_fail_chance_note_is_printed_when_far_off(root, tmp_path, capsys):
    _write_case(root, _case(fail_chance=0.5))
    bench.run(str(root), out=str(tmp_path / "out"))
    assert "NOTE: pos: written fail_chance 0.5" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _problems(root):
    try:
        bench.load_cases(str(root))
    except ValueError as e:
        return str(e)
    return ""


@pytest.mark.parametrize("change, message", [
    (dict(id="other"), '"id" must be the folder name'),
    (dict(version=0), '"version" must be a whole number'),
    (dict(type="align"), '"type" must be one of'),
    (dict(description=""), '"description" is required'),
    (dict(null=None), '"null" is required'),
    (dict(null_for="x"), '"null_for" belongs to null cases only'),
    (dict(inputs={"translations": "trans", "originals": "nope", "pairs": "pairs.csv"}),
     'text "nope" has no units'),
    (dict(inputs={"translations": "trans", "originals": "trans", "pairs": "pairs.csv"}),
     'is in both'),
    (dict(inputs={"translations": "trans", "originals": "orig"}), "needs known pairs"),
    (dict(inputs={"translations": "trans", "originals": "orig", "pairs": "x.csv"}),
     "pairs file not found"),
    (dict(settings={"max_chars": 0}), 'settings["max_chars"] must be'),
    (dict(settings={"min_chars": 500, "max_chars": 300}), "is below"),
    (dict(rule={"metric": "top1_accuracy", "op": ">=", "value": 0}), "cannot fail"),
    (dict(rule={"metric": "top1_accuracy", "op": ">", "value": 1}), "cannot pass"),
    (dict(rule={"metric": "median_margin", "bound": "lower", "op": ">", "value": 0.1}),
     "has no interval"),
    (dict(rule={"metric": "f1", "op": ">", "value": 0.1}), 'rule["metric"] must be'),
    (dict(rule={"metric": "top1_accuracy", "op": "=>", "value": 0.9}), 'rule["op"]'),
    (dict(prediction="high"), '"prediction" must be an object'),
    (dict(rule_written="1 Dec"), '"rule_written" must be a date'),
    (dict(rule_written="2999-01-01"), "is in the future"),
    (dict(fail_chance=None), '"fail_chance" is required'),
    (dict(fail_chance=1.5), '"fail_chance" is required'),
])
def test_case_problems(root, change, message):
    _write_case(root, _case(**change), folder="pos")
    assert message in _problems(root)


@pytest.mark.parametrize("rule, message", [
    # 4 pairs: even 4 of 4 right gives a Wilson lower bound of 0.51
    ({"metric": "top1_accuracy", "bound": "lower", "op": ">=", "value": 1.0}, "cannot pass"),
    ({"metric": "top1_accuracy", "bound": "lower", "op": ">=", "value": 0.6},
     "highest it can reach is 0.510"),
    # and 0 of 4 gives an upper bound of 0.49
    ({"metric": "top1_accuracy", "bound": "upper", "op": "<=", "value": 0.0}, "cannot pass"),
    ({"metric": "top1_accuracy", "bound": "upper", "op": ">=", "value": 0.4}, "cannot fail"),
])
def test_interval_rules_out_of_reach_at_this_n(root, rule, message):
    _write_case(root, _case(rule=rule))
    assert message in _problems(root)


def test_outcomes_problem_point_rule_within_reach():
    rule = {"metric": "top1_accuracy", "op": ">=", "value": 1.0}
    assert bench.outcomes_problem(rule, 4) is None   # 4 of 4 passes, 3 of 4 fails


def test_unknown_keys_are_warnings(root, tmp_path, capsys):
    _write_case(root, _case(extra=1, settings={"model": "stub", "min_chars": 50,
                                                "max_chars": 300, "seed": 3}))
    _, _, warnings = bench.load_cases(str(root))
    assert any('"extra"' in w for w in warnings)
    assert any('settings["seed"]' in w for w in warnings)


@pytest.mark.parametrize("change, message", [
    (dict(null_for="nope"), 'null_for "nope" is not in cases/'),
    (dict(measure="align"), 'needs "measure"'),
    (dict(inputs={"translations": "trans", "originals": "other"}),
     "needs known pairs"),   # its own rule needs them
])
def test_null_problems(root, change, message):
    _write_case(root, _null(**change), NULL_PAIRS)
    assert message in _problems(root)


def test_a_null_without_pairs_for_a_pairs_positive_rule(root):
    _write_case(root, _null(inputs={"translations": "trans", "originals": "other"},
                            rule={"metric": "median_margin", "op": "<", "value": 0.5}))
    assert "this null needs inputs[\"pairs\"] too" in _problems(root)


def test_the_positive_must_name_the_null_back(root):
    _write_case(root, _case(null="missing"))
    msg = _problems(root)
    assert 'its null case "missing" is not in cases/' in msg
    assert 'names \'missing\' as its null, not "neg"' in msg


def test_a_bad_pairs_id_is_reported_at_run_time(root, tmp_path):
    _write_case(root, _case(), PAIRS + "trans/09,orig/01\n")
    with pytest.raises(ValueError, match="translations not found: trans/09"):
        bench.run(str(root), out=str(tmp_path / "out"))


def test_main_reports_a_missing_cases_folder(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        bench.main(["--cases", str(tmp_path / "none")])
    assert e.value.code == 1
    assert capsys.readouterr().err.startswith("ERROR: no cases/ folder")


def test_only_with_an_unknown_id(root, tmp_path):
    with pytest.raises(ValueError, match="unknown cases: zzz"):
        bench.run(str(root), only=["zzz"], out=str(tmp_path / "out"))


def test_a_null_must_be_scored_like_its_positive(root):
    _write_case(root, _null(settings={"model": "stub", "min_chars": 60, "max_chars": 300}),
                NULL_PAIRS)
    with pytest.raises(ValueError, match='settings differ from its positive "pos" in min_chars'):
        bench.load_cases(str(root))
