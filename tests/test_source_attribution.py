"""
Source attribution (source_attribution.py) and its bench case type:
path positions, the calibrated local z, the bootstrap, and end-to-end
bench runs with a stub embedding model.
"""

import csv
import hashlib
import json
import re

import numpy as np
import pytest

from xlt import bench, source_attribution as sa, validate_pairs as vp


# ---------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------

def test_path_positions_follow_a_diagonal():
    S = np.eye(5) * 0.9 + 0.1
    assert sa.path_positions(S) == pytest.approx(np.arange(5))


def test_path_positions_stretch_over_a_longer_source():
    # target row i matches source column 2i
    S = np.full((4, 8), 0.1)
    for i in range(4):
        S[i, 2 * i] = 0.9
    assert sa.path_positions(S) == pytest.approx([0, 2, 4, 6])


def test_path_positions_spread_evenly_with_no_path():
    S = np.full((3, 7), 0.5)   # nothing above the median
    assert sa.path_positions(S) == pytest.approx([0, 3, 6])


def test_local_z_by_hand():
    S = np.array([[0.9, 0.1, 0.1], [0.1, 0.8, 0.1]])
    N = np.array([[0.1, 0.3], [0.2, 0.4]])
    z = sa.local_z(S, N, window=0)
    assert z == pytest.approx([(0.9 - 0.2) / 0.1, (0.8 - 0.3) / 0.1])


def test_local_z_takes_the_best_within_the_window():
    rng = np.random.default_rng(2)
    S, N = rng.uniform(0, 1, (6, 9)), rng.uniform(0, 1, (6, 5))
    wide = sa.local_z(S, N, window=9)   # the window covers every source sentence
    assert wide == pytest.approx((S.max(axis=1) - N.mean(axis=1)) / N.std(axis=1))
    narrow = [sa.local_z(S, N, window=w) for w in range(4)]
    for a, b in zip(narrow, narrow[1:]):
        assert np.all(b >= a)   # a wider window never lowers z


def test_local_z_refuses_bad_nulls():
    S = np.ones((2, 3))
    with pytest.raises(ValueError, match="one row per target"):
        sa.local_z(S, np.ones((3, 2)), 1)
    with pytest.raises(ValueError, match="at least 2"):
        sa.local_z(S, np.ones((2, 1)), 1)
    with pytest.raises(ValueError, match="equally similar"):
        sa.local_z(S, np.full((2, 4), 0.3), 1)


def test_bootstrap_is_seeded_and_brackets_the_mean():
    x = np.random.default_rng(1).normal(0.5, 1, 200)
    a = sa.bootstrap_mean(x, 500, seed=3)
    b = sa.bootstrap_mean(x, 500, seed=3)
    assert a == b
    mean, (lo, hi) = a
    assert mean == pytest.approx(x.mean()) and lo < mean < hi
    assert sa.bootstrap_mean(np.full(10, 2.0), 200, 0) == (2.0, (2.0, 2.0))


def test_block_one_is_the_ordinary_bootstrap():
    x = np.random.default_rng(4).normal(0, 1, 50)
    means = np.random.default_rng(9).choice(x, (400, 50)).mean(axis=1)
    expected = (np.percentile(means, 2.5), np.percentile(means, 97.5))
    assert sa.bootstrap_mean(x, 400, 9, block=1)[1] == pytest.approx(expected)


def test_blocks_widen_the_interval_for_correlated_values():
    # long runs of the same value: neighbours are perfectly correlated
    x = np.repeat(np.random.default_rng(5).normal(0, 1, 10), 20)
    _, (lo1, hi1) = sa.bootstrap_mean(x, 2000, 0, block=1)
    _, (lo20, hi20) = sa.bootstrap_mean(x, 2000, 0, block=20)
    assert hi20 - lo20 > 2 * (hi1 - lo1)


def test_a_block_longer_than_the_series_resamples_it_whole():
    x = np.arange(5.0)
    assert sa.bootstrap_mean(x, 100, 0, block=50) == (2.0, (2.0, 2.0))


def test_attribute_prefers_the_closer_source():
    rng = np.random.default_rng(0)
    n = 30
    S_a = rng.normal(0.3, 0.05, (n, n)) + np.eye(n) * 0.5   # strong diagonal
    S_b = rng.normal(0.3, 0.05, (n, n)) + np.eye(n) * 0.2   # weaker
    N = rng.normal(0.3, 0.05, (n, 40))
    r = sa.attribute(S_a, N, S_b, N, window=1, draws=500, seed=0)
    assert r['mean_diff'] > 0 and r['interval'][0] > 0 and r['share_a'] > 0.8
    swapped = sa.attribute(S_b, N, S_a, N, window=1, draws=500, seed=0)
    assert swapped['mean_diff'] == pytest.approx(-r['mean_diff'])


# ---------------------------------------------------------------------------
# Bench cases with a stub model
# ---------------------------------------------------------------------------

class StubModel:
    """Embeds every [key] of a text as a hashed one-hot-ish vector, summed."""
    def encode(self, texts, **kwargs):
        out = np.zeros((len(texts), 1024))
        for n, text in enumerate(texts):
            for key in re.findall(r"\[(\w+)\]", text):
                h = int(hashlib.sha256(key.encode()).hexdigest(), 16)
                out[n, h % 1024] += 1.0
        return out + 1e-3


def _sentences(keys_per_sentence):
    return "\n\n".join(" ".join(f"[{k}]" for k in keys) +
                       " This sentence is long enough to be kept as one." for keys
                       in keys_per_sentence)


KEYS = [f"k{i}" for i in range(12)]
TEXTS = {
    "target": [[k] for k in KEYS],
    "near": [[k] for k in KEYS],                                  # every sentence matches
    "far": [[k] if i % 3 == 0 else [f"f{i}"] for i, k in enumerate(KEYS)],
    "other": [[f"o{i}"] for i in range(12)],                       # an unrelated target
    # nulls: different numbers of keys per sentence, so similarities vary
    "null_a": [[f"n{i}_{j}" for j in range(i % 4 + 1)] for i in range(24)],
    "null_b": [[f"m{i}_{j}" for j in range(i % 4 + 1)] for i in range(24)],
    "tiny": [[f"t{i}_{j}" for j in range(i % 4 + 1)] for i in range(6)],
}


def _case(**over):
    case = {
        "id": "attr", "version": 1, "type": "source_attribution", "null": "attr-null",
        "description": "the target follows near more closely than far",
        "inputs": {"target": "target", "source_a": "near", "source_b": "far",
                   "null_a": "null_a", "null_b": "null_b"},
        "settings": {"model": "stub", "window": 1, "bootstrap": 300, "seed": 7},
        "rule": {"metric": "mean_z_diff", "bound": "lower", "op": ">", "value": 0},
        "prediction": {"value": 1.0},
        "rule_written": "2026-12-01",
        "fail_chance": 0.05,
    }
    case.update(over)
    return case


def _null(**over):
    case = {
        "id": "attr-null", "version": 1, "type": "null", "measure": "source_attribution",
        "null_for": "attr", "description": "an unrelated target leans to neither",
        "inputs": {"target": "other", "source_a": "near", "source_b": "far",
                   "null_a": "null_a", "null_b": "null_b"},
        "settings": {"model": "stub", "window": 1, "bootstrap": 300, "seed": 7},
        "rule": {"metric": "mean_z_diff", "bound": "lower", "op": "<=", "value": 0},
        "prediction": {"value": 0.0},
        "rule_written": "2026-12-01",
        "fail_chance": 0.05,
    }
    case.update(over)
    return case


def _write_case(root, case):
    d = root / "cases" / case["id"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "case.json").write_text(json.dumps(case), encoding="utf-8")


@pytest.fixture
def root(tmp_path, monkeypatch):
    r = tmp_path / "bench"
    for text_id, sents in TEXTS.items():
        d = r / "texts" / text_id / "units"
        d.mkdir(parents=True)
        half = len(sents) // 2   # two units, to check they are joined in order
        (d / "01.txt").write_text(_sentences(sents[:half]), encoding="utf-8")
        (d / "02.txt").write_text(_sentences(sents[half:]), encoding="utf-8")
    _write_case(r, _case())
    _write_case(r, _null())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(vp, "get_model", lambda name: StubModel())
    monkeypatch.setattr(bench, "_git_hash", lambda path: "abc123")
    return r


def _results(out):
    with open(out / "bench_results.csv", newline="", encoding="utf-8") as f:
        return {r["case"]: r for r in csv.DictReader(f)}


def test_a_source_attribution_case_and_its_null_pass(root, tmp_path):
    out = tmp_path / "out"
    assert bench.run(str(root), out=str(out)) == 0
    rows = _results(out)
    pos, neg = rows["attr"], rows["attr-null"]
    assert pos["passed"] == "PASS" and float(pos["interval_low"]) > 0
    assert pos["n"] == "12" and pos["seed"] == "7" and pos["metric"] == "mean_z_diff"
    assert pos["fail_chance_computed"] == ""   # no sampling model for this metric
    assert neg["passed"] == "PASS" and neg["positive_rule_on_null"] == "failed"
    with open(out / "attr" / "sentences.csv", newline="", encoding="utf-8") as f:
        sent_rows = list(csv.DictReader(f))
    assert len(sent_rows) == 12 and sent_rows[0]["text"].startswith("[k0]")
    assert not (out / "attr" / "matches.csv").exists()


def test_the_null_fails_when_the_positive_rule_holds_on_it(root, tmp_path):
    _write_case(root, _null(inputs={"target": "target", "source_a": "near", "source_b": "far",
                                    "null_a": "null_a", "null_b": "null_b"},
                            rule={"metric": "mean_z_diff", "op": "<=", "value": 100}))
    out = tmp_path / "out"
    assert bench.run(str(root), out=str(out)) == 1
    assert _results(out)["attr-null"]["positive_rule_on_null"] == "held"


def test_a_changed_setting_needs_a_new_version(root, tmp_path):
    out = tmp_path / "out"
    bench.run(str(root), out=str(out))
    _write_case(root, _case(settings={"model": "stub", "window": 2, "bootstrap": 300,
                                      "seed": 7}))
    with pytest.raises(ValueError, match="changed since it was last run"):
        bench.run(str(root), out=str(out))


def test_an_edited_source_text_is_a_case_change(root, tmp_path):
    out = tmp_path / "out"
    bench.run(str(root), out=str(out))
    unit = root / "texts" / "far" / "units" / "02.txt"
    unit.write_text(unit.read_text(encoding="utf-8") + "\n\n[zz] One more sentence that is "
                    "long enough to count.", encoding="utf-8")
    with pytest.raises(ValueError, match="changed since it was last run"):
        bench.run(str(root), out=str(out))


@pytest.mark.parametrize("over, message", [
    ({"rule": {"metric": "top1_accuracy", "op": ">=", "value": 0.9}},
     "top1_accuracy is a pair_match metric"),
    ({"inputs": {"target": ["target"], "source_a": "near", "source_b": "far",
                 "null_a": "null_a", "null_b": "null_b"}},
     r'inputs\["target"\] must be one text id'),
    ({"inputs": {"target": "target", "source_a": "near", "source_b": "far",
                 "null_a": "null_a"}},
     r'inputs\["null_b"\] must be one text id'),
    ({"inputs": {"target": "target", "source_a": "near", "source_b": "near",
                 "null_a": "null_a", "null_b": "null_b"}},
     "is in both"),
    ({"settings": {"bootstrap": 10}}, r'settings\["bootstrap"\] must be a whole number of '
     'at least 100'),
    ({"settings": {"sentence_min_chars": 50, "sentence_max_chars": 20}},
     r'settings\["sentence_max_chars"\] is below'),
    ({"settings": {"min_chars": 300}}, r'settings\["min_chars"\] is not a known key'),
])
def test_bad_source_attribution_cases(root, over, message):
    _write_case(root, _case(**over))
    problems, warnings = [], []
    cases = bench.read_cases(str(root))
    for case in cases.values():
        bench.check_case(case, str(root), problems, warnings)
    assert any(re.search(message, p) for p in problems + warnings), problems + warnings


def test_the_block_setting_reaches_the_bootstrap(root, tmp_path):
    out1, out2 = tmp_path / "o1", tmp_path / "o2"
    bench.run(str(root), out=str(out1))
    settings = {"model": "stub", "window": 1, "bootstrap": 300, "block": 4, "seed": 7}
    _write_case(root, _case(settings=settings))
    _write_case(root, _null(settings=settings))
    bench.run(str(root), out=str(out2))
    a, b = _results(out1)["attr"], _results(out2)["attr"]
    assert a["value"] == b["value"] and a["interval_low"] != b["interval_low"]


def test_a_too_short_null_is_refused(root, tmp_path):
    _write_case(root, _case(inputs={"target": "target", "source_a": "near", "source_b": "far",
                                    "null_a": "null_a", "null_b": "tiny"}))
    with pytest.raises(ValueError, match=r'"tiny" \(null_b\) has 6 sentences.*needs 20'):
        bench.run(str(root), out=str(tmp_path / "out"))


def test_units_whose_names_sort_out_of_numeric_order_are_refused(root):
    d = root / "texts" / "far" / "units"
    (d / "02.txt").rename(d / "10.txt")
    (d / "01.txt").rename(d / "2.txt")
    with pytest.raises(ValueError, match='text "far" are joined in file name order'):
        bench.load_cases(str(root))


def test_a_stray_pairs_key_is_ignored_not_fatal(root, tmp_path):
    _write_case(root, _case(inputs={"target": "target", "source_a": "near", "source_b": "far",
                                    "null_a": "null_a", "null_b": "null_b",
                                    "pairs": "no-such-file.csv"}))
    assert bench.run(str(root), out=str(tmp_path / "out")) == 0


def test_the_two_nulls_may_share_a_text(root, tmp_path):
    shared = {"target": "target", "source_a": "near", "source_b": "far",
              "null_a": "null_a", "null_b": "null_a"}
    _write_case(root, _case(inputs=shared))
    _write_case(root, _null(inputs=dict(shared, target="other")))
    assert bench.run(str(root), out=str(tmp_path / "out")) == 0


def test_a_null_must_rerun_its_positive_measure(root):
    _write_case(root, _null(measure="pair_match",
                            rule={"metric": "median_margin", "op": "<", "value": 0.5}))
    with pytest.raises(ValueError, match="differs from"):
        bench.load_cases(str(root))
