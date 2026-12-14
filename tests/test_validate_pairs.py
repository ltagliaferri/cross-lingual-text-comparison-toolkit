"""
Translation-pair matching (validate_pairs.py): the mean-of-best-chunk score,
ranking, the Wilson interval, the pairs file, config validation, and
end-to-end runs with a stub embedding model.
"""

import csv
import hashlib
import json
import re

import numpy as np
import pytest

from xlt import corpus, validate_pairs as vp


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _naive(t_emb, t_counts, o_emb, o_counts):
    t_edges = np.cumsum([0] + list(t_counts))
    o_edges = np.cumsum([0] + list(o_counts))
    out = np.zeros((len(t_counts), len(o_counts)))
    for i in range(len(t_counts)):
        for j in range(len(o_counts)):
            block = t_emb[t_edges[i]:t_edges[i + 1]] @ o_emb[o_edges[j]:o_edges[j + 1]].T
            out[i, j] = block.max(axis=1).mean()
    return out


def test_pair_scores_match_the_naive_mean_of_best_chunk():
    rng = np.random.default_rng(0)
    t_counts, o_counts = [3, 1, 4], [2, 5, 1, 3]
    t = vp.normalize_rows(rng.normal(size=(sum(t_counts), 8)))
    o = vp.normalize_rows(rng.normal(size=(sum(o_counts), 8)))
    assert np.allclose(vp.pair_scores(t, t_counts, o, o_counts),
                       _naive(t, t_counts, o, o_counts))


def test_an_abridged_translation_still_scores_one_against_its_original():
    rng = np.random.default_rng(1)
    o = vp.normalize_rows(rng.normal(size=(6, 16)))   # original A: 4 chunks; B: 2
    t = o[[0, 2]]                                     # a translation of two of A's chunks
    scores = vp.pair_scores(t, [2], o, [4, 2])
    assert scores[0, 0] == pytest.approx(1.0)
    assert scores[0, 1] < 1.0


def test_pair_scores_reject_bad_counts():
    e = np.eye(3)
    with pytest.raises(ValueError):
        vp.pair_scores(e, [3, 0], e, [3])
    with pytest.raises(ValueError):
        vp.pair_scores(e, [2], e, [3])


def test_rank_rows_and_rank_of():
    scores = np.array([[0.2, 0.9, 0.5], [0.7, 0.7, 0.1]])
    assert vp.rank_rows(scores)[0] == (1, 0.9, 2, 0.5)
    best, _, second, _ = vp.rank_rows(scores)[1]
    assert (best, second) == (0, 1)       # a tie keeps file order
    assert vp.rank_of(scores[0], 1) == 1 and vp.rank_of(scores[0], 0) == 3
    assert vp.rank_of(scores[1], 1) == 1  # ties counted in the item's favour


def test_wilson_interval():
    assert vp.wilson_interval(0, 0) == (None, None)
    low, high = vp.wilson_interval(10, 10)
    assert high == 1.0 and 0.69 < low < 0.73
    low, high = vp.wilson_interval(5, 10)
    assert low < 0.5 < high and low == pytest.approx(1 - high)


# ---------------------------------------------------------------------------
# The pairs file
# ---------------------------------------------------------------------------

def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_read_pairs_skips_blank_rows_and_strips(tmp_path):
    path = _write(tmp_path / "p.csv", "﻿translation, original\n a/1 , b/2\n,\nc/3,d/4\n")
    assert vp.read_pairs(path) == {"a/1": "b/2", "c/3": "d/4"}


@pytest.mark.parametrize("text, message", [
    ("translation,source\na,b\n", "missing: original"),
    ("translation,original\na,\n", "line 2"),
    ("translation,original\na,b\na,c\n", "listed twice"),
    ("translation,original\n", "has no pairs"),
    ("translation,original\n,\n\n", "has no pairs"),
    ("translation,original\na,b,note\n", "line 2: more fields"),
])
def test_read_pairs_errors(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        vp.read_pairs(_write(tmp_path / "p.csv", text))


def test_check_pairs_names_unknown_ids():
    with pytest.raises(ValueError, match="translations not found: x.*originals not found: y"):
        vp.check_pairs({"x": "y", "t": "o"}, ["t"], ["o"])
    vp.check_pairs({"t": "o"}, ["t", "u"], ["o"])


# ---------------------------------------------------------------------------
# Config and the script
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


ORIGINALS = {   # file: paragraphs (lists of keys); chunks are about one paragraph each
    "001.txt": [["a1", "a2"], ["a3", "a4"], ["a5", "a6"]],
    "002.txt": [["b1", "b2"], ["b3", "b4"]],
    "003.txt": [["c1", "c2"], ["c3", "c4"]],
    "004.txt": [["d1", "d2"]],
}
TRANSLATIONS = {
    "t1.txt": [["a1", "a2"], ["a3", "a4"], ["a5", "a6"]],   # full translation of 001
    "t2.txt": [["b3", "b4"]],                               # abridged translation of 002
    "t3.txt": [["c1", "c2"], ["c3", "c4"]],                 # 003
}


@pytest.fixture
def study(tmp_path, monkeypatch):
    root = tmp_path / "corpus"
    for folder, files in (("orig/Vol1", ORIGINALS), ("trans", TRANSLATIONS)):
        (root / folder).mkdir(parents=True)
        for name, paras in files.items():
            (root / folder / name).write_text("\n\n".join(_para(p) for p in paras),
                                              encoding="utf-8")
    (tmp_path / "pairs.csv").write_text(
        "translation,original\ntrans/t1,Vol1/001\ntrans/t2,Vol1/002\ntrans/t3,Vol1/004\n",
        encoding="utf-8")
    config = {
        "corpus_root": str(root),
        "languages": {"en": {}, "it": {}},
        "corpora": {
            "orig": {"type": "collection", "path": "orig", "groups": ["Vol1"],
                     "author": "a", "work": "o", "language": "it"},
            "trans": {"type": "collection", "path": "trans", "author": "b",
                      "work": "t", "language": "en"},
            "single": {"type": "single_file", "path": "orig/Vol1/004.txt",
                       "author": "c", "work": "s", "language": "it"},
        },
        "validate_pairs": {"_comment": "a comment", "translations": "trans",
                           "originals": "orig", "pairs": "pairs.csv",
                           "min_chars": 50, "max_chars": 300},
    }
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "study.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return corpus.load_config(str(path))


def _validate(config, check_paths=True):
    """Problems and warnings as one list of messages ([] if the config is clean)."""
    try:
        return corpus.validate_config(config, require=vp.REQUIRES, check_paths=check_paths)
    except ValueError as e:
        return str(e).splitlines()[1:]


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_the_study_fixture_is_valid(study):
    assert _validate(study) == []
    study["validate_pairs"]["max_char"] = 10
    assert any('"max_char"' in w for w in _validate(study))


@pytest.mark.parametrize("change, message", [
    (lambda s: s.pop("validate_pairs"), 'no "validate_pairs" section'),
    (lambda s: s["validate_pairs"].pop("originals"), '"originals"] is required'),
    (lambda s: s["validate_pairs"].update(originals="nope"), "unknown corpus 'nope'"),
    (lambda s: s["validate_pairs"].update(originals="single"), "must be a collection"),
    (lambda s: s["validate_pairs"].update(originals="trans"), "are the same corpus"),
    (lambda s: s["validate_pairs"].update(min_chars=400), "below"),
    (lambda s: s["validate_pairs"].update(max_chars=0), "positive integer"),
    (lambda s: s["validate_pairs"].update(pairs=3), "path to a CSV"),
    (lambda s: s["validate_pairs"].update(pairs="missing.csv"), "file not found"),
])
def test_config_problems(study, change, message):
    change(study)
    problems = _validate(study)
    assert any(message in p for p in problems), problems


def test_a_missing_pairs_file_is_not_checked_without_check_paths(study):
    study["validate_pairs"]["pairs"] = "missing.csv"
    assert _validate(study, check_paths=False) == []


def test_main_writes_every_output(study, tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(vp, "get_model", lambda name: calls.append(name) or StubModel())
    monkeypatch.setattr("sys.argv", ["xlt-validate-pairs", "--config", study["_config_path"]])
    vp.main()
    out = capsys.readouterr().out
    assert calls == [vp.DEFAULT_EMBEDDING_MODEL]

    results = tmp_path / "results"
    rows = {r["translation"]: r for r in _read_csv(results / "validate_pairs.csv")}
    assert list(next(iter(rows.values()))) == [
        "translation", "n_chunks", "best", "score", "runner_up", "runner_up_score",
        "margin", "expected", "expected_score", "expected_rank", "correct"]
    assert [rows[t]["best"] for t in ("trans/t1", "trans/t2", "trans/t3")] == \
        ["Vol1/001", "Vol1/002", "Vol1/003"]
    assert float(rows["trans/t2"]["score"]) > 0.99          # abridged, still exact
    assert all(float(r["margin"]) > 0.3 for r in rows.values())
    assert [rows[t]["correct"] for t in ("trans/t1", "trans/t2", "trans/t3")] == \
        ["True", "True", "False"]                           # pairs.csv says t3 -> 004
    assert rows["trans/t3"]["expected"] == "Vol1/004"
    assert int(rows["trans/t3"]["expected_rank"]) > 1

    matrix = _read_csv(results / "validate_pairs_scores.csv")
    assert list(matrix[0]) == ["translation", "Vol1/001", "Vol1/002", "Vol1/003", "Vol1/004"]
    assert len(matrix) == 3

    summary = (results / "validate_pairs_summary.txt").read_text(encoding="utf-8")
    for fragment in ("3 texts", "top-1 right: 2 of 3", "Wilson", "trans/t3: Vol1/003, expected "
                     "Vol1/004", "Lowest margins", "Distinct originals chosen: 3 of 3",
                     "shared meaning, not wording"):
        assert fragment in summary, fragment
    assert (tmp_path / "visualizations" / "validate_pairs_margins.png").exists()
    for cid in ("trans", "orig"):
        assert (tmp_path / "embeddings" / f"validate_pairs_{cid}_chunks.npy").exists()
    assert "top-1 right" in out


def test_without_pairs_only_best_matches_are_reported(study, tmp_path, monkeypatch):
    study["validate_pairs"].pop("pairs")
    monkeypatch.setattr(vp, "get_model", lambda name: StubModel())
    vp.analyze(study)
    rows = _read_csv(tmp_path / "results" / "validate_pairs.csv")
    assert "correct" not in rows[0]
    summary = (tmp_path / "results" / "validate_pairs_summary.txt").read_text(encoding="utf-8")
    assert "Known pairs" not in summary


def test_translations_left_out_of_the_pairs_file_have_blank_columns(study, tmp_path,
                                                                    monkeypatch):
    (tmp_path / "pairs.csv").write_text("translation,original\ntrans/t1,Vol1/001\n",
                                        encoding="utf-8")
    monkeypatch.setattr(vp, "get_model", lambda name: StubModel())
    vp.analyze(study)
    rows = {r["translation"]: r for r in _read_csv(tmp_path / "results" / "validate_pairs.csv")}
    assert rows["trans/t1"]["correct"] == "True"
    assert rows["trans/t2"]["correct"] == "" and rows["trans/t2"]["expected"] == ""
    summary = (tmp_path / "results" / "validate_pairs_summary.txt").read_text(encoding="utf-8")
    assert "Known pairs: 1 of 3 translations" in summary


def test_an_unknown_id_in_the_pairs_file_is_an_error(study, tmp_path, monkeypatch):
    (tmp_path / "pairs.csv").write_text("translation,original\ntrans/t1,Vol1/999\n",
                                        encoding="utf-8")
    monkeypatch.setattr(vp, "get_model", lambda name: StubModel())
    with pytest.raises(ValueError, match="originals not found: Vol1/999"):
        vp.analyze(study)


def test_a_shared_best_original_is_listed(study, tmp_path, monkeypatch):
    (tmp_path / "corpus" / "trans" / "t4.txt").write_text(_para(["a5", "a6"]),
                                                          encoding="utf-8")
    monkeypatch.setattr(vp, "get_model", lambda name: StubModel())
    vp.analyze(study)
    summary = (tmp_path / "results" / "validate_pairs_summary.txt").read_text(encoding="utf-8")
    assert "Vol1/001: trans/t1, trans/t4" in summary


def test_short_texts_are_kept_and_empty_ones_skipped(study, tmp_path, monkeypatch):
    (tmp_path / "corpus" / "trans" / "t5.txt").write_text("[d1] Short.", encoding="utf-8")
    (tmp_path / "corpus" / "trans" / "t6.txt").write_text("  \n", encoding="utf-8")
    monkeypatch.setattr(vp, "get_model", lambda name: StubModel())
    vp.analyze(study)
    rows = {r["translation"]: r for r in _read_csv(tmp_path / "results" / "validate_pairs.csv")}
    assert rows["trans/t5"]["best"] == "Vol1/004" and rows["trans/t5"]["n_chunks"] == "1"
    assert "trans/t6" not in rows
    summary = (tmp_path / "results" / "validate_pairs_summary.txt").read_text(encoding="utf-8")
    assert "Empty texts skipped: trans/t6" in summary


def test_one_original_is_an_error(study, tmp_path, monkeypatch):
    for name in ("002.txt", "003.txt", "004.txt"):
        (tmp_path / "corpus" / "orig" / "Vol1" / name).unlink()
    study["validate_pairs"].pop("pairs")
    monkeypatch.setattr(vp, "get_model", lambda name: StubModel())
    with pytest.raises(ValueError, match="at least 2"):
        vp.analyze(study)


def test_main_exits_1_with_a_one_line_error_on_a_bad_config(study, monkeypatch, capsys):
    study["validate_pairs"]["originals"] = "single"
    path = study["_config_path"]
    with open(path, "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in study.items() if k != "_config_path"}, f)
    monkeypatch.setattr("sys.argv", ["xlt-validate-pairs", "--config", path])
    with pytest.raises(SystemExit) as exc:
        vp.main()
    assert exc.value.code == 1
    assert capsys.readouterr().err.startswith("ERROR: ")


def test_the_configured_embedding_model_is_loaded(study, monkeypatch):
    study["embedding_model"] = "some/other-model"
    calls = []
    monkeypatch.setattr(vp, "get_model", lambda name: calls.append(name) or StubModel())
    vp.analyze(study)
    assert calls == ["some/other-model"]


def test_a_known_pair_with_an_empty_text_is_named_as_empty(study, tmp_path, monkeypatch):
    (tmp_path / "corpus" / "orig" / "Vol1" / "004.txt").write_text("\n", encoding="utf-8")
    monkeypatch.setattr(vp, "get_model", lambda name: StubModel())
    with pytest.raises(ValueError, match="empty texts .*: Vol1/004") as exc:
        vp.analyze(study)
    assert "not found" not in str(exc.value)
