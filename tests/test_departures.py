"""
Translator departures (departures.py): config validation, the order test
and its DP, mode selection, the literal-control check, unit typing,
marker counting, episode cutting, and end-to-end runs with a stub
embedding model.
"""

import csv
import hashlib
import json
import re
import time

import numpy as np
import pytest

from cross_lingual_toolkit import corpus, departures as dep


S_DEFAULTS = dict(dep.DEFAULTS, order_permutations=200, seed=0)


# ---------------------------------------------------------------------------
# The DP and the order test
# ---------------------------------------------------------------------------

def _brute_path(P):
    """Best monotonic path score by exhaustive recursion (tiny matrices)."""
    n, k = P.shape
    memo = {}

    def best(i, j):
        if i == n or j == k:
            return 0.0
        if (i, j) not in memo:
            memo[(i, j)] = max(best(i + 1, j), best(i, j + 1), P[i, j] + best(i + 1, j + 1))
        return memo[(i, j)]
    return best(0, 0)


def test_path_score_and_cells_match_brute_force():
    rng = np.random.default_rng(3)
    for _ in range(30):
        P = np.clip(rng.normal(size=(rng.integers(1, 7), rng.integers(1, 7))), 0, None)
        cells = dep.path_cells(P)
        assert dep.path_score(P) == pytest.approx(_brute_path(P))
        assert sum(P[i, j] for i, j in cells) == pytest.approx(dep.path_score(P))
        assert all(a[0] < b[0] and a[1] < b[1] for a, b in zip(cells, cells[1:]))


def test_path_score_scores_a_stack_like_each_matrix():
    rng = np.random.default_rng(4)
    stack = rng.random((5, 8, 6))
    assert np.allclose(dep.path_score(stack), [dep.path_score(m) for m in stack])


def test_order_test_separates_a_planted_diagonal_from_noise():
    rng = np.random.default_rng(0)
    noise = rng.normal(0.3, 0.05, (60, 60))
    planted = noise.copy()
    planted[np.arange(60), np.arange(60)] += 0.3
    assert dep.order_test(planted, 200, 0)['z'] > 10
    assert dep.order_test(planted, 200, 0)['p'] == pytest.approx(1 / 201)
    assert abs(dep.order_test(noise, 200, 0)['z']) < 3


def test_order_test_on_a_shuffled_diagonal_gives_z_near_zero():
    rng = np.random.default_rng(1)
    planted = rng.normal(0.3, 0.05, (60, 60))
    planted[np.arange(60), np.arange(60)] += 0.3
    shuffled = planted[:, rng.permutation(60)]
    assert abs(dep.order_test(shuffled, 200, 0)['z']) < 3


def test_order_test_is_deterministic_under_seed():
    S = np.random.default_rng(2).random((30, 25))
    assert dep.order_test(S, 50, 7) == dep.order_test(S, 50, 7)
    assert dep.order_test(S, 50, 7)['null_mean'] != dep.order_test(S, 50, 8)['null_mean']


def test_dp_handles_300_by_300_quickly():
    S = np.random.default_rng(5).random((300, 300))
    start = time.perf_counter()
    dep.path_score(dep.centred(S))
    dep.path_cells(dep.centred(S))
    assert time.perf_counter() - start < 10   # generous: a regression to O(n^3) would miss it


# ---------------------------------------------------------------------------
# Mode selection and the literal control
# ---------------------------------------------------------------------------

def _matrices(kind, n=40, seed=0):
    """(translation~source, translation~null) similarity matrices for a regime."""
    rng = np.random.default_rng(seed)
    null = rng.normal(0.30, 0.04, (n, n))
    source = rng.normal(0.30, 0.04, (n, n))
    if kind == 'sentence':
        source[np.arange(n), np.arange(n)] = 0.8
    elif kind == 'episode':
        # a weak diagonal: in order, but no better than the null row by row
        source[np.arange(n), np.arange(n)] += 0.06
        null = rng.normal(0.33, 0.04, (n, n))
    return source, null


@pytest.mark.parametrize('kind', ['sentence', 'episode', 'none'])
def test_mode_selection_for_each_regime(kind):
    source, null = _matrices(kind)
    g = dep.gate(source, null, S_DEFAULTS)
    assert g['mode'] == kind
    assert set(g['comparisons']) == {'translation~source', 'translation~null'}
    assert 'literal_ok' not in g


def test_an_ordered_null_blocks_episode_mode():
    source, _ = _matrices('episode')
    g = dep.gate(source, source.copy(), S_DEFAULTS)
    assert g['mode'] == 'none' and "null's order z" in g['reason']


def test_choose_mode_uses_the_pairs_own_null_not_a_fixed_threshold():
    # the same median is sentence mode against one null and not another
    cmp = {'median_best': 0.5, 'null_threshold': 0.45, 'share_above': 0.3, 'z': 0.0}
    assert dep.choose_mode(cmp, {'z': 0.0}, 0.95, 3.0)[0] == 'sentence'
    cmp['null_threshold'] = 0.55
    assert dep.choose_mode(cmp, {'z': 0.0}, 0.95, 3.0)[0] == 'none'


def test_a_literal_control_out_of_sentence_mode_is_flagged():
    source, null = _matrices('sentence')
    good, _ = _matrices('sentence', seed=1)
    bad, bad_null = _matrices('none', seed=2)
    assert dep.gate(source, null, S_DEFAULTS, good, null)['literal_ok'] is True
    g = dep.gate(source, null, S_DEFAULTS, bad, bad_null)
    assert g['literal_ok'] is False and g['mode'] == 'sentence'
    assert set(g['comparisons']) == {'translation~source', 'translation~null',
                                     'literal~source', 'literal~null'}


# ---------------------------------------------------------------------------
# Units and markers
# ---------------------------------------------------------------------------

def test_unit_typing():
    units = [(0, 1, 0, 1, 0.9), (1, 1, 1, 2, None), (1, 2, 2, 2, None),
             (2, 3, 2, 3, 0.4), (3, 4, 3, 5, 0.6)]
    assert dep.type_units(units, 0.5) == ['kept', 'addition', 'omission', 'rewrite', 'kept']


def test_rewrite_floor_is_a_quantile_of_the_aligned_units_only():
    units = [(0, 1, 0, 1, 0.2), (1, 1, 1, 2, None), (1, 2, 2, 3, 0.8)]
    assert dep.rewrite_floor(units, 0.5) == pytest.approx(0.5)
    assert dep.rewrite_floor([(0, 0, 0, 1, None)], 0.5) == float('-inf')


MARKERS = {'gloss': {'la': ['id est', 'scilicet'], 'it': ['cioè']},
           'hedge': {'la': ['fortasse']}}


def test_markers_match_multi_word_phrases_on_word_boundaries_case_insensitively():
    pat = dep.compile_markers(MARKERS, 'la')
    text = 'Id  est verum; quidest non; ID EST iterum; id estne; Scilicet. fortasse'
    assert dep.count_markers(pat, text) == {'gloss': 3, 'hedge': 1}
    # a marker type with no phrases for the language counts zero
    assert dep.count_markers(dep.compile_markers(MARKERS, 'it'), 'fortasse, cioè') == \
        {'gloss': 1, 'hedge': 0}


def test_marker_word_boundaries_include_combining_marks():
    pat = dep.compile_markers({'m': {'x': ['cioe']}}, 'x')
    # "e" + U+0331 (macron below) has no precomposed form, so it survives
    # NFC: "cioe" followed by it is not the word "cioe"
    assert dep.count_markers(pat, 'cioe\u0331 cioe')['m'] == 1


def test_regex_markers_count_whole_matches_case_insensitively():
    pat = dep.compile_markers({'m': {'la': [r're:\bid\s+est\b']}}, 'la')
    assert dep.count_markers(pat, 'ID est, id  est; quidest') == {'m': 2}
    # capture groups: whole matches are counted, not group lengths
    pat = dep.compile_markers({'m': {'la': [r're:(hoc) (est)|(id) (est)']}}, 'la')
    assert dep.count_markers(pat, 'hoc est, id est, hoc est') == {'m': 3}


HOC_EST = r're:(?<=, )hoc est\b|(?:^|(?<=[.!?] ))hoc est(?=:)'


def test_the_hoc_est_gloss_regex():
    pat = dep.compile_markers({'gloss': {'la': [HOC_EST]}}, 'la')
    assert dep.count_markers(pat, 'deus, hoc est bonum') == {'gloss': 1}
    assert dep.count_markers(pat, 'quantum hoc est mihi gratum') == {'gloss': 0}
    # ^ is the start of a sentence when count_markers gets a list of sentences
    sentences = ['Hoc est: verbum caro.', 'Sic hoc est: non.', 'nam, hoc est tale.']
    assert dep.count_markers(pat, sentences) == {'gloss': 2}
    # a later sentence opening with "Hoc est:" counts only because ^ is multiline
    assert dep.count_markers(pat, ['Verbum caro.', 'Hoc est: deus.']) == {'gloss': 1}
    assert dep.count_markers(pat, 'Verbum caro.\nHoc est: deus.') == {'gloss': 1}


def test_plain_and_regex_entries_in_one_marker_type_add_up():
    pat = dep.compile_markers({'m': {'la': ['id est', 're:scilicet']}}, 'la')
    assert dep.count_markers(pat, 'id est; scilicet; idest') == {'m': 2}
    assert dep.count_markers(pat, ['id', 'est']) == {'m': 1}   # plain phrases span lines


def test_rewrite_floor_defaults_to_a_quantile_of_the_null_alignment():
    s = dep.settings({'departures': {'pairs': []}})
    assert s['rewrite_floor'] == 'null'
    units = [(0, 1, 0, 1, 0.52), (1, 2, 1, 2, 0.92)]
    lit_units = [(0, 1, 0, 1, 0.88), (1, 2, 1, 2, 0.95)]
    nul_units = [(0, 1, 0, 1, 0.1), (1, 1, 1, 2, None), (1, 2, 2, 3, 0.7)]
    floor, why = dep.choose_floor(s, units, lit_units, nul_units)
    assert floor == pytest.approx(dep.rewrite_floor(nul_units, 0.95)) == pytest.approx(0.67)
    assert 'Rewrite floor (null)' in why and '0.670' in why and 'aligned against the null' in why
    assert dep.type_units(units, floor) == ['rewrite', 'kept']
    assert dep.choose_floor(s, units, None, nul_units)[0] == floor   # no literal control needed


def test_rewrite_floor_literal_mode_is_unchanged():
    s = dict(S_DEFAULTS, rewrite_floor='literal', rewrite_quantile=0.5)
    units = [(0, 1, 0, 1, 0.2), (1, 2, 1, 2, 0.4)]
    lit_units = [(0, 1, 0, 1, 0.8), (1, 2, 1, 2, 0.9)]
    floor, why = dep.choose_floor(s, units, lit_units)
    assert floor == pytest.approx(dep.rewrite_floor(lit_units, 0.5))
    assert "Rewrite floor (literal)" in why and "literal control's" in why
    floor, why = dep.choose_floor(s, units)
    assert floor == pytest.approx(0.3) and 'by construction' in why


def test_added_markers_and_excess_over_literal():
    t_pat, s_pat = dep.compile_markers(MARKERS, 'la'), dep.compile_markers(MARKERS, 'la')
    translation = dep.unit_markers(
        [('id est a, id est b', 'id est'), ('scilicet', ''), ('fortasse', 'fortasse')],
        t_pat, s_pat)
    assert translation == {'gloss': {'side': 3, 'source': 1, 'added': 2, 'units_with_added': 2},
                           'hedge': {'side': 1, 'source': 1, 'added': 0, 'units_with_added': 0}}
    literal = dep.unit_markers([('id est', 'id est'), ('scilicet', '')], t_pat, s_pat)
    rows = dep.marker_rows(translation, literal, 2000)
    g = rows['gloss']
    assert (g['added'], g['added_per10k_source_words'], g['literal_added'],
            g['literal_added_per10k_source_words']) == (2, 10.0, 1, 5.0)
    assert g['excess_per10k_source_words'] == pytest.approx(5.0)
    assert dep.marker_rows(translation, None, 2000)['gloss']['excess_per10k_source_words'] is None


def test_marker_excess_counts_markers_over_the_source_word_base():
    # the translation adds 4 markers in 2 units, the literal control 2 in 2
    pat = dep.compile_markers(MARKERS, 'la')
    translation = dep.unit_markers([('id est, id est, id est', 'id est'),
                                    ('scilicet scilicet', '')], pat, pat)
    literal = dep.unit_markers([('id est id est', 'id est'), ('scilicet', '')], pat, pat)
    assert (translation['gloss']['added'], translation['gloss']['units_with_added']) == (4, 2)
    g = dep.marker_rows(translation, literal, 1000)['gloss']
    assert (g['units_with_added'], g['literal_units_with_added']) == (2, 2)
    assert g['excess_per10k_source_words'] == pytest.approx(2 / 1000 * 10000)


# ---------------------------------------------------------------------------
# Episodes
# ---------------------------------------------------------------------------

def test_episode_cutting_with_omitted_and_unmapped_stretches():
    # source 0-29 in episodes of 10; episode 2 (10-19) has no path cells;
    # translation 3-4 lie between mapped spans, 8-9 after the last
    cells = [(0, 1), (1, 3), (2, 8), (5, 21), (7, 28)]
    eps = dep.cut_episodes(cells, 30, 10, 10)
    assert [(e['type'], e['episode'], e['source_first'], e['source_last'],
             e['translation_first'], e['translation_last']) for e in eps] == [
        ('mapped', 1, 0, 9, 0, 2),
        ('omitted', 2, 10, 19, None, None),
        ('unmapped', None, None, None, 3, 4),
        ('mapped', 3, 20, 29, 5, 7),
        ('unmapped', None, None, None, 8, 9)]
    assert eps[3]['cells'] == [(5, 21), (7, 28)]


def test_episode_cutting_with_a_short_last_episode_and_leading_unmapped_stretch():
    eps = dep.cut_episodes([(2, 0), (3, 12)], 13, 4, 5)
    assert [(e['type'], e['source_first'], e['source_last'], e['translation_first'])
            for e in eps] == [('unmapped', None, None, 0), ('mapped', 0, 4, 2),
                              ('omitted', 5, 9, None), ('mapped', 10, 12, 3)]


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

def _config():
    corpora = {cid: {'type': 'single_file', 'path': f'{cid}.txt', 'author': 'a', 'work': cid,
                     'language': lang}
               for cid, lang in (('src', 'la'), ('nul', 'la'), ('nul2', 'la'),
                                 ('tr', 'it'), ('lit', 'it'))}
    return {'languages': {'la': {}, 'it': {}}, 'corpora': corpora,
            'departures': {'_comment': 'x', 'pairs': [
                {'translation': 'tr', 'source': 'src', 'null': ['nul', 'nul2'],
                 'literal': 'lit'}],
                'markers': {'gloss': {'la': ['id est'], 'it': ['cioè']}}}}


def _validate(config):
    return corpus.validate_config(config, require=dep.REQUIRES, check_paths=False)


def test_a_valid_config_passes():
    assert _validate(_config()) == []


def test_valid_rewrite_floor_and_regex_markers_pass():
    for floor in ('null', 'literal'):
        config = _config()
        config['departures']['rewrite_floor'] = floor
        config['departures']['markers']['gloss']['la'].append(HOC_EST)
        assert _validate(config) == []


def test_validation_reports_every_problem_together():
    config = _config()
    config['departures'] = {
        'pairs': [{'translation': 'tr', 'source': 'tr', 'null': 'ghost'},
                  {'source': 'src', 'null': [], 'literal': 3},
                  'not a pair',
                  {'translation': 'tr', 'source': 'src', 'null': ['nul', 'nul']},
                  {'translation': 'tr', 'source': 'src', 'null': 'nul2'}],
        'null_quantile': 1, 'rewrite_quantile': 0, 'order_permutations': 1,
        'order_z_min': -1, 'seed': -2, 'skip_penalty': -0.1, 'episode_sentences': 0,
        'min_sentence_chars': -1, 'sentence_split': '(unclosed',
        'markers': {'gloss': {'la': 'id est'}, 'bad': [],
                    'hedge': {'la': ['fortasse', 're:(unclosed', 're:']},
                    'mixed': {'la': ['re:(', 5]}},
        'rewrite_floor': 'source',
    }
    with pytest.raises(ValueError) as exc:
        _validate(config)
    msg = str(exc.value)
    for fragment in ('["pairs"][0] names corpus "tr" more than once',
                     '["pairs"][0]["null"] refers to unknown corpus "ghost"',
                     '["pairs"][1]["translation"] is required',
                     '["pairs"][1]["null"] must not be empty',
                     '["pairs"][1]["literal"] must be a corpus id',
                     '["pairs"][2] must be an object',
                     '["pairs"][3] names corpus "nul" more than once',
                     '["pairs"][4] repeats the translation and source of pairs[3]',
                     '["null_quantile"] must be a number strictly between 0 and 1',
                     '["rewrite_quantile"] must be a number strictly between 0 and 1',
                     '["order_permutations"] must be an integer of at least 2',
                     '["order_z_min"] must be a positive number',
                     '["seed"] must be a non-negative integer',
                     '["skip_penalty"] must be a non-negative number',
                     '["episode_sentences"] must be a positive integer',
                     '["min_sentence_chars"] must be a non-negative integer',
                     '["sentence_split"] is not a valid',
                     '["markers"]["gloss"]["la"] must be a list',
                     '["markers"]["bad"] must be an object',
                     '["rewrite_floor"] must be "null" or "literal"',
                     '["markers"]["hedge"]["la"]: \'re:(unclosed\' is not a valid regular',
                     '["markers"]["hedge"]["la"]: \'re:\' is not a valid regular',
                     '["markers"]["mixed"]["la"] must contain only non-empty strings',
                     '["markers"]["mixed"]["la"]: \'re:(\' is not a valid regular'):
        assert fragment in msg, fragment


def test_validation_requires_the_section_and_non_empty_pairs():
    config = _config()
    config['departures']['pairs'] = []
    with pytest.raises(ValueError, match='"pairs"] must be a non-empty list'):
        _validate(config)
    del config['departures']['pairs']
    with pytest.raises(ValueError, match='"pairs"] is required'):
        _validate(config)
    del config['departures']
    with pytest.raises(ValueError, match='no "departures" section'):
        _validate(config)


def test_an_uppercase_regex_prefix_is_a_warning():
    config = _config()
    config['departures']['markers'] = {'m': {'la': ['RE:x+', 'Re:y', 're:z']}}
    warnings = _validate(config)
    assert sum('is matched as a plain phrase' in w for w in warnings) == 2
    assert any("'RE:x+'" in w for w in warnings)


def test_language_mismatches_are_warnings_not_problems():
    config = _config()
    config['departures']['pairs'][0].update(null='lit', literal='nul')
    warnings = _validate(config)
    assert any('["null"] "lit" is in "it", not the source\'s language "la"' in w
               for w in warnings)
    assert any('["literal"] "nul" is in "la", not the translation\'s language "it"' in w
               for w in warnings)


def test_unknown_keys_and_marker_languages_are_warned():
    config = _config()
    config['departures']['nul_quantile'] = 0.9
    config['departures']['pairs'][0]['nulls'] = 'x'
    config['departures']['markers']['gloss']['xx'] = ['y']
    warnings = _validate(config)
    assert any('"nul_quantile"' in w for w in warnings)
    assert any('["pairs"][0]["nulls"]' in w for w in warnings)
    assert any('["markers"]["gloss"]["xx"]: no corpus' in w for w in warnings)


def test_settings_fill_defaults_and_share_parallel_passages_sentence_defaults():
    from cross_lingual_toolkit import parallel_passages as pp
    s = dep.settings({'departures': {'pairs': [], 'seed': 3.0}})
    assert s['seed'] == 3 and isinstance(s['seed'], int)
    assert s['null_quantile'] == 0.95 and s['order_permutations'] == 200
    assert s['min_sentence_chars'] == pp.DEFAULTS['min_sentence_chars']
    assert s['sentence_split'].pattern == pp.DEFAULT_SENTENCE_SPLIT


# ---------------------------------------------------------------------------
# End to end with a stub model
# ---------------------------------------------------------------------------

class StubModel:
    """Sums a hashed one-hot vector for every [key] in a sentence."""
    def encode(self, texts, **kwargs):
        out = np.zeros((len(texts), 4096))
        for n, text in enumerate(texts):
            for key in re.findall(r"\[(\w+)\]", text):
                out[n, int(hashlib.sha256(key.encode()).hexdigest(), 16) % 4096] += 1.0
        return out + 1e-4


def _sents(keys, extra=''):
    return ' '.join(f'{k} {extra}sentence padded out to be long enough here.' for k in keys)


@pytest.fixture
def study(tmp_path, monkeypatch):
    root = tmp_path / 'corpus'
    root.mkdir()
    k = [f'[k{i}]' for i in range(15)]
    tr = k[:3] + ['[k3] Id est'] + k[4:5] + ['[k6] quidest'] + k[7:9] + ['[a1]'] + k[9:]
    texts = {
        # pair 1: a close translation, with an added gloss and a literal control
        'src': _sents(k), 'nul': _sents([f'[n{i}]' for i in range(15)]),
        'tr': _sents(tr), 'lit': _sents(k),
        # pair 2: a free retelling (episode mode) and a literal control that is not
        'src2': _sents([f'[e{i}]' for i in range(40)]),
        'tr2': _sents([f'[e{i}] [z{i}] [z{i}]' for i in range(30)]
                      + [f'[z{i}] [z{i}]' for i in range(30, 34)]),
        'nulp1': _sents([f'[z{i}]' for i in range(0, 34, 2)][::-1]),
        'nulp2': _sents([f'[z{i}]' for i in range(1, 34, 2)][::-1]),
        'badlit': _sents([f'[z{i}]' for i in range(12)]),
    }
    langs = {'src': 'la', 'nul': 'la', 'src2': 'la', 'nulp1': 'la', 'nulp2': 'la'}
    for cid, text in texts.items():
        (root / f'{cid}.txt').write_text(text, encoding='utf-8')
    config = {
        'corpus_root': str(root),
        'languages': {'la': {}, 'it': {}},
        'corpora': {cid: {'type': 'single_file', 'path': f'{cid}.txt', 'author': 'a',
                          'work': cid, 'language': langs.get(cid, 'it')} for cid in texts},
        'departures': {
            'pairs': [{'translation': 'tr', 'source': 'src', 'null': 'nul', 'literal': 'lit'},
                      {'translation': 'tr2', 'source': 'src2', 'null': ['nulp1', 'nulp2'],
                       'literal': 'badlit'}],
            'min_sentence_chars': 20,
            'order_permutations': 100,
            'markers': {'gloss': {'it': ['id est'], 'la': ['id est']}},
        },
    }
    monkeypatch.chdir(tmp_path)
    path = tmp_path / 'study.json'
    path.write_text(json.dumps(config), encoding='utf-8')
    return corpus.load_config(str(path))


def _read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def test_the_study_fixture_is_valid(study):
    assert corpus.validate_config(study, require=dep.REQUIRES) == []


def test_main_writes_every_output(study, tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(dep, 'get_model', lambda name: calls.append(name) or StubModel())
    monkeypatch.setattr('sys.argv', ['xlt-departures', '--config', study['_config_path']])
    dep.main()
    out = capsys.readouterr().out
    assert calls == [dep.DEFAULT_EMBEDDING_MODEL]
    results = tmp_path / 'results'

    gate = _read_csv(results / 'departures_gate.csv')
    assert list(gate[0]) == dep.GATE_HEADER
    modes = {(r['pair'], r['comparison']): r['mode'] for r in gate}
    assert modes[('tr_vs_src', 'translation~source')] == 'sentence'
    assert modes[('tr2_vs_src2', 'translation~source')] == 'episode'
    assert len(gate) == 8
    null2 = [r for r in gate if r['pair'] == 'tr2_vs_src2' and r['comparison'] == 'translation~null']
    assert null2[0]['columns'] == '34'   # the two null corpora pooled

    units = _read_csv(results / 'departures_units.csv')
    assert list(units[0]) == dep.UNITS_HEADER
    assert {r['pair'] for r in units} == {'tr_vs_src'}
    assert {r['type'] for r in units} <= set(dep.UNIT_TYPES)
    # [a1], which the aligner merges into a group with [k8], is split out
    a1 = [r for r in units if '[a1]' in r['translation_text']]
    assert a1 and a1[0]['type'] == 'addition' and a1[0]['translation_text'].startswith('[a1]')
    assert [r['type'] for r in units].count('addition') == 1
    covered = [i for r in units if r['translation_first']
               for i in range(int(r['translation_first']), int(r['translation_last']) + 1)]
    assert covered == list(range(15))

    episodes = _read_csv(results / 'departures_episodes.csv')
    assert list(episodes[0]) == dep.EPISODES_HEADER
    assert [(r['type'], r['episode']) for r in episodes] == \
        [('mapped', '1'), ('mapped', '2'), ('mapped', '3'), ('omitted', '4'), ('unmapped', '')]
    assert (episodes[0]['translation_first'], episodes[0]['translation_last']) == ('0', '9')
    assert (episodes[-1]['translation_first'], episodes[-1]['translation_last']) == ('30', '33')

    markers = _read_csv(results / 'departures_markers.csv')
    assert list(markers[0]) == dep.MARKERS_HEADER
    m1 = [r for r in markers if r['pair'] == 'tr_vs_src'][0]
    # "Id est" is added once; "quidest" is not a match; the literal adds none
    assert (m1['translation_total'], m1['source_total'], m1['added'], m1['units_with_added'],
            m1['literal_added']) == ('1', '0', '1', '1', '0')
    assert float(m1['added_per10k_source_words']) > 0
    assert float(m1['excess_per10k_source_words']) == \
        pytest.approx(float(m1['added_per10k_source_words']))
    m2 = [r for r in markers if r['pair'] == 'tr2_vs_src2'][0]
    assert m2['mode'] == 'episode' and m2['added'] == '' and m2['literal_total'] == ''

    summary = (results / 'departures_summary.txt').read_text(encoding='utf-8')
    for fragment in ('Mode: sentence', 'Mode: episode', 'literal control does not align '
                     'with the source; check it', 'is the floor', 'excess',
                     'only the excess over it is attributable to the translator',
                     'whole-text rates only', 'No fixed similarity threshold',
                     'Rewrite floor (null)', 'aligned against the null', 'floor for markers.',
                     'Share of translation sentences above the null threshold',
                     'chance about 0.050', 'order_d', 'a short clause added inside',
                     'often misalignments', 'hand-check every rewrite',
                     'not another translation', 'illustrations', 'meaning, not wording'):
        assert fragment in summary, fragment
    caveats = summary[summary.index('Caveats:'):].splitlines()
    assert 'Unit types describe meaning only' in caveats[1] and 'freely reworded' in caveats[1]
    assert 'WARNING: tr2_vs_src2: literal control does not align' in out
    for label in ('tr_vs_src', 'tr2_vs_src2'):
        assert (tmp_path / 'visualizations' / f'departures_{label}.png').exists()
    assert (tmp_path / 'embeddings' / 'departures_tr_sentences.npy').exists()


def test_literal_rewrite_floor_end_to_end(study, tmp_path, monkeypatch):
    monkeypatch.setattr(dep, 'get_model', lambda name: StubModel())
    study['departures']['rewrite_floor'] = 'literal'
    dep.analyze(study)
    units = _read_csv(tmp_path / 'results' / 'departures_units.csv')
    a1 = [r for r in units if '[a1]' in r['translation_text']]
    assert a1 and a1[0]['type'] == 'addition'
    summary = (tmp_path / 'results' / 'departures_summary.txt').read_text(encoding='utf-8')
    assert 'Rewrite floor (literal)' in summary and "literal control's aligned-unit" in summary
    assert 'floor for markers and rewrites.' in summary


def test_analyze_counts_regex_markers_per_sentence(study, tmp_path, monkeypatch):
    monkeypatch.setattr(dep, 'get_model', lambda name: StubModel())
    # ^ matches at every sentence start only if analyze() hands count_markers
    # a list of sentences; text joined with spaces would give 1
    study['departures']['markers'] = {'start': {'it': [r're:^\[k\d+\]']}}
    study['departures']['rewrite_floor'] = 'literal'
    dep.analyze(study)
    m = {r['pair']: r for r in _read_csv(tmp_path / 'results' / 'departures_markers.csv')}
    assert (m['tr_vs_src']['translation_total'], m['tr_vs_src']['source_total'],
            m['tr_vs_src']['literal_total']) == ('14', '0', '15')
    assert m['tr2_vs_src2']['translation_total'] == '0'


def test_literal_control_without_markers_is_not_called_the_marker_floor(study, tmp_path,
                                                                        monkeypatch):
    monkeypatch.setattr(dep, 'get_model', lambda name: StubModel())
    del study['departures']['markers']
    dep.analyze(study)
    summary = (tmp_path / 'results' / 'departures_summary.txt').read_text(encoding='utf-8')
    assert 'floor for markers' not in summary
    assert 'no markers are set and no rewrites are typed against it' in summary
    study['departures']['rewrite_floor'] = 'literal'
    dep.analyze(study)
    summary = (tmp_path / 'results' / 'departures_summary.txt').read_text(encoding='utf-8')
    assert 'is the floor for rewrites.' in summary


def test_analyze_is_deterministic_and_none_mode_writes_empty_units(study, tmp_path,
                                                                   monkeypatch):
    monkeypatch.setattr(dep, 'get_model', lambda name: StubModel())
    study['departures']['pairs'] = [{'translation': 'badlit', 'source': 'src', 'null': 'nulp1'}]
    del study['departures']['markers']
    dep.analyze(study)
    first = (tmp_path / 'results' / 'departures_gate.csv').read_text(encoding='utf-8')
    dep.analyze(study)
    assert (tmp_path / 'results' / 'departures_gate.csv').read_text(encoding='utf-8') == first
    gate = _read_csv(tmp_path / 'results' / 'departures_gate.csv')
    assert {r['mode'] for r in gate} == {'none'}
    for name, header in (('units', dep.UNITS_HEADER), ('markers', dep.MARKERS_HEADER)):
        assert (tmp_path / 'results' / f'departures_{name}.csv').read_text().splitlines() == \
            [','.join(header)]
    assert 'No claim' in (tmp_path / 'results' / 'departures_summary.txt').read_text()


def test_main_exits_1_on_a_bad_config(study, monkeypatch, capsys):
    study['departures']['null_quantile'] = 2
    path = study['_config_path']
    with open(path, 'w', encoding='utf-8') as f:
        json.dump({k: v for k, v in study.items() if k != '_config_path'}, f)
    monkeypatch.setattr('sys.argv', ['xlt-departures', '--config', path])
    with pytest.raises(SystemExit) as exc:
        dep.main()
    assert exc.value.code == 1
    assert capsys.readouterr().err.startswith('ERROR: ')


# ---------------------------------------------------------------------------
# Regression tests for the review fixes
# ---------------------------------------------------------------------------

class SumStub:
    """A group's embedding is the sum of a random vector for every [key]."""
    def __init__(self, dim=128):
        self.dim = dim

    def encode(self, texts, **kwargs):
        out = np.zeros((len(texts), self.dim))
        for n, text in enumerate(texts):
            for key in re.findall(r"\[(\w+)\]", text):
                seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
                out[n] += np.random.default_rng(seed).normal(size=self.dim)
        return out


def _aligned(source, translation, floor=0.3):
    from cross_lingual_toolkit import parallel_passages as pp
    sim = pp.group_similarity(SumStub(), source, translation)
    units = pp.align(len(source), len(translation), sim, 0.35)
    return units, dep.split_units(units, sim, floor)


def _covers(units, n_source, n_translation):
    s = [i for a, b, _, _, _ in units for i in range(a, b)]
    t = [i for _, _, c, d, _ in units for i in range(c, d)]
    return s == list(range(n_source)) and t == list(range(n_translation))


def test_an_inserted_translation_sentence_is_one_addition():
    source = [f'[s{i}]' for i in range(5)]
    translation = source[:3] + ['[extra]'] + source[3:]
    raw, units = _aligned(source, translation)
    assert dep.type_units(raw, 0.3).count('addition') == 0   # what align() alone gives
    types = dep.type_units(units, 0.3)
    assert types.count('addition') == 1 and set(types) == {'kept', 'addition'}
    assert units[types.index('addition')][2:4] == (3, 4)
    assert _covers(units, 5, 6)


def test_a_dropped_source_sentence_is_one_omission():
    source = [f'[s{i}]' for i in range(6)]
    translation = source[:2] + source[3:]
    _, units = _aligned(source, translation)
    types = dep.type_units(units, 0.3)
    assert types.count('omission') == 1 and set(types) == {'kept', 'omission'}
    assert units[types.index('omission')][:2] == (2, 3)
    assert _covers(units, 6, 5)


def test_a_genuine_one_to_two_split_stays_one_kept_unit():
    source = ['[s0]', '[s1] [s2]', '[s3]']
    translation = ['[s0]', '[s1]', '[s2]', '[s3]']
    raw, units = _aligned(source, translation)
    assert units == raw and set(dep.type_units(units, 0.3)) == {'kept'}
    # source sentence 1 and translation sentences 1 and 2 are in one unit
    assert any(a <= 1 < b and c <= 1 and 2 < d for a, b, c, d, _ in units)


def _random_rows(n, dim, seed):
    return dep.normalize_rows(np.random.default_rng(seed).normal(size=(n, dim)))


def test_the_gate_does_not_drift_with_null_length():
    s = dict(S_DEFAULTS, order_permutations=50)
    T, X = _random_rows(100, 128, 1), _random_rows(40, 128, 2)
    out = []
    for factor in (1, 5, 20):
        N = _random_rows(40 * factor, 128, 3)
        g = dep.gate(T @ X.T, T @ N.T, s)
        assert g['length_matched']
        out.append((g['mode'], g['comparisons']['translation~source']['null_threshold']))
    assert {m for m, _ in out} == {'none'}
    thresholds = [t for _, t in out]
    assert max(thresholds) - min(thresholds) < 0.02
    # reproducible for a fixed seed
    N = _random_rows(800, 128, 3)
    assert dep.gate(T @ X.T, T @ N.T, s) == dep.gate(T @ X.T, T @ N.T, s)
    other = dep.gate(T @ X.T, T @ N.T, dict(s, seed=1))
    assert other['comparisons']['translation~source']['null_threshold'] != thresholds[2]


def test_a_null_shorter_than_the_source_is_not_length_matched():
    T, X, N = _random_rows(30, 64, 1), _random_rows(60, 64, 2), _random_rows(20, 64, 3)
    assert dep.gate(T @ X.T, T @ N.T, S_DEFAULTS)['length_matched'] is False
    assert dep.column_draws(20, 60, 20, 0) == [None]   # the source is never subsampled


def test_the_null_rewrite_floor_does_not_drift_with_null_length():
    from cross_lingual_toolkit import parallel_passages as pp
    s, model, n = dict(S_DEFAULTS), SumStub(), 40
    source = [f'[s{i}]' for i in range(n)]
    # every other sentence rewritten, to graded degrees, so the count reacts to the floor
    translation = [f'[s{i}] ' + ' '.join(f'[r{i}_{j}]' for j in range(6 + i % 10))
                   if i % 2 == 0 else t for i, t in enumerate(source)]
    _, units = _aligned(source, translation)
    T, t_groups = pp._encode(model, translation), dep.group_embeddings(model, translation)
    floors, rewrites, best_of_many = [], [], []
    for factor in (1, 20):
        f, r, b = [], [], []
        for prefix in 'nxyzabcd':   # eight unrelated nulls, to average out the window's noise
            null = [f'[{prefix}{i}]' for i in range(n * factor)]
            floor = dep.rewrite_floor(dep.null_units(model, null, t_groups, n, s), 0.95)
            f.append(floor)
            r.append(dep.type_units(units, floor).count('rewrite'))
            b.append(np.quantile((T @ pp._encode(model, null).T).max(axis=1), 0.95))
        floors.append(np.mean(f))
        rewrites.append(np.mean(r))
        best_of_many.append(np.mean(b))
    assert best_of_many[1] - best_of_many[0] > 0.05   # the old floor drifts on these texts
    assert abs(floors[1] - floors[0]) < 0.03
    assert abs(rewrites[1] - rewrites[0]) <= 1
    assert dep.null_window(600, 30, 0) == dep.null_window(600, 30, 0)
    a, b = dep.null_window(600, 30, 0)
    assert b - a == 30 and dep.null_window(20, 30, 0) == (0, 20)


def test_order_d_is_length_independent_while_z_grows():
    def planted(n, seed):
        S = np.random.default_rng(seed).normal(0.3, 0.05, (n, n))
        S[np.arange(n), np.arange(n)] += 0.15
        return S
    short = dep.compare(planted(40, 0), 1.0, S_DEFAULTS)
    long = dep.compare(planted(160, 0), 1.0, S_DEFAULTS)
    assert long['z'] > 1.5 * short['z']
    assert long['order_d'] == pytest.approx(short['order_d'], rel=0.25)


def test_sentence_share_min_switches_the_sentence_rule():
    cmp = {'median_best': 0.4, 'null_threshold': 0.45, 'share_above': 0.3, 'z': 0.0}
    assert dep.choose_mode(cmp, {'z': 0.0}, 0.95, 3.0)[0] == 'none'
    mode, why = dep.choose_mode(cmp, {'z': 0.0}, 0.95, 3.0, 0.25)
    assert mode == 'sentence' and 'sentence_share_min 0.25' in why
    assert dep.choose_mode(cmp, {'z': 0.0}, 0.95, 3.0, 0.35)[0] == 'none'
    source, null = _matrices('sentence')
    source[np.arange(15), np.arange(15)] = 0.3   # 25 of 40 rows close: median rule passes
    assert dep.gate(source, null, S_DEFAULTS)['mode'] == 'sentence'
    assert dep.gate(source, null, dict(S_DEFAULTS, sentence_share_min=0.9))['mode'] != 'sentence'
    assert dep.gate(source, null, dict(S_DEFAULTS, sentence_share_min=0.5))['mode'] == 'sentence'


def test_validation_of_the_new_keys():
    config = _config()
    config['departures'].update(sentence_share_min=1, null_subsamples=0,
                                min_unmapped_sentences=0)
    config['departures']['markers']['gloss']['la'].append('re:(?:x)?')
    with pytest.raises(ValueError) as exc:
        _validate(config)
    msg = str(exc.value)
    for fragment in ('["sentence_share_min"] must be a number strictly between 0 and 1',
                     '["null_subsamples"] must be a positive integer',
                     '["min_unmapped_sentences"] must be a positive integer',
                     '["markers"]["gloss"]["la"]: \'re:(?:x)?\' matches the empty string'):
        assert fragment in msg, fragment
    config = _config()
    config['departures'].update(sentence_share_min=0.5, null_subsamples=5,
                                min_unmapped_sentences=1)
    assert _validate(config) == []
    s = dep.settings(config)
    assert (s['sentence_share_min'], s['null_subsamples'], s['min_unmapped_sentences']) == \
        (0.5, 5, 1)
    assert dep.settings(_config())['sentence_share_min'] is None


def test_zero_length_matches_are_not_counted():
    pat = dep.compile_markers({'m': {'la': ['re:(?=a)']}}, 'la')
    assert dep.count_markers(pat, 'aaa') == {'m': 0}


def test_soft_hyphens_do_not_break_markers():
    pat = dep.compile_markers({'m': {'la': ['scilicet']}}, 'la')
    assert dep.count_markers(pat, 'sci\u00adlicet') == {'m': 1}
    pat = dep.compile_markers({'m': {'la': ['sci\u00adlicet']}}, 'la')
    assert dep.count_markers(pat, 'scilicet') == {'m': 1}


def test_episode_sentences_hint():
    # a 20-sentence retelling of a 300-sentence source in episodes of 10
    assert dep.episode_sentences_hint(300, 20, 10) == 30
    assert dep.episode_sentences_hint(300, 200, 10) is None
    assert dep.episode_sentences_hint(40, 34, 1) == 3
    assert dep.episode_sentences_hint(40, 1, 10) == 40


def test_one_language_warning_per_pooled_null_id():
    config = _config()
    config['corpora']['other'] = dict(config['corpora']['lit'], path='other.txt')
    config['departures']['pairs'] = [{'translation': 'tr', 'source': 'src',
                                      'null': ['lit', 'nul', 'other']}]
    warnings = _validate(config)
    assert sum('["null"] "lit" is in "it"' in w for w in warnings) == 1
    assert sum('["null"] "other" is in "it"' in w for w in warnings) == 1
    assert sum('["null"]' in w for w in warnings) == 2


def _summary(tmp_path, root=None):
    return ((root or tmp_path) / 'results' / 'departures_summary.txt').read_text(encoding='utf-8')


def test_a_short_null_is_warned_and_marked_not_length_matched(study, tmp_path, monkeypatch,
                                                              capsys):
    monkeypatch.setattr(dep, 'get_model', lambda name: StubModel())
    dep.analyze(study)
    gate = _read_csv(tmp_path / 'results' / 'departures_gate.csv')
    matched = {r['pair']: r['length_matched'] for r in gate}
    assert matched == {'tr_vs_src': 'yes', 'tr2_vs_src2': 'no'}
    summary = _summary(tmp_path)
    assert ('WARNING: the null (34 sentences) is shorter than the source (40) by a factor of '
            '1.2, so the null threshold is lenient') in summary
    assert 'the rewrite floor is also built on this null shorter than the source' in summary
    assert 'at least as many sentences as the source' in summary
    assert summary.count('is shorter than the source') == 1
    assert 'WARNING: tr2_vs_src2: the null (34 sentences)' in capsys.readouterr().out


def test_stale_outputs_do_not_survive_a_rerun(study, tmp_path, monkeypatch):
    monkeypatch.setattr(dep, 'get_model', lambda name: StubModel())
    dep.analyze(study)
    results = tmp_path / 'results'
    for name in ('units', 'episodes', 'markers'):
        assert len(_read_csv(results / f'departures_{name}.csv')) > 0
    study['departures']['pairs'] = [{'translation': 'badlit', 'source': 'src', 'null': 'nul'}]
    del study['departures']['markers']
    dep.analyze(study)
    for name in ('units', 'episodes', 'markers'):
        assert _read_csv(results / f'departures_{name}.csv') == [], name
        assert (results / f'departures_{name}.csv').read_text().strip()   # the header


def _add_corpus(study, cid, text, lang='it'):
    path = f'{cid}.txt'
    with open(f'{study["corpus_root"]}/{path}', 'w', encoding='utf-8') as f:
        f.write(text)
    study['corpora'][cid] = {'type': 'single_file', 'path': path, 'author': 'a', 'work': cid,
                             'language': lang}


def test_literal_control_is_the_marker_floor_only_in_sentence_mode(study, tmp_path,
                                                                   monkeypatch):
    monkeypatch.setattr(dep, 'get_model', lambda name: StubModel())
    _add_corpus(study, 'lit2', _sents([f'[e{i}]' for i in range(40)]))
    study['departures']['pairs'] = [
        {'translation': 'tr2', 'source': 'src2', 'null': ['nulp1', 'nulp2'], 'literal': 'lit2'},
        {'translation': 'badlit', 'source': 'src', 'null': 'nul', 'literal': 'lit'}]
    dep.analyze(study)
    summary = _summary(tmp_path)
    gate = {r['pair']: r['mode'] for r in _read_csv(tmp_path / 'results' /
                                                    'departures_gate.csv')}
    assert gate == {'tr2_vs_src2': 'episode', 'badlit_vs_src': 'none'}
    assert 'floor for markers' not in summary
    assert 'Literal control lit2 is in sentence mode' in summary
    assert 'is shown for reference only' in summary
    assert 'is not used: no claim is made for this pair' in summary
    # episode mode with a usable literal control: its whole-text count is reported
    m = [r for r in _read_csv(tmp_path / 'results' / 'departures_markers.csv')
         if r['pair'] == 'tr2_vs_src2'][0]
    assert m['literal_total'] == '0' and m['added'] == ''


def test_episode_warning_and_unmapped_minimum(study, tmp_path, monkeypatch):
    monkeypatch.setattr(dep, 'get_model', lambda name: StubModel())
    dep.analyze(study)
    summary = _summary(tmp_path)
    assert 'fewer than two per episode' not in summary
    assert 'unmapped 1 (stretches of at least 3 translation sentences; 0 shorter' in summary
    study['departures'].update(episode_sentences=1, min_unmapped_sentences=5)
    dep.analyze(study)
    summary = _summary(tmp_path)
    assert 'fewer than two per episode, so omitted episodes may be forced by the method' \
        in summary and 'raise episode_sentences to at least 3' in summary
    episodes = _read_csv(tmp_path / 'results' / 'departures_episodes.csv')
    short = [r for r in episodes if r['type'] == 'unmapped'
             and int(r['translation_last']) - int(r['translation_first']) + 1 < 5]
    assert short   # still in the CSV
    assert f'unmapped 0 (stretches of at least 5 translation sentences; {len(short)} shorter' \
        in summary


def test_literal_floor_falls_back_to_the_translations_own_units(study, tmp_path, monkeypatch):
    monkeypatch.setattr(dep, 'get_model', lambda name: StubModel())
    study['departures']['pairs'] = [{'translation': 'tr', 'source': 'src', 'null': 'nul',
                                     'literal': 'badlit'}]
    study['departures']['rewrite_floor'] = 'literal'
    dep.analyze(study)
    summary = _summary(tmp_path)
    assert 'literal control does not align with the source' in summary
    assert "the translation's own aligned-unit similarities" in summary
    assert 'by construction' in summary


@pytest.mark.parametrize('how', ['config', 'cli'])
def test_outputs_go_under_a_custom_output_root(study, tmp_path, monkeypatch, how):
    monkeypatch.setattr(dep, 'get_model', lambda name: StubModel())
    out = tmp_path / 'elsewhere'
    if how == 'config':
        study['output'] = {'root': str(out)}
        dep.analyze(study)
    else:
        monkeypatch.setattr('sys.argv', ['xlt-departures', '--config', study['_config_path'],
                                         '--output-root', str(out)])
        dep.main()
    for name in ('gate', 'units', 'episodes', 'markers'):
        assert (out / 'results' / f'departures_{name}.csv').exists()
    assert (out / 'visualizations' / 'departures_tr_vs_src.png').exists()
    assert (out / 'embeddings' / 'departures_tr_sentences.npy').exists()
    assert not (tmp_path / 'results').exists()


def test_the_too_long_hint_names_the_departures_setting(study, monkeypatch):
    monkeypatch.setattr(dep, 'get_model', lambda name: StubModel())
    hints, real = [], dep.embed_chunks

    def spy(*args, **kwargs):
        hints.append(kwargs.get('too_long_hint'))
        return real(*args, **kwargs)
    monkeypatch.setattr(dep, 'embed_chunks', spy)
    dep.analyze(study)
    assert hints and set(hints) == {'Lower departures.max_sentence_chars (about {chars} '
                                    'characters fits this corpus) and rerun xlt-departures.'}


class CountingStub(StubModel):
    """StubModel that records every text it encodes."""
    def __init__(self):
        self.seen = []

    def encode(self, texts, **kwargs):
        self.seen.extend(texts)
        return super().encode(texts, **kwargs)


def test_each_side_s_sentence_groups_are_encoded_once_per_pair(study, tmp_path, monkeypatch):
    model = CountingStub()
    monkeypatch.setattr(dep, 'get_model', lambda name: model)
    dep.analyze(study)
    split = re.compile(r'(?<=\.) ')
    tr = split.split((tmp_path / 'corpus' / 'tr.txt').read_text(encoding='utf-8'))
    src = split.split((tmp_path / 'corpus' / 'src.txt').read_text(encoding='utf-8'))
    tr_group, src_group = ' '.join(tr[8:11]), ' '.join(src[3:6])
    assert '[a1]' in tr_group and src_group not in ' '.join(tr)
    # the translation's groups once, for both the source and the null alignment
    assert model.seen.count(tr_group) == 1
    # the source's groups once, for both the translation and the literal alignment; the
    # literal control's text is the source's, so its own groups add the second
    assert model.seen.count(src_group) == 2


def test_shared_group_embeddings_give_the_same_units_and_floor():
    from cross_lingual_toolkit import parallel_passages as pp
    s, model, n = dict(S_DEFAULTS), SumStub(), 30
    source = [f'[s{i}]' for i in range(n)]
    translation = [f'[s{i}] [r{i}]' if i % 3 else f'[q{i}]' for i in range(n)]
    null = [f'[n{i}]' for i in range(4 * n)]
    old = pp.align(n, n, pp.group_similarity(model, source, translation), s['skip_penalty'])
    a, b = dep.null_window(len(null), n, s['seed'])
    old_null = pp.align(b - a, n, pp.group_similarity(model, null[a:b], translation),
                        s['skip_penalty'])
    t_groups = dep.group_embeddings(model, translation)
    new = pp.align(n, n, dep.group_sim(dep.group_embeddings(model, source), t_groups),
                   s['skip_penalty'])
    assert new == old
    assert dep.null_units(model, null, t_groups, n, s) == old_null
    assert dep.rewrite_floor(old_null, 0.95) == dep.rewrite_floor(
        dep.null_units(model, null, t_groups, n, s), 0.95)


def test_a_list_valued_corpus_language_with_markers_is_a_problem_not_a_crash():
    config = _config()
    config['corpora']['tr']['language'] = ['it']
    with pytest.raises(ValueError, match=r'corpora\["tr"\]\["language"\] must be a string'):
        _validate(config)
