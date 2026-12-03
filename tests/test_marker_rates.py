"""Tests for xlt-marker-rates and the shared marker matching (synthetic texts only)."""

import csv
import math
import random
import re

import numpy as np
import pytest
from scipy.stats import t as scipy_t

from cross_lingual_toolkit import corpus, departures, markers
from cross_lingual_toolkit import marker_rates as mr


MARKERS = {'hedge': {'en': ['perhaps', 'it seems', r're:\bsort\s+of\b']},
           'gloss': {'en': ['that is'], 'xx': ['zum']}}


# ---------------------------------------------------------------------------
# Shared matching
# ---------------------------------------------------------------------------

def test_departures_uses_the_shared_marker_functions():
    assert departures.compile_markers is markers.compile_markers
    assert departures.count_markers is markers.count_markers


def test_phrase_and_regex_markers_across_punctuation_and_case():
    pat = markers.compile_markers(MARKERS, 'en')
    text = ('Perhaps. PERHAPS, "perhaps"; perhapsy no. It\n  seems so, it seems—'
            'Sort of; SORT  OF? sortof no. That is, that-is no.')
    assert markers.count_markers(pat, text) == {'hedge': 7, 'gloss': 1}


def test_find_markers_offsets_point_at_the_match():
    pat = markers.compile_markers(MARKERS, 'en')
    norm, hits = markers.find_markers(pat, 'Well, perha\u00adps it seems.')
    assert [(m, norm[a:b]) for m, a, b in hits] == [('hedge', 'perhaps'), ('hedge', 'it seems')]


# ---------------------------------------------------------------------------
# Counting (pure)
# ---------------------------------------------------------------------------

def test_word_starts_count_every_letter_run_including_one_letter_words():
    text = markers.normalize_text("I think a dog isn't well-known.")
    assert len(mr.word_starts(text)) == 8


def test_word_starts_agree_with_the_tokenizer_keeping_every_one_letter_token():
    text = markers.normalize_text("Don't, 1300 wórds — a b e-mail; x_y Éte\u00ad!")
    every = set(corpus.normalize_term(text))   # every character, so every 1-char token
    assert len(mr.word_starts(text)) == \
        len(corpus.tokenize(text, remove_stopwords=False, keep_short=every))


def test_count_text_words_and_word_index_of_each_hit():
    pat = markers.compile_markers(MARKERS, 'en')
    _, words, hits = mr.count_text(pat, 'One two, perhaps three: that is four. Perhaps.')
    assert words == 8
    assert [(m, w) for m, _, _, w in hits] == [('hedge', 2), ('gloss', 4), ('hedge', 7)]


def test_chunk_counts_keeps_a_last_chunk_of_half_size_and_merges_a_smaller_one():
    words, counts = mr.chunk_counts(25, [('m', 0), ('m', 9), ('m', 10), ('m', 24)], ['m'], 10)
    assert list(words) == [10, 10, 5]
    assert list(counts['m']) == [2, 1, 1]
    words, counts = mr.chunk_counts(24, [('m', 0), ('m', 19), ('m', 23)], ['m'], 10)
    assert list(words) == [10, 14]
    assert list(counts['m']) == [1, 2]


@pytest.mark.parametrize('total, n, last', [(5001, 10, 501), (5300, 11, 300), (200, 1, 200)])
def test_chunk_counts_merges_a_final_chunk_under_half_size(total, n, last):
    words, _ = mr.chunk_counts(total, [], ['m'], 500)
    assert (len(words), words[-1], words.sum()) == (n, last, total)


def _random_chunks(rate, n, size, seed):
    rng = np.random.default_rng(seed)
    return rng.binomial(size, rate, n).astype(float), np.full(n, float(size))


def test_bootstrap_ci_is_reproducible_and_contains_the_point_rate():
    counts, words = _random_chunks(0.01, 40, 500, 1)
    ci = mr.bootstrap_ci(counts, words, 500, 7)
    assert ci == mr.bootstrap_ci(counts, words, 500, 7)
    assert ci != mr.bootstrap_ci(counts, words, 500, 8)
    point = mr.per10k(counts.sum(), words.sum())
    assert ci[0] < point < ci[1]


def test_permutation_p_near_one_for_halves_of_one_text_and_small_for_different_rates():
    counts, words = _random_chunks(0.01, 60, 500, 2)
    # two halves of one random text, interleaved so neither half drifts
    p_same = mr.permutation_p(counts[::2], words[::2], counts[1::2], words[1::2], 999, 0)
    assert p_same > 0.2
    a, wa = _random_chunks(0.01, 30, 500, 3)
    b, wb = _random_chunks(0.03, 30, 500, 4)
    assert mr.permutation_p(a, wa, b, wb, 999, 0) < 0.01


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def _config(tmp_path=None, **section):
    corpora = {cid: {'type': 'single_file', 'path': f'{cid}.txt', 'author': cid, 'work': cid,
                     'language': lang}
               for cid, lang in (('narr', 'en'), ('speech', 'en'), ('other', 'xx'))}
    config = {'languages': {'en': {}, 'xx': {}}, 'corpora': corpora,
              'marker_rates': {'_comment': 'x', 'markers': MARKERS, **section}}
    if tmp_path is not None:
        config['corpus_root'] = str(tmp_path)
        config['_output_root'] = str(tmp_path / 'out')
    return config


def _validate(config):
    return corpus.validate_config(config, require=mr.REQUIRES, check_paths=False)


def test_a_valid_config_passes_and_defaults_to_one_group_per_corpus():
    config = _config(groups={'n': ['narr'], 's': ['speech']}, comparisons=[['n', 's']])
    assert _validate(config) == []
    assert _validate(_config()) == []
    s = mr.settings(_config())
    assert s['groups'] == {'narr': ['narr'], 'speech': ['speech'], 'other': ['other']}
    assert (s['chunk_words'], s['bootstrap'], s['min_count_warning'], s['comparisons']) == \
        (500, 2000, 5, [])


def test_validation_names_every_bad_key_at_once():
    config = _config(groups={'n': ['narr', 'ghost'], 'mix': ['narr', 'other'], 'e': []},
                     chunk_words=0, bootstrap=1.5, permutations=-1, seed=-1,
                     min_count_warning='5',
                     comparisons=[['n', 'nope'], ['n', 'n'], 'x', ['n', 'mix']])
    config['marker_rates']['markers'] = {'hedge': {'en': ['re:(']}, 'bad': []}
    with pytest.raises(ValueError) as e:
        _validate(config)
    msg = str(e.value)
    for needle in ('unknown corpus "ghost"', 'mixes languages', '["groups"]["e"] must list',
                   '"chunk_words"', '"bootstrap"', '"permutations"', '"seed"',
                   '"min_count_warning"', 'unknown group "nope"', 'with itself',
                   '["comparisons"][2]', 'not a valid regular expression',
                   '["markers"]["bad"] must be an object', 'share corpus "narr"'):
        assert needle in msg, needle


def test_validation_requires_the_section_and_markers():
    config = _config()
    del config['marker_rates']['markers']
    with pytest.raises(ValueError, match='"markers"] is required'):
        _validate(config)
    del config['marker_rates']
    with pytest.raises(ValueError, match='no "marker_rates" section'):
        _validate(config)


def test_unknown_key_is_a_warning():
    assert any('"extra"' in w for w in _validate(_config(extra=1)))


# ---------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------

def _read(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def _write(tmp_path, cid, text):
    (tmp_path / f'{cid}.txt').write_text(text, encoding='utf-8')


def _run(tmp_path, **section):
    config = _config(tmp_path, **section)
    corpus.validate_config(config, require=mr.REQUIRES)
    mr.analyze(config)
    return tmp_path / 'out' / 'results'


def test_rates_words_not_counted_small_flag_and_hits(tmp_path):
    # 20 words, 2 hedges, 1 gloss, written by hand
    _write(tmp_path, 'narr', 'One two three, perhaps four five six. Seven, that is, eight nine '
                             'ten.\nEleven it seems twelve thirteen fourteen fifteen.')
    _write(tmp_path, 'speech', 'Alpha beta gamma delta epsilon zeta eta theta iota kappa.')
    _write(tmp_path, 'other', 'Zum lorem zum ipsum.')
    out = _run(tmp_path, chunk_words=5, bootstrap=200, min_count_warning=2,
               groups={'n': ['narr'], 's': ['speech'], 'o': ['other']},
               comparisons=[['n', 's'], ['n', 'o']])
    rates = {(r['group'], r['marker']): r for r in _read(out / 'marker_rates.csv')}
    hedge = rates[('n', 'hedge')]
    assert (hedge['count'], hedge['words'], hedge['chunks']) == ('2', '20', '4')
    assert float(hedge['per10k']) == pytest.approx(1000.0)
    assert float(hedge['ci_low']) <= 1000.0 <= float(hedge['ci_high'])
    assert hedge['small'] == 'no' and rates[('n', 'gloss')]['small'] == 'yes'
    assert rates[('s', 'hedge')]['count'] == '0'
    # "xx" has gloss forms only: its hedges are not counted, not zero
    assert (rates[('o', 'hedge')]['counted'], rates[('o', 'hedge')]['count']) == ('no', '')
    assert rates[('o', 'gloss')]['count'] == '2'

    comps = {(r['group_b'], r['marker']): r for r in _read(out / 'marker_comparisons.csv')}
    assert float(comps[('s', 'hedge')]['difference_per10k']) == pytest.approx(1000.0)
    assert comps[('s', 'hedge')]['rate_ratio'] == ''     # zero rate in group b
    assert float(comps[('o', 'gloss')]['rate_ratio']) == pytest.approx(500 / 5000)
    assert comps[('o', 'hedge')]['permutation_p'] == ''
    assert 0 < float(comps[('s', 'hedge')]['permutation_p']) <= 1

    hits = _read(out / 'marker_hits.csv')
    assert len(hits) == 2 + 1 + 2
    first = hits[0]
    assert (first['group'], first['corpus'], first['marker'], first['match'], first['chunk']) == \
        ('n', 'narr', 'hedge', 'perhaps', '1')
    assert first['left_context'] == 'One two three,'
    assert first['right_context'].startswith('four five six. Seven')
    assert [h['chunk'] for h in hits if h['group'] == 'n'] == ['1', '2', '3']

    summary = (out / 'marker_rates_summary.txt').read_text(encoding='utf-8')
    assert summary.index('Small counts:') < summary.index('Rates:')
    assert 'n, gloss: only 1 match' in summary
    assert 'hedge: not counted (no "xx" forms)' in summary
    assert 'narration' in summary


def test_groups_pool_corpora_into_one_stream(tmp_path):
    _write(tmp_path, 'narr', 'perhaps ' * 3)
    _write(tmp_path, 'speech', 'word ' * 7)
    _write(tmp_path, 'other', 'zum')
    out = _run(tmp_path, chunk_words=4, bootstrap=50, groups={'all': ['narr', 'speech']})
    row = next(r for r in _read(out / 'marker_rates.csv') if r['marker'] == 'hedge')
    assert (row['count'], row['words'], row['chunks']) == ('3', '10', '3')


def test_run_is_reproducible_for_a_fixed_seed(tmp_path):
    rng = random.Random(0)
    vocab = ['alpha', 'beta', 'gamma', 'perhaps', 'delta', 'eps', 'zeta']
    _write(tmp_path, 'narr', ' '.join(rng.choice(vocab) for _ in range(3000)))
    _write(tmp_path, 'speech', ' '.join(rng.choice(vocab) for _ in range(3000)))
    _write(tmp_path, 'other', 'zum')
    kw = dict(chunk_words=100, bootstrap=300, permutations=300, seed=3,
              comparisons=[['narr', 'speech']])
    out = _run(tmp_path, **kw)
    first = (out / 'marker_rates.csv').read_text(), (out / 'marker_comparisons.csv').read_text()
    out = _run(tmp_path, **kw)
    assert first == ((out / 'marker_rates.csv').read_text(),
                     (out / 'marker_comparisons.csv').read_text())
    comp = next(r for r in _read(out / 'marker_comparisons.csv') if r['marker'] == 'hedge')
    assert float(comp['permutation_p']) > 0.05


def test_cli_entry_point_is_declared():
    import pathlib
    text = (pathlib.Path(__file__).parents[1] / 'pyproject.toml').read_text()
    assert 'xlt-marker-rates = "cross_lingual_toolkit.marker_rates:main"' in text


def test_a_group_with_no_words_gets_blank_rates_and_comparisons(tmp_path):
    _write(tmp_path, 'narr', 'One two perhaps three four.')
    _write(tmp_path, 'speech', '')
    _write(tmp_path, 'other', 'zum')
    out = _run(tmp_path, bootstrap=50, permutations=50,
               groups={'n': ['narr'], 's': ['speech']}, comparisons=[['n', 's'], ['s', 'n']])
    rates = {(r['group'], r['marker']): r for r in _read(out / 'marker_rates.csv')}
    empty = rates[('s', 'hedge')]
    assert (empty['words'], empty['per10k'], empty['ci_low'], empty['ci_high']) == \
        ('0', '', '', '')
    assert rates[('n', 'hedge')]['per10k'] != ''
    for c in _read(out / 'marker_comparisons.csv'):
        assert (c['rate_ratio'], c['difference_per10k'], c['permutation_p']) == ('', '', '')
        assert c['per10k_a' if c['group_a'] == 's' else 'per10k_b'] == ''
    summary = (out / 'marker_rates_summary.txt').read_text(encoding='utf-8')
    assert summary.index('s has no words') < summary.index('Rates:')


def test_a_list_valued_corpus_language_is_a_problem_not_a_crash():
    config = _config()
    config['corpora']['narr']['language'] = ['en']
    with pytest.raises(ValueError, match=r'corpora\["narr"\]\["language"\] must be a string'):
        _validate(config)


# ---------------------------------------------------------------------------
# Fix list 2
# ---------------------------------------------------------------------------

def _hedges(entries):
    return markers.compile_markers({'hedge': {'en': entries}}, 'en')


def test_one_occurrence_matched_by_two_entries_of_a_type_counts_once(tmp_path):
    pat = _hedges(['sort of', r're:\bsort\s+of\b'])
    _, _, hits = mr.count_text(pat, 'It was a sort of tool.')
    assert len(hits) == 1
    # xlt-departures counting is unchanged
    assert markers.count_markers(pat, 'It was a sort of tool.') == {'hedge': 2}
    _write(tmp_path, 'narr', 'It was a sort of tool.')
    _write(tmp_path, 'speech', 'word')
    _write(tmp_path, 'other', 'zum')
    out = _run(tmp_path, bootstrap=10, markers={'hedge': {'en': ['sort of',
                                                                   r're:\bsort\s+of\b']}})
    assert len(_read(out / 'marker_hits.csv')) == 1
    row = next(r for r in _read(out / 'marker_rates.csv') if r['group'] == 'narr')
    assert row['count'] == '1'


def test_partly_overlapping_entries_keep_the_longest_match_from_the_earliest_start():
    norm, hits = markers.find_markers(_hedges(['it seems', 're:seems']), 'It seems so.',
                                      dedupe=True)
    assert [norm[a:b] for _, a, b in hits] == ['It seems']


def test_hits_of_different_types_do_not_suppress_each_other():
    pat = markers.compile_markers({'a': {'en': ['sort of']}, 'b': {'en': ['sort of']}}, 'en')
    _, hits = markers.find_markers(pat, 'a sort of tool', dedupe=True)
    assert sorted(m for m, _, _ in hits) == ['a', 'b']


def test_permutation_p_holds_its_level_for_a_small_bursty_group_against_a_large_even_one():
    # equal true rates (40 per 10k): 80 even chunks against 8 bursty ones (negative
    # binomial, dispersion 1, same mean). The raw rate difference rejects in about 17%
    # of runs; the studentized difference in about 7%.
    rng = np.random.default_rng(11)
    runs, rejected, mean, k = 1000, 0, 2.0, 1.0
    for i in range(runs):
        a = rng.binomial(500, mean / 500, 80).astype(float), np.full(80, 500.0)
        b = rng.negative_binomial(k, k / (k + mean), 8).astype(float), np.full(8, 500.0)
        rejected += mr.permutation_p(*a, *b, 199, i) < 0.05
    assert rejected / runs < 0.12


def test_a_group_of_one_chunk_gets_no_p_no_difference_ci_and_a_note(tmp_path):
    _write(tmp_path, 'narr', 'perhaps word ' * 50)
    _write(tmp_path, 'speech', 'perhaps word word ' * 4)
    _write(tmp_path, 'other', 'zum')
    out = _run(tmp_path, chunk_words=10, bootstrap=50, permutations=50,
               groups={'n': ['narr'], 's': ['speech']}, comparisons=[['n', 's']])
    comp = next(r for r in _read(out / 'marker_comparisons.csv') if r['marker'] == 'hedge')
    assert (comp['permutation_p'], comp['permutation_p_holm'], comp['difference_ci_low'],
            comp['difference_ci_high']) == ('', '', '', '')
    assert comp['difference_per10k'] != ''
    summary = (out / 'marker_rates_summary.txt').read_text(encoding='utf-8')
    assert 'too few chunks for a permutation p' in summary


def test_one_chunk_gives_a_blank_ci_and_a_warning(tmp_path):
    _write(tmp_path, 'narr', 'perhaps ' * 3 + 'word ' * 497)
    _write(tmp_path, 'speech', 'word ' * 20000)
    _write(tmp_path, 'other', 'zum')
    out = _run(tmp_path, bootstrap=50)
    rates = {(r['group'], r['marker']): r for r in _read(out / 'marker_rates.csv')}
    one = rates[('narr', 'hedge')]
    assert (one['count'], one['chunks'], one['ci_low'], one['ci_high']) == ('3', '1', '', '')
    none = rates[('speech', 'hedge')]
    # exact Poisson (fix list 3): 0 to chi2.ppf(0.975, 2) / 2 / 20,000 x 10,000
    assert (none['count'], float(none['ci_low']), float(none['ci_high'])) == \
        ('0', 0.0, pytest.approx(1.844, abs=1e-3))
    summary = (out / 'marker_rates_summary.txt').read_text(encoding='utf-8')
    assert summary.index('narr has one chunk') < summary.index('Rates:')
    assert '(one chunk: no interval)' in summary
    assert '(none found; 95% CI 0.0-1.8, exact Poisson)' in summary


def test_keep_short_tokens_does_not_change_the_word_count(tmp_path):
    _write(tmp_path, 'narr', 'I think a dog is here, perhaps.')
    _write(tmp_path, 'speech', 'word')
    _write(tmp_path, 'other', 'zum')
    words = []
    for keep in ({}, {'keep_short_tokens': ['a', 'i']}):
        config = _config(tmp_path, bootstrap=10)
        config['languages']['en'] = keep
        corpus.validate_config(config, require=mr.REQUIRES)
        mr.analyze(config)
        words.append([r['words'] for r in _read(tmp_path / 'out' / 'results' /
                                                 'marker_rates.csv')])
    assert words[0] == words[1] and words[0][0] == '7'


def test_unsegmented_text_gets_a_warning(tmp_path):
    clause = '我认为这是一个非常好的想法因为今天天气很好'
    for text, warned in (('。'.join([clause] * 20), True),
                         (' '.join(clause * 20), False)):
        _write(tmp_path, 'narr', 'An ordinary English sentence, perhaps. ' * 10)
        _write(tmp_path, 'speech', 'word')
        _write(tmp_path, 'other', text)
        out = _run(tmp_path, bootstrap=10)
        summary = (out / 'marker_rates_summary.txt').read_text(encoding='utf-8')
        assert ('other looks unsegmented' in summary) is warned
        assert 'narr looks unsegmented' not in summary


def _collection(tmp_path, items):
    for name, text in items.items():
        path = tmp_path / 'letters' / 'vol1' / f'{name}.txt'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')


def _with_collection(tmp_path, **section):
    config = _config(tmp_path, **section)
    config['corpora']['speech'] = {'type': 'collection', 'path': 'letters', 'groups': ['vol1'],
                                   'author': 's', 'work': 's', 'language': 'en'}
    return config


def test_hits_name_the_collection_item_and_chunks_count_from_one(tmp_path):
    _write(tmp_path, 'narr', 'word')
    _write(tmp_path, 'other', 'zum')
    _collection(tmp_path, {'a01': 'perhaps one two', 'a02': 'three'})
    config = _with_collection(tmp_path, bootstrap=10)
    corpus.validate_config(config, require=mr.REQUIRES)
    mr.analyze(config)
    hits = [h for h in _read(tmp_path / 'out' / 'results' / 'marker_hits.csv')
            if h['corpus'] == 'speech']
    assert [(h['item'], h['chunk']) for h in hits] == [('vol1/a01', '1')]


def test_hits_in_later_corpora_and_items_land_in_the_right_chunk(tmp_path):
    _write(tmp_path, 'narr', 'one two three four five six')
    _write(tmp_path, 'speech', 'seven perhaps nine ten eleven twelve perhaps')
    _write(tmp_path, 'other', 'zum')
    _collection(tmp_path, {'a01': 'one two three four five six',
                           'a02': 'seven perhaps nine ten eleven twelve perhaps'})
    for config, ids in ((_config(tmp_path, chunk_words=4, bootstrap=10,
                                 groups={'g': ['narr', 'speech']}), ['narr', 'speech']),
                        (_with_collection(tmp_path, chunk_words=4, bootstrap=10,
                                          groups={'g': ['speech']}), ['speech'])):
        corpus.validate_config(config, require=mr.REQUIRES)
        s = mr.settings(config)
        g = mr.measure_group(config, config['corpora'], 'g', ids, s['markers'], s)
        assert list(g['chunk_words']) == [4, 4, 5]
        assert list(g['chunk_counts']['hedge']) == [0, 1, 1]
        mr.analyze(config)
        hits = _read(tmp_path / 'out' / 'results' / 'marker_hits.csv')
        assert [h['chunk'] for h in hits] == ['2', '3']


def _exact_p(a, wa, b, wb):
    from itertools import combinations
    c, w = np.concatenate([a, b]), np.concatenate([wa, wb])
    t = abs(mr.studentized_difference(a, wa, b, wb))
    stats = []
    for pick in combinations(range(len(c)), len(a)):
        mask = np.zeros(len(c), bool)
        mask[list(pick)] = True
        stats.append(abs(mr.studentized_difference(c[mask], w[mask], c[~mask], w[~mask])))
    return float(np.mean(np.array(stats) >= t - 1e-9))


@pytest.mark.parametrize('a, wa, b, wb', [
    ([5, 6, 7], [100, 120, 90], [1, 2, 4], [110, 100, 95]),
    ([3, 2], [100, 110], [3, 0, 6, 7, 3], [100, 120, 90, 105, 100]),
])
def test_permutation_p_matches_the_exact_two_sided_p(a, wa, b, wb):
    a, wa, b, wb = (np.array(x, float) for x in (a, wa, b, wb))
    exact = _exact_p(a, wa, b, wb)
    assert mr.permutation_p(a, wa, b, wb, 4000, 0) == pytest.approx(exact, abs=0.03)


def test_the_permutation_p_is_two_sided_not_one_sided():
    a, wa = np.array([5., 6, 7]), np.array([100., 120, 90])
    b, wb = np.array([1., 2, 4]), np.array([110., 100, 95])
    # exact two-sided p is 2/20 = 0.1; one-sided would be 0.05
    assert mr.permutation_p(a, wa, b, wb, 4000, 0) == pytest.approx(0.1, abs=0.015)


def test_permutation_p_formula_and_symmetry():
    a, wa = _random_chunks(0.01, 12, 500, 8)
    b, wb = _random_chunks(0.015, 7, 500, 9)
    assert mr.permutation_p(a, wa, b, wb, 1, 0) in (0.5, 1.0)
    assert mr.permutation_p(a, wa, b, wb, 300, 4) == mr.permutation_p(b, wb, a, wa, 300, 4)


def test_bootstrap_ci_is_the_percentile_interval_of_the_resampled_rates():
    counts, words = _random_chunks(0.01, 25, 500, 10)
    rng = np.random.default_rng(7)
    rates = []
    for _ in range(400):
        w = np.bincount(rng.integers(0, 25, 25), minlength=25)
        rates.append(mr.per10k(w @ counts, w @ words))
    lo, hi = mr.bootstrap_ci(counts, words, 400, 7)
    assert (lo, hi) == pytest.approx((np.percentile(rates, 2.5), np.percentile(rates, 97.5)))
    assert min(rates) < lo < hi < max(rates)


def test_few_chunks_warning_below_thirty(tmp_path):
    _write(tmp_path, 'narr', 'word ' * 48)
    _write(tmp_path, 'speech', 'word ' * 60)
    _write(tmp_path, 'other', 'zum')
    out = _run(tmp_path, chunk_words=2, bootstrap=10)
    summary = (out / 'marker_rates_summary.txt').read_text(encoding='utf-8')
    assert 'narr has 24 chunks' in summary and 'speech has' not in summary


def test_comparison_of_two_languages_gets_a_note_and_not_counted_sides_are_blank(tmp_path):
    _write(tmp_path, 'narr', 'that is word ' * 10)
    _write(tmp_path, 'speech', 'word')
    _write(tmp_path, 'other', 'zum word ' * 10)
    out = _run(tmp_path, chunk_words=4, bootstrap=10, permutations=10,
               comparisons=[['narr', 'other']])
    summary = (out / 'marker_rates_summary.txt').read_text(encoding='utf-8')
    assert '(different languages, en and xx' in summary
    assert 'hedge: not counted in other' in summary
    hedge = next(r for r in _read(out / 'marker_comparisons.csv') if r['marker'] == 'hedge')
    assert all(hedge[k] == '' for k in mr.COMPARISONS_HEADER[5:17]) and hedge['small'] == ''
    with open(out / 'marker_comparisons.csv', newline='', encoding='utf-8') as f:
        assert {len(row) for row in csv.reader(f)} == {len(mr.COMPARISONS_HEADER)}


def test_no_p_line_does_not_blame_the_chunks_when_no_marker_is_counted_on_both_sides(tmp_path):
    _write(tmp_path, 'narr', 'perhaps word ' * 10)
    _write(tmp_path, 'speech', 'word')
    _write(tmp_path, 'other', 'zum word ' * 10)
    out = _run(tmp_path, chunk_words=4, bootstrap=10, permutations=10,
               markers={'hedge': {'en': ['perhaps']}}, comparisons=[['narr', 'other']])
    summary = _summary(out)
    assert 'No permutation p value computed.' in summary
    assert 'too few chunks' not in summary


@pytest.mark.parametrize('section, needle', [
    ({'groups': {'n': ['narr', 'narr']}}, 'lists a corpus more than once'),
    ({'markers': {}}, 'must name at least one marker type'),
    ({'groups': {'mix': ['narr', 'other']}}, 'mixes languages'),
])
def test_single_config_problems(section, needle):
    with pytest.raises(ValueError, match=needle):
        _validate(_config(**section))


def test_small_column_in_comparisons(tmp_path):
    _write(tmp_path, 'narr', 'perhaps ' + 'word ' * 19)
    _write(tmp_path, 'speech', 'perhaps word ' * 10)
    _write(tmp_path, 'other', 'zum')
    out = _run(tmp_path, chunk_words=5, bootstrap=10, permutations=10,
               comparisons=[['narr', 'speech']])
    comps = {r['marker']: r for r in _read(out / 'marker_comparisons.csv')}
    assert comps['hedge']['small'] == 'yes'
    assert mr.COMPARISONS_HEADER[-1] == 'small'
    assert float(comps['hedge']['permutation_p_holm']) >= float(comps['hedge']['permutation_p'])
    summary = (out / 'marker_rates_summary.txt').read_text(encoding='utf-8')
    assert '2 permutation p value(s) computed' in summary


def test_holm_by_hand():
    got = mr.holm([0.01, None, 0.04, 0.03])
    assert got[1] is None
    assert [got[0], got[2], got[3]] == pytest.approx([0.03, 0.06, 0.06])


def test_results_do_not_depend_on_config_order(tmp_path):
    rng = random.Random(1)
    vocab = ['alpha', 'perhaps', 'beta', 'that is', 'gamma']
    _write(tmp_path, 'narr', ' '.join(rng.choice(vocab) for _ in range(600)))
    _write(tmp_path, 'speech', ' '.join(rng.choice(vocab) for _ in range(400)))
    _write(tmp_path, 'other', 'zum')
    results = []
    for order in (1, -1):
        groups = dict(list({'n': ['narr'], 's': ['speech']}.items())[::order])
        mk = dict(list(MARKERS.items())[::order])
        out = _run(tmp_path, chunk_words=50, bootstrap=200, permutations=200, groups=groups,
                   markers=mk, comparisons=[['n', 's']])
        results.append(({(r['group'], r['marker']): r for r in _read(out / 'marker_rates.csv')},
                        {r['marker']: r for r in _read(out / 'marker_comparisons.csv')}))
    assert results[0] == results[1]


def test_an_invalid_groups_does_not_cascade_into_unknown_group_problems():
    with pytest.raises(ValueError) as e:
        _validate(_config(groups=[], comparisons=[['a', 'b']]))
    assert '["groups"] must be a non-empty object' in str(e.value)
    assert 'unknown group' not in str(e.value)


def test_compared_groups_must_not_share_a_corpus():
    groups = {'a': ['narr', 'speech'], 'b': ['speech']}
    with pytest.raises(ValueError, match='share corpus "speech"; compared groups must not'):
        _validate(_config(groups=groups, comparisons=[['a', 'b']]))
    assert _validate(_config(groups=groups)) == []


def test_two_corpus_ids_with_one_path_compared_give_a_warning():
    config = _config(comparisons=[['narr', 'copy']])
    config['corpora']['copy'] = dict(config['corpora']['narr'], path='./narr.txt')
    warnings = _validate(config)
    assert any('"narr" and "copy"' in w and 'compared with itself' in w for w in warnings)


def test_round_blanks_nan_of_any_float_type():
    # _round moved to corpus.py; a numpy float32 NaN (embedding similarities
    # are float32) must still give an empty cell, as np.isnan did before
    import numpy as np
    from cross_lingual_toolkit.corpus import _round
    for nan in (float('nan'), np.float32('nan'), np.float64('nan')):
        assert _round(nan) == ''
    assert _round(None) == ''
    assert _round(np.float32(0.123456)) == 0.1235
    assert _round(3) == 3.0


# ---------------------------------------------------------------------------
# Fix list 3
# ---------------------------------------------------------------------------

def _summary(out):
    return (out / 'marker_rates_summary.txt').read_text(encoding='utf-8')


@pytest.mark.parametrize('text', [
    '也许他明天会来，我们不知道。大概是这样吧。' * 20,                 # punctuated Chinese
    'たぶん彼は明日来るでしょう、私たちは知りません。' * 20,            # punctuated Japanese
    ' '.join(['เขาจะมา', 'พรุ่งนี้เช้า', 'เราไม่รู้', 'ว่าจะมา'] * 20),   # Thai, short phrases
    '\n'.join(['床前明月光', '疑是地上霜', '举头望明月', '低头思故乡'] * 20),   # verse lines
    '\n'.join(['はい。', 'そうね。', 'いいえ。', 'だめだ。'] * 20),   # one utterance a line
])
def test_punctuated_text_without_spaces_is_flagged_by_script(tmp_path, text):
    _write(tmp_path, 'narr', 'Mr Wang (王) met Ms Yamada (山田) in town, perhaps. ' * 10)
    _write(tmp_path, 'speech', 'word')
    _write(tmp_path, 'other', text)
    summary = _summary(_run(tmp_path, bootstrap=10))
    assert 'other looks unsegmented' in summary
    assert 'narr looks unsegmented' not in summary   # English with a few CJK names


def test_difference_interval_is_the_welch_interval_at_any_number_of_chunks(tmp_path):
    rng = random.Random(2)
    vocab = ['alpha', 'perhaps', 'beta', 'gamma', 'delta']
    for n in (3, mr.FEW_CHUNKS + 10):
        _write(tmp_path, 'narr', ' '.join(rng.choice(vocab) for _ in range(10 * n)))
        _write(tmp_path, 'speech', ' '.join(rng.choice(vocab) for _ in range(400)))
        _write(tmp_path, 'other', 'zum')
        config = _config(tmp_path, chunk_words=10, bootstrap=50, permutations=50,
                         comparisons=[['narr', 'speech']])
        mr.analyze(config)
        out = tmp_path / 'out' / 'results'
        comp = next(r for r in _read(out / 'marker_comparisons.csv') if r['marker'] == 'hedge')
        assert comp['chunks_a'] == str(n) and comp['permutation_p'] != ''
        chunks = []
        for cid in ('narr', 'speech'):
            words = (tmp_path / f'{cid}.txt').read_text(encoding='utf-8').split()
            chunks += [np.array([words[i:i + 10].count('perhaps')
                                 for i in range(0, len(words), 10)], float)]
        lo, hi = mr.studentized_ci(chunks[0], np.full(len(chunks[0]), 10.),
                                   chunks[1], np.full(len(chunks[1]), 10.))
        assert float(comp['difference_ci_low']) == pytest.approx(lo, abs=0.01)
        assert float(comp['difference_ci_high']) == pytest.approx(hi, abs=0.01)


def test_studentized_ci_by_hand():
    # a: rates 2/500, 4/500, 6/500; b: 1/500, 1/500, 4/500, 2/500
    a, wa = np.array([2., 4., 6.]), np.full(3, 500.)
    b, wb = np.array([1., 1., 4., 2.]), np.full(4, 500.)
    ra, va = 12 / 1500, 3 / 2 * 8 / 1500 ** 2
    rb, vb = 8 / 2000, 4 / 3 * 6 / 2000 ** 2
    df = (va + vb) ** 2 / (va ** 2 / 2 + vb ** 2 / 3)
    half = scipy_t.ppf(0.975, df) * math.sqrt(va + vb)
    lo, hi = mr.studentized_ci(a, wa, b, wb)
    assert lo == pytest.approx((ra - rb - half) * 1e4)
    assert hi == pytest.approx((ra - rb + half) * 1e4)
    # symmetric in the groups, and None with one chunk or when either group does not vary
    lo2, hi2 = mr.studentized_ci(b, wb, a, wa)
    assert (lo2, hi2) == pytest.approx((-hi, -lo))
    assert mr.studentized_ci(np.zeros(3), wa, np.zeros(4), wb) is None
    assert mr.studentized_ci(np.zeros(3), wa, b, wb) is None
    assert mr.studentized_ci(a, wa, np.full(4, 2.), wb) is None
    assert mr.studentized_ci(a[:1], wa[:1], b, wb) is None


def test_studentized_ci_covers_for_a_small_bursty_group_against_a_large_even_one():
    # same setting as the permutation-p level test: equal true rates, 80 even chunks
    # against 8 bursty ones, then 8 bursty against 8 bursty; coverage about 89% and 97%
    # in simulation (a percentile bootstrap: about 86% and 91%, and about 80% at 2 chunks each).
    # The bands shut out a normal quantile, pooled degrees of freedom and an interval
    # 15% too narrow or 30% too wide; a blank interval counts as a miss
    rng = np.random.default_rng(12)
    for n_a, runs, floor, ceiling in ((80, 2000, 0.875, 0.915), (8, 2000, 0.95, 0.985)):
        covered = 0
        for _ in range(runs):
            a = rng.binomial(500, 2.0 / 500, n_a).astype(float) if n_a > 8 else \
                rng.negative_binomial(1.0, 1.0 / 3.0, n_a).astype(float)
            b = rng.negative_binomial(1.0, 1.0 / 3.0, 8).astype(float)
            ci = mr.studentized_ci(a, np.full(n_a, 500.0), b, np.full(8, 500.0))
            covered += ci is not None and ci[0] <= 0 <= ci[1]
        assert floor < covered / runs < ceiling


def test_zero_matches_get_a_plain_warning(tmp_path):
    _write(tmp_path, 'narr', 'word ' * 600)
    _write(tmp_path, 'speech', 'perhaps word ' * 300)
    _write(tmp_path, 'other', 'zum')
    summary = _summary(_run(tmp_path, bootstrap=10))
    assert 'narr, hedge: no matches (fewer than' in summary
    assert 'only 0 match' not in summary


def test_difference_interval_is_blank_when_a_small_group_has_no_matches(tmp_path):
    # 0 matches in 2 chunks say little about the rate, so no interval is given
    rng = random.Random(3)
    _write(tmp_path, 'narr', 'word ' * 1000)
    _write(tmp_path, 'speech', ' '.join(rng.choice(['perhaps', 'word', 'beta', 'gamma'])
                                        for _ in range(3000)))
    _write(tmp_path, 'other', 'zum')
    out = _run(tmp_path, bootstrap=10, permutations=10, comparisons=[['narr', 'speech']])
    comp = next(r for r in _read(out / 'marker_comparisons.csv') if r['marker'] == 'hedge')
    assert (comp['chunks_a'], comp['count_a']) == ('2', '0')
    assert comp['difference_ci_low'] == comp['difference_ci_high'] == ''
    assert comp['difference_per10k'] != '' and comp['permutation_p'] != ''
    summary = _summary(out)
    assert 'The interval of the difference is blank where either side does not vary' in summary
    line = next(x for x in summary.splitlines() if x.startswith('    hedge:') and ' vs ' in x)
    assert '95% CI' not in line and 'permutation p' in line


def test_unsegmented_warning_mentions_one_word_per_line(tmp_path):
    _write(tmp_path, 'narr', 'perhaps word ' * 300)
    _write(tmp_path, 'speech', 'word ' * 300)
    # segmented text in such a script, one word per line: flagged by mistake, and told so
    _write(tmp_path, 'other', '\n'.join(['中文', '文本', '没有', '空格'] * 40))
    summary = _summary(_run(tmp_path, bootstrap=10))
    assert 'other looks unsegmented' in summary
    assert 'one word per line is correctly segmented' in summary
    # the long-word trigger has nothing to do with line breaks, so no such note
    _write(tmp_path, 'other', 'abcdefghijklmnopqrstuvwxyz ' * 40)
    summary = _summary(_run(tmp_path, bootstrap=10))
    assert 'other looks unsegmented (mean word 26 characters)' in summary
    assert 'one word per line' not in summary


@pytest.mark.parametrize('count, lo, hi', [(1, 0.0127, 2.786), (0, 0.0, 1.844)])
def test_exact_poisson_interval(count, lo, hi):
    assert mr.poisson_ci(count, 20000) == pytest.approx((lo, hi), abs=5e-4)


def test_small_counts_get_the_exact_poisson_interval_in_the_rates(tmp_path):
    _write(tmp_path, 'narr', 'perhaps ' + 'word ' * 19999)
    _write(tmp_path, 'speech', ('perhaps ' + 'word ' * 99) * 200)
    _write(tmp_path, 'other', 'zum')
    out = _run(tmp_path, bootstrap=50)
    rates = {(r['group'], r['marker']): r for r in _read(out / 'marker_rates.csv')}
    one = rates[('narr', 'hedge')]
    assert (one['count'], one['small']) == ('1', 'yes')
    assert (float(one['ci_low']), float(one['ci_high'])) == \
        pytest.approx((0.0127, 2.786), abs=5e-4)
    many = rates[('speech', 'hedge')]    # 200 matches: the bootstrap, not Poisson
    assert many['small'] == 'no'
    assert (float(many['ci_low']), float(many['ci_high'])) != \
        pytest.approx(mr.poisson_ci(200, 20000), abs=1e-3)
    assert '(95% CI 0.0-2.8, exact Poisson) [small count]' in _summary(out)


def test_a_match_inside_a_word_is_placed_in_the_word_that_contains_it(tmp_path):
    pat = _hedges(['re:seems'])
    _, _, hits = mr.count_text(pat, 'aa bb itseems cc dd ee')
    assert [w for _, _, _, w in hits] == [2]
    _, _, hits = mr.count_text(pat, 'aa bb cc seems dd ee')    # at a word start: unchanged
    assert [w for _, _, _, w in hits] == [3]
    for text, chunk in (('aa bb itseems cc dd ee', '1'), ('aa bb cc seems dd ee', '2')):
        _write(tmp_path, 'narr', text)
        _write(tmp_path, 'speech', 'word')
        _write(tmp_path, 'other', 'zum')
        out = _run(tmp_path, chunk_words=3, bootstrap=10,
                   markers={'hedge': {'en': ['re:seems']}}, groups={'n': ['narr']})
        g = mr.measure_group(_config(tmp_path), _config(tmp_path)['corpora'], 'n', ['narr'],
                             {'hedge': {'en': ['re:seems']}}, mr.settings(_config(
                                 tmp_path, chunk_words=3)))
        assert list(g['chunk_counts']['hedge']) == ([1, 0] if chunk == '1' else [0, 1])
        assert [h['chunk'] for h in _read(out / 'marker_hits.csv')] == [chunk]


def test_collection_without_groups_gives_the_bare_item_name(tmp_path):
    _write(tmp_path, 'narr', 'word')
    _write(tmp_path, 'other', 'zum')
    (tmp_path / 'letters').mkdir()
    (tmp_path / 'letters' / '017.txt').write_text('perhaps one two', encoding='utf-8')
    config = _config(tmp_path, bootstrap=10)
    config['corpora']['speech'] = {'type': 'collection', 'path': 'letters', 'author': 's',
                                   'work': 's', 'language': 'en'}
    corpus.validate_config(config, require=mr.REQUIRES)
    mr.analyze(config)
    hits = [h for h in _read(tmp_path / 'out' / 'results' / 'marker_hits.csv')
            if h['corpus'] == 'speech']
    assert [h['item'] for h in hits] == ['017']


def test_re_entries_are_case_insensitive_unless_an_inline_group_says_otherwise():
    text = 'ab Ab ab'
    assert markers.count_markers(_hedges([r're:\bab\b']), text) == {'hedge': 3}
    assert markers.count_markers(_hedges([r're:(?-i:\bAb)\b']), text) == {'hedge': 1}
    _, _, hits = mr.count_text(_hedges([r're:(?-i:\bAb)\b']), text)
    assert len(hits) == 1


def test_the_holm_column_is_holm_of_the_written_raw_p_values(tmp_path):
    rng = random.Random(4)
    vocab = ['alpha', 'perhaps', 'beta', 'that is', 'gamma', 'perhaps']
    _write(tmp_path, 'narr', ' '.join(rng.choice(vocab) for _ in range(800)))
    _write(tmp_path, 'speech', ' '.join(rng.choice(vocab[:5]) for _ in range(600)))
    _write(tmp_path, 'other', 'zum')
    out = _run(tmp_path, chunk_words=40, bootstrap=20, permutations=99,
               comparisons=[['narr', 'speech']])
    rows = _read(out / 'marker_comparisons.csv')
    raw = [float(r['permutation_p']) for r in rows]
    assert len(raw) == 2 and raw[0] != raw[1]
    expected = mr.holm(raw)
    assert expected != pytest.approx(raw)    # the adjustment changes something
    assert [float(r['permutation_p_holm']) for r in rows] == pytest.approx(expected, abs=1e-4)


def test_the_summary_states_the_holm_floor_and_calls_the_p_approximate(tmp_path):
    _write(tmp_path, 'narr', 'perhaps that is word ' * 30)
    _write(tmp_path, 'speech', 'perhaps word word ' * 30)
    _write(tmp_path, 'other', 'zum')
    summary = _summary(_run(tmp_path, chunk_words=10, bootstrap=10, permutations=99,
                            comparisons=[['narr', 'speech']]))
    assert 'No Holm-adjusted p can be below 0.0200 (2 / (99 + 1)).' in summary
    assert 'approximate permutation p' in summary.splitlines()[0]


@pytest.mark.parametrize('n, warned', [(mr.FEW_CHUNKS - 1, True), (mr.FEW_CHUNKS, False)])
def test_few_chunks_warning_at_the_threshold(tmp_path, n, warned):
    _write(tmp_path, 'narr', 'word ' * (2 * n))
    _write(tmp_path, 'speech', 'word ' * 60)
    _write(tmp_path, 'other', 'zum')
    summary = _summary(_run(tmp_path, chunk_words=2, bootstrap=10))
    assert (f'narr has {n} chunks' in summary) is warned


def test_context_is_cut_at_context_chars_on_a_long_line(tmp_path):
    left, right = 'x' * 100 + ' ' + 'l' * 100, 'r' * 100 + ' ' + 'y' * 100
    _write(tmp_path, 'narr', f'{left} perhaps {right}')
    _write(tmp_path, 'speech', 'word')
    _write(tmp_path, 'other', 'zum')
    hit = _read(_run(tmp_path, bootstrap=10) / 'marker_hits.csv')[0]
    assert hit['left_context'] == ('l' * 100 + ' ')[-mr.CONTEXT_CHARS:].strip()
    assert hit['right_context'] == (' ' + 'r' * 100)[:mr.CONTEXT_CHARS].strip()
    assert len(hit['left_context']) <= mr.CONTEXT_CHARS
    assert len(hit['right_context']) <= mr.CONTEXT_CHARS
    assert mr.CONTEXT_CHARS == 60


def test_permutation_p_is_one_plus_hits_over_one_plus_n():
    # identical groups: every relabelling ties the observed |t| = 0, so hits = N
    c, w = np.array([2., 2, 2]), np.array([100., 100, 100])
    assert mr.permutation_p(c, w, c, w, 9, 0) == 1.0
    # all counts in one group: |t| is infinite (zero variance, unequal rates), and a
    # relabelling reaches it only when it keeps the two groups' chunks apart; replay
    # permutation_p's generator to count those hits exactly
    a, b, w = np.array([5., 5, 5]), np.array([0., 0, 0]), np.array([100., 100, 100])
    n, seed = 200, 3
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n):
        first = set(rng.permutation(6)[:3].tolist())
        hits += first in ({0, 1, 2}, {3, 4, 5})
    assert 0 < hits < n
    assert mr.permutation_p(a, w, b, w, n, seed) == (1 + hits) / (1 + n)


# ---------------------------------------------------------------------------
# Fix list 5
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('text', [
    # Thai, Khmer, Myanmar and Lao already segmented with spaces between words: most
    # words are more than 4 code points long, but only because of combining marks
    ' '.join('เพื่อน ของ ฉัน เปลี่ยน เรื่อง ทั้งหมด แล้ว'.split() * 20),
    ' '.join('ខ្ញុំ ស្រឡាញ់ ប្រទេស កម្ពុជា ណាស់ ក្រុង ភ្នំពេញ ស្អាត'.split() * 20),
    ' '.join('ကျွန်တော် မြို့ ကြီး ထိုင် ကျောင်း သွား ပြီး'.split() * 20),
    ' '.join('ເພື່ອນ ຂອງ ຂ້ອຍ ປ່ຽນ ເລື່ອງ ທັງໝົດ ແລ້ວ'.split() * 20),
])
def test_word_segmented_southeast_asian_text_is_not_flagged(tmp_path, text):
    _write(tmp_path, 'narr', 'An ordinary English sentence, perhaps. ' * 10)
    _write(tmp_path, 'speech', 'word')
    _write(tmp_path, 'other', text)
    summary = _summary(_run(tmp_path, bootstrap=10))
    assert 'looks unsegmented' not in summary


def test_the_printed_holm_floor_is_capped_at_one(tmp_path):
    # 3 p values from 1 relabelling: uncapped, the floor would be 3 / 2 = 1.5
    markers = {'hedge': {'en': ['perhaps']}, 'gloss': {'en': ['that is']},
               'word': {'en': ['word']}}
    _write(tmp_path, 'narr', 'perhaps that is word ' * 30)
    _write(tmp_path, 'speech', 'perhaps word word that is ' * 30)
    _write(tmp_path, 'other', 'zum')
    summary = _summary(_run(tmp_path, markers=markers, chunk_words=10, bootstrap=10,
                            permutations=1, comparisons=[['narr', 'speech']]))
    assert 'No Holm-adjusted p can be below 1.0000 (3 / (1 + 1)).' in summary


def test_the_share_of_letters_without_spaces_is_at_most_100_percent(tmp_path):
    # Thai digits and middle dots are in the Thai/CJK ranges or near them but are
    # not letters; they must not count towards the script share
    _write(tmp_path, 'narr', 'An ordinary English sentence, perhaps. ' * 10)
    _write(tmp_path, 'speech', 'word')
    _write(tmp_path, 'other', '\n'.join(['เขาจะมาพรุ่งนี้เช้า๑๒๓๔๕·เราไม่รู้ว่าจะมา·๖๗๘'] * 20))
    summary = _summary(_run(tmp_path, bootstrap=10))
    line = next(x for x in summary.splitlines() if 'other looks unsegmented' in x)
    share = int(re.search(r'(\d+)% of its letters', line).group(1))
    assert share <= 100
