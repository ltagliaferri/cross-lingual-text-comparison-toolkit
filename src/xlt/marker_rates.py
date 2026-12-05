"""
Marker rates: how often short words and phrases (hedges, glosses,
interjections, vocatives, ...) occur in groups of corpora, per 10,000
words, with bootstrap confidence intervals and permutation tests between
configured pairs of groups.

Markers are matched over the raw text as the corpus reader loads it (no
stopword removal, no lemmatising), with the same matching as
xlt-departures (see markers.py), except that an occurrence matched by
several entries of one marker type counts once (the longest match from
the earliest start). The base of every rate is the number of words: a
word is a run of letters (and in-word marks); digits, punctuation,
apostrophes and hyphens separate words, so "isn't" and "well-known" are
two words each; one-letter words count; keep_short_tokens and stopword
lists have no effect here. Text written without spaces between words
(Chinese, Japanese, Thai) is not segmented: a group gets a warning when
at least 30% of its letters are in such a script and fewer than half of
its runs of those letters between spaces have 4 letters or fewer (not
counting combining marks such as Thai vowel and tone marks), or when it
has at least 20 words and its mean word is longer than 15 characters.
Each group's word stream is cut into chunks of chunk_words words, a final chunk under half that
size merged into the one before; the chunks are what the bootstrap of
a group's rate resamples and the permutation test relabels. The permutation statistic
is the studentized rate difference (the difference over its standard
error estimated from the chunks); the difference also gets a Welch
interval from the same standard error, and the p values a Holm adjustment over the run.

Outputs (under output.root / --output-root):
  results/marker_rates.csv
  results/marker_comparisons.csv
  results/marker_hits.csv
  results/marker_rates_summary.txt
"""

import math
import os
import re
import unicodedata
import zlib
from bisect import bisect_right

import numpy as np
from scipy.stats import chi2
from scipy.stats import t as t_dist

from .corpus import (WORD_MARKS, _check_list, _check_whole, _dict_entries, _round,
                     _write_csv, config_entries, ensure_output_dirs, load_source_corpus,
                     run_cli)
from .markers import check_markers, compile_markers, find_markers

DEFAULTS = {
    'groups': None,
    'chunk_words': 500,
    'bootstrap': 2000,
    'permutations': 2000,
    'seed': 0,
    'min_count_warning': 5,
    'comparisons': [],
}
KEYS = ('markers',) + tuple(DEFAULTS)
CONTEXT_CHARS = 60
# a group with fewer chunks than this gets a CI-coverage warning
FEW_CHUNKS = 30
# a group with at least UNSEGMENTED_MIN_WORDS words whose mean word is longer
# than UNSEGMENTED_CHARS characters looks like text written without spaces
UNSEGMENTED_MIN_WORDS = 20
UNSEGMENTED_CHARS = 15
# ... and so does one with at least this share of its letters in a script
# usually written without spaces (Han, Hiragana, Katakana, Thai, Lao,
# Khmer, Myanmar), whose punctuation cuts it into short "words", when fewer
# than SHORT_RUN_SHARE of its runs of those letters between spaces (line
# breaks do not separate runs, so short lines join up) have at most
# SHORT_RUN_CHARS letters, combining marks (Unicode category M: Thai and
# Lao vowel and tone marks, Khmer and Myanmar dependent vowels and stacking
# signs) not counted (text segmented with spaces between words is mostly
# such short runs)
UNSEGMENTED_SCRIPT_SHARE = 0.3
SHORT_RUN_CHARS = 4
SHORT_RUN_SHARE = 0.5
_UNSPACED_SCRIPT = re.compile(
    '[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u31f0-\u31ff'
    '\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f\U00020000-\U0002fa1f]')
NOT_COUNTED = 'not counted'

# one word: a run of letters and in-word marks (what tokenize() keeps)
_WORD_RUN = re.compile(rf'(?:(?![\d_])[\w{WORD_MARKS}])+')

CAVEATS = [
    'Caveats:',
    '  - Rates in different genres are not comparable: hedges and similar markers can be '
    'several times more frequent in a writer\'s narration than in the same writer\'s '
    'reported speech. Compare speech with speech and narration with narration.',
    '  - A marker can be ambiguous (a gloss in one place, an ordinary clause in another): '
    'read marker_hits.csv before trusting a rate.',
    '  - Small counts are flagged as such, and a confidence interval from few chunks is rough.',
    '  - The permutation p treats chunks as the unit and is approximate when a group has few '
    'chunks or the marker comes in bursts: read it as a screen. The interval of the '
    'difference (a Welch interval over the chunks) is rougher still.',
]


# ---------------------------------------------------------------------------
# Settings and validation
# ---------------------------------------------------------------------------

def settings(config):
    """The marker_rates section with defaults filled in."""
    entries = config_entries(config.get('marker_rates') or {})
    s = dict(DEFAULTS)
    s.update({k: v for k, v in entries.items() if k in DEFAULTS})
    for key in ('chunk_words', 'bootstrap', 'permutations', 'seed', 'min_count_warning'):
        s[key] = int(s[key])
    if s['groups'] is None:
        s['groups'] = {cid: [cid] for cid in config_entries(config.get('corpora'))}
    else:
        s['groups'] = config_entries(s['groups'])
    s['comparisons'] = [tuple(p) for p in s['comparisons'] or []]
    s['markers'] = {k: config_entries(v)
                    for k, v in config_entries(entries.get('markers') or {}).items()}
    return s


def check_config(config, check_paths, problems, warnings):
    """
    Append every problem with config['marker_rates'] to `problems`
    (unknown keys to `warnings`); return the corpus ids it reads.
    """
    if 'marker_rates' not in config:
        problems.append('config has no "marker_rates" section, which this script needs')
        return []
    section = config['marker_rates']
    if not isinstance(section, dict):
        return []   # reported by validate_config's section-type check
    corpora = _dict_entries(config.get('corpora'))
    entries = config_entries(section)
    where = 'marker_rates'

    for key in entries:
        if key not in KEYS:
            warnings.append(f'{where}["{key}"] is not a known setting and is ignored')

    markers = entries.get('markers')
    if markers is None:
        problems.append(f'{where}["markers"] is required '
                        '({marker_type: {language_code: [phrases]}})')
    else:
        check_markers(markers, f'{where}["markers"]',
                      {c.get('language') for c in corpora.values()
                       if isinstance(c.get('language'), str)}, problems, warnings)
        if isinstance(markers, dict) and not config_entries(markers):
            problems.append(f'{where}["markers"] must name at least one marker type')

    groups = entries.get('groups')
    groups_bad = False
    if groups is None:
        names = set(corpora)
        used = list(corpora)
        members = {c: [c] for c in corpora}
    elif not isinstance(groups, dict) or not config_entries(groups):
        problems.append(f'{where}["groups"] must be a non-empty object '
                        '{group_name: [corpus_id, ...]}')
        names, used, members = set(), [], {}
        groups_bad = True
    else:
        names, used, members = set(), [], {}
        for name, ids in config_entries(groups).items():
            key = f'{where}["groups"]["{name}"]'
            names.add(name)
            if not _check_list(ids, key, problems):
                continue
            members[name] = [c for c in ids if isinstance(c, str) and c in corpora]
            if not ids:
                problems.append(f'{key} must list at least one corpus id')
                continue
            unknown = [c for c in ids if c not in corpora]
            for c in unknown:
                problems.append(f'{key} refers to unknown corpus "{c}"')
            if len(set(ids)) < len(ids):
                problems.append(f'{key} lists a corpus more than once')
            known = [c for c in ids if c in corpora]
            langs = sorted({str(corpora[c].get('language')) for c in known})
            if len(langs) > 1:
                problems.append(f'{key} mixes languages ({", ".join(langs)}); a group\'s '
                                'corpora must share one language')
            used.extend(known)

    for key in ('chunk_words', 'bootstrap', 'permutations'):
        _check_whole(entries, key, 1, where, problems)
    _check_whole(entries, 'seed', 0, where, problems)
    _check_whole(entries, 'min_count_warning', 0, where, problems)

    comparisons = entries.get('comparisons')
    if comparisons is not None:
        if not isinstance(comparisons, list):
            problems.append(f'{where}["comparisons"] must be a list of [group_a, group_b] pairs')
        else:
            for n, pair in enumerate(comparisons):
                key = f'{where}["comparisons"][{n}]'
                if not (isinstance(pair, list) and len(pair) == 2
                        and all(isinstance(g, str) for g in pair)):
                    problems.append(f'{key} must be a pair [group_a, group_b] of group names, '
                                    f'got {pair!r}')
                    continue
                if not groups_bad:
                    # an invalid "groups" is already reported; every name would be unknown
                    for g in pair:
                        if g not in names:
                            problems.append(f'{key} refers to unknown group "{g}"')
                if pair[0] == pair[1]:
                    problems.append(f'{key} compares group "{pair[0]}" with itself')
                    continue
                _check_overlap(key, members.get(pair[0], []), members.get(pair[1], []),
                               corpora, problems, warnings)
    return used


def _check_overlap(key, ids_a, ids_b, corpora, problems, warnings):
    """Compared groups must not share a corpus, nor (as a warning) a file."""
    for c in sorted(set(ids_a) & set(ids_b)):
        problems.append(f'{key} compares groups that share corpus "{c}"; compared groups '
                        'must not overlap')

    def source(c):
        path = corpora[c].get('path')
        return (corpora[c].get('type'), os.path.normpath(path)) if isinstance(path, str) else None

    for ca in ids_a:
        for cb in ids_b:
            if ca != cb and source(ca) is not None and source(ca) == source(cb):
                warnings.append(f'{key}: corpora "{ca}" and "{cb}" read the same '
                                f'{source(ca)[0] or "path"} "{corpora[ca]["path"]}", so the '
                                'text is compared with itself')


# ---------------------------------------------------------------------------
# Counting (pure)
# ---------------------------------------------------------------------------

def word_starts(text):
    """
    Start offsets of the words of `text` (already normalized by
    markers.normalize_text): every run of letters and in-word marks is one
    word, whatever its length.
    """
    return [run.start() for run in _WORD_RUN.finditer(text)]


def count_text(patterns, text):
    """
    (normalized text, number of words, [(marker_type, start, end,
    word_index)]) for one text; word_index is the index of the word that
    contains the match start, or of the last word before it (0 if none),
    which places it in a chunk. Overlapping hits
    of one marker type count once (find_markers(dedupe=True)).
    """
    norm, hits = find_markers(patterns, text, dedupe=True)
    starts = word_starts(norm)
    return norm, len(starts), [(m, a, b, max(0, bisect_right(starts, a) - 1))
                               for m, a, b in hits]


def chunk_counts(word_total, hit_words, markers, chunk_words):
    """
    (words per chunk, {marker: counts per chunk}) for a stream of
    `word_total` words cut into chunks of `chunk_words`, where `hit_words`
    is [(marker, word_index), ...]. A final chunk of fewer than
    chunk_words / 2 words that is not the only chunk is merged into the
    one before, so chunks hold 0.5 to 1.5 times chunk_words.
    """
    n = max(1, -(-word_total // chunk_words))
    if n > 1 and word_total - chunk_words * (n - 1) < chunk_words / 2:
        n -= 1
    words = np.full(n, chunk_words, dtype=float)
    words[-1] = word_total - chunk_words * (n - 1)
    counts = {m: np.zeros(n) for m in markers}
    for m, w in hit_words:
        counts[m][min(w // chunk_words, n - 1)] += 1
    return words, counts


def per10k(count, words):
    return count / words * 10000 if words else 0.0


def poisson_ci(count, words, level=0.95):
    """
    Exact two-sided (Garwood) Poisson interval of the rate per 10k for
    `count` matches in `words` words; the lower bound is 0 for a count of 0.
    """
    tail = (1 - level) / 2
    lo = chi2.ppf(tail, 2 * count) / 2 if count else 0.0
    hi = chi2.ppf(1 - tail, 2 * count + 2) / 2
    return float(lo) / words * 10000, float(hi) / words * 10000


def bootstrap_ci(counts, words, iterations, seed, level=0.95):
    """
    Percentile interval of the rate per 10k over `iterations` resamplings
    of the chunks with replacement (counts and words are per chunk).
    """
    counts, words = np.asarray(counts, float), np.asarray(words, float)
    n = len(words)
    rng = np.random.default_rng(seed)
    rates = np.empty(iterations)
    for i in range(iterations):
        w = np.bincount(rng.integers(0, n, n), minlength=n)
        rates[i] = per10k(w @ counts, w @ words)
    tail = (1 - level) / 2 * 100
    return float(np.percentile(rates, tail)), float(np.percentile(rates, 100 - tail))


def _rate_and_variance(counts, words):
    """Rate r = sum(c) / sum(w) and its variance n/(n-1) * sum((c - r w)^2) / sum(w)^2."""
    n, total_w = len(counts), words.sum()
    r = counts.sum() / total_w
    return r, n / (n - 1) * float(((counts - r * words) ** 2).sum()) / total_w ** 2


def studentized_difference(counts_a, words_a, counts_b, words_b):
    """
    (r_a - r_b) / sqrt(v_a + v_b), each rate's variance estimated from its
    chunks (see _rate_and_variance; each group needs 2 or more chunks).
    With zero variance: 0 for equal rates, else infinite with the sign of
    the difference.
    """
    ra, va = _rate_and_variance(np.asarray(counts_a, float), np.asarray(words_a, float))
    rb, vb = _rate_and_variance(np.asarray(counts_b, float), np.asarray(words_b, float))
    v = va + vb
    if v <= 0:
        return 0.0 if math.isclose(ra, rb, rel_tol=1e-12) else math.copysign(math.inf, ra - rb)
    return (ra - rb) / math.sqrt(v)


def permutation_p(counts_a, words_a, counts_b, words_b, permutations, seed):
    """
    Two-sided permutation p for the studentized difference of the two
    rates (studentized_difference): the chunks of both groups pooled and
    relabelled at random, each group keeping its number of chunks;
    p = (1 + #|t| >= |t observed|) / (1 + N). None when either group has
    fewer than 2 chunks.
    """
    if len(counts_a) < 2 or len(counts_b) < 2:
        return None
    # |t| is symmetric in the groups; a canonical order makes p symmetric too
    key = [(len(c), list(map(float, c)), list(map(float, w)))
           for c, w in ((counts_a, words_a), (counts_b, words_b))]
    if key[1] < key[0]:
        counts_a, words_a, counts_b, words_b = counts_b, words_b, counts_a, words_a
    counts = np.concatenate([counts_a, counts_b]).astype(float)
    words = np.concatenate([words_a, words_b]).astype(float)
    n_a = len(counts_a)

    def stat(order):
        a, b = order[:n_a], order[n_a:]
        return abs(studentized_difference(counts[a], words[a], counts[b], words[b]))

    observed = stat(np.arange(len(counts)))
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(permutations):
        # a tolerance, so ties in floating point count as ties
        hits += stat(rng.permutation(len(counts))) >= observed - 1e-9
    return (1 + hits) / (1 + permutations)


def studentized_ci(counts_a, words_a, counts_b, words_b, level=0.95):
    """
    Welch interval of the difference of the rates per 10k (a - b):
    r_a - r_b +/- t * sqrt(v_a + v_b), with the variances of
    _rate_and_variance (the standard error of studentized_difference) and
    t on Welch-Satterthwaite degrees of freedom, so it widens as the chunks
    get fewer. None when either group has
    fewer than 2 chunks or a variance of 0 (every chunk at its group's
    rate, e.g. no matches): the interval would take that group's rate as
    known exactly and come out far too narrow.
    """
    if len(counts_a) < 2 or len(counts_b) < 2:
        return None
    ra, va = _rate_and_variance(np.asarray(counts_a, float), np.asarray(words_a, float))
    rb, vb = _rate_and_variance(np.asarray(counts_b, float), np.asarray(words_b, float))
    if va <= 0 or vb <= 0:
        return None
    v = va + vb
    df = v ** 2 / (va ** 2 / (len(counts_a) - 1) + vb ** 2 / (len(counts_b) - 1))
    half = float(t_dist.ppf(1 - (1 - level) / 2, df)) * math.sqrt(v)
    return (ra - rb - half) * 10000, (ra - rb + half) * 10000


def holm(ps):
    """Holm-adjusted p values, in the input order; None entries stay None."""
    order = sorted((p, i) for i, p in enumerate(ps) if p is not None)
    out, running = [None] * len(ps), 0.0
    for rank, (p, i) in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p))
        out[i] = running
    return out


def _seed(seed, use, *names):
    """A seed from the run seed, a constant per use and the names involved."""
    return [seed, use] + [zlib.crc32(n.encode('utf-8')) for n in names]


# ---------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------

def _texts(config, corpus_id):
    """[(item label, text)] of a corpus as the corpus reader loads it."""
    loaded = load_source_corpus(config, corpus_id)
    if isinstance(loaded, str):
        return [('', loaded)]
    if not config['corpora'][corpus_id].get('groups'):
        return [(x['item_num'], x['text']) for x in loaded]
    return [(f'{x["group"]}/{x["item_num"]}', x['text']) for x in loaded]


def _context(text, a, b):
    def flat(s):
        return ' '.join(s.split())
    return (flat(text[max(0, a - CONTEXT_CHARS):a]), flat(text[a:b]),
            flat(text[b:b + CONTEXT_CHARS]))


def measure_group(config, corpora, group, ids, markers, s):
    """
    {'language', 'words', 'chunks', 'mean_word_chars', 'script_share', 'script_short',
    'counted'
    {marker: bool}, 'chunk_words' array, 'chunk_counts' {marker: array},
    'hits' rows}.
    The group's texts are one word stream, in config order.
    """
    lang = corpora[ids[0]].get('language')
    patterns = compile_markers(markers, lang)
    total, letters, unspaced, runs_n, short_n, hit_words, hit_rows = 0, 0, 0, 0, 0, [], []
    for cid in ids:
        for item, text in _texts(config, cid):
            norm, n_words, hits = count_text(patterns, text)
            runs = ''.join(_WORD_RUN.findall(norm))
            letters += len(runs)
            for token in re.sub(r'[\n\r\v\f\x85\u2028\u2029]+', '', norm).split():
                found = _UNSPACED_SCRIPT.findall(''.join(_WORD_RUN.findall(token)))
                unspaced += len(found)
                runs_n += bool(found)
                base = sum(unicodedata.category(c)[0] != 'M' for c in found)
                short_n += bool(found) and base <= SHORT_RUN_CHARS
            for m, a, b, w in hits:
                left, match, right = _context(norm, a, b)
                hit_rows.append([group, cid, item, m, lang, (total + w) // s['chunk_words'] + 1,
                                 match, left, right])
                hit_words.append((m, total + w))
            total += n_words
    words, counts = chunk_counts(total, hit_words, markers, s['chunk_words'])
    n_chunks = len(words)
    for row in hit_rows:
        row[5] = min(row[5], n_chunks)
    return {'language': lang, 'words': total, 'chunks': n_chunks if total else 0,
            'mean_word_chars': letters / total if total else 0.0,
            'script_share': unspaced / letters if letters else 0.0,
            'script_short': short_n / runs_n if runs_n else 1.0,
            'counted': {m: bool(patterns[m]) for m in markers},
            'chunk_words': words, 'chunk_counts': counts, 'hits': hit_rows}


RATES_HEADER = ['group', 'marker', 'language', 'counted', 'count', 'words', 'chunks',
                'per10k', 'ci_low', 'ci_high', 'small']
COMPARISONS_HEADER = ['group_a', 'group_b', 'marker', 'language_a', 'language_b', 'count_a',
                      'words_a', 'per10k_a', 'count_b', 'words_b', 'per10k_b', 'rate_ratio',
                      'difference_per10k', 'difference_ci_low', 'difference_ci_high',
                      'permutation_p', 'permutation_p_holm', 'chunks_a', 'chunks_b', 'small']
HITS_HEADER = ['group', 'corpus', 'item', 'marker', 'language', 'chunk', 'match',
               'left_context', 'right_context']


def _fmt(x):
    return f'{x:,.1f}'


def analyze(config):
    results_dir, _, _ = ensure_output_dirs(config)
    s = settings(config)
    corpora = config_entries(config['corpora'])
    markers = s['markers']
    mcw = s['min_count_warning']

    groups = {}
    for group, ids in s['groups'].items():
        print(f'Counting markers in group {group} ({", ".join(ids)})...')
        groups[group] = measure_group(config, corpora, group, ids, markers, s)

    rate_rows, hit_rows, table, warns, small = [], [], [], [], []
    for group, g in groups.items():
        hit_rows.extend(g['hits'])
        if not g['words']:
            warns.append(f'  WARNING: {group} has no words, so its rates are blank')
        elif g['chunks'] < 2:
            warns.append(f'  WARNING: {group} has one chunk ({g["words"]:,} words), so it has '
                         'no confidence intervals, difference intervals or permutation p')
        elif g['chunks'] < FEW_CHUNKS:
            warns.append(f'  WARNING: {group} has {g["chunks"]} chunks (fewer than '
                         f'{FEW_CHUNKS}); with this few, the 95% interval covers the true '
                         'rate less often than 95% (roughly 75-85% for a bursty marker in '
                         '8-24 chunks)')
        note = ''
        if (g['script_share'] >= UNSEGMENTED_SCRIPT_SHARE
                and g['script_short'] < SHORT_RUN_SHARE):
            # line breaks do not end a run, so one word per line looks like one long run
            note = (' (such text with one word per line is correctly segmented and can '
                    'trigger this warning by mistake)')
            why = (f'{g["script_share"]:.0%} of its letters are in a script written without '
                   f'spaces, and only {g["script_short"]:.0%} of their runs between spaces '
                   f'have {SHORT_RUN_CHARS} letters or fewer')
        elif (g['words'] >= UNSEGMENTED_MIN_WORDS
                and g['mean_word_chars'] > UNSEGMENTED_CHARS):
            why = f'mean word {g["mean_word_chars"]:.0f} characters'
        else:
            why = None
        if why:
            warns.append(f'  WARNING: {group} looks unsegmented ({why}): words are separated by '
                         'spaces and punctuation, so its word count and rates are not '
                         'meaningful and phrases may not match; supply text with spaces '
                         'between words' + note)
        table.append(f'{group} ({g["language"]}): {g["words"]:,} words in {g["chunks"]} '
                     f'chunk(s) of about {s["chunk_words"]} words')
        for m in markers:
            if not g['counted'][m]:
                rate_rows.append([group, m, g['language'], 'no', '', g['words'], g['chunks'],
                                  '', '', '', ''])
                table.append(f'  {m}: {NOT_COUNTED} (no "{g["language"]}" forms)')
                continue
            count = int(g['chunk_counts'][m].sum())
            is_small = count < mcw
            if not g['words']:
                rate_rows.append([group, m, g['language'], 'yes', count, 0, 0, '', '', '',
                                  'yes' if is_small else 'no'])
                table.append(f'  {m}: no words, no rate')
                continue
            rate = per10k(count, g['words'])
            if g['chunks'] < 2:
                lo = hi = None
                ci_text = '(one chunk: no interval)'
            elif count == 0 or is_small:
                lo, hi = poisson_ci(count, g['words'])
                ci_text = ('(none found; ' if count == 0 else '(') + \
                    f'95% CI {_fmt(lo)}-{_fmt(hi)}, exact Poisson)'
            else:
                lo, hi = bootstrap_ci(g['chunk_counts'][m], g['chunk_words'], s['bootstrap'],
                                      _seed(s['seed'], 0, group, m))
                ci_text = f'(95% CI {_fmt(lo)}-{_fmt(hi)})'
            rate_rows.append([group, m, g['language'], 'yes', count, g['words'], g['chunks'],
                              _round(rate), _round(lo), _round(hi), 'yes' if is_small else 'no'])
            table.append(f'  {m}: {count} in {g["words"]:,} words, {_fmt(rate)} per 10k '
                         + ci_text + (' [small count]' if is_small else ''))
            if is_small:
                small.append(f'  WARNING: {group}, {m}: '
                             + (f'only {count} match(es)' if count else 'no matches')
                             + f' (fewer than {mcw}); the rate is an illustration, not a '
                             'measurement')

    comp_rows, comp_lines, p_values, blank_dci = [], [], [], False
    for a, b in s['comparisons']:
        ga, gb = groups[a], groups[b]
        comp_lines.append(f'{a} vs {b}:')
        for m in markers:
            if not (ga['counted'][m] and gb['counted'][m]):
                comp_rows.append([a, b, m, ga['language'], gb['language']] + [''] * 12
                                 + [ga['chunks'], gb['chunks'], ''])
                which = ' and '.join(g for g, x in ((a, ga), (b, gb)) if not x['counted'][m])
                comp_lines.append(f'  {m}: {NOT_COUNTED} in {which}')
                continue
            ca, cb = int(ga['chunk_counts'][m].sum()), int(gb['chunk_counts'][m].sum())
            is_small = 'yes' if min(ca, cb) < mcw else 'no'
            if not (ga['words'] and gb['words']):
                comp_rows.append([a, b, m, ga['language'], gb['language'], ca, ga['words'], '',
                                  cb, gb['words']] + [''] * 7
                                 + [ga['chunks'], gb['chunks'], is_small])
                which = ' and '.join(g for g, x in ((a, ga), (b, gb)) if not x['words'])
                comp_lines.append(f'  {m}: no rate in {which} (no words)')
                continue
            ra, rb = per10k(ca, ga['words']), per10k(cb, gb['words'])
            ratio = ra / rb if rb else None
            args = (ga['chunk_counts'][m], ga['chunk_words'],
                    gb['chunk_counts'][m], gb['chunk_words'])
            p = permutation_p(*args, s['permutations'], _seed(s['seed'], 1, a, b, m))
            dci = studentized_ci(*args)
            blank_dci = blank_dci or (dci is None and p is not None)
            comp_rows.append([a, b, m, ga['language'], gb['language'], ca, ga['words'],
                              _round(ra), cb, gb['words'], _round(rb), _round(ratio),
                              _round(ra - rb), _round(dci and dci[0]), _round(dci and dci[1]),
                              _round(p), len(p_values), ga['chunks'], gb['chunks'], is_small])
            p_values.append(p)
            comp_lines.append(
                f'  {m}: {_fmt(ra)} vs {_fmt(rb)} per 10k ({ca} vs {cb} matches), '
                + (f'ratio {ratio:.2f}, ' if ratio is not None else 'ratio undefined, ')
                + f'difference {_fmt(ra - rb)} per 10k'
                + (f' (95% CI {_fmt(dci[0])} to {_fmt(dci[1])})' if dci else '')
                + (f', permutation p {p:.4f}' if p is not None
                   else ', too few chunks for a permutation p')
                + (' [small count]' if is_small == 'yes' else ''))
            if ga['language'] != gb['language']:
                comp_lines.append(f'    (different languages, {ga["language"]} and '
                                  f'{gb["language"]}: each counted with its own forms)')
    # the Holm column holds an index into p_values until the adjustment is known
    adjusted = holm(p_values)
    for row in comp_rows:
        if isinstance(row[16], int):
            row[16] = _round(adjusted[row[16]])
    n_p = sum(p is not None for p in p_values)

    hit_rows.sort(key=lambda r: (list(groups).index(r[0]), r[5]))
    for name, header, rows in (('marker_rates', RATES_HEADER, rate_rows),
                               ('marker_comparisons', COMPARISONS_HEADER, comp_rows),
                               ('marker_hits', HITS_HEADER, hit_rows)):
        _write_csv(os.path.join(results_dir, f'{name}.csv'), header, rows)

    lines = [f'Marker rates: {len(groups)} group(s), {len(markers)} marker type(s); '
             f'rates per 10,000 words; 95% CI from {s["bootstrap"]} bootstrap resamplings of '
             f'{s["chunk_words"]}-word chunks (exact Poisson for a count of 0 or below {mcw}); '
             'approximate permutation p of the studentized rate difference '
             f'(the difference over its standard error from the chunks) from '
             f'{s["permutations"]} relabellings (seed {s["seed"]}).']
    if warns:
        lines += ['', 'Warnings:'] + warns
    if small:
        lines += ['', 'Small counts:'] + small
    lines += ['', 'Rates:'] + ['  ' + x for x in table]
    if comp_lines:
        lines += ['', 'Comparisons:',
                  (f'  {n_p} permutation p value(s) computed; with this many, some fall '
                   'below 0.05 by chance; permutation_p_holm in marker_comparisons.csv '
                   'corrects for it.'
                   + (f' No Holm-adjusted p can be below '
                      f'{min(1, n_p / (s["permutations"] + 1)):.4f} '
                      f'({n_p} / ({s["permutations"]} + 1)).' if n_p else ''))
                  if n_p else '  No permutation p value computed.']
        if blank_dci:
            lines.append('  The interval of the difference is blank where either side does '
                         'not vary from chunk to chunk (for example, has no matches): it '
                         "would take that side's rate as known exactly.")
        lines += ['  ' + x for x in comp_lines]
    lines += ['', f'Every match, with context, is in marker_hits.csv ({len(hit_rows)} rows).',
              ''] + CAVEATS
    path = os.path.join(results_dir, 'marker_rates_summary.txt')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'  Saved {path}')
    print('\n' + '\n'.join(lines))


REQUIRES = ('marker_rates',)


def main():
    run_cli(analyze, require=REQUIRES)


if __name__ == '__main__':
    main()
