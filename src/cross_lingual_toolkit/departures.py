"""
Translator departures with a closeness gate: what does a translation (or
retelling) add, drop or change relative to its source, and does that beat
what any translation of the source would show?

For every configured pair (translation, source, null, optional literal
control) the gate compares the translation with its source and with an
unrelated null text in the source's language, sentence by sentence, with
multilingual sentence embeddings. No fixed similarity threshold is used:
every decision is relative to the pair's own null.

  * sentence mode: the median best match of the translation in the source
    is above the `null_quantile` quantile of its best matches in the null
    (or, with `sentence_share_min`, enough of its best matches are). A
    null longer than the source is subsampled to the source's length; a
    shorter one is warned about (the threshold is then lenient). The texts
    are aligned sentence by sentence, stray sentences merged into 1:2 or
    2:1 units are split out, and every unit is typed (kept, rewrite,
    addition, omission) by meaning only; optional markers (hedges,
    glosses, ...) are counted on both sides of each unit.
  * episode mode: not close sentence by sentence, but a monotonic path
    through the similarity matrix beats shuffled source order (order z at
    least `order_z_min`, while the null's stays below it). The source is
    cut into episodes and each is mapped to a translation span; the rest
    of the translation is in unmapped stretches.
  * none: no claim.

Every comparison also reports the share of best matches above the null
threshold and order_d, the order test's gain per translation sentence,
which unlike z does not grow with text length.

A literal control (a deliberately literal rendering of the source into
the translation's language, an ordinary corpus) is, in sentence mode, the
floor for markers: only what the translation adds beyond it is
attributable to the translator. Rewrites are units below the rewrite
floor: by default (rewrite_floor "null") the null_quantile quantile of
the translation's units aligned against a stretch of the null as long
as the source, i.e. no closer than the aligner finds in unrelated text;
with "literal" a quantile of the literal control's units.

Sentences are split exactly as in parallel_passages; sentence embeddings
are cached as embeddings/departures_<corpus_id>_sentences.npy.

Outputs:
  results/departures_gate.csv       – gate numbers per pair and comparison
  results/departures_units.csv      – aligned units (sentence-mode pairs)
  results/departures_episodes.csv   – episodes (episode-mode pairs)
  results/departures_markers.csv    – marker counts (if markers are set)
  (all four CSVs are written on every run, header-only when empty)
  results/departures_summary.txt    – mode and why, counts, caveats
  visualizations/departures_<pair>.png
"""

import os
import re
import unicodedata

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .corpus import (WORD_MARKS, _check_list, _dict_entries, config_entries,
                     ensure_output_dirs, keep_short_tokens, load_source_corpus, run_cli,
                     tokenize)
from .embed import embed_chunks, get_model
from .parallel_passages import (DEFAULT_EMBEDDING_MODEL, SENTENCE_KEYS, _check_whole,
                                _encode, _number, _round, _write_csv, align,
                                check_sentence_settings, corpus_sentences, normalize_rows,
                                sentence_settings)

DEFAULTS = {
    'null_quantile': 0.95,
    'null_subsamples': 20,
    'sentence_share_min': None,
    'order_permutations': 200,
    'order_z_min': 3.0,
    'seed': 0,
    'skip_penalty': 0.35,
    'rewrite_floor': 'null',
    'rewrite_quantile': 0.05,
    'episode_sentences': 10,
    'min_unmapped_sentences': 3,
    'markers': {},
}
# order tests on a longer null are averaged over at most this many of its
# null_subsamples column subsets (each costs order_permutations path scores)
ORDER_DRAWS = 5
KEYS = ('pairs',) + SENTENCE_KEYS + tuple(DEFAULTS)
PAIR_KEYS = ('translation', 'source', 'null', 'literal')

UNIT_TYPES = ('kept', 'rewrite', 'addition', 'omission')
REWRITE_FLOORS = ('null', 'literal')
REGEX_PREFIX = 're:'
SOFT_HYPHEN = '\u00ad'

CAVEATS = [
    'Caveats:',
    '  - Unit types describe meaning only: sentence embeddings (e.g. LaBSE) measure shared '
    'meaning, not wording, so a "kept" unit can be freely reworded, and a "rewrite" is a '
    'candidate change of meaning. Changes of wording show only in the marker counts.',
    '  - No fixed similarity threshold transfers between pairs: every decision above is '
    'relative to the pair\'s own null.',
    '  - The null must be unrelated content in the source\'s language (ideally the same '
    'author or genre), not another translation of the same source.',
    '  - Small counts are illustrations, not measurements.',
]


# ---------------------------------------------------------------------------
# Settings and validation
# ---------------------------------------------------------------------------

def settings(config):
    """The departures section with defaults filled in (numbers coerced)."""
    entries = config_entries(config.get('departures') or {})
    s = dict(DEFAULTS)
    s.update({k: v for k, v in entries.items() if k in DEFAULTS})
    s.update(sentence_settings(entries))
    for key in ('order_permutations', 'seed', 'episode_sentences', 'null_subsamples',
                'min_unmapped_sentences'):
        s[key] = int(s[key])
    if s['sentence_share_min'] is not None:
        s['sentence_share_min'] = float(s['sentence_share_min'])
    for key in ('null_quantile', 'order_z_min', 'skip_penalty', 'rewrite_quantile'):
        s[key] = float(s[key])
    s['markers'] = {k: config_entries(v) for k, v in config_entries(s['markers'] or {}).items()}
    return s


def pair_null(pair):
    """A pair's null corpus ids as a list (a single id or a list of ids)."""
    null = pair.get('null')
    return [null] if isinstance(null, str) else list(null or [])


def pair_label(pair):
    return f'{pair["translation"]}_vs_{pair["source"]}'


def _check_pair(n, pair, corpora, problems, warnings):
    """Problems with pairs[n]; returns the corpus ids it names that exist."""
    where = f'departures["pairs"][{n}]'
    if not isinstance(pair, dict):
        problems.append(f'{where} must be an object {{translation, source, null, literal}}')
        return []
    entries = config_entries(pair)
    for key in entries:
        if key not in PAIR_KEYS:
            warnings.append(f'{where}["{key}"] is not a known key and is ignored')
    ids = []
    for key in PAIR_KEYS:
        value = entries.get(key)
        if value is None:
            if key != 'literal':
                problems.append(f'{where}["{key}"] is required')
            continue
        if key == 'null' and isinstance(value, list):
            if not _check_list(value, f'{where}["null"]', problems):
                continue
            if not value:
                problems.append(f'{where}["null"] must not be empty')
            values = value
        elif isinstance(value, str) and value:
            values = [value]
        else:
            kind = 'a corpus id or a list of corpus ids' if key == 'null' else 'a corpus id'
            problems.append(f'{where}["{key}"] must be {kind}, got {value!r}')
            continue
        for corpus_id in values:
            if corpus_id not in corpora:
                problems.append(f'{where}["{key}"] refers to unknown corpus "{corpus_id}"')
            elif corpus_id in ids:
                problems.append(f'{where} names corpus "{corpus_id}" more than once')
            else:
                ids.append(corpus_id)

    def language(corpus_id):
        lang = corpora.get(corpus_id, {}).get('language') if isinstance(corpus_id, str) else None
        return lang if isinstance(lang, str) else None

    source_lang = language(entries.get('source'))
    translation_lang = language(entries.get('translation'))
    if source_lang and isinstance(entries.get('null'), (str, list)):
        for corpus_id in pair_null(entries):
            lang = language(corpus_id)
            if lang and lang != source_lang:
                warnings.append(f'{where}["null"] "{corpus_id}" is in "{lang}", not the '
                                f'source\'s language "{source_lang}"; the null should be '
                                'unrelated text in the source\'s language')
    lang = language(entries.get('literal'))
    if lang and translation_lang and lang != translation_lang:
        warnings.append(f'{where}["literal"] "{entries["literal"]}" is in "{lang}", not the '
                        f'translation\'s language "{translation_lang}"')
    return ids


def check_config(config, check_paths, problems, warnings):
    """
    Append every problem with config['departures'] to `problems` (unknown
    keys and language mismatches to `warnings`); return the corpus ids it
    reads, so their paths get checked too.
    """
    if 'departures' not in config:
        problems.append('config has no "departures" section, which this script needs')
        return []
    section = config['departures']
    if not isinstance(section, dict):
        return []   # reported by validate_config's section-type check
    corpora = _dict_entries(config.get('corpora'))
    entries = config_entries(section)
    where = 'departures'
    used = []

    for key in entries:
        if key not in KEYS:
            warnings.append(f'{where}["{key}"] is not a known setting and is ignored')

    pairs = entries.get('pairs')
    if pairs is None:
        problems.append(f'{where}["pairs"] is required (a list of '
                        '{translation, source, null, literal} objects)')
        pairs = []
    elif not isinstance(pairs, list) or not pairs:
        problems.append(f'{where}["pairs"] must be a non-empty list of objects')
        pairs = []
    labels = {}
    for n, pair in enumerate(pairs):
        used.extend(_check_pair(n, pair, corpora, problems, warnings))
        if isinstance(pair, dict) and isinstance(pair.get('translation'), str) \
                and isinstance(pair.get('source'), str):
            label = pair_label(pair)
            if label in labels:
                problems.append(f'{where}["pairs"][{n}] repeats the translation and source of '
                                f'pairs[{labels[label]}]; pool the nulls in one pair instead')
            labels.setdefault(label, n)

    check_sentence_settings(entries, where, problems, warnings)
    for key in ('null_quantile', 'rewrite_quantile', 'sentence_share_min'):
        if key in entries and not (key == 'sentence_share_min' and entries[key] is None):
            value = entries[key]
            if not (_number(value) and 0 < value < 1):
                problems.append(f'{where}["{key}"] must be a number strictly between 0 and 1, '
                                f'got {value!r}')
    if 'rewrite_floor' in entries and entries['rewrite_floor'] not in REWRITE_FLOORS:
        problems.append(f'{where}["rewrite_floor"] must be "null" or "literal", '
                        f'got {entries["rewrite_floor"]!r}')
    _check_whole(entries, 'order_permutations', 2, where, problems)
    _check_whole(entries, 'seed', 0, where, problems)
    _check_whole(entries, 'episode_sentences', 1, where, problems)
    _check_whole(entries, 'null_subsamples', 1, where, problems)
    _check_whole(entries, 'min_unmapped_sentences', 1, where, problems)
    if 'order_z_min' in entries:
        value = entries['order_z_min']
        if not (_number(value) and value > 0):
            problems.append(f'{where}["order_z_min"] must be a positive number, got {value!r}')
    if 'skip_penalty' in entries:
        value = entries['skip_penalty']
        if not (_number(value) and value >= 0):
            problems.append(f'{where}["skip_penalty"] must be a non-negative number, '
                            f'got {value!r}')

    markers = entries.get('markers')
    if markers is not None:
        if not isinstance(markers, dict):
            problems.append(f'{where}["markers"] must be an object '
                            '{marker_type: {language_code: [phrases]}}')
        else:
            declared = {c.get('language') for c in corpora.values()}
            for marker, by_lang in config_entries(markers).items():
                key = f'{where}["markers"]["{marker}"]'
                if not isinstance(by_lang, dict):
                    problems.append(f'{key} must be an object {{language_code: [phrases]}}')
                    continue
                for lang, phrases in config_entries(by_lang).items():
                    if (_check_list(phrases, f'{key}["{lang}"]', problems) is False
                            and not isinstance(phrases, list)):
                        continue
                    # the strings of a list with bad items are still checked
                    for entry in phrases:
                        if not isinstance(entry, str):
                            continue
                        entry = unicodedata.normalize('NFC', entry).strip()
                        if not entry.startswith(REGEX_PREFIX):
                            if entry[:len(REGEX_PREFIX)].lower() == REGEX_PREFIX:
                                warnings.append(f'{key}["{lang}"]: {entry!r} is matched as a '
                                                f'plain phrase; the regex prefix is lowercase '
                                                f'"{REGEX_PREFIX}"')
                            continue
                        pattern = entry[len(REGEX_PREFIX):]
                        try:
                            if not pattern:
                                raise re.error('empty pattern')
                            compiled = re.compile(pattern, re.IGNORECASE | re.MULTILINE)
                        except re.error as e:
                            problems.append(f'{key}["{lang}"]: {entry!r} is not a valid '
                                            f'regular expression ({e})')
                            continue
                        if compiled.match(''):
                            problems.append(f'{key}["{lang}"]: {entry!r} matches the empty '
                                            'string, so it would count matches of nothing')
                    if lang not in declared:
                        warnings.append(f'{key}["{lang}"]: no corpus is in language "{lang}"')
    return used


# ---------------------------------------------------------------------------
# The gate (pure)
# ---------------------------------------------------------------------------

def path_score(P):
    """
    Score of the best monotonic path through `P` (rows x columns, or a
    stack of such matrices, shape (m, rows, columns)): the largest sum of
    cells with strictly increasing row and column indices, so each row and
    each column is used at most once. Vectorised per row, like an
    order-preserving weighted LCS.
    """
    P = np.asarray(P, dtype=float)
    stack = P if P.ndim == 3 else P[None]
    m, n, k = stack.shape
    D = np.zeros((m, k + 1))
    for i in range(n):
        row = np.maximum(D[:, 1:], D[:, :-1] + stack[:, i])
        D[:, 1:] = np.maximum.accumulate(row, axis=1)
    out = D[:, k]
    return out if P.ndim == 3 else float(out[0])


def path_cells(P):
    """
    The cells (row, column) of the best monotonic path through `P` (the
    path whose score path_score() returns), in order, by backtracing the
    same recurrence.
    """
    P = np.asarray(P, dtype=float)
    n, k = P.shape
    D = np.zeros((n + 1, k + 1))
    for i in range(1, n + 1):
        D[i, 1:] = np.maximum.accumulate(np.maximum(D[i - 1, 1:], D[i - 1, :-1] + P[i - 1]))
    cells, i, j = [], n, k
    while i > 0 and j > 0:
        if D[i, j] == D[i - 1, j]:
            i -= 1
        elif D[i, j] == D[i, j - 1]:
            j -= 1
        else:
            cells.append((i - 1, j - 1))
            i, j = i - 1, j - 1
    return cells[::-1]


def centred(S):
    """`S` minus its median, clipped at 0: the matrix the order test scores."""
    S = np.asarray(S, dtype=float)
    return np.clip(S - np.median(S), 0, None)


def order_test(S, permutations, seed):
    """
    Does the best monotonic path through the similarity matrix `S` (rows:
    translation sentences, columns: source or null sentences) beat the same
    matrix with its columns shuffled? Returns observed, null_mean, null_sd,
    z and p (empirical, (k + 1) / (n + 1) with k shuffles scoring at least
    the observed).
    """
    P = centred(S)
    observed = path_score(P)
    rng = np.random.default_rng(seed)
    perms = np.array([rng.permutation(P.shape[1]) for _ in range(permutations)])
    # shuffled matrices scored in batches, keeping memory to about 32 MB
    batch = max(1, 4_000_000 // max(1, P.size))
    null = np.concatenate([path_score(P[:, perms[b:b + batch]].transpose(1, 0, 2))
                           for b in range(0, permutations, batch)])
    mean, sd = float(null.mean()), float(null.std())
    if sd > 0:
        z = (observed - mean) / sd
    else:
        z = 0.0 if observed == mean else float('inf')
    p = (int((null >= observed).sum()) + 1) / (permutations + 1)
    return {'observed': observed, 'null_mean': mean, 'null_sd': sd, 'z': z, 'p': p}


def column_draws(n_columns, width, draws, seed):
    """
    Column subsets for a null with `n_columns` sentences compared with a
    source of `width`: [None] (all columns) when the null is no longer than
    the source, else `draws` seeded random subsets of `width` columns, each
    kept in text order.
    """
    if n_columns <= width:
        return [None]
    rng = np.random.default_rng(seed)
    return [np.sort(rng.choice(n_columns, width, replace=False)) for _ in range(draws)]


def _cols(S, cols):
    return S if cols is None else S[:, cols]


def null_threshold(S_null, width, s):
    """
    The `null_quantile` quantile of the rows' best matches in the null,
    computed on null column subsets the source's `width` (column_draws())
    and averaged, so a longer or pooled null does not raise it.
    """
    S_null = np.asarray(S_null, dtype=float)
    draws = column_draws(S_null.shape[1], width, s['null_subsamples'], s['seed'])
    return float(np.mean([np.quantile(_cols(S_null, c).max(axis=1), s['null_quantile'])
                          for c in draws]))


def compare(S, threshold, s, width=None):
    """
    Gate numbers for one comparison: `S` the similarity matrix, `threshold`
    the null threshold (null_threshold()). With `width` smaller than S's
    columns (S is a longer null), every number is the mean over column
    subsets of that width: null_subsamples of them for the best matches,
    at most ORDER_DRAWS for the order test. order_d is the order test's
    gain per translation sentence, (observed - null_mean) / rows.
    """
    S = np.asarray(S, dtype=float)
    width = S.shape[1] if width is None else width
    draws = column_draws(S.shape[1], width, s['null_subsamples'], s['seed'])
    bests = [_cols(S, c).max(axis=1) for c in draws]
    out = {'rows': S.shape[0], 'columns': S.shape[1],
           'median_best': float(np.mean([np.median(b) for b in bests])),
           'null_threshold': threshold,
           'share_above': float(np.mean([np.mean(b > threshold) for b in bests]))}
    tests = [order_test(_cols(S, c), s['order_permutations'], s['seed'])
             for c in draws[:ORDER_DRAWS]]
    for key in tests[0]:
        out[key] = float(np.mean([t[key] for t in tests]))
    out['order_d'] = (out['observed'] - out['null_mean']) / S.shape[0]
    return out


def choose_mode(source_cmp, null_cmp, null_quantile, z_min, share_min=None):
    """
    'sentence', 'episode' or 'none' for a (translation~source,
    translation~null) pair of compare() results, and the reason in words.
    Sentence mode needs the median best match above the null threshold, or
    with `share_min` set, a share of best matches above it of at least
    `share_min`.
    """
    med, thr = source_cmp['median_best'], source_cmp['null_threshold']
    share = source_cmp['share_above']
    z, null_z = source_cmp['z'], null_cmp['z']
    if share_min is None:
        close = med > thr
        why = (f'median best match {med:.3f} is {"" if close else "not "}above the null\'s '
               f'{null_quantile:g} quantile {thr:.3f}')
    else:
        close = share >= share_min
        why = (f'share of best matches above the null\'s {null_quantile:g} quantile '
               f'{thr:.3f} is {share:.3f}, {"at least" if close else "below"} '
               f'sentence_share_min {share_min:g}')
    if close:
        return 'sentence', why
    why += '; '
    if z >= z_min and null_z < z_min:
        return 'episode', why + (f'order z {z:.1f} >= {z_min:g} while the null\'s order z is '
                                 f'{null_z:.1f}')
    if z < z_min:
        return 'none', why + f'order z {z:.1f} is below {z_min:g}'
    return 'none', why + (f'order z {z:.1f} >= {z_min:g}, but the null\'s order z {null_z:.1f} '
                          'is too, so order says nothing about this source')


def gate(S_source, S_null, s, S_literal=None, S_literal_null=None):
    """
    The gate for one pair from similarity matrices (rows: translation or
    literal sentences; columns: source or pooled null sentences). A null
    longer than the source is subsampled to the source's length
    (null_threshold(), compare()). Returns a dict: comparisons {name:
    compare() result}, mode, reason, length_matched (the null has at
    least as many sentences as the source), and with a literal control
    literal_ok (the literal control is itself in sentence mode against
    its own null) and literal_reason.
    """
    comps = {}
    width = np.asarray(S_source).shape[1]
    thr = null_threshold(S_null, width, s)
    comps['translation~source'] = compare(S_source, thr, s)
    comps['translation~null'] = compare(S_null, thr, s, width)
    mode, reason = choose_mode(comps['translation~source'], comps['translation~null'],
                               s['null_quantile'], s['order_z_min'], s['sentence_share_min'])
    out = {'comparisons': comps, 'mode': mode, 'reason': reason,
           'length_matched': np.asarray(S_null).shape[1] >= width}
    if S_literal is not None:
        lit_thr = null_threshold(S_literal_null, width, s)
        comps['literal~source'] = compare(S_literal, lit_thr, s)
        comps['literal~null'] = compare(S_literal_null, lit_thr, s, width)
        lit_mode, lit_reason = choose_mode(comps['literal~source'], comps['literal~null'],
                                           s['null_quantile'], s['order_z_min'],
                                           s['sentence_share_min'])
        out['literal_ok'] = lit_mode == 'sentence'
        out['literal_reason'] = lit_reason
    return out


# ---------------------------------------------------------------------------
# Sentence mode (pure)
# ---------------------------------------------------------------------------

def type_units(units, floor):
    """
    Type each align() unit (s0, s1, t0, t1, similarity), source on the
    first range, translation on the second: 'addition' (translation with
    no source), 'omission' (source with no translation), 'rewrite'
    (similarity below `floor`), else 'kept'.
    """
    out = []
    for s0, s1, t0, t1, sim in units:
        if s1 == s0:
            out.append('addition')
        elif t1 == t0:
            out.append('omission')
        elif sim < floor:
            out.append('rewrite')
        else:
            out.append('kept')
    return out


def split_units(units, sim, floor):
    """
    Split added and omitted sentences out of align() units. The aligner
    nearly always prefers merging a stray sentence into a neighbouring 1:2
    or 2:1 group over skipping it, so for every two-sided unit with more
    than one sentence on a side, each sentence at either end of that side
    is scored on its own against the other side's group (`sim`, as for
    align()). If it is below `floor` alone and the unit without it is at or
    above `floor`, it becomes its own unit: a translation sentence an
    addition, a source sentence an omission; the rest keeps its recomputed
    similarity and is checked again. Units stay in text order and every
    sentence stays in exactly one unit. A short added clause inside a
    sentence is still invisible.
    """
    def split(unit):
        s0, s1, t0, t1, _ = unit
        best = None
        if s1 > s0 and t1 > t0:
            for side, lo, hi in (('t', t0, t1), ('s', s0, s1)):
                if hi - lo < 2:
                    continue
                for j, rest, first in ((lo, (lo + 1, hi), True), (hi - 1, (lo, hi - 1), False)):
                    if side == 't':
                        alone, rest_sim = sim((s0, s1), (j, j + 1)), sim((s0, s1), rest)
                    else:
                        alone, rest_sim = sim((j, j + 1), (t0, t1)), sim(rest, (t0, t1))
                    if alone < floor <= rest_sim and (best is None or alone < best[0]):
                        best = (alone, side, j, rest, rest_sim, first)
        if best is None:
            return [unit]
        _, side, j, (lo, hi), rest_sim, first = best
        if side == 't':
            edge = s0 if first else s1
            piece, rest = (edge, edge, j, j + 1, None), (s0, s1, lo, hi, rest_sim)
        else:
            edge = t0 if first else t1
            piece, rest = (j, j + 1, edge, edge, None), (lo, hi, t0, t1, rest_sim)
        return [piece] + split(rest) if first else split(rest) + [piece]

    return [v for u in units for v in split(u)]


def rewrite_floor(units, quantile):
    """The `quantile` quantile of the aligned (two-sided) units' similarities."""
    sims = [u[4] for u in units if u[4] is not None]
    return float(np.quantile(sims, quantile)) if sims else float('-inf')


def null_window(n_null, width, seed):
    """
    (start, stop) of a seeded contiguous window of `width` null sentences
    (the whole null when it is no longer), so the null stays text-like.
    """
    if n_null <= width:
        return 0, n_null
    start = int(np.random.default_rng(seed).integers(0, n_null - width + 1))
    return start, start + width


def group_embeddings(model, texts):
    """
    {(a, b): embedding of the joined sentences texts[a:b]} for every group
    of 1-3 sentences, in one batch: what group_similarity() embeds for one
    side, computed once so a side aligned more than once is encoded once.
    """
    keys = [(a, a + k) for k in (1, 2, 3) for a in range(len(texts) - k + 1)]
    emb = _encode(model, [' '.join(texts[a:b]) for a, b in keys]) if keys else []
    return {key: emb[n] for n, key in enumerate(keys)}


def group_sim(source_groups, target_groups):
    """sim(src_range, tgt_range) for align() from two group_embeddings()."""
    return lambda a, b: float(source_groups[a] @ target_groups[b])


def null_units(model, null_texts, translation_groups, width, s):
    """
    The translation (its group_embeddings()) aligned against a null window
    the source's `width` (null_window()), with the same align(), group
    similarity and skip_penalty as the translation~source alignment: the
    units the default rewrite floor is a quantile of. `null_texts` is every
    null corpus's sentences concatenated, so with several null corpora the
    window can straddle the join between two unrelated texts.
    """
    a, b = null_window(len(null_texts), width, s['seed'])
    window = null_texts[a:b]
    n_translation = sum(1 for key in translation_groups if key[1] - key[0] == 1)
    return align(len(window), n_translation,
                 group_sim(group_embeddings(model, window), translation_groups),
                 s['skip_penalty'])


def choose_floor(s, units, lit_units=None, nul_units=None):
    """
    (floor, description) for typing rewrites. With rewrite_floor "null"
    (the default) the null_quantile quantile of the two-sided units of the
    translation aligned against the null (`nul_units`, null_units()), so a
    rewrite is an aligned unit no closer to its source than the aligner
    finds in unrelated text. With "literal" the rewrite_quantile quantile
    of the literal control's aligned units (`lit_units`), or of the
    translation's own when there is none.
    """
    if s['rewrite_floor'] == 'null':
        floor = rewrite_floor(nul_units, s['null_quantile'])
        return floor, (f'Rewrite floor (null): the {s["null_quantile"]:g} quantile of the '
                       'similarities of the translation\'s units aligned against the null, '
                       f'{floor:.3f} (a rewrite is an aligned unit no closer to its source '
                       'than the aligner finds in unrelated text)')
    q = s['rewrite_quantile']
    if lit_units is not None:
        floor = rewrite_floor(lit_units, q)
        return floor, (f'Rewrite floor (literal): the {q:g} quantile of the literal control\'s '
                       f'aligned-unit similarities, {floor:.3f}')
    floor = rewrite_floor(units, q)
    return floor, (f'Rewrite floor (literal): the {q:g} quantile of the translation\'s own '
                   f'aligned-unit similarities, {floor:.3f} (no usable literal control, so a '
                   'fixed share of units is called rewrites by construction)')


def compile_markers(markers, language):
    """
    {marker_type: [compiled regexes]} for `language`. Plain phrases make
    one regex: any of them, case-insensitive, NFC, soft hyphens removed,
    on word boundaries (letters and in-word marks), whitespace inside a
    phrase matching any whitespace. Each "re:<pattern>" entry is its own
    regex, compiled case-insensitively and multiline (count_markers() puts
    each sentence on its own line, so ^ and $ are a sentence's start and
    end, and also the wrap points of a sentence longer than
    max_sentence_chars), with no boundaries added. The prefix is lowercase
    "re:" only. Marker types with no entries in `language` match nothing.
    """
    out = {}
    word = rf'[\w{WORD_MARKS}]'
    for marker, by_lang in markers.items():
        entries = [unicodedata.normalize('NFC', p).replace(SOFT_HYPHEN, '').strip()
                   for p in by_lang.get(language, [])]
        regexes = sorted({p[len(REGEX_PREFIX):] for p in entries
                          if p.startswith(REGEX_PREFIX) and len(p) > len(REGEX_PREFIX)})
        phrases = sorted({p for p in entries if p and not p.startswith(REGEX_PREFIX)},
                         key=len, reverse=True)
        out[marker] = [re.compile(r, re.IGNORECASE | re.MULTILINE) for r in regexes]
        if phrases:
            body = '|'.join(r'\s+'.join(re.escape(w) for w in p.split()) for p in phrases)
            out[marker].insert(0, re.compile(rf'(?<!{word})(?:{body})(?!{word})',
                                             re.IGNORECASE))
    return out


def count_markers(patterns, text):
    """
    {marker_type: number of non-overlapping, non-empty whole matches in
    `text` (a string, or a list of sentences, joined one per line; NFC,
    soft hyphens removed)}, summed over the type's regexes.
    """
    if not isinstance(text, str):
        text = '\n'.join(text)
    text = unicodedata.normalize('NFC', text).replace(SOFT_HYPHEN, '')
    # zero-length matches are skipped (validation rejects patterns that match
    # the empty string; this guards the ones that match it only in context)
    return {m: sum(sum(1 for x in p.finditer(text) if x.end() > x.start()) for p in ps)
            for m, ps in patterns.items()}


def unit_markers(unit_texts, side_patterns, source_patterns):
    """
    For (side_text, source_text) units: per marker type, the total on the
    side, the total in the source, the number of added markers (per unit,
    max(0, side - source), summed) and the number of units with one.
    """
    totals = {m: {'side': 0, 'source': 0, 'added': 0, 'units_with_added': 0}
              for m in side_patterns}
    for side_text, source_text in unit_texts:
        a = count_markers(side_patterns, side_text)
        b = count_markers(source_patterns, source_text)
        for m in totals:
            totals[m]['side'] += a[m]
            totals[m]['source'] += b[m]
            totals[m]['added'] += max(0, a[m] - b[m])
            totals[m]['units_with_added'] += int(a[m] > b[m])
    return totals


def per10k(count, words):
    """`count` per 10,000 `words` (0 for no words)."""
    return count / words * 10000 if words else 0.0


def marker_rows(translation, literal, source_words):
    """
    Per marker type: translation totals, added markers and units with one,
    the added rate per 10k *source* words, the same for the literal control
    (or None), and the excess of the translation's added rate over the
    literal's. Both rates share the source's word count as their base, so
    a wordier rendering is not undercounted against the other.
    """
    rows = {}
    for m, t in translation.items():
        rate = per10k(t['added'], source_words)
        row = {'translation_total': t['side'], 'source_total': t['source'],
               'added': t['added'], 'units_with_added': t['units_with_added'],
               'added_per10k_source_words': rate, 'literal_total': None,
               'literal_added': None, 'literal_units_with_added': None,
               'literal_added_per10k_source_words': None, 'excess_per10k_source_words': None}
        if literal is not None:
            lit_rate = per10k(literal[m]['added'], source_words)
            row.update(literal_total=literal[m]['side'], literal_added=literal[m]['added'],
                       literal_units_with_added=literal[m]['units_with_added'],
                       literal_added_per10k_source_words=lit_rate,
                       excess_per10k_source_words=rate - lit_rate)
        rows[m] = row
    return rows


# ---------------------------------------------------------------------------
# Episode mode (pure)
# ---------------------------------------------------------------------------

def cut_episodes(cells, n_source, n_translation, episode_sentences):
    """
    Cut the source into consecutive episodes of `episode_sentences` and map
    each to the translation span of the path `cells` ((translation row,
    source column) pairs, both increasing) that fall in it. Returns units in
    order, dicts with type ('mapped', 'omitted' or 'unmapped'), episode
    (or None for 'unmapped'), source_first/last, translation_first/last
    (None if that side is empty) and cells (the path cells in the unit).
    Translation sentences outside every mapped span, before, between or
    after them, are 'unmapped' stretches; most short ones are noise in the
    path, not additions, and additions inside a mapped span are not seen.
    """
    out, next_t = [], 0

    def unmapped(upto):
        if upto > next_t:
            out.append({'type': 'unmapped', 'episode': None, 'source_first': None,
                        'source_last': None, 'translation_first': next_t,
                        'translation_last': upto - 1, 'cells': []})

    for e, start in enumerate(range(0, n_source, episode_sentences), 1):
        stop = min(start + episode_sentences, n_source)
        mine = [c for c in cells if start <= c[1] < stop]
        unit = {'episode': e, 'source_first': start, 'source_last': stop - 1, 'cells': mine}
        if not mine:
            unit.update(type='omitted', translation_first=None, translation_last=None)
        else:
            first, last = mine[0][0], mine[-1][0]
            unmapped(first)
            unit.update(type='mapped', translation_first=first, translation_last=last)
            next_t = last + 1
        out.append(unit)
    unmapped(n_translation)
    return out


def episode_sentences_hint(n_source, n_translation, episode_sentences):
    """
    None when the translation has at least two sentences per episode; else
    the smallest episode_sentences that gives it two (or the whole source
    as one episode). The path uses each translation sentence at most once,
    so with fewer, episodes are left omitted by the method.
    """
    def episodes(e):
        return -(-n_source // e)
    if n_translation >= 2 * episodes(episode_sentences):
        return None
    e = episode_sentences
    while e < n_source and n_translation < 2 * episodes(e):
        e += 1
    return e


# ---------------------------------------------------------------------------
# The script
# ---------------------------------------------------------------------------

def _plot(S, label, row_label, col_label, mode, cells, units, path):
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(S, aspect='auto', origin='upper', cmap='viridis', interpolation='nearest')
    fig.colorbar(im, ax=ax, label='cosine similarity')
    if mode == 'sentence':
        for s0, s1, t0, t1, _ in units:
            if s1 > s0 and t1 > t0:
                ax.add_patch(plt.Rectangle((s0 - 0.5, t0 - 0.5), s1 - s0, t1 - t0,
                                           fill=False, ec='tab:red', lw=0.8))
        ax.set_title(f'{label}: sentence alignment (mode: sentence)')
    elif mode == 'episode':
        if cells:
            rows, cols = zip(*cells)
            ax.plot(cols, rows, '.', color='tab:red', ms=3)
        ax.set_title(f'{label}: monotonic path (mode: episode)')
    else:
        ax.set_title(f'{label}: no claim (mode: none)')
    ax.set_xlabel(f'{col_label} sentence')
    ax.set_ylabel(f'{row_label} sentence')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'  Saved {path}')


def _words(config, corpora, corpus_id, texts):
    lang = corpora[corpus_id].get('language')
    keep = keep_short_tokens(config, lang)
    return sum(len(tokenize(t, remove_stopwords=False, keep_short=keep)) for t in texts)


def _join(sentences, a, b):
    return ' '.join(x['text'] for x in sentences[a:b])


def _lines(sentences, a=0, b=None):
    """The sentences' texts as a list, for count_markers()."""
    return [x['text'] for x in sentences[a:b]]


GATE_HEADER = ['pair', 'comparison', 'rows', 'columns', 'median_best', 'null_threshold',
               'share_above_threshold', 'order_observed', 'order_null_mean', 'order_null_sd',
               'order_z', 'order_p', 'order_d', 'length_matched', 'mode']
UNITS_HEADER = ['pair', 'unit', 'type', 'source_first', 'source_last', 'translation_first',
                'translation_last', 'similarity', 'source_text', 'translation_text']
EPISODES_HEADER = ['pair', 'unit', 'type', 'episode', 'source_first', 'source_last',
                   'translation_first', 'translation_last', 'path_cells', 'mean_similarity',
                   'source_words', 'translation_words', 'length_ratio', 'source_text',
                   'translation_text']
MARKERS_HEADER = ['pair', 'mode', 'marker', 'translation_total', 'source_total', 'added',
                  'units_with_added', 'added_per10k_source_words', 'literal_total',
                  'literal_added', 'literal_units_with_added',
                  'literal_added_per10k_source_words', 'excess_per10k_source_words',
                  'translation_per10k', 'source_per10k']


def _blank(x):
    return '' if x is None else x


def _warn(label, msg, lines):
    print(f'WARNING: {label}: {msg}')
    lines.append(f'  WARNING: {msg}')


def analyze(config):
    results_dir, viz_dir, embed_dir = ensure_output_dirs(config)
    s = settings(config)
    pairs = [config_entries(p) for p in config['departures']['pairs']]
    corpora = config_entries(config['corpora'])

    ids = []
    for pair in pairs:
        for cid in [pair['translation'], pair['source']] + pair_null(pair) + \
                ([pair['literal']] if pair.get('literal') else []):
            if cid not in ids:
                ids.append(cid)

    print('=== Splitting sentences ===')
    sentences = {}
    for cid in ids:
        sentences[cid] = corpus_sentences(cid, load_source_corpus(config, cid),
                                          s['sentence_split'], s['min_sentence_chars'],
                                          s['max_sentence_chars'])
        print(f'  {cid}: {len(sentences[cid])} sentences')
        if not sentences[cid]:
            raise ValueError(f'corpus "{cid}" has no sentences of at least '
                             f'{s["min_sentence_chars"]} characters')

    model_name = config.get('embedding_model') or DEFAULT_EMBEDDING_MODEL
    print(f'\n=== Embedding sentences ({model_name}) ===')
    model = get_model(model_name)
    emb = {cid: normalize_rows(embed_chunks(
               sentences[cid], model,
               cache_path=os.path.join(embed_dir, f'departures_{cid}_sentences.npy'),
               model_name=model_name,
               too_long_hint='Lower departures.max_sentence_chars (about {chars} '
                             'characters fits this corpus) and rerun xlt-departures.'))
           for cid in ids}

    gate_rows, unit_rows, episode_rows, marker_out, lines = [], [], [], [], []
    for pair in pairs:
        label = pair_label(pair)
        t_id, s_id, lit_id = pair['translation'], pair['source'], pair.get('literal')
        null_ids = pair_null(pair)
        t_sents, s_sents = sentences[t_id], sentences[s_id]
        null_emb = np.vstack([emb[cid] for cid in null_ids])
        S = emb[t_id] @ emb[s_id].T
        print(f'\n=== Gate: {label} ===')
        g = gate(S, emb[t_id] @ null_emb.T, s,
                 *((emb[lit_id] @ emb[s_id].T, emb[lit_id] @ null_emb.T) if lit_id else ()))
        mode = g['mode']
        matched = 'yes' if g['length_matched'] else 'no'
        for name, c in g['comparisons'].items():
            gate_rows.append([label, name, c['rows'], c['columns'], _round(c['median_best']),
                              _round(c['null_threshold']), _round(c['share_above']),
                              _round(c['observed']), _round(c['null_mean']),
                              _round(c['null_sd']), _round(c['z']), _round(c['p']),
                              _round(c['order_d']), matched, mode])
        literal_ok = bool(lit_id) and g['literal_ok']
        ts = g['comparisons']['translation~source']
        lines += ['', f'Pair {label}: translation {t_id} ({len(t_sents)} sentences), source '
                  f'{s_id} ({len(s_sents)}), null ' + ', '.join(null_ids)
                  + f' ({len(null_emb)})' + (f', literal control {lit_id} '
                                             f'({len(sentences[lit_id])})' if lit_id else '')]
        if not g['length_matched']:
            _warn(label, f'the null ({len(null_emb)} sentences) is shorter than the source '
                  f'({len(s_sents)}) by a factor of {len(s_sents) / len(null_emb):.1f}, so the '
                  'null threshold is lenient (a best match over fewer sentences is lower)'
                  + ('; the rewrite floor is also built on this null shorter than the source'
                     if s['rewrite_floor'] == 'null' else '')
                  + '; the null should have at least as many sentences as the source (pool '
                  'several null corpora to reach that).', lines)
        lines += [f'  Mode: {mode} ({g["reason"]})',
                  f'  Share of translation sentences above the null threshold: '
                  f'{ts["share_above"]:.3f} (chance about {1 - s["null_quantile"]:.3f}); '
                  f'order z {ts["z"]:.1f}, order_d {ts["order_d"]:.4f} (gain per translation '
                  'sentence of true over shuffled order; z grows with text length, order_d '
                  'is the number to compare between pairs)']
        if lit_id and not literal_ok:
            _warn(label, f'literal control does not align with the source; check it '
                  f'({lit_id}: {g["literal_reason"]}). It is not used as the floor.', lines)
        elif lit_id:
            status = (f'  Literal control {lit_id} is in sentence mode '
                      f'({g["literal_reason"]}), so it ')
            if mode == 'sentence':
                floors = (['markers'] if s['markers'] else []) \
                    + (['rewrites'] if s['rewrite_floor'] == 'literal' else [])
                status += (f'is the floor for {" and ".join(floors)}.' if floors else
                           'could be a floor, but no markers are set and no rewrites are '
                           'typed against it.')
            elif mode == 'episode':
                status += ('is shown for reference only: its whole-text marker counts are in '
                           'departures_markers.csv.' if s['markers'] else
                           'is not used in episode mode.')
            else:
                status += 'is not used: no claim is made for this pair.'
            lines.append(status)

        units = cells = None
        markers = s['markers']
        t_lang = corpora[t_id].get('language')
        s_pat = compile_markers(markers, corpora[s_id].get('language'))
        t_pat = compile_markers(markers, t_lang)
        t_words = _words(config, corpora, t_id, [x['text'] for x in t_sents])

        if mode == 'sentence':
            print('  Aligning sentences…')
            s_texts, t_texts = [x['text'] for x in s_sents], [x['text'] for x in t_sents]
            s_groups = group_embeddings(model, s_texts)
            t_groups = group_embeddings(model, t_texts)
            t_sim = group_sim(s_groups, t_groups)
            units = align(len(s_texts), len(t_texts), t_sim, s['skip_penalty'])
            lit_units = nul_units = None
            if literal_ok and (markers or s['rewrite_floor'] == 'literal'):
                l_texts = [x['text'] for x in sentences[lit_id]]
                l_sim = group_sim(s_groups, group_embeddings(model, l_texts))
                lit_units = align(len(s_texts), len(l_texts), l_sim, s['skip_penalty'])
            if s['rewrite_floor'] == 'null':
                print('  Aligning the translation against the null…')
                nul_units = null_units(model, [x['text'] for cid in null_ids
                                               for x in sentences[cid]],
                                       t_groups, len(s_texts), s)
            floor, why = choose_floor(s, units, lit_units, nul_units)
            lines.append('  ' + why)
            units = split_units(units, t_sim, floor)
            if lit_units is not None:
                lit_units = split_units(lit_units, l_sim, floor)
            types = type_units(units, floor)
            for u, ((a, b, c, d, sim), kind) in enumerate(zip(units, types), 1):
                unit_rows.append([label, u, kind, a if b > a else '', b - 1 if b > a else '',
                                  c if d > c else '', d - 1 if d > c else '', _round(sim),
                                  _join(s_sents, a, b), _join(t_sents, c, d)])
            lines.append('  Units: ' + ', '.join(f'{k} {types.count(k)}' for k in UNIT_TYPES))
            lines.append('  Additions and omissions are whole sentences the aligner skipped, or '
                         'split out of a 1:2 or 2:1 unit because alone they are below the floor '
                         'and the rest is not; a short clause added inside a sentence is not '
                         'seen.')
            lines.append('  Low-similarity units are often misalignments (one long sentence on '
                         'one side split across groups of 1-3 sentences on the other), not '
                         'rewrites: hand-check every rewrite before reading it as a change of '
                         'meaning.')
            if markers:
                t_m = unit_markers([(_lines(t_sents, c, d), _lines(s_sents, a, b))
                                    for a, b, c, d, _ in units], t_pat, s_pat)
                l_m = None
                if lit_units is not None:
                    lit = sentences[lit_id]
                    l_m = unit_markers([(_lines(lit, c, d), _lines(s_sents, a, b))
                                        for a, b, c, d, _ in lit_units],
                                       compile_markers(markers, corpora[lit_id].get('language')),
                                       s_pat)
                s_words = _words(config, corpora, s_id, s_texts)
                lines.append('  Markers (added markers per 10k source words, the same base for '
                             'both sides' + ('; excess over the literal control' if l_m else '')
                             + '):')
                for m, r in marker_rows(t_m, l_m, s_words).items():
                    marker_out.append([label, mode, m, r['translation_total'],
                                       r['source_total'], r['added'], r['units_with_added'],
                                       _round(r['added_per10k_source_words']),
                                       _blank(r['literal_total']), _blank(r['literal_added']),
                                       _blank(r['literal_units_with_added']),
                                       _round(r['literal_added_per10k_source_words']),
                                       _round(r['excess_per10k_source_words']),
                                       _round(per10k(r['translation_total'], t_words)),
                                       _round(per10k(r['source_total'], s_words))])
                    lines.append(f'    {m}: {r["added"]} added in {r["units_with_added"]} units '
                                 f'({r["added_per10k_source_words"]:.2f}/10k)'
                                 + (f'; literal {r["literal_added"]} in '
                                    f'{r["literal_units_with_added"]} units '
                                    f'({r["literal_added_per10k_source_words"]:.2f}/10k); '
                                    f'excess {r["excess_per10k_source_words"]:+.2f}/10k'
                                    if l_m else ''))
                if l_m:
                    lines.append('  The literal control\'s added markers are the floor: only '
                                 'the excess over it is attributable to the translator.')
                else:
                    lines.append('  No usable literal control: added markers include what '
                                 'any translation of this source would add.')

        elif mode == 'episode':
            hint = episode_sentences_hint(len(s_sents), len(t_sents), s['episode_sentences'])
            if hint is not None:
                _warn(label, f'the translation has {len(t_sents)} sentences for '
                      f'{-(-len(s_sents) // s["episode_sentences"])} episodes, fewer than two '
                      'per episode, so omitted episodes may be forced by the method (the path '
                      'uses each translation sentence once); raise episode_sentences to at '
                      f'least {hint}.', lines)
            # the path is the order test's own (path_cells backtraces
            # path_score), so the episodes follow the path that was tested
            cells = path_cells(centred(S))
            episodes = cut_episodes(cells, len(s_sents), len(t_sents), s['episode_sentences'])
            for u, ep in enumerate(episodes, 1):
                sa, sb = ep['source_first'], ep['source_last']
                ta, tb = ep['translation_first'], ep['translation_last']
                s_text = _join(s_sents, sa, sb + 1) if sa is not None else ''
                t_text = _join(t_sents, ta, tb + 1) if ta is not None else ''
                sw = _words(config, corpora, s_id, [s_text])
                tw = _words(config, corpora, t_id, [t_text])
                sims = [S[i, j] for i, j in ep['cells']]
                episode_rows.append([
                    label, u, ep['type'], _blank(ep['episode']), _blank(sa), _blank(sb),
                    _blank(ta), _blank(tb), len(ep['cells']),
                    _round(np.mean(sims)) if sims else '', sw, tw,
                    _round(tw / sw) if sw and ta is not None else '', s_text, t_text])
            kinds = [ep['type'] for ep in episodes]
            gaps = [ep['translation_last'] - ep['translation_first'] + 1
                    for ep in episodes if ep['type'] == 'unmapped']
            short = sum(n < s['min_unmapped_sentences'] for n in gaps)
            lines.append(f'  Episodes of {s["episode_sentences"]} source sentences: '
                         f'mapped {kinds.count("mapped")}, omitted {kinds.count("omitted")}, '
                         f'unmapped {len(gaps) - short} (stretches of at least '
                         f'{s["min_unmapped_sentences"]} translation sentences; {short} '
                         'shorter, in departures_episodes.csv but not counted)')
            lines.append('  Unmapped stretches are translation sentences off the path, mostly '
                         'noise; additions inside a mapped episode are not seen.')
            if markers:
                s_texts = [x['text'] for x in s_sents]
                s_words = _words(config, corpora, s_id, s_texts)
                t_tot = count_markers(t_pat, _lines(t_sents))
                s_tot = count_markers(s_pat, s_texts)
                l_tot = None
                if literal_ok:
                    l_tot = count_markers(compile_markers(markers,
                                                          corpora[lit_id].get('language')),
                                          _lines(sentences[lit_id]))
                for m in t_tot:
                    marker_out.append([label, mode, m, t_tot[m], s_tot[m], '', '', '',
                                       _blank(l_tot and l_tot[m]), '', '', '', '',
                                       _round(per10k(t_tot[m], t_words)),
                                       _round(per10k(s_tot[m], s_words))])
                lines.append('  Markers: whole-text rates only (episodes are too coarse to '
                             'pair markers unit by unit), see departures_markers.csv.')
        else:
            lines.append('  No claim: the translation is not demonstrably close to this '
                         'source, sentence by sentence or in order.')

        _plot(S, label, t_id, s_id, mode, cells, units,
              os.path.join(viz_dir, f'departures_{label}.png'))

    # every file is written on every run (header-only when empty), so a
    # rerun never leaves the previous run's units, episodes or markers behind
    for name, header, rows in (('gate', GATE_HEADER, gate_rows),
                               ('units', UNITS_HEADER, unit_rows),
                               ('episodes', EPISODES_HEADER, episode_rows),
                               ('markers', MARKERS_HEADER, marker_out)):
        _write_csv(os.path.join(results_dir, f'departures_{name}.csv'), header, rows)

    lines = [f'Departures: {len(pairs)} pair(s); null quantile {s["null_quantile"]:g} (a '
             f'longer null subsampled to the source\'s length, {s["null_subsamples"]} draws), '
             f'order z needed {s["order_z_min"]:g} ({s["order_permutations"]} shuffles, '
             f'seed {s["seed"]})'
             + (f'; sentence mode needs a share above the null threshold of at least '
                f'{s["sentence_share_min"]:g}' if s['sentence_share_min'] is not None else '')
             ] + lines + [''] + CAVEATS
    path = os.path.join(results_dir, 'departures_summary.txt')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'  Saved {path}')
    print('\n' + '\n'.join(lines))


REQUIRES = ('departures',)


def main():
    run_cli(analyze, require=REQUIRES)


if __name__ == '__main__':
    main()
