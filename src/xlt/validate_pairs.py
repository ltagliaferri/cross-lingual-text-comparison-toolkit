"""
Translation-pair matching and validation (xlt-validate-pairs).

For every text of a `translations` collection, find its original among the
texts of an `originals` collection. Both sides are cut into chunks at the
section's chunk size; the score of a pair (translation T, original O) is the
mean, over T's chunks, of each chunk's best cosine similarity to any chunk
of O. Every chunk of T only has to find its counterpart somewhere in O, so an
abridged translation still scores high against its original.

Two uses:
  * validation: with a `pairs` file of known (translation, original) pairs,
    report top-1 accuracy and the rank of the right original, to check that
    the model finds translations in this corpus before trusting it on
    unknown cases;
  * recovery: without one, report the best match for each translation (for
    instance to carry numbering or dates from a translated edition over to
    untitled source files).

Config section (see README):
  "validate_pairs": {
      "translations": "<collection corpus id>",
      "originals": "<collection corpus id>",
      "pairs": "known_pairs.csv",        (optional; relative to the config file)
      "min_chars": 300, "max_chars": 800 (chunk size, as in `chunking`)
  }

Outputs (in results/ and visualizations/):
  results/validate_pairs.csv          - one row per translation: best and
                                        runner-up original, scores, margin,
                                        and with `pairs` the expected original,
                                        its score and rank, and whether top-1
                                        is right
  results/validate_pairs_scores.csv   - the full translation x original score matrix
  results/validate_pairs_summary.txt  - counts, accuracy with interval, margins,
                                        originals chosen more than once, caveats
  visualizations/validate_pairs_margins.png
"""

import csv
import math
import os
import unicodedata

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .corpus import (_check_whole, _dict_entries, _round, _write_csv, config_entries,
                     ensure_output_dirs, load_source_corpus, run_cli)
from .embed import chunk_by_paragraph, embed_chunks, get_model

DEFAULT_EMBEDDING_MODEL = 'sentence-transformers/LaBSE'

DEFAULTS = {
    'pairs': None,
    'min_chars': 300,
    'max_chars': 800,
}
KEYS = ('translations', 'originals') + tuple(DEFAULTS)
PAIR_COLUMNS = ('translation', 'original')
LOWEST_MARGINS = 5


# ---------------------------------------------------------------------------
# Settings and validation
# ---------------------------------------------------------------------------

def settings(config):
    """The validate_pairs section with defaults filled in (numbers coerced)."""
    s = dict(DEFAULTS)
    s.update(config_entries(config.get('validate_pairs') or {}))
    s['min_chars'] = int(s['min_chars'])
    s['max_chars'] = int(s['max_chars'])
    return s


def pairs_path(config, value):
    """The `pairs` file's path: absolute as given, else relative to the config file."""
    if os.path.isabs(value):
        return value
    base = os.path.dirname(config['_config_path']) if config.get('_config_path') else os.getcwd()
    return os.path.join(base, value)


def check_config(config, check_paths, problems, warnings):
    """
    Append every problem with config['validate_pairs'] to `problems`
    (unknown keys to `warnings`); return the corpus ids it reads, so their
    paths get checked too.
    """
    if 'validate_pairs' not in config:
        problems.append('config has no "validate_pairs" section, which this script needs')
        return []
    section = config['validate_pairs']
    if not isinstance(section, dict):
        return []   # reported by validate_config's section-type check
    corpora = _dict_entries(config.get('corpora'))
    entries = config_entries(section)
    where = 'validate_pairs'
    used = []

    for key in entries:
        if key not in KEYS:
            warnings.append(f'{where}["{key}"] is not a known setting and is ignored')

    for role in ('translations', 'originals'):
        corpus_id = entries.get(role)
        if corpus_id is None:
            problems.append(f'{where}["{role}"] is required (a collection corpus id)')
        elif not isinstance(corpus_id, str) or corpus_id not in corpora:
            problems.append(f'{where}["{role}"] refers to unknown corpus {corpus_id!r}')
        elif corpora[corpus_id].get('type') != 'collection':
            problems.append(f'{where}["{role}"] must be a collection corpus (one file per '
                            f'text), but "{corpus_id}" is '
                            f'{corpora[corpus_id].get("type")!r}')
        else:
            used.append(corpus_id)
    if len(used) == 2 and used[0] == used[1]:
        problems.append(f'{where}["translations"] and ["originals"] are the same corpus '
                        f'"{used[0]}"')

    _check_whole(entries, 'min_chars', 0, where, problems)
    _check_whole(entries, 'max_chars', 1, where, problems)
    low, high = entries.get('min_chars', DEFAULTS['min_chars']), \
        entries.get('max_chars', DEFAULTS['max_chars'])
    if isinstance(low, (int, float)) and isinstance(high, (int, float)) and 1 <= high < low:
        problems.append(f'{where}["max_chars"] ({high}) is below ["min_chars"] ({low})')

    value = entries.get('pairs')
    if value is not None:
        if not isinstance(value, str) or not value.strip():
            problems.append(f'{where}["pairs"] must be a path to a CSV file, got {value!r}')
        elif check_paths and not os.path.isfile(pairs_path(config, value)):
            problems.append(f'{where}["pairs"] file not found: {pairs_path(config, value)}')
    return used


# ---------------------------------------------------------------------------
# Known pairs
# ---------------------------------------------------------------------------

def read_pairs(path):
    """
    Known pairs from a CSV with columns `translation` and `original` (item
    ids `group/item_num`, as in the output). Returns {translation: original}.
    Blank rows are skipped; a translation listed twice is an error.
    """
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        header = [h.strip() for h in (reader.fieldnames or [])]
        missing = [c for c in PAIR_COLUMNS if c not in header]
        if missing:
            raise ValueError(f'pairs file {path} needs columns "translation" and "original" '
                             f'(missing: {", ".join(missing)})')
        pairs = {}
        for n, row in enumerate(reader, 2):
            if row.get(None):
                raise ValueError(f'pairs file {path}, line {n}: more fields than the '
                                 'header has columns')
            row = {(k or '').strip(): (v or '').strip() for k, v in row.items()
                   if k is not None}
            t, o = row.get('translation', ''), row.get('original', '')
            if not t and not o:
                continue
            if not t or not o:
                raise ValueError(f'pairs file {path}, line {n}: both "translation" and '
                                 '"original" are needed')
            if t in pairs:
                raise ValueError(f'pairs file {path}, line {n}: translation "{t}" is listed '
                                 'twice')
            pairs[t] = o
    if not pairs:
        raise ValueError(f'pairs file {path} has no pairs (only a header or blank rows)')
    return pairs


def check_pairs(pairs, translation_ids, original_ids, empty_ids=()):
    """
    Raise ValueError naming every id in `pairs` that is not a loaded text;
    ids in `empty_ids` (files found but empty, so skipped) are named as such.
    """
    t_known, o_known, empty = set(translation_ids), set(original_ids), set(empty_ids)
    named = list(pairs) + list(pairs.values())
    bad_empty = sorted({x for x in named if x in empty})
    bad_t = sorted(t for t in pairs if t not in t_known and t not in empty)
    bad_o = sorted({o for o in pairs.values() if o not in o_known and o not in empty})
    problems = []
    if bad_empty:
        problems.append('empty texts (the files exist but have no text): '
                        + ', '.join(bad_empty[:10]) + (' …' if len(bad_empty) > 10 else ''))
    if bad_t:
        problems.append('translations not found: ' + ', '.join(bad_t[:10])
                        + (' …' if len(bad_t) > 10 else ''))
    if bad_o:
        problems.append('originals not found: ' + ', '.join(bad_o[:10])
                        + (' …' if len(bad_o) > 10 else ''))
    if problems:
        raise ValueError('pairs file ids must be item ids "group/item_num" of the loaded '
                         'texts; ' + '; '.join(problems))


# ---------------------------------------------------------------------------
# Scoring (pure)
# ---------------------------------------------------------------------------

def normalize_rows(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def pair_scores(t_emb, t_counts, o_emb, o_counts):
    """
    The translation x original score matrix. `t_emb` and `o_emb` are
    row-normalized chunk embeddings, grouped so that each text's chunks are
    contiguous; `t_counts` and `o_counts` give the number of chunks per text
    (all positive). Score[i, j] = mean over translation i's chunks of the
    chunk's maximum cosine to any chunk of original j.
    """
    t_counts, o_counts = np.asarray(t_counts), np.asarray(o_counts)
    if (t_counts <= 0).any() or (o_counts <= 0).any():
        raise ValueError('every text needs at least one chunk')
    if t_counts.sum() != len(t_emb) or o_counts.sum() != len(o_emb):
        raise ValueError('chunk counts do not add up to the embeddings')
    o_starts = np.concatenate([[0], np.cumsum(o_counts)[:-1]])
    t_starts = np.concatenate([[0], np.cumsum(t_counts)[:-1]])
    best = np.empty((len(t_emb), len(o_counts)))
    block = 2048
    for a in range(0, len(t_emb), block):
        sim = t_emb[a:a + block] @ o_emb.T
        best[a:a + block] = np.maximum.reduceat(sim, o_starts, axis=1)
    return np.add.reduceat(best, t_starts, axis=0) / t_counts[:, None]


def rank_rows(scores):
    """For each row: (best index, best score, runner-up index or None, runner-up score)."""
    out = []
    for row in scores:
        order = np.argsort(-row, kind='stable')
        second = order[1] if len(order) > 1 else None
        out.append((int(order[0]), float(row[order[0]]),
                    None if second is None else int(second),
                    float('nan') if second is None else float(row[second])))
    return out


def rank_of(row, j):
    """1-based rank of column j in `row` (ties counted in j's favour)."""
    return int((row > row[j]).sum()) + 1


def wilson_interval(k, n, z=1.96):
    """Wilson score interval for k successes in n trials (None, None if n == 0)."""
    if n == 0:
        return None, None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


# ---------------------------------------------------------------------------
# Loading and embedding
# ---------------------------------------------------------------------------

def texts_and_chunks(corpus_id, loaded, min_chars, max_chars):
    """
    (ids, chunk dicts, counts, skipped) for a loaded collection. A text with
    no chunk (shorter than min_chars) is kept as one chunk of its whole text,
    so that short texts still take part; an empty text is skipped.
    """
    ids, chunks, counts, skipped = [], [], [], []
    for item in loaded:
        text_id = f"{item['group']}/{item['item_num']}"
        text = unicodedata.normalize('NFC', item['text'])
        pieces = chunk_by_paragraph(text, min_chars=min_chars, max_chars=max_chars)
        if not pieces and text.strip():
            pieces = chunk_by_paragraph(text, min_chars=0, max_chars=max_chars)
        if not pieces:
            skipped.append(text_id)
            continue
        ids.append(text_id)
        counts.append(len(pieces))
        chunks.extend({'corpus': corpus_id, 'text_id': text_id, 'text': p} for p in pieces)
    return ids, chunks, counts, skipped


def _plot(margins, correct, path):
    """Margins sorted, one dot per translation; coloured by top-1 right/wrong/unknown."""
    margins = np.asarray(margins, dtype=float)
    order = np.argsort(margins, kind='stable')
    status = ['unknown' if correct is None or correct[i] is None
              else ('right' if correct[i] else 'wrong') for i in order]
    colours = {'right': '#55a868', 'wrong': '#c44e52', 'unknown': '#4c72b0'}
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(1, len(order) + 1)
    for name in ('right', 'wrong', 'unknown'):
        sel = [k for k, st in enumerate(status) if st == name]
        if sel:
            label = {'right': 'top-1 right', 'wrong': 'top-1 wrong',
                     'unknown': 'no known pair'}[name]
            ax.scatter(x[sel], margins[order][sel], s=14, color=colours[name], label=label)
    ax.axhline(0, color='#999999', linewidth=0.8)
    ax.set_xlabel('translations, sorted by margin')
    ax.set_ylabel('margin of the best original over the runner-up')
    ax.set_title('Translation-pair matching: margins')
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'  Saved {path}')


# ---------------------------------------------------------------------------
# The script
# ---------------------------------------------------------------------------

def match(t_items, o_items, *, min_chars, max_chars, model_name, embed_dir,
          t_label='translations', o_label='originals', pairs=None):
    """
    The matching core, writing no results: chunk and embed both sides,
    score every (translation, original) pair and rank them. Items are dicts
    with 'group', 'item_num' and 'text' (as the corpus loaders give them);
    text ids are "group/item_num". `pairs` is {translation: original} or
    None. Embeddings are cached in `embed_dir`, keyed by the model and every
    chunk text. Returns a dict: ids, chunk counts, the score matrix, the
    ranking, margins, and with `pairs` the top-1 flag and the rank of the
    right original for each translation (None where no pair is known).
    """
    print('=== Chunking ===')
    sides = {}
    for role, label, items in (('translations', t_label, t_items),
                               ('originals', o_label, o_items)):
        ids, chunks, counts, skipped = texts_and_chunks(label, items, min_chars, max_chars)
        print(f'  {label}: {len(ids)} texts, {len(chunks)} chunks'
              + (f'; {len(skipped)} empty texts skipped' if skipped else ''))
        if not ids:
            raise ValueError(f'corpus "{label}" ({role}) has no texts with any content')
        sides[role] = (ids, chunks, counts, skipped)
    t_ids, t_chunks, t_counts, t_skipped = sides['translations']
    o_ids, o_chunks, o_counts, o_skipped = sides['originals']
    if len(o_ids) < 2:
        raise ValueError(f'corpus "{o_label}" has {len(o_ids)} original; at least 2 are '
                         'needed for a runner-up and a margin')
    if pairs is not None:
        check_pairs(pairs, t_ids, o_ids, t_skipped + o_skipped)

    print(f'\n=== Embedding chunks ({model_name}) ===')
    model = get_model(model_name)
    hint = ('Lower validate_pairs.max_chars (about {chars} characters fits this corpus) '
            'and rerun xlt-validate-pairs.')
    embedded = []
    for label, chunks in ((t_label, t_chunks), (o_label, o_chunks)):
        cache = os.path.join(embed_dir, f'validate_pairs_{_file_safe(label)}_chunks.npy')
        embedded.append(normalize_rows(embed_chunks(
            chunks, model, cache_path=cache, model_name=model_name, too_long_hint=hint)))
    t_emb, o_emb = embedded

    print('\n=== Scoring ===')
    scores = pair_scores(t_emb, t_counts, o_emb, o_counts)
    ranked = rank_rows(scores)
    o_index = {o: j for j, o in enumerate(o_ids)}
    correct = expected_rank = None
    if pairs is not None:
        correct, expected_rank = [], []
        for i, t in enumerate(t_ids):
            j = o_index.get(pairs.get(t))
            correct.append(None if j is None else ranked[i][0] == j)
            expected_rank.append(None if j is None else rank_of(scores[i], j))
    return {
        't_ids': t_ids, 'o_ids': o_ids, 't_counts': t_counts, 'o_counts': o_counts,
        'n_t_chunks': len(t_chunks), 'n_o_chunks': len(o_chunks),
        'skipped': t_skipped + o_skipped, 'scores': scores, 'ranked': ranked,
        'margins': [bs - rs for (_, bs, _, rs) in ranked], 'o_index': o_index,
        'pairs': pairs, 'correct': correct, 'expected_rank': expected_rank,
    }


def _file_safe(label):
    """A corpus label usable in a file name (ids like "a/b" lose the slash)."""
    return ''.join(c if c.isalnum() or c in '-_.' else '_' for c in label)


def analyze(config):
    results_dir, viz_dir, embed_dir = ensure_output_dirs(config)
    s = settings(config)
    t_id, o_id = config['validate_pairs']['translations'], config['validate_pairs']['originals']
    pairs = read_pairs(pairs_path(config, s['pairs'])) if s['pairs'] else None
    model_name = config.get('embedding_model') or DEFAULT_EMBEDDING_MODEL
    r = match(load_source_corpus(config, t_id), load_source_corpus(config, o_id),
              min_chars=s['min_chars'], max_chars=s['max_chars'], model_name=model_name,
              embed_dir=embed_dir, t_label=t_id, o_label=o_id, pairs=pairs)
    t_ids, o_ids, t_counts = r['t_ids'], r['o_ids'], r['t_counts']
    scores, ranked, o_index = r['scores'], r['ranked'], r['o_index']
    margins, correct_flags = r['margins'], r['correct']

    header = ['translation', 'n_chunks', 'best', 'score', 'runner_up', 'runner_up_score',
              'margin']
    if pairs is not None:
        header += ['expected', 'expected_score', 'expected_rank', 'correct']
    rows = []
    for i, (t, (b, bs, ru, rs)) in enumerate(zip(t_ids, ranked)):
        row = [t, t_counts[i], o_ids[b], _round(bs), o_ids[ru], _round(rs), _round(margins[i])]
        if pairs is not None:
            if correct_flags[i] is None:
                row += ['', '', '', '']
            else:
                row += [pairs[t], _round(scores[i, o_index[pairs[t]]]), r['expected_rank'][i],
                        correct_flags[i]]
        rows.append(row)
    _write_csv(os.path.join(results_dir, 'validate_pairs.csv'), header, rows)
    _write_csv(os.path.join(results_dir, 'validate_pairs_scores.csv'), ['translation'] + o_ids,
               [[t] + [_round(v) for v in scores[i]] for i, t in enumerate(t_ids)])

    chosen = {}
    for t, (b, _, _, _) in zip(t_ids, ranked):
        chosen.setdefault(o_ids[b], []).append(t)
    shared = {o: ts for o, ts in chosen.items() if len(ts) > 1}

    m = np.asarray(margins)
    lines = [
        f'Translations: {t_id} ({len(t_ids)} texts, {r["n_t_chunks"]} chunks); originals: '
        f'{o_id} ({len(o_ids)} texts, {r["n_o_chunks"]} chunks); chunk size '
        f'{s["min_chars"]}-{s["max_chars"]} characters; model {model_name}',
        f'Margin of best over runner-up: median {np.median(m):.3f}, minimum {m.min():.3f}',
        f'Distinct originals chosen: {len(chosen)} of {len(t_ids)} translations',
    ]
    if r['skipped']:
        lines.append(f'Empty texts skipped: {", ".join(r["skipped"])}')
    if pairs is not None:
        known = [c for c in correct_flags if c is not None]
        k, n = sum(known), len(known)
        low, high = wilson_interval(k, n)
        lines += [
            f'Known pairs: {n} of {len(t_ids)} translations; top-1 right: {k} of {n} '
            f'({k / n:.1%}; 95% Wilson interval {low:.1%} to {high:.1%})',
        ]
        wrong = [(t, o_ids[ranked[i][0]], pairs[t], r['expected_rank'][i])
                 for i, t in enumerate(t_ids) if correct_flags[i] is False]
        if wrong:
            lines.append('Wrong top-1 (translation: chosen, expected at rank):')
            lines += [f'  {t}: {b}, expected {e} at rank {k_}' for t, b, e, k_ in wrong]
        known_m = [margins[i] for i, c in enumerate(correct_flags) if c]
        if known_m:
            lines.append(f'Margin when right: median {np.median(known_m):.3f}, '
                         f'minimum {min(known_m):.3f}')
    if shared:
        lines.append('Originals chosen by more than one translation:')
        lines += [f'  {o}: {", ".join(ts)}' for o, ts in sorted(shared.items())]
    lines.append('Lowest margins (check these first):')
    for i in np.argsort(m, kind='stable')[:LOWEST_MARGINS]:
        lines.append(f'  {t_ids[i]}: {o_ids[ranked[i][0]]} by {m[i]:.3f} over '
                     f'{o_ids[ranked[i][2]]}')
    lines += [
        '',
        'Caveat: the score measures shared meaning, not wording. A near-duplicate '
        'original (two versions of one text, or a text quoted in another) gives a small '
        'margin without any error; a translation whose original is not among the '
        'candidates still gets a best match, usually with a small margin and a low '
        'score. Read the low-margin matches before trusting them.',
    ]
    path = os.path.join(results_dir, 'validate_pairs_summary.txt')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'  Saved {path}')

    _plot(margins, correct_flags if pairs is not None else None,
          os.path.join(viz_dir, 'validate_pairs_margins.png'))
    print('\n' + '\n'.join(lines))


REQUIRES = ('validate_pairs',)


def main():
    run_cli(analyze, require=REQUIRES)


if __name__ == '__main__':
    main()
