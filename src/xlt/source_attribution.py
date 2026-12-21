"""
Source attribution: which of two candidate sources does a target text
follow more closely, sentence by sentence?

For each target sentence t and each candidate source X, the score is

    best_X(t) = best similarity to X within a window of source sentences
                around t's place on the target~X alignment path

The alignment path is the best monotonic path through the target~X
similarity matrix (as in `departures`). best_X(t) is high even for an
unrelated X: it is the best of up to 2 * window + 1 values, on a path fitted
to the highest similarities. So it is scaled against unrelated text in X's
language (X's null), in one of two ways (setting `null_method`):

  matched (the default): the null is put through the same steps. Each of
    `null_draws` pseudo-sources is the null's sentences in a random order,
    cut to X's length (strung from fresh shuffles when the null is shorter);
    its own path is fitted and best(t) taken in the same window. Then
        z_X(t) = (best_X(t) - mean of the pseudo-sources' best(t))
                 / their sd
    An unrelated X scores about 0, whatever the window or the source's length.

  mean (the first version, kept to reproduce it):
        z_X(t) = (best_X(t) - mean similarity of t to X's null)
                 / sd of t's similarities to X's null
    This leaves the lift of the best-in-window step in z: on an unrelated
    target, each source scores well above 0, by different amounts.

Either way, what neither removes is any difference between X and its null
other than X's relation to the target (genre, OCR); null cases with an
unrelated target measure it. The statistic is the mean over target
sentences of z_A(t) - z_B(t), with a bootstrap interval over sentences. A
positive difference whose interval excludes 0 says the target follows A
more closely than B.

Used by `xlt-bench` (case type `source_attribution`); the pure functions
here take similarity matrices and need no model.
"""

import os
import re

import numpy as np

from . import validate_pairs as vp
from .departures import centred, path_cells
from .parallel_passages import DEFAULT_SENTENCE_SPLIT, split_sentences

DEFAULTS = {
    'sentence_min_chars': 40,
    'sentence_max_chars': 600,
    'window': 3,
    'bootstrap': 2000,
    'block': 1,
    'seed': 0,
    'null_method': 'matched',
    'null_draws': 200,
}
NULL_METHODS = ('matched', 'mean')
# the matched null strings shuffles of the null together when it is shorter
# than the source, so each pseudo-source repeats null sentences and scores a
# little high against the target, which lifts z. In simulation (unrelated
# source and null drawn alike, window 3) the lift is under 0.1 while the
# source has at most twice the null's sentences, and near 0.5 at 7 to 15
# times. Longer sources than this, for their null, are refused.
MAX_SOURCE_TO_NULL = 2.0
# a null this short gives each target sentence too few similarities for a
# stable mean and sd, so z swings widely
MIN_NULL_SENTENCES = 20


def path_positions(S):
    """
    For every row of S (target sentences), its place in the columns (source
    sentences) along the best monotonic path, interpolated between the path's
    cells. With no path (no cell above the median) the target is spread
    evenly over the source.
    """
    n, k = S.shape
    cells = path_cells(centred(S))
    if not cells:
        return np.linspace(0, k - 1, n) if n > 1 else np.zeros(n)
    rows = np.array([c[0] for c in cells], dtype=float)
    cols = np.array([c[1] for c in cells], dtype=float)
    return np.interp(np.arange(n), rows, cols)


def best_in_window(S, window):
    """
    Each target sentence's (row's) best similarity within `window` source
    sentences (columns) of its place on the best monotonic path through S.
    """
    S = np.asarray(S, dtype=float)
    pos = np.rint(path_positions(S)).astype(int)
    k = S.shape[1]
    lo, hi = np.clip(pos - window, 0, k - 1), np.clip(pos + window, 0, k - 1)
    return np.array([S[t, lo[t]:hi[t] + 1].max() for t in range(S.shape[0])])


def pseudo_source_columns(n_null, k, rng):
    """
    Column order for one pseudo-source of length k from a null of n_null
    sentences: a random permutation, with more permutations strung on when
    the null is shorter than k, cut to k.
    """
    perms = -(-k // n_null)
    return np.concatenate([rng.permutation(n_null) for _ in range(perms)])[:k]


def matched_null(N, k, window, draws, seed):
    """
    Per target sentence (row of N), the mean and sd of best_in_window over
    `draws` pseudo-sources of length k drawn from the null's columns.
    """
    N = np.asarray(N, dtype=float)
    rng = np.random.default_rng(seed)
    best = np.array([best_in_window(N[:, pseudo_source_columns(N.shape[1], k, rng)], window)
                     for _ in range(draws)])
    return best.mean(axis=0), best.std(axis=0)


def local_z(S, N, window, null_method='matched', null_draws=200, seed=0):
    """
    z of each target sentence's best match within `window` source sentences
    of its path position, against the null (rows of N): by the matched
    procedure or by the null's mean similarity (see the module docstring).
    Raises ValueError if a target sentence's null has no spread.
    """
    S, N = np.asarray(S, dtype=float), np.asarray(N, dtype=float)
    if S.shape[0] != N.shape[0]:
        raise ValueError('the source and null matrices need one row per target sentence')
    if N.shape[1] < 2:
        raise ValueError('the null needs at least 2 sentences')
    if null_method not in NULL_METHODS:
        raise ValueError(f'null_method must be one of {", ".join(NULL_METHODS)}, '
                         f'got {null_method!r}')
    if null_method == 'mean':
        centre, sd = N.mean(axis=1), N.std(axis=1)
    else:
        k, n_null = S.shape[1], N.shape[1]
        if null_draws < 2:
            raise ValueError('the matched null needs at least 2 draws')
        if k > MAX_SOURCE_TO_NULL * n_null:
            raise ValueError(f'the source has {k} sentences and its null {n_null}: the matched '
                             f'null needs at least 1/{MAX_SOURCE_TO_NULL:g} as many null sentences '
                             'as source sentences, or z comes out high (use a longer null)')
        if 2 * window + 1 >= k:
            raise ValueError(f'the window ({2 * window + 1} sentences) covers the whole source '
                             f'({k}), so every null draw gives the same best match and the matched '
                             'null has no spread: use a smaller window')
        centre, sd = matched_null(N, k, window, null_draws, seed)
    if np.any(sd <= 1e-12):   # rounding leaves a constant's sd a hair above 0
        raise ValueError('a target sentence is equally similar to every null sentence '
                         '(or scores the same in every null draw), so its z is undefined')
    return (best_in_window(S, window) - centre) / sd


def bootstrap_mean(x, draws, seed, block=1):
    """
    Mean of x and its 95% percentile bootstrap interval. With block > 1, a
    moving-block bootstrap: each draw strings together runs of `block`
    consecutive values (starting anywhere a whole run fits), cut to len(x),
    so values that are correlated with their neighbours (sentences that
    follow the same source passage) are resampled together. block = 1 is
    the ordinary bootstrap over independent values.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)
    if block <= 1:
        means = rng.choice(x, (draws, n)).mean(axis=1)
    else:
        block = min(block, n)
        runs = -(-n // block)
        starts = rng.integers(0, n - block + 1, (draws, runs))
        idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
        means = x[idx].mean(axis=1)
    return float(x.mean()), (float(np.percentile(means, 2.5)),
                             float(np.percentile(means, 97.5)))


def attribute(S_a, N_a, S_b, N_b, window, draws, seed, block=1, null_method='matched',
              null_draws=200):
    """
    The comparison from similarity matrices (target rows): z_a, z_b, their
    per-sentence difference, its mean and interval, and the share of target
    sentences where A scores higher. `draws` is for the bootstrap,
    `null_draws` for the matched null; A's and B's null draws use separate
    streams of `seed`.
    """
    z_a = local_z(S_a, N_a, window, null_method, null_draws, seed=[seed, 1])
    z_b = local_z(S_b, N_b, window, null_method, null_draws, seed=[seed, 2])
    diff = z_a - z_b
    mean, interval = bootstrap_mean(diff, draws, seed, block)
    return {'z_a': z_a, 'z_b': z_b, 'diff': diff, 'mean_diff': mean, 'interval': interval,
            'share_a': float(np.mean(diff > 0))}


def sentences(text, min_chars, max_chars):
    pattern = re.compile(DEFAULT_SENTENCE_SPLIT)
    return [s for s, _, _ in split_sentences(text, pattern, min_chars, max_chars)]


def embed_sentences(label, sents, model, model_name, embed_dir):
    chunks = [{'text': s} for s in sents]
    cache = os.path.join(embed_dir, f'source_attribution_{vp._file_safe(label)}.npy')
    return vp.normalize_rows(vp.embed_chunks(chunks, model, cache_path=cache,
                                             model_name=model_name))
