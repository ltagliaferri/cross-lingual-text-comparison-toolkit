"""
Source attribution: which of two candidate sources does a target text
follow more closely, sentence by sentence?

For each target sentence t and each candidate source X:

    z_X(t) = (best similarity to X within a window around t's place on the
              target~X alignment path  -  mean similarity of t to X's null)
             / sd of t's similarities to X's null

The alignment path is the best monotonic path through the target~X
similarity matrix (as in `departures`). The null is unrelated text in X's
language, so z is on one scale across languages and text quality. The
statistic is the mean over target sentences of z_A(t) - z_B(t), with a
percentile bootstrap interval over sentences. A positive difference whose
interval excludes 0 says the target follows A more closely than B.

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
}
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


def local_z(S, N, window):
    """
    z of each target sentence's best match within `window` source sentences
    of its path position, against the same sentence's similarities to the
    null (rows of N). Raises ValueError if a null row has no spread.
    """
    S, N = np.asarray(S, dtype=float), np.asarray(N, dtype=float)
    if S.shape[0] != N.shape[0]:
        raise ValueError('the source and null matrices need one row per target sentence')
    if N.shape[1] < 2:
        raise ValueError('the null needs at least 2 sentences')
    sd = N.std(axis=1)
    if np.any(sd == 0):
        raise ValueError('a target sentence is equally similar to every null sentence, '
                         'so its z is undefined')
    pos = path_positions(S)
    k = S.shape[1]
    z = np.empty(S.shape[0])
    for t in range(S.shape[0]):
        a = int(max(0, round(pos[t]) - window))
        b = int(min(k - 1, round(pos[t]) + window))
        z[t] = (S[t, a:b + 1].max() - N[t].mean()) / sd[t]
    return z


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


def attribute(S_a, N_a, S_b, N_b, window, draws, seed, block=1):
    """
    The comparison from similarity matrices (target rows): z_a, z_b, their
    per-sentence difference, its mean and interval, and the share of target
    sentences where A scores higher.
    """
    z_a, z_b = local_z(S_a, N_a, window), local_z(S_b, N_b, window)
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
