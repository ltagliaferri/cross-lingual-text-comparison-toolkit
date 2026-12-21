"""
Known-answer bench (xlt-bench).

Runs a folder of cases whose answer is already known and checks each one
against a pass rule written into the case before the run. A measure that
fails a case it should pass, or passes its null, should not be trusted on
a question whose answer is unknown.

    xlt-bench --cases <dir> [--only id,...] [--out <dir>]

<dir> holds:

    texts/<text-id>/units/*.txt     one plain UTF-8 file per unit (chapter,
                                    letter, section); unit id = file name
                                    without .txt
    texts/<text-id>/PROVENANCE.md   where the text comes from (not read here)
    cases/<case-id>/case.json       the case
    cases/<case-id>/<pairs>.csv     known pairs, if the case uses them

Units are named "<text-id>/<unit-id>" everywhere, in pairs files and in
the output.

case.json (keys starting with "_" are comments):

    {
      "id": "<case-id>",                 same as the folder name
      "version": 1,                      a changed rule is a new version
      "type": "pair_match" | "source_attribution" | "null",
      "description": "...",
      "null": "<null case id>" or [...], required: the case (or cases)
                                         that must fail this case's rule
      "null_for": "<case id>",           null: the positive case it checks
      "measure": "pair_match",           null: the measure it reruns
      "inputs": {"translations": "<text-id>" or [...],
                 "originals": "<text-id>" or [...],
                 "pairs": "pairs.csv"},  pairs optional unless the metric needs them
      "settings": {"model": "...", "min_chars": 300, "max_chars": 800},
      "rule": {"metric": "top1_accuracy", "bound": "lower", "op": ">=", "value": 0.8},
      "prediction": {"value": 0.95, "note": "why this value is expected"},
      "rule_written": "YYYY-MM-DD",
      "fail_chance": 0.03                chance a measure as good as predicted
                                         still fails the rule at this n
    }

Rules: "bound" is "point" (the estimate, the default), "lower" or "upper"
(the 95% interval's bounds, for metrics that have one); "op" is one of
>=, >, <=, <. A rule that no value of the metric could fail, or none could
pass, is rejected when the cases are loaded; for top1_accuracy, over every
outcome possible with the case's number of pairs.

A null case passes when its own rule holds and the positive case's rule
fails on the null's result. A null is scored the same way as its positive:
its settings must match the positive's, except "seed" and "bootstrap"
(for every measure; a case set that differed before is refused on load).

source_attribution cases (see source_attribution.py) ask which of two
candidate sources a target follows more closely. Each input names one text,
read as its units joined in order:

      "inputs": {"target": "<text-id>", "source_a": "<text-id>",
                 "source_b": "<text-id>", "null_a": "<text-id>",
                 "null_b": "<text-id>"},   null_X: unrelated text in X's
                                         language, the scale for z_X
      "settings": {"model": "...", "sentence_min_chars": 40,
                   "sentence_max_chars": 600, "window": 3,
                   "bootstrap": 2000, "block": 1, "seed": 0,
                   "null_method": "matched", "null_draws": 200},
      "rule": {"metric": "mean_z_diff", "bound": "lower", "op": ">", "value": 0}

Metrics: mean_z_diff (mean over target sentences of z_A - z_B, with a 95%
bootstrap interval) and share_a (share of sentences where A scores higher).
"block" > 1 resamples runs of that many consecutive sentences (a
moving-block bootstrap): neighbouring sentences tend to follow the same
source passage, so the default of 1 (sentences as independent) can give
too narrow an interval. "null_method" is how z_X is scaled: "matched"
(the default) puts X's null through the same path and best-in-window steps
as X, over "null_draws" shuffles of it cut to X's length, so an unrelated
source scores about 0; "mean" is the first version, against the null's
mean similarity, which leaves the best-in-window lift in z. A case run
before these settings existed keeps its hash only with "null_method": "mean"
written out; left out, the case is scored the new way and must raise its
version. Each null text needs at least 20 sentences, and for the matched
null at least half as many as its source.
The bench cannot compute a fail chance for these: write one estimated from
an earlier run or a simulation, and say how in a "_fail_chance" comment.

Outputs under --out (default ./bench_out):
    bench_results.csv          one row per case per run, appended, stamped
                               with toolkit version and git hash, cases-repo
                               git hash, model, seed and time, written as
                               each case finishes; a case version whose
                               rule, settings (defaults included), pairs or
                               unit texts changed since an earlier row is
                               refused
    <case-id>/matches.csv      per-unit results (pair_match), or
    <case-id>/sentences.csv    per-target-sentence z_A, z_B (source_attribution)
    <case-id>/embeddings/      embedding cache (model + chunk-text keyed)

Exit status: 0 if every case passes, 1 if any fails or the cases are invalid.
"""

import argparse
import csv
import datetime as dt
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys

import numpy as np

from . import __version__
from . import source_attribution as sa
from . import validate_pairs as vp
from .corpus import _read_text, _round, config_entries

DEFAULT_MODEL = vp.DEFAULT_EMBEDDING_MODEL
CASE_TYPES = ('pair_match', 'source_attribution', 'null')
MEASURES = ('pair_match', 'source_attribution')
OPS = ('>=', '>', '<=', '<')
BOUNDS = ('point', 'lower', 'upper')
CASE_KEYS = {'id', 'version', 'type', 'description', 'null', 'null_for', 'measure',
             'inputs', 'settings', 'rule', 'prediction', 'rule_written', 'fail_chance'}
# measure: the input roles that name texts (one id or a list, or exactly one id)
TEXT_ROLES = {
    'pair_match': {'translations': 'list', 'originals': 'list'},
    'source_attribution': {'target': 'one', 'source_a': 'one', 'source_b': 'one',
                           'null_a': 'one', 'null_b': 'one'},
}
# roles that may name the same text (two sources in one language share a null)
SHAREABLE = {'source_attribution': {'null_a', 'null_b'}}
INPUT_KEYS = {'pair_match': {'translations', 'originals', 'pairs'},
              'source_attribution': set(TEXT_ROLES['source_attribution'])}
SETTING_DEFAULTS = {
    'pair_match': {'model': DEFAULT_MODEL, 'min_chars': vp.DEFAULTS['min_chars'],
                   'max_chars': vp.DEFAULTS['max_chars']},
    'source_attribution': dict({'model': DEFAULT_MODEL}, **sa.DEFAULTS),
}
# setting: lowest allowed whole number (the model is checked apart)
SETTING_FLOORS = {'min_chars': 0, 'max_chars': 1, 'sentence_min_chars': 0,
                  'sentence_max_chars': 1, 'window': 0, 'bootstrap': 100, 'block': 1,
                  'seed': 0, 'null_draws': 20}
# settings that take one of a set of names (the model is checked apart)
SETTING_CHOICES = {'null_method': sa.NULL_METHODS}

# metric: (needs pairs, has an interval, lowest value, highest value)
METRICS = {
    'top1_accuracy':        (True, True, 0.0, 1.0),
    'median_expected_rank': (True, False, 1.0, math.inf),
    'median_margin':        (False, False, 0.0, 2.0),
    'median_best_score':    (False, False, -1.0, 1.0),
    'mean_z_diff':          (False, True, -math.inf, math.inf),
    'share_a':              (False, False, 0.0, 1.0),
}
METRIC_MEASURE = {'top1_accuracy': 'pair_match', 'median_expected_rank': 'pair_match',
                  'median_margin': 'pair_match', 'median_best_score': 'pair_match',
                  'mean_z_diff': 'source_attribution', 'share_a': 'source_attribution'}
RESULT_COLUMNS = (
    'run_at', 'case', 'version', 'type', 'null_for', 'metric', 'bound', 'value',
    'interval_low', 'interval_high', 'n', 'rule', 'passed', 'margin_to_rule',
    'positive_rule_on_null', 'fail_chance_written', 'fail_chance_computed', 'model',
    'seed', 'xlt_version', 'xlt_git', 'cases_git', 'case_hash',
)


# ---------------------------------------------------------------------------
# Rules (pure)
# ---------------------------------------------------------------------------

def rule_text(rule):
    bound = rule.get('bound', 'point')
    name = rule['metric'] if bound == 'point' else f"{rule['metric']} ({bound} bound)"
    return f"{name} {rule['op']} {rule['value']}"


def holds(x, op, value):
    return {'>=': x >= value, '>': x > value, '<=': x <= value, '<': x < value}[op]


def margin_to_rule(x, op, value):
    """Signed distance from the threshold; positive on the passing side."""
    return x - value if op in ('>=', '>') else value - x


def rule_range_problem(rule):
    """
    None if the rule can both pass and fail over the metric's range, else
    why not. The range is closed at both ends ([0, 1] for accuracy).
    """
    _, _, lo, hi = METRICS[rule['metric']]
    op, v = rule['op'], rule['value']
    always = {'>=': v <= lo, '>': v < lo, '<=': v >= hi, '<': v > hi}[op]
    never = {'>=': v > hi, '>': v >= hi, '<=': v < lo, '<': v <= lo}[op]
    if always:
        return f'"{rule_text(rule)}" holds for every possible value, so it cannot fail'
    if never:
        return f'"{rule_text(rule)}" holds for no possible value, so it cannot pass'
    return None


def outcomes_problem(rule, n):
    """
    For top1_accuracy with n known pairs: None if some number right in 0..n
    passes the rule and some fails it, else why not. Interval bounds are
    narrower in reach than the estimate (with 20 of 20 right the Wilson
    lower bound is 0.84), so a rule within [0, 1] can still be out of reach.
    """
    if rule['metric'] != 'top1_accuracy' or not n:
        return None
    bound = rule.get('bound', 'point')
    results = []
    for k in range(n + 1):
        x = k / n if bound == 'point' else vp.wilson_interval(k, n)[0 if bound == 'lower' else 1]
        results.append(holds(x, rule['op'], rule['value']))
    if all(results):
        return (f'"{rule_text(rule)}" holds for every outcome with {n} known pairs, so it '
                'cannot fail')
    if not any(results):
        best = max(k / n if bound == 'point' else
                   vp.wilson_interval(k, n)[0 if bound == 'lower' else 1]
                   for k in range(n + 1)) if rule['op'] in ('>=', '>') else None
        reach = f' (the highest it can reach is {best:.3f})' if best is not None else ''
        return (f'"{rule_text(rule)}" holds for no outcome with {n} known pairs, so it '
                f'cannot pass{reach}')
    return None


def judged_value(result, rule):
    """The number the rule is applied to: the estimate or an interval bound."""
    metric = result[rule['metric']]
    bound = rule.get('bound', 'point')
    if bound == 'point':
        return metric['value']
    return metric['interval'][0 if bound == 'lower' else 1]


def binom_pmf(n, p):
    return [math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]


def computed_fail_chance(rule, n, p):
    """
    For top1_accuracy: the chance that a measure whose true accuracy is p
    fails the rule with n known pairs (binomial over k right). None for
    metrics without a sampling model here.
    """
    if rule['metric'] != 'top1_accuracy' or not n or p is None or not 0 <= p <= 1:
        return None
    bound = rule.get('bound', 'point')
    fail = 0.0
    for k, prob in enumerate(binom_pmf(n, p)):
        if bound == 'point':
            x = k / n
        else:
            x = vp.wilson_interval(k, n)[0 if bound == 'lower' else 1]
        if not holds(x, rule['op'], rule['value']):
            fail += prob
    return fail


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------

def _natural_key(name):
    return [int(p) if p.isdigit() else p for p in re.split(r'(\d+)', name)]


def _as_list(value):
    return [value] if isinstance(value, str) else value


def text_units_dir(root, text_id):
    return os.path.join(root, 'texts', text_id, 'units')


def load_units(root, text_id):
    """Items as the corpus loaders give them: group = text id, item_num = unit id."""
    items = []
    for path in sorted(glob.glob(os.path.join(text_units_dir(root, text_id), '*.txt'))):
        items.append({'group': text_id, 'item_num': os.path.splitext(os.path.basename(path))[0],
                      'path': path, 'text': _read_text(path)})
    return items


def data_digest(case, root):
    """
    SHA-256 over the case's pairs file and every unit file of its input
    texts (relative name and bytes), so an edited pair or unit text counts
    as a change to the case.
    """
    h = hashlib.sha256()
    inputs = config_entries(case.get('inputs') or {})
    if 'pairs' in INPUT_KEYS.get(_measure(case), ()) and inputs.get('pairs'):
        h.update(b'pairs\0')
        with open(os.path.join(case['_dir'], inputs['pairs']), 'rb') as f:
            h.update(f.read())
    for role in TEXT_ROLES.get(_measure(case), {}):
        for text_id in _as_list(inputs.get(role)) or []:
            for path in sorted(glob.glob(os.path.join(text_units_dir(root, text_id), '*.txt'))):
                h.update(f'\0{role}\0{text_id}/{os.path.basename(path)}\0'.encode('utf-8'))
                with open(path, 'rb') as f:
                    h.update(f.read())
    return h.hexdigest()


def case_hash(case, root):
    """
    Hash of the pre-registered parts: the rule, prediction, inputs, the
    settings with defaults filled in, and the contents of the data.
    Changing any of them needs a new version.
    """
    keep = {k: case.get(k) for k in ('type', 'measure', 'null', 'null_for', 'inputs',
                                     'rule', 'prediction', 'fail_chance', 'rule_written')}
    settings = dict(case.get('_settings') or {})
    if settings.get('null_method') == 'mean':
        # the first scoring, from before these settings existed: hashed as it was
        # then, so a case written for it still matches its earlier runs
        settings.pop('null_method'); settings.pop('null_draws', None)
    keep['settings'] = settings
    keep['data'] = data_digest(case, root)
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode('utf-8')).hexdigest()[:16]


def read_cases(root):
    """{case id: case dict} for every cases/*/case.json; JSON errors raise ValueError."""
    cases = {}
    for path in sorted(glob.glob(os.path.join(root, 'cases', '*', 'case.json'))):
        try:
            with open(path, encoding='utf-8-sig') as f:
                case = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f'{path}: not valid JSON ({e})') from e
        if not isinstance(case, dict):
            raise ValueError(f'{path}: a case must be a JSON object')
        case = config_entries(case)
        case['_dir'] = os.path.dirname(path)
        case['_folder'] = os.path.basename(case['_dir'])
        cases[case['_folder']] = case
    return cases


def _measure(case):
    return case.get('type') if case.get('type') != 'null' else case.get('measure')


def null_ids(case):
    """A positive case's null case ids, as a list ("null" is one id or a list)."""
    nulls = case.get('null')
    if isinstance(nulls, str):
        return [nulls]
    return [x for x in nulls if isinstance(x, str)] if isinstance(nulls, list) else []


def check_case(case, root, problems, warnings):
    """Append every problem with one case (cross-case links are checked later)."""
    where = f'case "{case["_folder"]}"'
    for key in case:
        if not key.startswith('_') and key not in CASE_KEYS:
            warnings.append(f'{where}: "{key}" is not a known key and is ignored')

    if case.get('id') != case['_folder']:
        problems.append(f'{where}: "id" must be the folder name "{case["_folder"]}", '
                        f'got {case.get("id")!r}')
    v = case.get('version')
    if not isinstance(v, int) or isinstance(v, bool) or v < 1:
        problems.append(f'{where}: "version" must be a whole number of at least 1, got {v!r}')
    if case.get('type') not in CASE_TYPES:
        problems.append(f'{where}: "type" must be one of {", ".join(CASE_TYPES)}, '
                        f'got {case.get("type")!r}')
        return
    if not isinstance(case.get('description'), str) or not case['description'].strip():
        problems.append(f'{where}: "description" is required')

    if case['type'] == 'null':
        if case.get('measure') not in MEASURES:
            problems.append(f'{where}: a null case needs "measure", one of '
                            f'{", ".join(MEASURES)}, got {case.get("measure")!r}')
            return
        if not isinstance(case.get('null_for'), str):
            problems.append(f'{where}: a null case needs "null_for", the id of the case it '
                            'checks')
        if 'null' in case:
            problems.append(f'{where}: a null case has no "null" of its own')
    else:
        nulls = case.get('null')
        if not (isinstance(nulls, str) or (isinstance(nulls, list) and nulls and
                                           all(isinstance(x, str) for x in nulls))):
            problems.append(f'{where}: "null" is required, the id of a null case that must '
                            'fail this case\'s rule, or a list of them')
        elif isinstance(nulls, list) and len(set(nulls)) < len(nulls):
            problems.append(f'{where}: "null" names a case more than once')
        for key in ('null_for', 'measure'):
            if key in case:
                problems.append(f'{where}: "{key}" belongs to null cases only')

    # inputs
    measure = _measure(case)
    inputs = case.get('inputs')
    has_pairs = False
    if not isinstance(inputs, dict):
        problems.append(f'{where}: "inputs" must be an object')
    else:
        inputs = config_entries(inputs)
        for key in inputs:
            if key not in INPUT_KEYS[measure]:
                warnings.append(f'{where}: inputs["{key}"] is not a known key for '
                                f'{measure} and is ignored')
        seen = {}
        for role, kind in TEXT_ROLES[measure].items():
            ids = _as_list(inputs.get(role))
            if kind == 'one' and not (isinstance(inputs.get(role), str) and inputs[role]):
                problems.append(f'{where}: inputs["{role}"] must be one text id')
                continue
            if not ids or not isinstance(ids, list) or \
                    not all(isinstance(t, str) and t for t in ids):
                problems.append(f'{where}: inputs["{role}"] must be a text id or a list of '
                                'text ids')
                continue
            for t in ids:
                if t in seen and {seen[t], role} != SHAREABLE.get(measure):
                    problems.append(f'{where}: text "{t}" is in both {seen[t]} and {role}'
                                    if seen[t] != role else
                                    f'{where}: text "{t}" is listed twice in {role}')
                seen[t] = role
                if not glob.glob(os.path.join(text_units_dir(root, t), '*.txt')):
                    problems.append(f'{where}: text "{t}" has no units: expected .txt files '
                                    f'in {text_units_dir(root, t)}')
                elif measure == 'source_attribution':
                    names = [os.path.basename(x) for x in
                             glob.glob(os.path.join(text_units_dir(root, t), '*.txt'))]
                    if sorted(names) != sorted(names, key=_natural_key):
                        problems.append(f'{where}: the units of text "{t}" are joined in file '
                                        'name order, which is not their numeric order (2.txt '
                                        'would follow 10.txt): pad the numbers with zeros '
                                        '(02.txt, 10.txt)')
        pairs = inputs.get('pairs') if 'pairs' in INPUT_KEYS[measure] else None
        if pairs is not None:
            if not isinstance(pairs, str) or not pairs.strip() or os.path.isabs(pairs):
                problems.append(f'{where}: inputs["pairs"] must be a file name in the case '
                                f'folder, got {pairs!r}')
            elif not os.path.isfile(os.path.join(case['_dir'], pairs)):
                problems.append(f'{where}: pairs file not found: '
                                f'{os.path.join(case["_dir"], pairs)}')
            else:
                try:
                    case['_pairs'] = vp.read_pairs(os.path.join(case['_dir'], pairs))
                    has_pairs = True
                except ValueError as e:
                    problems.append(f'{where}: {e}')

    # settings
    s = case.get('settings', {})
    if not isinstance(s, dict):
        problems.append(f'{where}: "settings" must be an object')
        s = {}
    s = config_entries(s)
    defaults = SETTING_DEFAULTS[measure]
    for key in s:
        if key not in defaults:
            warnings.append(f'{where}: settings["{key}"] is not a known key for {measure} '
                            'and is ignored')
    merged = dict(defaults, **{k: v for k, v in s.items() if k in defaults})
    if not isinstance(merged['model'], str) or not merged['model'].strip():
        problems.append(f'{where}: settings["model"] must be a model name')
    for key, x in merged.items():
        if key == 'model':
            continue
        if key in SETTING_CHOICES:
            if x not in SETTING_CHOICES[key]:
                problems.append(f'{where}: settings["{key}"] must be one of '
                                f'{", ".join(SETTING_CHOICES[key])}, got {x!r}')
            continue
        low = SETTING_FLOORS[key]
        if not isinstance(x, int) or isinstance(x, bool) or x < low:
            problems.append(f'{where}: settings["{key}"] must be a whole number of at least '
                            f'{low}, got {x!r}')
    for lo, hi in (('min_chars', 'max_chars'), ('sentence_min_chars', 'sentence_max_chars')):
        if isinstance(merged.get(lo), int) and isinstance(merged.get(hi), int) and \
                merged[hi] < merged[lo]:
            problems.append(f'{where}: settings["{hi}"] is below ["{lo}"]')
    case['_settings'] = merged

    # rule
    rule = case.get('rule')
    if not isinstance(rule, dict):
        problems.append(f'{where}: "rule" must be an object {{metric, bound, op, value}}')
    else:
        rule = config_entries(rule)
        case['rule'] = rule
        ok = True
        if rule.get('metric') not in METRICS:
            problems.append(f'{where}: rule["metric"] must be one of {", ".join(METRICS)}, '
                            f'got {rule.get("metric")!r}')
            ok = False
        if rule.get('bound', 'point') not in BOUNDS:
            problems.append(f'{where}: rule["bound"] must be one of {", ".join(BOUNDS)}')
            ok = False
        if rule.get('op') not in OPS:
            problems.append(f'{where}: rule["op"] must be one of {", ".join(OPS)}')
            ok = False
        value = rule.get('value')
        if not isinstance(value, (int, float)) or isinstance(value, bool) or \
                not math.isfinite(value):
            problems.append(f'{where}: rule["value"] must be a number')
            ok = False
        for key in rule:
            if key not in ('metric', 'bound', 'op', 'value'):
                warnings.append(f'{where}: rule["{key}"] is not a known key and is ignored')
        if ok and METRIC_MEASURE[rule['metric']] != measure:
            problems.append(f'{where}: {rule["metric"]} is a {METRIC_MEASURE[rule["metric"]]} '
                            f'metric, not one of {measure}')
            ok = False
        if ok:
            needs_pairs, has_interval, _, _ = METRICS[rule['metric']]
            if rule.get('bound', 'point') != 'point' and not has_interval:
                problems.append(f'{where}: {rule["metric"]} has no interval, so rule["bound"] '
                                'must be "point"')
            if needs_pairs and not has_pairs and isinstance(inputs, dict):
                problems.append(f'{where}: {rule["metric"]} needs known pairs '
                                '(inputs["pairs"])')
            reason = rule_range_problem(rule) or \
                outcomes_problem(rule, len(case.get('_pairs') or {}))
            if reason:
                problems.append(f'{where}: the rule {reason}')
            else:
                case['_rule_ok'] = True

    # pre-registration
    pred = case.get('prediction')
    if not isinstance(pred, dict) or not isinstance(pred.get('value'), (int, float)) or \
            isinstance(pred.get('value'), bool):
        problems.append(f'{where}: "prediction" must be an object with a numeric "value" '
                        '(the metric value expected) and optionally a "note"')
    written = case.get('rule_written')
    try:
        day = dt.date.fromisoformat(written) if isinstance(written, str) else None
    except ValueError:
        day = None
    if day is None:
        problems.append(f'{where}: "rule_written" must be a date YYYY-MM-DD, got {written!r}')
    elif day > dt.date.today():
        problems.append(f'{where}: "rule_written" ({written}) is in the future')
    fc = case.get('fail_chance')
    if not isinstance(fc, (int, float)) or isinstance(fc, bool) or not 0 <= fc <= 1:
        problems.append(f'{where}: "fail_chance" is required, a number from 0 to 1: the '
                        'chance that a measure as good as predicted still fails the rule '
                        'at this n')


def check_links(cases, problems):
    """Every positive names a null that names it back; the null reruns its measure."""
    for cid, case in cases.items():
        for nid in (null_ids(case) if case.get('type') in MEASURES else []):
            null = cases.get(nid)
            if null is None:
                problems.append(f'case "{cid}": its null case "{nid}" is not in cases/')
            elif null.get('type') != 'null':
                problems.append(f'case "{cid}": "{nid}" is not a null case')
            elif null.get('null_for') != cid:
                problems.append(f'case "{cid}": its null "{nid}" has null_for '
                                f'{null.get("null_for")!r}, not "{cid}"')
        if case.get('type') == 'null' and isinstance(case.get('null_for'), str):
            pos = cases.get(case['null_for'])
            if pos is None:
                problems.append(f'case "{cid}": null_for "{case["null_for"]}" is not in '
                                'cases/')
                continue
            if pos.get('type') == 'null':
                problems.append(f'case "{cid}": null_for "{case["null_for"]}" is itself a '
                                'null case')
                continue
            if cid not in null_ids(pos):
                problems.append(f'case "{cid}": "{case["null_for"]}" names {pos.get("null")!r} '
                                f'as its null, not "{cid}"')
            ns, ps = case.get('_settings') or {}, pos.get('_settings') or {}
            differ = sorted(k for k in set(ns) | set(ps)
                            if k not in FREE_NULL_SETTINGS and ns.get(k) != ps.get(k))
            if differ and case.get('measure') == pos.get('type'):
                problems.append(f'case "{cid}": its settings differ from its positive '
                                f'"{case["null_for"]}" in {", ".join(differ)}; a null must be '
                                'scored the same way (only seed and bootstrap may differ)')
            if case.get('measure') != pos.get('type'):
                problems.append(f'case "{cid}": measure {case.get("measure")!r} differs from '
                                f'the positive case\'s type {pos.get("type")!r}')
            prule = pos.get('rule') if pos.get('_rule_ok') else None
            if prule and METRICS[prule['metric']][0] and '_pairs' not in case:
                problems.append(f'case "{cid}": the positive rule uses {prule["metric"]}, '
                                'which needs known pairs, so this null needs inputs["pairs"] '
                                'too')


# settings that may differ between a positive case and its nulls: they change
# the draw, not the scale the result is on
FREE_NULL_SETTINGS = {'seed', 'bootstrap'}


def check_sentence_counts(case, root, problems):
    """
    For a source_attribution case, the sentence counts its scoring needs,
    checked before anything is embedded: each null at least
    MIN_NULL_SENTENCES, and with the matched null, each null at least
    1/MAX_SOURCE_TO_NULL of its source and a window narrower than the source.
    """
    if _measure(case) != 'source_attribution':
        return
    s, inputs = case['_settings'], config_entries(case['inputs'])
    n = {role: len(sa.sentences(_whole_text(root, inputs[role]), s['sentence_min_chars'],
                                s['sentence_max_chars']))
         for role in TEXT_ROLES['source_attribution']}
    where = f'case "{case["id"]}"'
    if n['target'] < 2:
        problems.append(f'{where}: the target ("{inputs["target"]}") has {n["target"]} sentences '
                        f'of at least {s["sentence_min_chars"]} characters; it needs 2')
    for x in ('a', 'b'):
        src, null = n[f'source_{x}'], n[f'null_{x}']
        sid, nid = inputs[f'source_{x}'], inputs[f'null_{x}']
        if src < 2:
            problems.append(f'{where}: source_{x} ("{sid}") has {src} sentences; it needs 2')
        if null < sa.MIN_NULL_SENTENCES:
            problems.append(f'{where}: null_{x} ("{nid}") has {null} sentences of at least '
                            f'{s["sentence_min_chars"]} characters; it needs '
                            f'{sa.MIN_NULL_SENTENCES}, so that each target sentence\'s z has a '
                            'stable mean and sd')
        elif s['null_method'] == 'matched' and src > sa.MAX_SOURCE_TO_NULL * null:
            problems.append(f'{where}: source_{x} ("{sid}") has {src} sentences and null_{x} '
                            f'("{nid}") {null}: the matched null needs at least '
                            f'1/{sa.MAX_SOURCE_TO_NULL:g} as many, or z comes out high')
        if s['null_method'] == 'matched' and 2 <= src <= 2 * s['window'] + 1:
            problems.append(f'{where}: the window ({2 * s["window"] + 1} sentences) covers all '
                            f'of source_{x} ("{sid}", {src}), so the matched null has no spread')


def load_cases(root, only=None):
    """
    Load, validate and select cases. Returns (cases to run, in order, all
    cases, warnings); raises ValueError listing every problem.
    """
    if not os.path.isdir(os.path.join(root, 'cases')):
        raise FileNotFoundError(f'no cases/ folder in {root}')
    cases = read_cases(root)
    if not cases:
        raise ValueError(f'no cases/*/case.json found in {root}')
    problems, warnings = [], []
    for case in cases.values():
        check_case(case, root, problems, warnings)
    check_links(cases, problems)
    if not problems:   # the texts are there and the settings sound: count sentences
        for case in cases.values():
            check_sentence_counts(case, root, problems)
    if problems:
        raise ValueError('the cases have problems:\n  ' + '\n  '.join(problems))

    if only:
        unknown = [c for c in only if c not in cases]
        if unknown:
            raise ValueError(f'--only names unknown cases: {", ".join(unknown)}')
        picked = set(only)
        for cid in only:   # a positive brings its nulls and a null its positive's rule
            if cases[cid].get('type') == 'null':
                picked.add(cases[cid].get('null_for'))
            else:
                picked.update(null_ids(cases[cid]))
        selected = [c for c in cases if c in picked]
    else:
        selected = list(cases)
    return [cases[c] for c in selected], cases, warnings


def check_history(selected, results_path, root):
    """Refuse a case version whose pre-registered parts changed since an earlier run."""
    if not os.path.isfile(results_path):
        return
    with open(results_path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    earlier = {(r['case'], r['version']): r['case_hash'] for r in rows}
    problems = []
    for case in selected:
        old = earlier.get((case['id'], str(case['version'])))
        if old and old != case_hash(case, root):
            problems.append(f'case "{case["id"]}" version {case["version"]} changed since it '
                            f'was last run (rule, inputs, settings, prediction, pairs or '
                            'texts); a changed '
                            'case is a new version: raise "version"')
    if problems:
        raise ValueError('\n  '.join(['the bench history refuses:'] + problems))


# ---------------------------------------------------------------------------
# Adapters: each returns {metric: {value, interval, n}} plus per-unit rows
# ---------------------------------------------------------------------------

def pair_match_metrics(r):
    """All pair_match metrics from a validate_pairs.match() result."""
    out = {
        'median_margin': {'value': float(np.median(r['margins'])), 'interval': None,
                          'n': len(r['margins'])},
        'median_best_score': {'value': float(np.median([b for _, b, _, _ in r['ranked']])),
                              'interval': None, 'n': len(r['ranked'])},
    }
    if r['correct'] is not None:
        known = [c for c in r['correct'] if c is not None]
        k, n = sum(known), len(known)
        out['top1_accuracy'] = {'value': k / n if n else float('nan'),
                                'interval': vp.wilson_interval(k, n), 'n': n}
        ranks = [x for x in r['expected_rank'] if x is not None]
        out['median_expected_rank'] = {'value': float(np.median(ranks)) if ranks
                                       else float('nan'), 'interval': None, 'n': len(ranks)}
    return out


def run_pair_match(case, root, case_out):
    inputs = config_entries(case['inputs'])
    s = case['_settings']
    t_texts, o_texts = _as_list(inputs['translations']), _as_list(inputs['originals'])
    t_items = [it for t in t_texts for it in load_units(root, t)]
    o_items = [it for t in o_texts for it in load_units(root, t)]
    r = vp.match(t_items, o_items, min_chars=s['min_chars'], max_chars=s['max_chars'],
                 model_name=s['model'], embed_dir=os.path.join(case_out, 'embeddings'),
                 t_label='+'.join(t_texts), o_label='+'.join(o_texts),
                 pairs=case.get('_pairs'))
    rows = []
    for i, t in enumerate(r['t_ids']):
        b, bs, ru, rs = r['ranked'][i]
        row = [t, r['o_ids'][b], _round(bs), r['o_ids'][ru], _round(rs),
               _round(r['margins'][i])]
        if r['correct'] is not None:
            row += ([r['pairs'][t], r['expected_rank'][i], r['correct'][i]]
                    if r['correct'][i] is not None else ['', '', ''])
        rows.append(row)
    header = ['translation', 'best', 'score', 'runner_up', 'runner_up_score', 'margin']
    if r['correct'] is not None:
        header += ['expected', 'expected_rank', 'correct']
    return pair_match_metrics(r), header, rows


def _whole_text(root, text_id):
    """A text's units joined in file order, as one text."""
    return '\n\n'.join(it['text'] for it in load_units(root, text_id))


def run_source_attribution(case, root, case_out):
    inputs = config_entries(case['inputs'])
    s = case['_settings']
    model = vp.get_model(s['model'])
    embed_dir = os.path.join(case_out, 'embeddings')
    sents, emb = {}, {}
    for role in TEXT_ROLES['source_attribution']:
        text_id = inputs[role]
        if text_id not in emb:
            sents[text_id] = sa.sentences(_whole_text(root, text_id), s['sentence_min_chars'],
                                          s['sentence_max_chars'])
            least = sa.MIN_NULL_SENTENCES if role in ('null_a', 'null_b') else 2
            if len(sents[text_id]) < least:
                raise ValueError(f'text "{text_id}" ({role}) has {len(sents[text_id])} '
                                 f'sentences of at least {s["sentence_min_chars"]} characters; '
                                 f'it needs {least}' + (', so that each target sentence\'s z '
                                                        'has a stable mean and sd'
                                                        if least > 2 else ''))
            print(f'  {text_id}: {len(sents[text_id])} sentences')
            emb[text_id] = sa.embed_sentences(text_id, sents[text_id], model, s['model'],
                                              embed_dir)
    T = emb[inputs['target']]
    sim = lambda role: T @ emb[inputs[role]].T
    r = sa.attribute(sim('source_a'), sim('null_a'), sim('source_b'), sim('null_b'),
                     s['window'], s['bootstrap'], s['seed'], s['block'],
                     null_method=s['null_method'], null_draws=s['null_draws'])
    n = len(r['diff'])
    metrics = {'mean_z_diff': {'value': r['mean_diff'], 'interval': r['interval'], 'n': n},
               'share_a': {'value': r['share_a'], 'interval': None, 'n': n}}
    header = ['target_sentence', 'z_a', 'z_b', 'diff', 'text']
    rows = [[i + 1, _round(a), _round(b), _round(d), sents[inputs['target']][i][:200]]
            for i, (a, b, d) in enumerate(zip(r['z_a'], r['z_b'], r['diff']))]
    return metrics, header, rows


ADAPTERS = {'pair_match': run_pair_match, 'source_attribution': run_source_attribution}
UNIT_FILES = {'pair_match': 'matches.csv', 'source_attribution': 'sentences.csv'}


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def _git_hash(path):
    try:
        head = subprocess.run(['git', '-C', path, 'rev-parse', '--short', 'HEAD'],
                              capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', path, 'status', '--porcelain'],
                               capture_output=True, text=True, check=True).stdout.strip()
        return head + ('-dirty' if dirty else '')
    except (OSError, subprocess.CalledProcessError):
        return ''


def _fmt(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ''
    return f'{x:.3f}' if isinstance(x, float) else str(x)


def judge(case, result, positive=None):
    """(passed, judged value, margin to rule, positive rule held on this result)."""
    rule = case['rule']
    x = judged_value(result, rule)
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return False, x, None, None
    passed = holds(x, rule['op'], rule['value'])
    margin = margin_to_rule(x, rule['op'], rule['value'])
    pos_held = None
    if positive is not None:
        px = judged_value(result, positive['rule'])
        pos_held = px is not None and holds(px, positive['rule']['op'],
                                            positive['rule']['value'])
        passed = passed and not pos_held
    return passed, x, margin, pos_held


def run(root, only=None, out='bench_out'):
    selected, cases, warnings = load_cases(root, only)
    for w in warnings:
        print(f'WARNING: {w}')
    os.makedirs(out, exist_ok=True)
    results_path = os.path.join(out, 'bench_results.csv')
    check_history(selected, results_path, root)

    stamp = {
        'run_at': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        'xlt_version': __version__,
        'xlt_git': _git_hash(os.path.dirname(os.path.abspath(__file__))),
        'cases_git': _git_hash(root),
    }
    rows = []
    new = not os.path.isfile(results_path)
    with open(results_path, 'a', newline='', encoding='utf-8') as results_file:
        writer = csv.DictWriter(results_file, fieldnames=RESULT_COLUMNS)
        if new:
            writer.writeheader()
            results_file.flush()
        for case in selected:
            rows.append(_run_case(case, cases, root, out, stamp))
            writer.writerow(rows[-1])   # kept even if a later case fails with an error
            results_file.flush()
    _report(rows, results_path)
    failed = [r['case'] for r in rows if r['passed'] != 'PASS']
    if failed:
        print(f'FAILED: {", ".join(failed)}')
    return 1 if failed else 0


def _run_case(case, cases, root, out, stamp):
    """Run one case; return its results row."""
    print(f'\n##### {case["id"]} (v{case["version"]}, {case["type"]}) #####')
    case_out = os.path.join(out, case['id'])
    os.makedirs(case_out, exist_ok=True)
    result, header, unit_rows = ADAPTERS[_measure(case)](case, root, case_out)
    vp._write_csv(os.path.join(case_out, UNIT_FILES[_measure(case)]), header, unit_rows)
    positive = cases[case['null_for']] if case['type'] == 'null' else None
    passed, x, margin, pos_held = judge(case, result, positive)
    rule = case['rule']
    metric = result.get(rule['metric'], {})
    interval = metric.get('interval') or (None, None)
    computed = computed_fail_chance(rule, len(case.get('_pairs') or {}),
                                    case['prediction']['value'])
    return dict(stamp, **{
        'seed': case['_settings'].get('seed', ''),   # pair_match has no random step
        'case': case['id'], 'version': case['version'], 'type': case['type'],
        'null_for': case.get('null_for', ''), 'metric': rule['metric'],
        'bound': rule.get('bound', 'point'), 'value': _fmt(metric.get('value')),
        'interval_low': _fmt(interval[0]), 'interval_high': _fmt(interval[1]),
        'n': metric.get('n', ''), 'rule': rule_text(rule),
        'passed': 'PASS' if passed else 'FAIL', 'margin_to_rule': _fmt(margin),
        'positive_rule_on_null': '' if pos_held is None else
        ('held' if pos_held else 'failed'),
        'fail_chance_written': case['fail_chance'], 'fail_chance_computed': _fmt(computed),
        'model': case['_settings']['model'], 'case_hash': case_hash(case, root),
    })


def _report(rows, results_path):
    """Print the results table and any fail-chance notes."""
    print('\n=== Bench ===')
    table = [('case', 'v', 'judged', 'rule', 'result', 'margin', 'fail chance')]
    for r in rows:
        x = r['value'] if r['bound'] == 'point' else \
            r['interval_low' if r['bound'] == 'lower' else 'interval_high']
        fc = f"{r['fail_chance_written']}" + (f" (computed {r['fail_chance_computed']})"
                                              if r['fail_chance_computed'] else '')
        result = r['passed'] + (' (positive rule held)' if r['positive_rule_on_null'] == 'held'
                                else '')
        table.append((r['case'], str(r['version']), x, r['rule'], result,
                      r['margin_to_rule'], fc))
    widths = [max(len(row[i]) for row in table) for i in range(len(table[0]))]
    for row in table:
        print('  '.join(c.ljust(w) for c, w in zip(row, widths)).rstrip())
    for r in rows:
        if r['fail_chance_computed'] and \
                abs(float(r['fail_chance_computed']) - float(r['fail_chance_written'])) > 0.05:
            print(f'NOTE: {r["case"]}: written fail_chance {r["fail_chance_written"]} differs '
                  f'from the computed {r["fail_chance_computed"]} (binomial at the predicted '
                  'value); check the case')
    print(f'\nSaved {results_path}')


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='xlt-bench', description='Run known-answer cases against their pass rules.')
    parser.add_argument('--cases', required=True,
                        help='folder holding cases/ and texts/')
    parser.add_argument('--only', default=None,
                        help='comma-separated case ids (their paired cases come along)')
    parser.add_argument('--out', default='bench_out',
                        help='output folder (default ./bench_out)')
    args = parser.parse_args(argv)
    only = [c.strip() for c in args.only.split(',') if c.strip()] if args.only else None
    try:
        status = run(os.path.abspath(args.cases), only, args.out)
    except (ValueError, FileNotFoundError, ImportError, OSError) as e:
        print(f'ERROR: {e}', file=sys.stderr)
        sys.exit(1)
    sys.exit(status)


if __name__ == '__main__':
    main()
