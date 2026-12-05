"""
Marker matching shared by xlt-departures and xlt-marker-rates.

A `markers` config section is {marker_type: {language_code: [entry, ...]}},
where an entry is a plain phrase or "re:<pattern>". Phrases and text are
NFC-normalized with soft hyphens removed; see compile_markers().
"""

import re
import unicodedata

from .corpus import WORD_MARKS, _check_list, config_entries

REGEX_PREFIX = 're:'
SOFT_HYPHEN = '\u00ad'


def normalize_text(text):
    """NFC with soft hyphens removed: the text markers are matched against."""
    return unicodedata.normalize('NFC', text).replace(SOFT_HYPHEN, '')


def compile_markers(markers, language):
    """
    {marker_type: [compiled regexes]} for `language`. Plain phrases make
    one regex: any of them, case-insensitive, NFC, soft hyphens removed,
    on word boundaries (letters and in-word marks), whitespace inside a
    phrase matching any whitespace. Each "re:<pattern>" entry is its own
    regex, compiled case-insensitively and multiline (so ^ and $ are the
    start and end of a line; count_markers() puts each sentence of a list
    on its own line, so in xlt-departures ^ and $ are a sentence's start
    and end, and also the wrap points of a sentence longer than
    max_sentence_chars), with no boundaries added. The prefix is lowercase
    "re:" only. Marker types with no entries in `language` match nothing.
    """
    out = {}
    word = rf'[\w{WORD_MARKS}]'
    for marker, by_lang in markers.items():
        entries = [normalize_text(p).strip() for p in by_lang.get(language, [])]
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


def _prepare(text):
    if not isinstance(text, str):
        text = '\n'.join(text)
    return normalize_text(text)


def find_markers(patterns, text, dedupe=False):
    """
    (normalized text, [(marker_type, start, end), ...]) for every
    non-empty match in `text` (a string, or a list of sentences, joined
    one per line), sorted by position. Offsets are into the normalized
    text (NFC, soft hyphens removed).

    With dedupe=True, overlapping hits of one marker type (from different
    entries of the type) count once: the hits are taken by start, longer
    first, and a hit is kept only if it starts at or after the end of the
    last one kept for its type. Hits of different types never suppress
    each other.
    """
    text = _prepare(text)
    # zero-length matches are skipped (validation rejects patterns that match
    # the empty string; this guards the ones that match it only in context)
    hits = [(m, x.start(), x.end()) for m, ps in patterns.items() for p in ps
            for x in p.finditer(text) if x.end() > x.start()]
    if dedupe:
        kept, end = [], {}
        for h in sorted(hits, key=lambda h: (h[1], -h[2], h[0])):
            if h[1] >= end.get(h[0], 0):
                kept.append(h)
                end[h[0]] = h[2]
        hits = kept
    return text, sorted(hits, key=lambda h: (h[1], h[2], h[0]))


def count_markers(patterns, text):
    """
    {marker_type: number of non-empty whole matches in `text` (a string,
    or a list of sentences, joined one per line; NFC, soft hyphens
    removed)}, summed over the type's regexes. Matches are non-overlapping
    within one regex, not across the regexes of a type: a phrase and a
    "re:" entry covering the same words count twice.
    """
    counts = {m: 0 for m in patterns}
    for m, _, _ in find_markers(patterns, text)[1]:
        counts[m] += 1
    return counts


def check_markers(markers, where, declared, problems, warnings):
    """
    Append every problem with a `markers` section (at `where`, e.g.
    'departures["markers"]') to `problems`; a language no corpus declares
    (not in `declared`) and a wrong-case regex prefix to `warnings`.
    """
    if not isinstance(markers, dict):
        problems.append(f'{where} must be an object '
                        '{marker_type: {language_code: [phrases]}}')
        return
    for marker, by_lang in config_entries(markers).items():
        key = f'{where}["{marker}"]'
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
