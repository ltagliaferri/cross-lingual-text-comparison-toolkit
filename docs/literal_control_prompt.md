# Literal-control prompt template

`xlt-departures` reports a translation's departures against a **literal
control**: a deliberately literal rendering of the source into the
translation's language. The control reproduces the source's own content
and markers and none of a translator's additions, so whatever it shows
is what any translation of the source would show, and only the
translation's excess over it is attributable to the translator.

The toolkit does not make the control and calls no language model. You
can make one by hand, with a machine-translation system, or with a large
language model given a fixed prompt like the one below. Whatever you
use, keep it fixed for every part of the source, write it down with your
results, and never give it the translation you are studying.

## Preparing the input

Split the source into numbered sentences (or short passages), one per
line: `<number><TAB><sentence>`. Long sources can be sent in parts; use
the same prompt, unchanged, for every part.

## The prompt

Replace the bracketed placeholders, then use the text verbatim.

```
You are producing a deliberately literal [TARGET LANGUAGE] rendering of a
[PERIOD, GENRE] text written in [SOURCE LANGUAGE], for use as a control in
a translation study. Read the input file. Each line is
`<number><TAB><[SOURCE LANGUAGE] sentence>`. For each line, write one
[TARGET LANGUAGE] rendering that:
- follows the source's word order and clause structure as closely as
  [TARGET LANGUAGE] grammar allows;
- renders every content word and every connective, and adds nothing (no
  glosses, hedges, explanations, rhetorical expansion, allusions or
  moralising);
- omits nothing;
- uses a plain register of [TARGET LANGUAGE] appropriate to [PERIOD], with
  [SPELLING CONVENTIONS];
- renders proper names as: [LIST OF NAME FORMS].
Do not read or use any other file, and do not consult any existing
[TARGET LANGUAGE] version of this text. Write the output file as JSON
lines, one per input line, in order:
{"n": <number>, "text": "<[TARGET LANGUAGE] rendering>"}
Output nothing else into the file.
```

## Using the output

Check that every input number appears once, in order, then join the
`text` fields (one per line, or with spaces) into a plain-text file and
add it to the study config as an ordinary corpus in the translation's
language. Name it as the pair's `literal`:

```json
"departures": {
  "pairs": [{"translation": "my_translation", "source": "my_source",
             "null": "unrelated_source_language_text", "literal": "my_literal_control"}]
}
```

`xlt-departures` checks the control itself: if it is not in sentence
mode against the source (judged against its own null, like the
translation), it prints a warning ("literal control does not align with
the source; check it") and does not use it as the floor.
