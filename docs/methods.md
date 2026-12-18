# Methods notes: lessons from calibration runs

These notes are lessons learned by running the toolkit's measures on cases
where the answer was already known before trusting them on cases where it
was not. Lessons 1 to 8 and 11 each cost one or more failed runs; lessons 9
and 10 are general practice that those runs depend on. They concern how to design
a study, not how to use any one command, and they apply to any corpus or
language pair.

## 1. Calibrate on a known answer first, and write the pass rule down before the run

Before reading a measure on the question you care about, run it on a case of
the same shape whose answer is known, for example a writer known to have
both translated and composed, or a translation whose source is established.
Write the pass rule (which share of test chunks must go where) and your
prediction before running it, and keep the result even if it fails. With
only a handful of test chunks, a pass rule can fail a good measure by chance;
work out that chance before the run.

Three such calibrations failed for us (lessons 2, 4 and 5), each as written in
advance. Each failure showed that the design built on that measure could not
work as stated, and we set aside the real-question results it would have
produced. A calibration that cannot fail tells you nothing.

`xlt-bench` runs such cases with the rule, prediction and fail chance written
into each case file, and refuses a rule that cannot fail (see the README).

## 2. Genre dominates function-word profiles

Function-word profiles (Burrows's Delta, the measure behind `xlt-stylometry`)
sort text by **speech versus narration** before they sort it by anything
subtler. In a two-by-two calibration on one writer (translating versus
composing, crossed with speech versus narration, 500-word chunks; the run used
a fixed function-word list, where `xlt-stylometry` takes the most frequent
words), almost none of the (few) translated-narration chunks were assigned to
the translating profile. With first- and second-person words removed, most
composed speech in the planned version was assigned to translated speech.
With them kept, nearly everything went to narration. Matching the profile
sizes rescued neither version.

So a profile taken from one genre cannot be tested against text in another.
"Text X looks like profile T" may only mean "speech looks like speech".
**Compare within one genre**: speech with speech, narration with narration.
Where the question is about one speaker's reported speech, use the other
speakers' reported speech in the same work as controls.

## 3. Marker words are often genre markers too

Hedges, glosses, interjections and similar short markers can differ several
times over between a writer's narration and the same writer's reported
speech. In the calibration above, hedges ran several times higher in
narration than in speech (on small counts in speech). A marker separates two
hands only if the difference has the same sign within each genre. Check this on the
calibration case before reading a marker rate on the real one. For the same
reason, compare one speaker's reported speech with narration only alongside
other speakers' reported speech as a control: without it, a difference may
belong to speech in general rather than to that speaker.

## 4. Profile distances lack power on short passages

Writers from the same school, period or circle share most of their
function-word habits. A short passage by a second writer, inserted into a much longer work
by a single author, could not be picked out: its chunks were not separable
from the host's under the pre-specified primary test, and one secondary cell
of twelve passed, about what chance gives. With only a handful of test chunks,
even a real difference would usually be missed, so this is a limit of the
measure at that length, not evidence that the writers are indistinguishable.
Profile distances alone will not settle questions about short passages in a closely related style. That needs
more text, or evidence of another kind (markers that pass lesson 3, the
wording against a known source, documents).

## 5. Measure at the unit where the evidence lives

Whether a translator followed one of two possible sources often shows only in
single words (a borrowed spelling, a calqued term), not in the meaning of a
sentence. When we scored the spelling similarity of each translated word to
the words of each source nearby, the test was near chance at sentence level
and clearly above chance at line level. It held up under every
variation of the threshold, window and stoplist. A sentence spanned several
lines, and more than half of all sentences overlapped some labelled passage, so
averaging to sentences washed the signal out. Sentence embeddings miss this
evidence for the same reason: they encode meaning, and here the two sources
share the meaning. We chose the line as the headline unit after seeing the
data, so it still needs a fresh check. The known answer had itself been
reached by comparing words, so the test shows the measure recovers that
judgment, not that the judgment is right.

Choose the unit of analysis, whether word, line, sentence or chunk, to match
the kind of evidence being sought. Report the choice as post hoc if the data
suggested it, and recheck it on fresh material.

## 6. Read the hits before trusting a count

A pattern can count something other than what it names. One example: a
pattern for a personal name, matched case-insensitively, also matched a common
verb with the same spelling, and most of its hits were false. Restricting it
to the capitalised form cut the rate several-fold, but nothing in the rate
itself showed the problem, and the corrected rate is still an upper bound
until the hits are read: narrowing errs both ways, dropping true hits the
transcription left lowercase and keeping false ones at the start of a
sentence. The toolkit's `re:` entries are case-insensitive, so restricting to
a capitalised form needs an inline `(?-i:...)` group, e.g.
`re:(?-i:\bWill\b)`; a plain `re:\bWill\b` still matches `will`.
Before quoting a rate, read a sample of the matches in context for every
marker and language, and narrow ambiguous forms with a `re:` entry.
`xlt-marker-rates` writes every match with its context to `marker_hits.csv`
for this.

## 7. Small counts and many comparisons

Marker counts in reported speech are often in single figures. Treat a rate
built on fewer than about five occurrences as an illustration. Correct for
the number of comparisons: with half a dozen marker types and several group
pairs, a few raw p values below 0.05 are expected by chance alone. In one
run with dozens of comparisons, none of the contrasts involving the group of
interest survived Holm's correction, although some had raw p below 0.05; the
few that did survive were not the question asked. With very few chunks per
group, a chunk-level permutation p has a floor (2 against 3 chunks allow only
10 splits, so p cannot fall below about 0.1), so a null result can be
guaranteed by design. The p is the screen; the interval of the difference is
rough, and wide when a group has few chunks. Read the hits.
`xlt-marker-rates` reports the difference interval and a Holm-adjusted p
(`permutation_p_holm`) for each comparison in `marker_comparisons.csv`.

## 8. What the source holds fixed

When a text is a translation of a known source, the source holds the content
fixed. Departures from it (additions, omissions, rewrites, added markers) are
then evidence of the translator's habits. But this holds only if the pair is
close enough to compare unit by unit, and only if the departure exceeds what
a literal rendering of the same source would show. `xlt-departures` checks
both: a closeness gate against an unrelated null text, and an optional
literal control (see
[literal_control_prompt.md](literal_control_prompt.md)). The same logic
extends to wording measures: the baseline for added *markers* is a literal
translation of the same source, not another text. For rewrites
`xlt-departures` uses the unrelated null by default (`rewrite_floor`),
because a literal control sits too close to its source to serve as a floor.

The general move: when author, language and genre coincide (each author
wrote in only one language, or only one genre), look for passages that hold
one of them fixed. A translation with a known source holds the language and
the writer fixed, so every departure from the source belongs to the
translator.

## 9. Cross-lingual embeddings find parallels, not voice

Multilingual sentence encoders such as LaBSE are trained to give a sentence
and its translation the same vector, so they tend to discard much of the
habits of expression that authorship rests on. Across languages their
similarities track topic and genre more than voice. Use them to find translations and parallel passages
(`xlt-parallel-passages`, the alignment in `xlt-departures`), not to measure
whose voice a passage is in.

## 10. Check OCR against the page images before any analysis

A critical edition's apparatus, running heads, facing-page margins and
photographs taken at an angle all leak into raw OCR, and a two-column page
can come out interleaved. Every one of these changes word counts and can
create or hide markers. Correct the text against the page images before any
run, and keep a note of what was corrected. A file someone has already
"corrected" by hand can be worse than the raw output, so check it too.

## 11. Two independent witnesses are not a translation pair

When two writers each report the same events or sayings independently, with
neither copying the other, a passage search between them finds little.
`xlt-parallel-passages` looks for runs of close matches, which is what
translation produces; independent reports paraphrase, reorder and select, so
they rarely give runs. In one same-language run between two such witnesses
(about 900 source sentences), no passage formed at the default threshold,
and the highest single matches were mostly scripture that both writers
quote, not anything either reported. Of the sayings known to occur in both,
only one ranked in the top 5% of matches; the others ranked among unrelated
pairs. Shared quotation outranks shared reporting because a quotation keeps
its wording and a report does not.

So a null passage result between independent witnesses does not mean they
share nothing. To find the same saying in two witnesses, start from a list
of candidate sayings or episodes (from the scholarship, or from reading one
witness) and search the other for each, by keyword or by embedding one
sentence at a time, then read the pairs side by side. Remove or flag shared
quotations (scripture, liturgy, proverbs) before ranking matches, or they
fill the top of the list.
