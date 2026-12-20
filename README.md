# xlt: Cross-Lingual Text Comparison Toolkit

Installed as the `xlt-toolkit` package; imported as `xlt`; every command is
`xlt-*`.

A pipeline for comparing texts across language boundaries, using
multilingual sentence embeddings to bridge languages that break
traditional stylometry (function-word counting requires a shared lexicon;
embeddings don't). Within a single language, it also offers that
stylometry (`xlt-stylometry`: Burrows's and Cosine Delta, General
Imposters), as the same-language complement to the cross-lingual tools.
Built for cross-lingual authorship questions, but the
underlying tools — embedding-space clustering, bilingual concept
frequency, cross-lingual dependency comparison, topic modeling — apply
just as well to translation studies, genre comparison, or dating texts.

Every path, language model, stopword list, and domain-specific term list is
driven by a JSON study config — nothing about the corpus or its languages
is hardcoded into the scripts. Point `--config` at your own JSON file,
following the schema described below, to run the pipeline on your own
corpus and language pair. Nothing here is specific to historical text: the
underlying embedding model was trained predominantly on modern text, so a
modern cross-lingual question is, if anything, an easier case than the
historical-language one this toolkit was built for.

## What's included

The pipeline code, a config template to copy, and two example stopword
lists — no corpus, no results, no figures. To use it, write a study
config (see **Config** below) and supply your own corpus.

```
cross-lingual-text-comparison-toolkit/
├── pyproject.toml
├── config/
│   └── template_study.json         # copy this to start your own study
├── src/
│   └── xlt/
│       ├── *.py                    # the pipeline — see table below
│       └── stopwords/*.txt         # example lists, installed with the package
└── tests/
```

Running a script creates `results/`, `visualizations/`, and `embeddings/`
in the current working directory — pass `--output-root` (or set
`output.root` in the config) to put them elsewhere. `--output-root` wins
over `output.root`.

| Module | Installed command | Purpose |
|---|---|---|
| `corpus.py` | *(library, no CLI)* | Config-driven text loading, tokenization, stopwords, config validation |
| `metrics.py` | *(library, no CLI)* | Corpus-independent measures (TTR/MATTR, Dunning G², cluster counts, dependency-label variants) — no plotting or NLP imports |
| `embed.py` | *(library, no CLI)* | Chunking, embedding, similarity/permutation-test helpers, embedded-corpus registry |
| `embed_corpus.py` | `xlt-embed-corpus` | Builds chunked corpus JSON + cached embeddings for every corpus in the config — needed only by `analysis_a_umap.py` and `analysis_b_topics.py` |
| `term_frequency.py` | `xlt-term-frequency` | Normalized frequency of configured term clusters: single work vs. dated collection |
| `lexical_richness.py` | `xlt-lexical-richness` | Type-token ratio and MATTR (moving-average TTR) |
| `adjective_window.py` | `xlt-adjective-window` | Adjectives co-occurring within a token window of configured anchor terms (spaCy) |
| `dependency_parsing.py` | `xlt-dependency-parsing` | Dependency-parse patterns around configured agents/verbs (spaCy) |
| `cross_corpus_frequency.py` | `xlt-cross-corpus-frequency` | Bilingual concept-cluster frequency + Dunning log-likelihood across languages |
| `cross_corpus_dependency.py` | `xlt-cross-corpus-dependency` | Cross-lingual dependency comparison (spaCy for the primary language, Stanza for the comparison language) |
| `analysis_a_umap.py` | `xlt-analysis-umap` | Embedding-space clustering by author/work, UMAP projection, permutation test |
| `analysis_b_topics.py` | `xlt-analysis-topics` | Cross-lingual topic modeling (BERTopic over the embedding space) |
| `stylometry.py` | `xlt-stylometry` | Same-language stylometry: most-frequent-word Delta between groups, leave-one-out attribution, General Imposters verification, rolling Delta |
| `parallel_passages.py` | `xlt-parallel-passages` | Cross-lingual parallel-passage search: best match for every source sentence in the target corpora, merged into passages and aligned sentence by sentence |
| `departures.py` | `xlt-departures` | Translator departures behind a closeness gate: is a translation close enough to its source (against an unrelated null) to compare sentence by sentence or episode by episode, and what it adds, drops or rewrites beyond a literal control |
| `marker_rates.py` | `xlt-marker-rates` | Rates per 10,000 words of short marker words and phrases (hedges, glosses, interjections, ...) in groups of corpora, with bootstrap CIs, permutation tests between groups and every hit in context |
| `validate_pairs.py` | `xlt-validate-pairs` | Translation-pair matching: finds each translated text's original among a collection of candidates, with the margin over the runner-up; with a file of known pairs, reports top-1 accuracy, so you can check the model finds translations in your corpus before trusting it |
| `bench.py` | `xlt-bench` | Known-answer bench: runs a folder of cases whose answer is known (translation-pair matching, source attribution), each with a pass rule written before the run and a paired null that must fail it; appends stamped results and exits 1 if any case fails |
| `source_attribution.py` | *(library, used by `xlt-bench`)* | Which of two candidate sources a target follows more closely: per target sentence, the best match near its place on each alignment path, as a z against unrelated text in that source's language; the mean difference with a bootstrap interval |
| `markers.py` | *(library, no CLI)* | Marker phrase/regex matching shared by `xlt-departures` and `xlt-marker-rates` |

## Method

A multilingual sentence embedding model (default:
[LaBSE](https://huggingface.co/sentence-transformers/LaBSE)) maps text
chunks from any of its training languages into a shared geometric space,
trained so that semantically equivalent passages in different languages
land near each other. This makes it possible to ask distance-based
questions — do two corpora cluster together or apart, by author, work, or
period? — across a language boundary that word-frequency stylometry
cannot cross.

Before drawing conclusions from embedding distances, it's worth validating
the model on known translation pairs in your corpus (does a passage land
closer to its known translation than to unrelated passages?) — this matters
most for historical-language corpora, since these models are trained
predominantly on modern text.

Multilingual encoders truncate long input. LaBSE reads 256 word-pieces
and silently ignores the rest, and medieval Italian and Latin come to about
3.9 characters per word-piece, so chunks of 800 characters fill the window
while chunks of 1,600 lose roughly their second half (measured on a
three-corpus study: at 1,600 characters, 73 to 87 percent of chunks
overran the window; at 800, none did). The template default is therefore
`chunking.max_chars: 800`, and `xlt-embed-corpus` prints a warning with a
suggested `max_chars` for your corpus whenever chunks exceed the model's
window. Chunks are built from blank-line-separated paragraphs, never
longer than `chunking.max_chars`:
an over-long paragraph is split at sentence ends, then line breaks, then
whitespace. `chunking.min_chars` only drops a whole text shorter than
it; chunks of a longer text (the last one included) can be shorter than
`min_chars` when a paragraph break and `max_chars` force a flush; `0`
keeps everything. All of this describes
single-file corpora. In a collection corpus, items shorter than
`chunking.collection_item_min_chars` (default 200) are skipped, since very
short items give noisy embeddings; an item up to
`chunking.collection_item_split_threshold` (default 900) is kept whole, so
it can be longer than `max_chars`; and a longer item is chunked as above but
with `collection_item_min_chars` in place of `chunking.min_chars`.

**Permutation test** (`analysis_a_umap.py`). The statistic is the mean of
the two corpora's within-corpus similarities minus their between-corpus
similarity, so it does not depend on which corpus is listed first.
Corpus labels are shuffled `analysis.n_permutations` times and
p = (count + 1) / (n + 1), so p is never exactly 0. Each corpus needs at
least two chunks. Read the result with two caveats in mind: chunks of one
text are not independent (neighbours share vocabulary and topic), which
overstates significance; and the two corpora always differ in language
(and often genre), so a small p alone does not show an authorial
difference.

**Log-likelihood (G²)** (`cross_corpus_frequency.py`). The score is the
two-cell log-likelihood standard in corpus linguistics (Rayson & Garside
2000), which sums over each cluster's two observed counts rather than all
four cells of Dunning's full 2×2 table, and is signed (positive = the
primary corpus uses the cluster more). As a rough guide, compare |G²|
with chi-square at 1 df: 3.84 (p < .05), 6.63 (p < .01), 10.83
(p < .001). Those values assume independent tokens and a single test;
with many clusters, and words that cluster in real text, treat them as
lower bounds. A G² of 0 (equal rates, or no occurrences on either side) is
reported as favouring "neither".

**Stylometry (same language)** (`stylometry.py`). The embedding
analyses measure meaning, not style: LaBSE is trained to make translations
look alike, so it discards the habits of expression authorship rests on
and in practice tracks topic and genre. Stylometry measures those habits
directly, as the relative frequencies of the most frequent words (mostly
function words). It therefore only works *within one language*: every
corpus the `stylometry` section uses (and the rolling corpus) must share
one `language`, and validation says so otherwise. Use the embedding
analyses to compare across languages.

You define groups of texts in `stylometry.groups`, e.g. letters from
different periods, scribes or attributed authors. Each group's texts are
concatenated in config order (collection items in their sorted load
order), cleaned with `strip_patterns`, tokenized as everywhere else but
*without* stopword removal (function words are the signal), and cut into
consecutive samples of `sample_words` tokens. The features are the `mfw`
most frequent tokens over all samples of all groups (minus
`exclude_words`; ties broken alphabetically), as relative frequencies
per sample, z-scored over all samples (population SD; a feature with zero
SD is dropped and the count printed). Burrows's Delta is the mean
absolute difference of two z-score vectors; Cosine Delta (Smith and
Aldridge 2011; Evert et al. 2017) is their cosine distance (1 − cosine
similarity). It is the default, and the more robust of the two.
The numerical core (samples, features, Delta, attribution, General
Imposters, rolling Delta) is in `stylo_core.py`, which needs only numpy
and the standard library; `stylometry.py` adds the config, I/O and plots.

- **Distances.** Group-to-group distance is the distance between group
  centroids (the mean of a group's sample z-vectors).
- **Leave-one-out attribution.** Each sample is assigned to the nearest
  group centroid, its own group's centroid computed without it; the
  script prints the confusion matrix and accuracy. High accuracy means the
  groups are stylistically distinguishable. As is common practice, the
  z-scores are computed once over all samples, the held-out one included;
  only the centroid leaves it out.
- **General Imposters verification** (Koppel and Winter 2014; Kestemont
  et al. 2016). For each `verification` pair: in each of `iterations`
  rounds, sample `feature_fraction` of the features and as many samples
  from the `imposters` groups as the candidate has (all, if fewer). A
  questioned sample wins the round when its nearest candidate sample is
  closer than every sampled imposter. The score is wins / (iterations ×
  questioned samples), in [0, 1]; the swapped score (candidate as
  questioned) and their mean are reported too, since the two groups may
  differ in size.
- **Rolling Delta** (optional `rolling`). Windows of `window_words`
  tokens every `step_words` across one corpus, each z-scored with the
  group samples' means and SDs and compared with each reference group's
  centroid. A warning is printed if the rolling corpus is also part of a
  reference group, which inflates its closeness to that group.

Config keys (all optional except `groups`):

| Key | Meaning | Default |
|---|---|---|
| `groups` | `{group_name: [selector, ...]}`. A selector is a corpus id (the whole corpus), `"<corpus_id>:<group>"` (one configured group of a collection, e.g. `"letters:Volume1"`), or `"<corpus_id>:<group>/<item>"` (one item, its file name without `.txt`, e.g. `"letters:Volume1/017"`). Group and item selectors need a collection with `groups` | required |
| `groups_file` | CSV with a `group,selector` header whose rows add to (never replace) `groups`, for long lists. A relative path is looked for next to the config file, then under the working directory (like `stopwords_file`, without the bundled lists) | none |
| `corpora` | a restriction: the only corpus ids that selectors and `rolling.corpus` may use (each must be a configured corpus) | no restriction |
| `mfw` | number of most frequent words used as features | 200 |
| `sample_words` | tokens per sample; a trailing remainder shorter than half a sample is dropped | 2000 |
| `strip_patterns` | regular expressions removed (replaced by a space) from every text before tokenizing, after NFC normalization, with `re.MULTILINE` | `[]` |
| `exclude_words` | words never used as features (e.g. proper names, which track topic) | `[]` |
| `distance` | `"cosine_delta"` or `"burrows_delta"` | `"cosine_delta"` |
| `imposters` | groups forming the imposter pool | `[]` |
| `verification` | `[{"questioned": group, "candidate": group}, ...]`; the two must differ and neither may be an imposter; needs `imposters` | `[]` |
| `iterations` | General Imposters rounds | 100 |
| `feature_fraction` | share of features sampled per round, in (0, 1] | 0.5 |
| `rolling` | `{"corpus": id, "references": [group, ...], "window_words": 2000, "step_words": 500}` | none |
| `random_seed` | seed for every random choice | 42 |

A text assigned to two groups, or twice to one group, is a warning, not
an error, since overlapping groups can be intended; it does make the
groups look more alike.

Outputs: `results/stylometry_distances.csv` (group × group),
`results/stylometry_attribution.csv` (per sample: group, nearest group,
distance to each group; blank where a group has no other sample),
`results/stylometry_features.csv` (the MFW list with overall relative
frequency, and whether a zero SD dropped it),
`results/stylometry_verification.csv`, `results/stylometry_rolling.csv`,
`visualizations/stylometry_distances.png` (heatmap) and
`visualizations/stylometry_rolling.png`.

Cautions:

- **Editions.** Punctuation and spelling in edited historical texts are
  often the modern editor's, so the features are words only (no
  punctuation, no sentence length), and texts from different editions may
  still differ for editorial reasons.
- **Formulas.** Fixed openings and closings (a letter's salutation and
  farewell) inflate a group's consistency; strip them with
  `strip_patterns`.
- **Sample size.** Delta is unreliable below a few thousand words per
  sample (Eder 2015). A group too short for one full sample is kept as one
  short sample, with a printed warning.
- **Same language only.** See above.
- **The imposters score is a proportion, not a test.** It is not a
  p-value, and it is only as good as the imposter pool, which should match
  the questioned and candidate texts in language, period and genre as
  closely as possible. With fewer than three imposter groups or ten
  imposter samples it is weak, and the script prints a warning.

**Parallel-passage search** (`parallel_passages.py`). Finds where one
corpus (the `source`) translates, quotes or paraphrases others (the
`targets`) in another language: an author's own translation embedded in a
third work, say, or a biographer quoting a subject's letters. It reads the
raw texts with the same loaders as every other script (so
`xlt-embed-corpus` need not have run), splits each text or collection item
into blank-line-separated paragraphs and then into sentences at
`sentence_split` (whitespace collapsed, NFC), and embeds every sentence
with `embedding_model`, caching them as
`embeddings/parallel_<corpus_id>_sentences.npy` (re-embedded when the
sentences or the model change). For each source sentence it keeps the
best and runner-up target sentence across all targets by cosine
similarity, computed in blocks of 512 rows so memory stays bounded.

Matches (score ≥ `threshold`) are merged into runs separately for each
target text (the same collection item, or the same single-file corpus).
Walking the source in order, a match joins the current run into its
target text if at most `merge_gap` source sentences lie since that run's
last match (whatever those sentences matched, so a match into another
text does not end the run) and its target index moves forward by at most
`target_window` sentences (or back by one, since the two sides split
sentences differently); otherwise it starts a new run in that text, while
the old run stays open for later matches that fit it. Runs
with at least `min_passage_sentences` matches are passages. With `align`,
each passage's source span is aligned with its target span (extended by
`align_context` sentences each side, within the same target text) by a
monotonic dynamic programme over groups of 1–3 sentences per side (steps
1–1, 1–2, 2–1, 1–3, 3–1, 2–2, 2–3, 3–2), each scored as the cosine of the
joined groups' embeddings × (sentences on both sides) / 2; leaving one
sentence unaligned costs `skip_penalty`.

Config keys (all optional except `source` and `targets`):

| Key | Meaning | Default |
|---|---|---|
| `source` | corpus id whose sentences are searched for | required |
| `targets` | non-empty list of corpus ids to search in; must not include `source` | required |
| `min_sentence_chars` | sentences shorter than this are skipped | 40 |
| `max_sentence_chars` | longer sentences are wrapped (at whitespace) into pieces of at most this length; a value below `min_sentence_chars` is accepted with a warning | 600 |
| `sentence_split` | regular expression splitting a paragraph into sentences | after `.` `?` `!` `;` `:` followed by whitespace, and after `。` `！` `？` with or without whitespace |
| `location_patterns` | `{corpus_id: regex}`. A sentence's location is the last match of the regex (`re.MULTILINE`) in its text up to and including the sentence: group 1 if the regex has a group, else the whole match, e.g. chapter headings | the collection item (`group/item`), or `p<paragraph>` in a single file; also used before a pattern's first match |
| `threshold` | minimum cosine similarity for a sentence match to count as a match and join a passage (0–1) | 0.70 |
| `merge_gap` | most source sentences between two consecutive matches of one passage (counted in the source, whatever they matched; translators condense, so several source sentences in a row can fall below threshold inside a real translation) | 5 |
| `target_window` | most target sentences a passage may move forward between consecutive matches (a step back of one is allowed) | 10 |
| `min_passage_sentences` | matched source sentences a run needs to become a passage | 2 |
| `align` | align each passage sentence by sentence and write `parallel_alignment.csv` | `true` |
| `align_context` | target sentences added each side of a passage's span before aligning | 2 |
| `skip_penalty` | alignment cost of leaving one sentence unaligned | 0.35 |

Outputs: `results/parallel_sentences.csv` (one row per source sentence
in order: `source_idx, source_location, score, runner_up, margin,
target_corpus, target_location, target_idx, source_text, target_text`;
indices count sentences within each corpus), `results/parallel_passages.csv`
(`passage, source_first, source_last, source_location, n_matches,
mean_score, max_score, target_corpus, target_location, target_first,
target_last, source_text, target_text`), `results/parallel_alignment.csv`
(with `align`: `passage, unit, source_first, source_last, target_first,
target_last, similarity, source_text, target_text`; a skipped sentence
has one side empty and no similarity), `results/parallel_summary.txt`
(sentence counts, score quantiles, counts at or above 0.60–0.80, the
passages and their locations) and `visualizations/parallel_passages.png`
(the best score along the source, with the threshold and the passages
shaded). It needs the `embeddings` extra.

Reading the results: validate the settings on a known translation pair
in your corpus first, to see what scores a real translation gets with
your model and texts. Passages, runs of nearby matches into one target
text, are much stronger evidence than isolated matches; isolated
matches between about 0.70 and 0.80 are often shared formulae (stock
phrases, liturgy, scripture) rather than translation. Runs are merged per
target text, so passages into different target texts can overlap in
source span: a source passage may translate one text while a few of its
sentences also match another, as stock phrases or a second witness. A
stock phrase repeated elsewhere in the same target text can still
distort a passage: if it lands within `target_window` of the run it
joins the run, and a long enough stretch of such matches splits it. The
score measures shared meaning, not wording, so paraphrase is found as
well as translation, and a high score is not proof of translation: read
the aligned pairs.

**Translator departures** (`departures.py`). When a text is a
translation or retelling of a known source, the source holds the content
fixed, so what the translator adds, drops or changes is evidence of the
translator's own voice. A departure count means something only if the
pair really is close enough to compare unit by unit, and only if it
beats what any translation of that source would show. `xlt-departures`
checks the first with a **closeness gate** against an unrelated
**null**, and the second against a **literal control**.

Each entry of `pairs` names a `translation`, its `source`, a `null`
(unrelated text in the source's language, ideally by the same author or
in the same genre; a list of corpus ids is pooled) and optionally a
`literal` control. Texts are split into sentences exactly as in
`xlt-parallel-passages` (same keys and defaults) and embedded with
`embedding_model`, cached as `embeddings/departures_<corpus_id>_sentences.npy`.
For each comparison (translation~source, translation~null, and with a
literal control literal~source and literal~null) the gate computes:

- the **best-match distribution** (each translation sentence's highest
  cosine similarity in the other text), its median, and the share of
  sentences above the null threshold (the `null_quantile` quantile of the
  same rows' best matches in the null; chance gives a share of about
  1 − `null_quantile`);
- an **order test**: the score of the best monotonic path through the
  similarity matrix (rows: translation sentences, columns: the other
  text's; each row and column used at most once, both in order), on the
  matrix minus its median and clipped at 0, against the same matrix with
  its columns shuffled `order_permutations` times (`seed`). It reports
  the observed score, the shuffles' mean and sd, z, an empirical p,
  (k + 1) / (n + 1), and `order_d`, (observed − shuffled mean) / number
  of translation sentences: the mean gain per sentence of the true order
  over shuffled order. z grows with text length and is not comparable
  between pairs; `order_d` is the number to compare. The mode rule uses z.

A best match is a maximum over the other text's sentences, so it rises
with that text's length. **The null should have at least as many
sentences as the source.** A longer null is subsampled to the source's
length: the threshold is the mean of the quantiles over
`null_subsamples` seeded random subsets of the null's sentences, each
the source's size, and the translation~null numbers (median, share,
order z) are means over such subsets (the order test over at most 5 of
them, since each costs `order_permutations` path scores). A shorter null
cannot be made fair without more null text (subsampling the source would
remove true matches), so the script warns that the threshold is lenient
(and, with `rewrite_floor` `"null"`, that the rewrite floor is built on
the short null too), by how much the null is shorter, and marks the pair `length_matched` `no`
in `departures_gate.csv`. Pool several null corpora (a list of ids) to
reach the source's length. The literal control's comparisons are
treated the same way.

The pair is then in one of three modes:

- **sentence**: the translation~source median best match is above the
  null threshold. A close translation. With `sentence_share_min` set,
  the rule is instead that the share of best matches above the null
  threshold is at least `sentence_share_min` (no default boundary is
  given: calibrate it on pairs whose answer you know).
- **episode**: not that, but the translation~source order z is at least
  `order_z_min` while the translation~null order z stays below it. A free
  retelling: no sentence is closer to its source than to unrelated text,
  yet the story runs through the source in order. A null longer than the
  source is tested for order on random subsets of its sentences (kept in
  text order, not a contiguous stretch), which thins any in-order stretch
  in it and so makes this guard slightly weaker than a contiguous window
  would.
- **none**: neither. No claim is made.

No fixed similarity threshold is used, because none transfers between
pairs: a close translation's median best match in an *unrelated* text by
its source's author can be higher than a free retelling's in its *true*
source. Every decision is relative to the pair's own null. The summary
gives, for every pair, the share of best matches above the null
threshold beside its chance level, and the order z and `order_d`.

In **sentence mode** the whole translation is aligned with the whole
source by the same monotonic 1–3-sentence dynamic programme as
`xlt-parallel-passages` (with `skip_penalty`), and so is the literal
control. Each aligned unit is an `addition` (translation sentences with
no source), an `omission` (source sentences with no translation), a
`rewrite` (similarity below the rewrite floor) or `kept`. **Unit types
describe meaning only**: a `kept` unit has the same meaning as its
source, not the same wording, and can be freely reworded; changes of
wording are visible only through the marker counts. The aligner nearly
always prefers merging a stray sentence into a neighbouring 1:2 or 2:1
unit over skipping it, so after alignment each sentence at either end of
a multi-sentence side is scored on its own against the other side: if
it is below the rewrite floor alone and the rest of the unit is at or
above it, it is split out as an `addition` (a translation sentence) or
an `omission` (a source sentence), and the rest keeps its recomputed
similarity. Additions and omissions are therefore whole sentences; a
short clause added inside a sentence is still invisible. By default
(`rewrite_floor` `"null"`) the rewrite floor is built from the same kind
of number as the units: the translation is aligned against the null with
the same dynamic programme and `skip_penalty` (against a seeded
contiguous stretch of the null as long as the source, when the null is
longer), and the floor is the `null_quantile` quantile of those units'
similarities. A rewrite is then an aligned unit no closer to its source
than the aligner finds in unrelated text. With several null corpora their
sentences are concatenated before the stretch is taken, so it can
straddle the join between two unrelated texts. This floor is separate from
the gate's threshold (a best match over many sentences); both are
reported. It needs no literal control. With `rewrite_floor` `"literal"`
the floor is the `rewrite_quantile` quantile of the literal control's
aligned-unit similarities instead; without a usable literal control it
is that quantile of the translation's own units, so that share of units
is called a rewrite by construction (the summary says so). The null is
the default because a machine-literal control sits near the ceiling: its
low quantile can be above most of a close but human translation's units,
which would then nearly all be typed `rewrite`. The summary names the
floor used and its value.
Low-similarity units are often **misalignments** rather than rewrites:
one long sentence on one side split across groups of 1–3 sentences on
the other. Hand-check every `rewrite` before reading it as a change of
meaning. With `markers`, each marker type is counted on both
sides of each unit; a unit's *added* markers are the translation side's
count minus the source side's (never below 0), and the report gives both
the number of added markers and the number of units with one. The same
is done for the literal control against the source. Both added rates are
per 10,000 words of the *source*, one shared base, so a wordier
rendering is not undercounted against the other. Only the translation's
excess over the literal control is attributable to the translator: in
sentence mode the literal control is the floor for markers whatever
`rewrite_floor` says.

In **episode mode** the monotonic path of the order test is recovered
(by a backtrace of the same DP, so the episodes follow exactly the path
that was tested, rather than a second alignment with its own costs). The
source is cut into consecutive episodes of `episode_sentences`; each is
mapped to the span of translation sentences the path pairs with it, with
the mean similarity on the path, word counts on both sides and their
ratio. An episode with no path cell is `omitted`; translation stretches
outside every mapped span are `unmapped`. Most short unmapped stretches
are noise in the path rather than additions, so the summary counts only
stretches of at least `min_unmapped_sentences` translation sentences
(and says how many shorter ones there were); all of them are in
`departures_episodes.csv`. Episode mode cannot see additions inside a
mapped episode. The path uses each translation sentence at most once, so
a retelling with fewer sentences than the source has episodes must leave
some `omitted` even if it covers them all: when the translation has fewer
than two sentences per episode the script warns and suggests an
`episode_sentences` that gives it two. Markers are reported as whole-text
rates only: episodes are too coarse to pair markers unit by unit, and
the literal control's whole-text count is shown for reference only. In
`none` mode the literal control is not used.

**The null and the literal control.** The null must be unrelated
content: text in the source's language that the translation does *not*
translate, ideally by the source's author or in its genre, so it shares
the source's style but not its content. Never use another translation of
the same source. The literal control is a deliberately literal rendering
of the source into the translation's language, added as an ordinary
corpus: it reproduces the source's content and its own markers and none
of a translator's additions, so it is the floor. The toolkit calls no
language model; [docs/literal_control_prompt.md](docs/literal_control_prompt.md)
is a prompt template for making one. The literal control is itself put
through the gate against the null; if it is not in sentence mode the
script warns ("literal control does not align with the source; check
it") and does not use it as the floor.

Config keys (all optional except `pairs`):

| Key | Meaning | Default |
|---|---|---|
| `pairs` | non-empty list of `{translation, source, null, literal}` corpus ids; `literal` optional; `null` a corpus id or a list of ids (pooled). All ids must exist and be distinct within a pair; a `null` not in the source's language, or a `literal` not in the translation's, is a warning | required |
| `min_sentence_chars`, `max_sentence_chars`, `sentence_split` | as in `parallel_passages` | 40, 600, as there |
| `null_quantile` | sentence mode needs the translation~source median best match above this quantile of the translation~null best matches (strictly between 0 and 1); also the quantile of the null-aligned units that is the default rewrite floor | 0.95 |
| `null_subsamples` | seeded random subsets of a null longer than the source, each the source's size, over which the threshold and the translation~null numbers are averaged (the order test over at most 5) (positive integer) | 20 |
| `sentence_share_min` | if set (a number strictly between 0 and 1), sentence mode needs the share of translation~source best matches above the null threshold to be at least this, instead of the median rule | unset |
| `order_permutations` | column shuffles for the order test (at least 2) | 200 |
| `order_z_min` | order z needed for episode mode; the null's order z must stay below it | 3.0 |
| `seed` | random seed for the shuffles | 0 |
| `skip_penalty` | sentence-mode alignment cost of leaving one sentence unaligned | 0.35 |
| `rewrite_floor` | `"null"`: an aligned unit is a rewrite below the `null_quantile` quantile of the similarities of the translation's units aligned against the null (a stretch of it as long as the source); `"literal"`: below the `rewrite_quantile` quantile of the literal control's aligned-unit similarities | `"null"` |
| `rewrite_quantile` | with `rewrite_floor` `"literal"` only (ignored otherwise): the quantile of the literal control's aligned-unit similarities below which a unit is a rewrite (strictly between 0 and 1) | 0.05 |
| `episode_sentences` | source sentences per episode in episode mode | 10 |
| `min_unmapped_sentences` | episode mode: shorter unmapped stretches are written to the CSV but not counted in the summary (positive integer) | 3 |
| `markers` | `{marker_type: {language_code: [phrases]}}`, e.g. glosses or hedges per language. Matched case-insensitively (NFC, soft hyphens removed from phrases and text) on word boundaries over the raw sentence text (all tokens, no stopword removal); multi-word phrases match across any whitespace. An entry `"re:<pattern>"` is a regular expression (see below) | none |

Plain marker phrases over-count ambiguous markers. Latin *hoc est* is a
gloss ("that is") only after a comma, or opening a sentence before a
colon; elsewhere it is "this is" (*quantum hoc est mihi gratum*).
For such markers write the entry as a regular expression prefixed with
`re:` (in JSON, backslashes are doubled):

```json
"gloss": {"la": ["id est", "re:(?<=, )hoc est\\b|(?:^|(?<=[.!?] ))hoc est(?=:)"]}
```

A `re:` entry is compiled case-insensitively and matched against the NFC
text with no word boundaries added (the pattern supplies its own, e.g.
`\b`); an inline `(?-i:...)` group makes part of a pattern
case-sensitive (`re:(?-i:\bAb)\b` matches "Ab" but not "ab"). Whole matches are counted, so capture groups do not change the
count. Markers are counted over a unit's sentences (in episode mode, a
whole text's) put one sentence per line, and the pattern is compiled
multiline, so `^` and `$` match at the start and end of each sentence,
and also where a sentence longer than `max_sentence_chars` is wrapped
into pieces. Sentences are whitespace-collapsed, so there is no other
line break inside one. The prefix must be lowercase `re:` (an entry
starting `RE:` or `Re:` is matched as a plain phrase, with a validation
warning). Each `re:` entry is counted separately and added to the count of
the type's plain phrases, so do not let the entries of one marker type
overlap. A pattern that does not compile, an empty `re:`, or one that
matches the empty string (e.g. `re:(?:x)?`) is a validation error, and
zero-length matches are never counted. Each entry is trimmed of leading and trailing
whitespace before the prefix is read, so a pattern cannot end in a literal
space; use `\s` or `[ ]` instead.

Outputs (all four CSVs are written on every run, header-only when empty,
so a rerun leaves nothing stale): `results/departures_gate.csv` (one row
per pair and comparison: `pair, comparison, rows, columns, median_best,
null_threshold, share_above_threshold, order_observed, order_null_mean,
order_null_sd, order_z, order_p, order_d, length_matched, mode`, where
`mode` is the pair's and `length_matched` is `yes` when the null has at
least as many sentences as the source), `results/departures_units.csv`
(sentence-mode pairs: `pair, unit, type, source_first, source_last,
translation_first, translation_last, similarity, source_text,
translation_text`), `results/departures_episodes.csv` (episode-mode
pairs: `pair, unit, type, episode, source_first, source_last,
translation_first, translation_last, path_cells, mean_similarity,
source_words, translation_words, length_ratio, source_text,
translation_text`), `results/departures_markers.csv` (with `markers`:
`pair, mode, marker, translation_total, source_total, added,
units_with_added, added_per10k_source_words, literal_total, literal_added,
literal_units_with_added, literal_added_per10k_source_words,
excess_per10k_source_words, translation_per10k, source_per10k`; `added`
counts added markers and `units_with_added` the units with one; the
`added` and `excess` rates are per 10,000 source words, while
`translation_per10k` and `source_per10k` are whole-text rates per 10,000
words of that side; episode-mode rows have whole-text totals and rates
only), `results/departures_summary.txt` (per pair the mode and the numbers that
decided it, the share above the null threshold with its chance level,
order z and `order_d`, warnings (a null shorter than the source, too few
translation sentences per episode), the literal control's status, counts
by unit or episode type, marker excess over the literal control, and the
caveats below) and
`visualizations/departures_<pair>.png` (the translation~source
similarity matrix with the alignment or the path drawn on it), where
`<pair>` is `<translation>_vs_<source>`. Sentence indices count
sentences within each corpus. It needs the `embeddings` extra.

Caveats: unit types describe meaning only, since LaBSE (like any
sentence embedding) measures meaning, not wording, so a `kept` unit can
be freely reworded and markers are the only place wording shows; no
fixed threshold transfers between pairs; the null must be unrelated
content, not another translation of the same source; and small counts
are illustrations, not measurements. Sentence-mode
alignment of whole texts is quadratic in the number of sentences.

**Marker rates** (`marker_rates.py`). Small sets of short words and
phrases (hedges, glosses, interjections, vocatives) can show a
translator's or editor's habits of wording that embedding distances are
not designed to measure, but the frequency
scripts cannot count them: they match single tokens after stopword
removal, which drops exactly these words. `xlt-marker-rates` counts
them (no stopword removal, no lemmatising) in each
corpus's raw text as the corpus reader loads it (a collection's items in
order), with the same matching as `departures` markers: plain phrases
case-insensitively on word boundaries, multi-word phrases across any
whitespace (including line breaks), `re:<pattern>` entries as
case-insensitive regular expressions with no boundaries added (`^` and
`$` are the start and end of a line of the file; an inline `(?-i:...)`
group makes part of a pattern case-sensitive), NFC, soft hyphens
removed; see **Translator departures** above. An occurrence matched by
several entries of one marker type (a phrase and a `re:` entry for the
same words, say) is counted once: the longest match from the earliest
start. The base of every rate is the number of words: a word is a run of
letters (combining marks and joiners included); digits, punctuation,
apostrophes and hyphens separate words, so "isn't" and "well-known" are
two words each; one-letter words count; `keep_short_tokens` and stopword
lists have no effect on this command. It needs only the core install.

Words are separated by spaces and punctuation, so text written without
spaces between words (Chinese, Japanese, Thai) has a meaningless word
count and rates: a clause is one "word". Phrase entries match only
between non-letter characters, so such text needs pre-segmentation
(spaces between words); `re:` entries can match inside it, but the base
is still wrong. A group gets a warning at the top of the summary when
at least 30% of its letters are Han, Hiragana, Katakana, Thai, Lao, Khmer
or Myanmar and fewer than half of its runs of those letters between
spaces have 4 letters or fewer, not counting combining marks such as
Thai and Lao vowel and tone marks or Khmer and Myanmar dependent vowels
and stacking signs (line breaks do not end a run, so short lines join up;
punctuation cuts such text into short "words", so word length alone does
not show it; in text already segmented with spaces, most runs are that
short), or when it has at least 20 words and its
mean word is longer than 15 characters. Because line breaks do not end a run,
correctly segmented text in those scripts with one word per line also
gets the first kind of warning; the warning says so.

Groups are what get compared. A group is one or more corpora in one
language, pooled into one word stream in the order listed; by default
every corpus is its own group. To compare narration with each speaker's
speech, supply them as separate corpora (the toolkit does not extract
quotations). Each group's stream is cut into chunks of `chunk_words`
words; a final chunk of fewer than `chunk_words` / 2 words that is not
the only chunk is merged into the one before, so chunks hold 0.5 to 1.5
times `chunk_words`. The 95% confidence interval is the
percentile interval over `bootstrap` resamplings of the group's chunks
with replacement. A group with fewer than 30 chunks gets a warning: with
this few, the 95% interval covers the true rate less often than 95%
(roughly 75-85% for a bursty marker in 8-24 chunks); with bursty
markers coverage is still below 95% (roughly 88-91% in simulation) for
groups of 30-60 chunks, though no warning is given. A count below
`min_count_warning` (including 0) gets the exact two-sided Poisson
(Garwood) 95% interval instead, `chi2.ppf(0.025, 2k) / 2` (0 for k = 0)
to `chi2.ppf(0.975, 2k + 2) / 2` per `words` × 10,000, which treats
words as independent. A comparison's
two-sided permutation p uses the studentized rate difference, the
difference of the two rates divided by its standard error estimated from
each group's chunks (variance of a rate r = sum(c) / sum(w) over n chunks:
n / (n - 1) × sum((c - r w)²) / sum(w)²); it pools the
two groups' chunks and relabels them `permutations` times, each group
keeping its number of chunks (p = (1 + relabellings with |t| at least the
observed |t|) / (1 + `permutations`)). The difference also gets a 95%
interval, the Welch interval: the difference ± t × sqrt(v_a + v_b),
with the same standard error as the permutation p and t on
Welch-Satterthwaite degrees of freedom, so it widens as the chunks get
fewer. In simulation with a bursty marker and equal rates it covered
the true difference about 88-99% of the time with 2 to 29 chunks in
each group and about 92-96% with 30 to 200, as often as a percentile
bootstrap of the same chunks or more often in every setting tried. It is blank when
either group does not vary from chunk to chunk (for example, has no
matches): the interval would take that group's rate as known exactly
and come out far too narrow.
The p and the interval need 2 or more chunks in each group. Seeds
are derived from `seed` and the group and marker names, so reordering
groups or marker types in the config does not change any interval or p.

Config keys:

| Key | Meaning | Default |
|---|---|---|
| `markers` | `{marker_type: {language_code: [phrase or "re:pattern", ...]}}`, the same format as `departures` `markers`. A group's language picks its forms; a group whose language has no forms for a type is reported as "not counted" for it, not as zero | required |
| `groups` | `{group_name: [corpus_id, ...]}`; the corpora of a group must share one language | one group per corpus, named by its id |
| `comparisons` | list of `[group_a, group_b]` pairs to compare; the two groups of a pair must not share a corpus (and two corpus ids reading the same file get a warning) | none |
| `chunk_words` | words per chunk, the unit the bootstrap resamples and the permutation test relabels (positive integer) | 500 |
| `bootstrap` | bootstrap resamplings for the CI (positive integer) | 2000 |
| `permutations` | relabellings for the permutation p (positive integer) | 2000 |
| `seed` | random seed (non-negative integer) | 0 |
| `min_count_warning` | a count below this is flagged `small` (non-negative integer) | 5 |

Outputs (all written on every run, header-only when empty):
`results/marker_rates.csv` (one row per group and marker type:
`group, marker, language, counted, count, words, chunks, per10k, ci_low,
ci_high, small`; `counted` is `no`, with `count`, the rate and the CI
blank, when the group's language has no forms for the type; the rate and
the CI are blank when the group has no words; the CI is blank when the
group has one chunk; for a count below `min_count_warning` (or of 0) in
2 or more chunks the CI is the exact Poisson interval above, two-sided
also for a count of 0 (`ci_low` 0, `ci_high` 3.69 / `words` × 10,000);
and `small`
is `yes` when `count` is below `min_count_warning`),
`results/marker_comparisons.csv` (one row per configured pair and marker
type: `group_a, group_b, marker, language_a, language_b, count_a,
words_a, per10k_a, count_b, words_b, per10k_b, rate_ratio,
difference_per10k, difference_ci_low, difference_ci_high, permutation_p,
permutation_p_holm, chunks_a, chunks_b, small`;
`rate_ratio` is a / b, blank when b's rate is 0; `difference_ci_low` and
`difference_ci_high` are the 95% Welch interval of the difference per 10k;
`permutation_p_holm` is the p Holm-adjusted over all the p values of the
run, since with many marker types and pairs some p fall below 0.05 by
chance (the smallest possible adjusted p is the number of p values /
(`permutations` + 1), so with 199 relabellings and 20 p values none can
fall below 0.10; the summary prints this floor); `small` is `yes` when either count is below `min_count_warning`;
the numbers are blank when either side
is not counted, the rates, ratio, difference, interval and p are blank
when either side has no words, the interval and p are blank when
either side has fewer than 2 chunks, and the interval is blank when
either side does not vary from chunk to chunk), `results/marker_hits.csv` (one row per match: `group,
corpus, item, marker, language, chunk, match, left_context,
right_context`, with about 60 characters of context either side,
whitespace collapsed; `item` is a collection item's `<group>/<file name
without extension>` (just the file name for a collection without
`groups`), blank for a single file; `chunk` is the chunk number
within the group, counted from 1) and `results/marker_rates_summary.txt`
(warnings first: groups with no words, one chunk, fewer than 30 chunks
or text that looks unsegmented, then the small counts,
then the rates and comparisons in words, with the number of p values
computed, then the caveats below).

A worked example with invented texts. Two corpora in English, a
narrator's chapters and the characters' speech from the same book, kept
as separate files:

```json
"marker_rates": {
  "markers": {
    "hedge": {"en": ["perhaps", "it seems", "re:\\bsort\\s+of\\b"]},
    "gloss": {"en": ["that is", "namely"]}
  },
  "groups": {"narration": ["book_narration"], "speech": ["book_speech"]},
  "comparisons": [["narration", "speech"]],
  "chunk_words": 500
}
```

If `book_narration` has 40,000 words with 120 hedges and `book_speech`
12,000 words with 9, the rates are 30.0 and 7.5 per 10k (ratio 4.0,
difference 22.5 per 10k), from 80 and 24 chunks. That difference says
the narration hedges more, not that two hands are at work: see the
first caveat. Before reading anything into the 120, open
`marker_hits.csv` and check that each "sort of" is a hedge and not
"a sort of tool".

Caveats, stated plainly:

- **Rates in different genres are not comparable.** Hedges and similar
  markers can be several times more frequent in a writer's narration
  than in the same writer's reported speech, so compare speech with
  speech and narration with narration.
- **A marker can be ambiguous** (a phrase that is a gloss in one place
  and an ordinary clause in another), so read `marker_hits.csv` before
  trusting a rate, and narrow an ambiguous phrase with a `re:` entry.
- **Small counts are shown as such** (`small`, and first in the
  summary), and a CI from few chunks is rough.
- **The permutation p treats chunks as the unit** and is approximate
  when a group has few chunks or the marker comes in bursts, so read it
  as a screen. The interval of the difference is rougher still, and
  blank when a group has no matches.

**Translation-pair matching** (`validate_pairs.py`). Finds, for every
text of a `translations` collection, its original among the texts of an
`originals` collection, in the same or another language: a translated
edition matched to the untitled files of the original, say. Both
corpora must be collections (one file per text); a text's id is its
`group/item_num`, as elsewhere. Each text is cut into chunks of
`min_chars`–`max_chars` characters (paragraphs merged, as in `chunking`;
a text shorter than `min_chars` is kept as one chunk, an empty one is
skipped), and every chunk is embedded with `embedding_model`, cached as
`embeddings/validate_pairs_<corpus_id>_chunks.npy`. The score of a pair
(translation T, original O) is the mean, over T's chunks, of each chunk's
best cosine similarity to any chunk of O. Every passage of T only has to
find its counterpart somewhere in O, so an abridged or reordered
translation still scores high against its original, while an unrelated
original does not.

With a `pairs` file of known answers it reports how often the right
original comes first. This is the check to run before trusting any
cross-lingual measure on a corpus (see [methods notes](docs/methods.md),
lesson 1): if the model cannot find known translations among your texts,
nothing built on its similarities should be trusted there. Without a
`pairs` file it only reports the best matches, for instance to carry
numbering, recipients or dates over from a translated edition.

Config keys (all optional except `translations` and `originals`):

| Key | Meaning | Default |
|---|---|---|
| `translations` | collection corpus id of the texts to place | required |
| `originals` | collection corpus id of the candidate originals (at least 2 texts); must differ from `translations` | required |
| `pairs` | CSV with columns `translation` and `original` (text ids, `group/item_num`), the known answers; a relative path is read from the config file's folder. Translations it leaves out are matched but not scored; an id that is not a loaded text is an error | none |
| `min_chars`, `max_chars` | chunk size in characters | 300, 800 |

Outputs: `results/validate_pairs.csv` (one row per translation:
`translation, n_chunks, best, score, runner_up, runner_up_score, margin`,
and with `pairs` also `expected, expected_score, expected_rank,
correct`), `results/validate_pairs_scores.csv` (the whole translation ×
original score matrix), `results/validate_pairs_summary.txt` (counts, the
median and minimum margin, how many distinct originals were chosen, with
`pairs` the top-1 accuracy with a 95% Wilson interval and every wrong
match with the rank of the right one, any original chosen by more than one
translation, and the five lowest margins) and
`visualizations/validate_pairs_margins.png` (the margins sorted, coloured
by right, wrong or no known pair). It needs the `embeddings` extra.

Reading the results: the margin is the main signal. A wrong match usually
has a small one, but so does a right match whose original has a
near-duplicate among the candidates (two versions of one text, or one text
quoted in another), so read the low-margin rows rather than set a cut-off.
A translation whose original is not among the candidates still gets a
best match; a low score with a small margin is the sign. Two translations
choosing the same original is either a translation in two parts or an
error. The score measures shared meaning, not wording. Every translation
chunk is compared with every original chunk (in blocks, so memory stays
bounded), so time grows with the product of the two chunk counts.

**Known-answer bench** (`bench.py`). Runs cases whose answer is already
known, so that a change of model, chunk size or method is checked against
them before it is trusted on a question whose answer is not (see
[methods notes](docs/methods.md), lesson 1). It reads a folder, not a
study config:

```
texts/<text-id>/units/*.txt     one UTF-8 file per unit (chapter, letter, ...)
texts/<text-id>/PROVENANCE.md   edition, source, edits (not read by the command)
cases/<case-id>/case.json       the case
cases/<case-id>/pairs.csv       known pairs, if the case uses them
```

A unit's id is `<text-id>/<file name without .txt>`, in pairs files and
output alike. Run it with `xlt-bench --cases <folder> [--only id,...]
[--out bench_out]`; `--only` brings each named case's paired case along.

```json
{
  "id": "my-case", "version": 1, "type": "pair_match",
  "description": "Find each translated chapter's original",
  "null": "my-case-null",
  "inputs": {"translations": "english-chapters", "originals": "source-chapters",
             "pairs": "pairs.csv"},
  "settings": {"model": "sentence-transformers/LaBSE", "min_chars": 300, "max_chars": 800},
  "rule": {"metric": "top1_accuracy", "bound": "lower", "op": ">=", "value": 0.8},
  "prediction": {"value": 0.95, "note": "close prose translation, long chapters"},
  "rule_written": "2026-12-18",
  "fail_chance": 0.16
}
```

- **Types.** `pair_match` reruns `xlt-validate-pairs` on the case's texts
  (`translations` and `originals` are a text id or a list of them).
  `source_attribution` asks which of two candidate sources a target text
  follows more closely (below). A `null` case has `"measure"` (the
  positive's type) and `"null_for": "<positive id>"`, and runs the same
  measure on inputs where the answer should not be found (an unrelated
  candidate pool, or an unrelated target). Every positive case names its
  null and the null names it back.
- **Metrics.** For `pair_match`: `top1_accuracy` (with a 95% Wilson
  interval; needs `pairs`), `median_expected_rank` (needs `pairs`),
  `median_margin`, `median_best_score`. For `source_attribution`:
  `mean_z_diff` (with a 95% bootstrap interval) and `share_a`.
- **Rules.** `bound` is `point` (the estimate; the default), `lower` or
  `upper` (the interval's bounds, for `top1_accuracy` and `mean_z_diff`); `op` is `>=`,
  `>`, `<=` or `<`. A rule that no value of the metric could fail (such as
  accuracy `>= 0`), or none could pass, is refused when the cases load.
  For `top1_accuracy` this is checked against every outcome possible with
  the case's number of pairs: with 20 pairs even 20 right gives a Wilson
  lower bound of 0.84, so a lower-bound rule of `>= 0.9` is refused.
- **A null passes** when its own rule holds **and** the positive case's
  rule fails on the null's result.
- **Pre-registration.** `prediction.value`, `rule_written` (not in the
  future) and `fail_chance` are required. `fail_chance` is the chance that
  a measure as good as predicted still fails the rule at this number of
  pairs. For `top1_accuracy` the bench also computes it (binomial at the
  predicted value, through the Wilson bound for interval rules) and prints
  a note when the written value is more than 0.05 away. The example above
  assumes 42 pairs: at a true accuracy of 0.95, a Wilson lower bound of
  at least 0.8 is missed about one run in six (0.16), and at 20 pairs
  nearly two in three. Work this out before choosing a rule. For
  `source_attribution` metrics the bench cannot compute it: estimate it
  (from an earlier run's interval, or a simulation) and say how in a
  `"_fail_chance"` comment.
- **History.** Each run appends one row per case to
  `<out>/bench_results.csv`, stamped with the time, the toolkit version and
  git hash, the cases folder's git hash and the model, as each case
  finishes (so an error in a later case keeps the earlier rows). If a
  case's rule, inputs, settings (defaults included, so a changed toolkit
  default counts), prediction, pairs file or unit texts change while its
  `version` stays the same, the next run is refused: a changed case is a
  new version, and the old result stays in the file.

**Source attribution cases.** Each input names one text (its units are
joined in order):

```json
"inputs": {"target": "translation", "source_a": "first-candidate",
           "source_b": "second-candidate", "null_a": "unrelated-in-a's-language",
           "null_b": "unrelated-in-b's-language"},
"settings": {"model": "sentence-transformers/LaBSE", "sentence_min_chars": 40,
             "sentence_max_chars": 600, "window": 3, "bootstrap": 2000, "block": 1,
             "seed": 0},
"rule": {"metric": "mean_z_diff", "bound": "lower", "op": ">", "value": 0}
```

The target and both sources are split into sentences. For each source,
the best monotonic path through the target~source similarity matrix (as
in `xlt-departures`) gives each target sentence a place in the source; its
score is the best similarity within `window` source sentences of that
place, as a z against the same sentence's similarities to the source's
null. Taking the best of up to `2 * window + 1` sentences lifts every
score; the lift cancels in the difference when the two sources are alike
in length and spread, and a null case with an unrelated target shows
whether it does. Because each source is scaled by unrelated text in its own language,
sources in different languages or of different text quality can be
compared. `mean_z_diff` is the mean over target sentences of z_A - z_B,
with a percentile bootstrap interval over sentences (`bootstrap` draws,
`seed`); `share_a` is the share of sentences where A scores higher. With
the default `block` of 1 the bootstrap treats sentences as independent;
neighbouring sentences usually follow the same source passage, so that
interval can be too narrow. A `block` above 1 resamples runs of that many
consecutive sentences (a moving-block bootstrap) and gives a more honest
interval. Each null needs at least 20 sentences, and a text's unit files
must sort into their numeric order (`02.txt`, not `2.txt`, beside `10.txt`),
since the units are joined in file name order. The
two nulls may be the same text when both sources share a language. A
useful null case keeps both sources and replaces the target with an
unrelated text in the target's language: it should lean to neither.

Outputs besides the results file: `<out>/<case-id>/matches.csv` (each
unit's best and runner-up candidates, margin, and with `pairs` the
expected candidate, its rank and whether top-1 is right) or, for
`source_attribution`, `<out>/<case-id>/sentences.csv` (each target
sentence's z_A, z_B and difference), and the embedding
cache in `<out>/<case-id>/embeddings/` (reused while the model and every
chunk text are unchanged). It prints a table of case, judged value, rule,
PASS/FAIL, margin to the rule and fail chance, and exits with status 1 if
any case fails. It needs the `embeddings` extra.

**Counting.** Configured terms, forms, lemmas and stopwords are matched
case-insensitively and after Unicode NFC normalization, exactly as the
text is tokenized (lowercase, NFC, split on anything that is not a
letter; combining marks such as Devanagari vowel signs or Arabic and
Hebrew pointing, and the joiners ZWNJ and ZWJ, count as part of the word;
soft hyphens (U+00AD) are removed, so a word split by one counts as
the unbroken word). A configured term the tokenizer can never produce — one with an
apostrophe or hyphen (`l'amour`, `well-being`), a single character not in
`keep_short_tokens`, or a word on the stopword list — would always count
zero, so the scripts print a `WARNING` naming it. Term-frequency clusters
(`term_frequency_clusters`) are counted independently, so one token can
count toward several clusters; cross-corpus concept clusters credit each
token to the first cluster that lists it only. A term listed twice in one
cluster is counted once.

**Lexical richness.** `lexical_richness.py` prints MATTR (the mean TTR
over every `lexical_richness.mattr_window`-token window) for the single
work; the `mattr` column of `lexical_richness_single_work.csv` holds the
per-window TTRs it averages. The single-work windows keep stopwords,
while the collection box plot and scatter use content-word TTR, so the
two numbers are not directly comparable. Collection items with no content
tokens get blank TTR cells and are left out of the plots and summary.

## Config

Everything study-specific lives in one JSON file, passed via `--config`.
Top-level keys:

- `corpus_root` — the directory corpus paths are resolved against
  (overridden by `--corpus-root`; defaults to the working directory).
- `corpora` — one entry per named corpus: `type` (`single_file` or
  `collection`, e.g. letters grouped into volumes), `path` (relative to
  `corpus_root`), `author`, `work`, `language`, `label`, optional `color`
  (used in the UMAP plots), optional `strip_after_marker` (drop everything
  from a marker line onward, e.g. an editorial apparatus section), and,
  for a collection, optional `groups`: the subdirectories of `path`, in
  order, each holding one `.txt` file per item. Omit `groups` when the
  `.txt` files sit directly in `path`. Plots and CSVs label each group by
  its name.
- `study` — which corpus ids play which role: `single_work_corpus`,
  `collection_corpus`, `comparison_corpus`, `primary_corpora` (combined for
  the single-language analyses), `primary_language`, `comparison_language`.
- `languages` — spaCy model name (+ fallback) and/or Stanza model code per
  language code, and language-specific tokenization behavior:
  `stopwords_file` (a filename resolved as described under **Stopword
  lists** below — next to the config, then the working directory, then the
  bundled lists — or an absolute path), `keep_short_tokens`
  (single-character words that are real content, e.g. Italian
  "e"/"o"/"a"/"è", exempt from the tokenizer's length filter), and
  `adjective_suffixes` (a fallback POS heuristic `adjective_window.py`
  uses only when spaCy is unavailable — leave unset to skip the heuristic
  rather than guess).
- `term_frequency_clusters`, `adjective_anchor_terms`, `dependency_agents`,
  `cross_corpus_concept_clusters`, `cross_corpus_dependency`,
  `topic_modeling`, `stylometry`, `parallel_passages`, `departures`,
  `marker_rates`, `validate_pairs` — the domain-specific term lists and settings each script needs. All
  keys inside these are your own vocabulary, not fixed categories.
- `colors`, `chunking`, `embedding_model`, `output` — cosmetic/pipeline
  defaults, all optional (`embedding_model` defaults to
  `sentence-transformers/LaBSE`). `output.root` (or `--output-root`, which
  takes precedence) sets where `results/`, `visualizations/` and
  `embeddings/` are written; by default that is the working directory.
- `analysis`, `lexical_richness`, `adjective_window`, `dependency_parsing`,
  `topic_modeling` — per-script tuning that used to be hardcoded:
  permutation count, MATTR window, context-window size, spaCy chunk size,
  and BERTopic's `min_topic_size`. All optional, all with defaults.

**Comment keys:** any key starting with `_` is treated as an annotation
and skipped wherever the toolkit iterates a section, so you can document
your own config inline the way `template_study.json` does.

**Config validation:** every script checks the config before doing any
work — that the corpus ids named in `study` exist, that each corpus
declares the keys the loaders need, that the languages line up, that the
study roles and config sections *that script* uses are present and well
formed (every cluster has a `label`, term lists are lists, a concept
cluster has forms for both languages, numeric settings are positive — or
non-negative for the `min_chars` settings and the split threshold, where 0
is meaningful), and
that the corpus files and `groups` directories it reads exist on disk —
and reports all the problems at once instead of failing partway through.
Config errors and missing optional dependencies print a one-line
`ERROR:` and exit with status 1.

**Language codes:** pick a short code per language (ISO 639-1 two-letter
codes are a reasonable default, e.g. `en`, `fr`, `de`; the template config
uses `en`/`fr` as placeholders) and use it consistently everywhere a
language is referenced: as a key in `languages`, as the value of
`corpora[...]['language']` and
`study['primary_language']`/`['comparison_language']`, and as a key
inside any per-language dict your own config adds (e.g.
`cross_corpus_concept_clusters[cluster]['en']`/`['fr']`, or
`cross_corpus_dependency`'s `primary`/`comparison` sections, which are
keyed by role rather than by code but still correspond 1:1 with
`primary_language`/`comparison_language`). The scripts always look
languages up by whatever code you chose — no code is hardcoded anywhere.

**Stopword lists:** plain text, one token per line — blank lines and lines
starting with `#` are ignored, so you can group/comment them (see
`src/xlt/stopwords/` for two examples, which install
with the package and can be referenced by filename from any config).
`stopwords_file` is looked for in a `stopwords/` directory next to your
config file, then under the working directory, then among the bundled
lists; an absolute path also works. Entirely optional: a language with no
`stopwords_file` configured just gets an empty stopword set, not an
error. One caveat for `cross_corpus_frequency.py`: configure a list for
both languages or for neither, since removing stopwords from only one
side of a cross-corpus comparison biases every rate and G² score toward
that corpus (the script warns if you do). Instead of a file name,
`stopwords_file` also accepts `"spacy"`, which uses spaCy's built-in
stopword list for the language code (about 70 languages; needs the
`parsing` extra but no model download), or `"spacy:<lang>"` to name
spaCy's code when your config uses its own (e.g. `"spacy:it"` for a
language you call `it_med`). A real file named `spacy` is shadowed by the
sentinel; rename it. An unknown code or a missing spaCy is reported when
the config is validated.

Every script accepts `--config path/to/your_study.json`,
`--corpus-root path/to/corpus/root` (the directory containing the paths
referenced in `corpora[...]['path']`), and `--output-root path/to/output`.

## Adding your own texts

1. **Prepare your files.** Two supported shapes, one per corpus:
   - `single_file` — one plain `.txt` file (a continuous work).
   - `collection` — a directory of dated/grouped items: one subdirectory
     per group, each containing one `.txt` file per item (e.g. one letter
     per file, volumes as groups).
2. **Pick a short code for each language** in your corpus (e.g. `en`,
   `fr` — see **Language codes** above). You'll use these consistently
   throughout the config.
3. **Copy the template** rather than writing a config from scratch:
   ```bash
   cp config/template_study.json config/my_study.json
   ```
   Fill in a `languages` entry per code (spaCy/Stanza model names,
   stopwords file if you have one), a `corpora` entry per text (`path`
   resolved against wherever you set as `corpus_root`), and `study`,
   assigning your corpus ids to whichever roles your analysis needs (see
   next step).
4. **Not every script needs every role.** Each script checks for the
   roles and sections it uses (see **Config validation**):
   - `term_frequency.py` and `lexical_richness.py` compare a
     `single_work_corpus` (a `single_file`) against a `collection_corpus`
     (a `collection`) — skip them if your corpus doesn't have that shape.
   - `cross_corpus_frequency.py`, `cross_corpus_dependency.py` and both
     `analysis_*.py` read `single_work_corpus` and `comparison_corpus`
     (both `single_file` for the two `cross_corpus_*` scripts).
   - `adjective_window.py` and `dependency_parsing.py` read
     `primary_corpora` and `primary_language`.
   - `stylometry.py` reads only its `stylometry` section (see
     **Stylometry (same language)** above), whose corpora must share one
     language.
   - `parallel_passages.py` reads only its `parallel_passages` section
     (see **Parallel-passage search** above).
   - `departures.py` reads only its `departures` section (see
     **Translator departures** above).
   - `marker_rates.py` reads only its `marker_rates` section (see
     **Marker rates** above).
   - `embed_corpus.py` embeds every entry in `corpora`;
     `analysis_a_umap.py` plots the corpora beyond the two compared ones
     as context.
5. **Point at your files:** set `corpus_root` in the config, or pass
   `--corpus-root /path/to/your/texts` at runtime — your texts don't need
   to live inside this repo.
6. **Run `embed_corpus.py` first if you use UMAP analysis or topic
   modelling** (see **Usage** below): `analysis_a_umap.py` and
   `analysis_b_topics.py` read the embeddings it caches. Parallel passages
   and departures embed their own sentences into separate caches, so they
   need the embeddings install but not `embed_corpus.py`. Term frequency,
   lexical richness, adjective window, dependency parsing, cross-corpus
   dependency, cross-corpus frequency, stylometry and marker rates run
   without embeddings. A cached
   `embeddings/<corpus_id>.npy` is reused only if the hash in the
   `.npy.key` file next to it matches the current chunk texts and
   `embedding_model`, so changing a text, the `chunking` settings or the
   model re-embeds that corpus. The analysis scripts
   stop with an error if a corpus's chunk and embedding counts disagree.

## Setup

The core install is small — matplotlib, numpy, scipy, scikit-learn — and
covers `term_frequency.py`, `lexical_richness.py`,
`cross_corpus_frequency.py`, `stylometry.py` and `marker_rates.py`. The model-heavy stacks are extras, so add
only what your analysis needs:

```bash
pip install -e .                  # core: frequency, lexical richness, stylometry, marker rates
pip install -e ".[embeddings]"    # + embed_corpus, analysis_a_umap, parallel_passages, departures
pip install -e ".[parsing]"       # + adjective_window, both dependency scripts
pip install -e ".[topics]"        # + analysis_b_topics
pip install -e ".[all]"           # everything
```

After pulling a change that adds a command (such as `xlt-departures`),
rerun `pip install -e .` (with your extras) so the new entry point exists.

(Editable install — recommended, since you'll likely be adapting the
config/scripts to your own study. Drop `-e` for a plain install if not;
outputs and stopword lists resolve the same way either way.)

Then install whatever spaCy and/or Stanza models your config's
`languages` section references, e.g.:

```bash
python -m spacy download en_core_web_lg
python -c "import stanza; stanza.download('fr')"
```

(These match the template config's `en`/`fr` placeholders — substitute
the models your own `languages` section names.)

## Usage

```bash
xlt-embed-corpus --config path/to/your_study.json --corpus-root /path/to/your/corpus        # before UMAP / topics
xlt-analysis-umap --config path/to/your_study.json --corpus-root /path/to/your/corpus
xlt-analysis-topics --config path/to/your_study.json --corpus-root /path/to/your/corpus
# ...etc — see the command column in the script table above; all accept --config and --corpus-root
```

Without installing, run any module directly instead:
`python -m xlt.embed_corpus --config ... --corpus-root ...`
(from `src/`, or with `src/` on `PYTHONPATH`).

Each script writes to `results/` (CSV/text) and `visualizations/` (PNG)
under the working directory, or under `--output-root` (or the config's
`output.root`) if you set one.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Covers the corpus-independent logic — tokenization (including combining
marks and joiners), per-script config validation and on-disk path checks,
stopword resolution, chunking and parser splitting, the embedding cache,
the permutation test, Dunning G², TTR/MATTR, Burrows's and Cosine
Delta, General Imposters, parallel-passage matching, run merging and
sentence alignment, the departures gate (order test, modes, unit
typing, markers, episodes), marker rates (word counts, chunking, bootstrap CIs,
permutation p), dependency-label and context-window helpers — plus end-to-end runs of the model-free analyses
over a small synthetic two-language corpus (the parallel-passage search
and the departures command with a stub embedding model), the spaCy/Stanza extraction
code driven by stub pipelines, and the CLI wrappers' error reporting and
exit codes. No real corpus data and no downloaded spaCy/Stanza models are
involved.

`tests/test_metrics.py` imports only `xlt.metrics`, so
that half of the suite runs with nothing but `pytest` installed.

## Methods notes

Lessons from calibration runs on cases with known answers (genre dominates
function-word profiles, low power on short passages, choosing the unit
of analysis, reading the hits), with two notes of general practice
(cross-lingual embeddings find parallels, not voice; check OCR against
the page images), are in [docs/methods.md](docs/methods.md).

## Future work

Deferred review items and open questions are listed in
[docs/future-work.md](docs/future-work.md).

## License

MIT — see [LICENSE](LICENSE).
