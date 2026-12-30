# memrecall

Chunk-level recall over a personal Markdown/text corpus, in one
zero-dependency Python file. Built for an AI agent that needs to answer
"what did we decide about X?" from its own notes — and, just as often,
to honestly answer "that's not in my notes."

## Why it exists

Embedding search always returns *something*. For an agent deciding what
it knows, a confident neighbour is worse than an honest empty: the
neighbour gets quoted as evidence. memrecall is built around the
opposite contract:

- **Abstention is a feature.** Low query-term coverage, a named entity
  absent from the whole corpus, or a single-concept match returns an
  explicit `no reliable hit`, with the reason and the observable index
  state (db age, scope size, files changed since indexing) — because
  "no hit" can mean *stale index*, *out of scope*, or *truly absent*,
  and those need different next steps.
- **A hit is the answer, not a pointer.** Results are paragraph/line
  chunks with `path:line` provenance, packed into a character budget
  you choose. No second read to find the relevant line.
- **Old understanding stays visible but labelled.** Chunks matching
  status patterns (`superseded`, `stopped`, `unverified`, `pending`, …)
  are tagged and demoted, never hidden. If you materialise a
  `superseded_links` table from your own decision history, hits that a
  later decision replaced are annotated with the replacing entry.
- **Chinese questions work.** Chinese bigram + Latin token BM25 for the
  question route; exact-phrase FTS5 with CJK per-character spacing for
  the keyword route. Exact-phrase indexes return silent zero on Chinese
  questions; this one doesn't.

## Requirements

Python 3.10+, standard library only (`sqlite3` with FTS5, which ships
with CPython). No pip install, no models, no network.

## Usage

```bash
# Index a notes directory (incremental; safe to re-run)
python3 memrecall.py --corpus ~/notes index

# Question route: natural language, abstains when evidence is thin
python3 memrecall.py --corpus ~/notes ask "why did we stop pushing that tool"

# Keyword route: exact phrases, ANDed within one chunk
python3 memrecall.py --corpus ~/notes phrase "增量索引" "召回"

python3 memrecall.py --corpus ~/notes stats
python3 memrecall.py --corpus ~/notes audit   # duplicates, status labels, big files
```

- `--corpus` is repeatable (directories or files); or set
  `MEMRECALL_CORPUS` to a path-separator list. Default: `./notes` if it
  exists, else the current directory. `.md` / `.markdown` / `.txt` files
  are indexed; `.git`, `__pycache__`, `node_modules`, venvs, `sealed/`
  and `credentials/` directories are skipped.
- The index defaults to `memrecall.db` next to the script; override with
  `--db` or `MEMRECALL_DB`. Sources are only read, never modified.
- `ask` options: `--top N`, `--budget CHARS`, `--history` (don't demote
  superseded chunks), `--explain` (show matched terms), `--l0`
  (90-char previews). When the question route abstains, it retries once
  with exact phrases extracted from the question; absent phrases keep
  the abstention honest.
- `phrase` options: `--any` retries each phrase alone and merges.

As a library: `import memrecall`, set `memrecall.CORPUS_PATHS` and
`memrecall.DB`, then call `index()`, `ask(q, verbose=False)`,
`phrase_search([...], verbose=False)`. `ask(..., return_reason=True)`
also returns the abstention reason (`entity_absent`, `low_coverage`,
`single_concept`, `entity_absent_zh`, …).

## Measured behaviour

From a head-to-head against [QMD](https://github.com/tobi/qmd) 2.9.0 on
the author's own corpus (2026-12-19): 1,053 files, 31 questions
(26 recall + 5 abstention; 12 of the recall questions were an older set
memrecall had been tuned on, 13 were fresh). A hit means the expected
substring appears in the top-k result text/path.

| mode | hit@1 | hit@3 | abstention | avg output |
|---|---|---|---|---|
| memrecall `ask` (natural question) | 21/26 | 24/26 | 2/5 → 5/5 after fix* | 604 chars |
| QMD `search` (question verbatim) | 11/26 | 12/26 | 5/5 | 322 chars |
| QMD `search` (agent-style keywords) | 17/26 | 21/26 | 2/5 | 867 chars |
| QMD keywords, document-level | 24/26 | 25/26 | — | needs a second `get` |

Fresh subset: memrecall hit@3 12/13. QMD's document-level localisation
is genuinely better (25/26), but its snippets often don't contain the
answer line, so the context cost of the second read isn't in the table.
QMD's hybrid (embedding) route could not embed this corpus on the test
machine at all (no GPU, ~0.6 GB free RAM: 14/1117 chunks in 29 minutes),
so hybrid quality was not measured — only its unavailability there.
Cost comparison on that machine: QMD install 934 MB `node_modules`,
index 30 MB; memrecall one file, db 88 MB, incremental index ~0.4–3 s.

\* The abstention column is the honest part. As the corpus grew from
476 to 1,053 files, abstention degraded from 3/3 to 2/5: Chinese entity
phrases absent from the corpus (passport number, driver's licence
number, bank card password) matched neighbour chunks via shared bigrams
at up to 71% coverage, breaking the coverage gate. The fix — an absent
≥4-char CJK entity phrase plus no exact distinctive phrase in the top-3
hits means abstain — restored 5/5 while keeping hit@3 at 24/26. It is
tuned on that 31-question set, not proven in general; a known leak
remains when another present phrase "covers for" the absent entity.

The exact-phrase route added after that test scores hit@1 23/26,
hit@3 24/26 on the same set with keyword input — chunk-level phrases
beat document-level snippets for agent use, at zero dependency cost.

## Honest boundaries

- **Scale degradation is real.** The abstention gates were tuned at
  ~1,000 files / ~9 MB of text. Neighbour density grows with the corpus;
  expect to re-tune `abstain_cov` and re-run your own regression set as
  yours grows. Keep an abstention test set — without one, degradation is
  silent.
- **New-vs-old ranking is not solved.** Asked about a topic whose
  decision was later reversed, both memrecall and QMD returned the old
  decision in the top-3; the correction didn't rank. Status tags and
  `superseded_links` help only where the reversal was written down in a
  machine-readable way. This is a writing-discipline problem, not a
  retrieval-engine problem.
- **No semantics beyond bigrams and a small synonym table.** Paraphrases
  with no shared vocabulary will miss or abstain. That is the price of
  zero dependencies and honest empties; if you need semantic recall, use
  an embedding tool alongside, not instead.
- **The synonym table and status patterns are the author's**, tuned for
  a Chinese/English mixed corpus. Edit `SYNONYMS` and `STATUS_PATTERNS`
  for yours.
- The db is a derived index: delete it and re-run `index` any time.
  Indexing commits per file, so an interrupted run resumes instead of
  restarting.

## Tests

```bash
python3 tests/test_memrecall.py
```

Builds a tiny synthetic corpus in a temp directory and checks the
question route (English + Chinese), the phrase route, both abstention
gates, incremental re-index, and the budget pack.

## License

MIT — see [LICENSE](LICENSE).
