#!/usr/bin/env python3
"""memrecall — chunk-level recall over a personal Markdown/text corpus.

Zero dependencies: Python 3.10+ standard library only (sqlite3 with FTS5).

Design points, each earned from measured failures in daily use:
- Chunk granularity (paragraph/line) with path:line provenance, not files.
  A hit is meant to be the answer, not a pointer to a file you must re-read.
- Chinese bigram + Latin token BM25. A question's wording rarely matches
  the note's wording, and exact-phrase indexes return silent zero on
  Chinese questions.
- Abstention: low query-term coverage, a named entity absent from the
  whole corpus, or a single-concept match returns an explicit
  "no reliable hit" instead of the least-bad neighbour. Embedding routes
  never abstain; this one must, because a confident neighbour is worse
  than an honest empty for an agent deciding what it knows.
- Status labels surfaced, never hidden: superseded / stopped / unverified
  chunks are marked and demoted, so old understanding stays visible but
  is not mistaken for current.
- Context pack: budget-limited output in chars, so recall cost is chosen,
  not suffered.
- Exact-phrase second route: FTS5 over chunks with CJK per-character
  spacing at index and query time. `ask` is the question route
  (bigram BM25 + abstention); `phrase` is the keyword route
  (space-separated phrases ANDed in one chunk). When `ask` would abstain,
  it retries once via exact phrases extracted from the question; absent
  phrases preserve abstention (no hit, no neighbours).

Usage:
  memrecall.py [--corpus DIR_OR_FILE ...] [--db PATH] index
  memrecall.py ask "your question" [--budget 3000] [--top 8] [--history]
  memrecall.py phrase "keyword phrase" [--any] [--top 8]
  memrecall.py stats
  memrecall.py audit

Corpus selection: repeat --corpus for directories or files, or set
MEMRECALL_CORPUS to an os.pathsep-separated list. Default: ./notes if it
exists, else the current directory. The index database defaults to
memrecall.db next to this script (override with --db or MEMRECALL_DB).
Sources are only read, never modified.
"""
import hashlib
import math
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

# --------------------------------------------------------------------------
# Configuration (set by CLI parsing in main(); env vars as fallback)
# --------------------------------------------------------------------------

CORPUS_PATHS: list[Path] = []
DB = Path(os.environ.get("MEMRECALL_DB") or Path(__file__).with_name("memrecall.db"))

TEXT_SUFFIXES = {".md", ".markdown", ".txt"}
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv",
             "sealed", "credentials", ".tox", ".mypy_cache"}


def corpus_files() -> list[Path]:
    """All indexable files under the configured corpus paths."""
    roots = CORPUS_PATHS
    if not roots:
        env = os.environ.get("MEMRECALL_CORPUS", "")
        roots = [Path(p).expanduser() for p in env.split(os.pathsep) if p]
    if not roots:
        notes = Path.cwd() / "notes"
        roots = [notes if notes.is_dir() else Path.cwd()]
    out: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        candidates = [root] if root.is_file() else sorted(root.rglob("*"))
        for f in candidates:
            if not f.is_file() or f.suffix.lower() not in TEXT_SUFFIXES:
                continue
            if any(part in SKIP_DIRS for part in f.parts):
                continue
            key = str(f.resolve())
            if key not in seen:
                seen.add(key)
                out.append(Path(key))
    return out


def tier(path: str) -> float:
    """Source-tier prior. Curated summary files (MEMORY.md / README.md /
    AGENTS.md style) outrank raw notes; notes outrank dated logs."""
    name = Path(path).name
    if name in ("MEMORY.md", "AGENTS.md", "USER.md", "README.md"):
        return 1.25
    if "/notes/" in path or "/originals/" in path:
        return 1.1
    if "/people/" in path or "/groups/" in path:
        return 0.95
    return 0.85  # dated logs: voluminous, partly machine-summarised


# --------------------------------------------------------------------------
# Tokenisation
# --------------------------------------------------------------------------

STOP_BG = {"什么", "怎么", "为什", "是否", "可以", "需要", "进行", "使用",
           "通过", "关于", "如果", "因为", "所以", "但是", "已经", "还是",
           "或者", "以及", "我们", "一个", "没有", "这个", "那个", "这样",
           "那样", "现在", "多少", "为何", "如何", "哪些", "哪个"}
# Negation (不/没/无) is deliberately kept: "不推送" is content, not filler.
STOP_CHARS = set("的了是么为呢吧啊呀就也都而之其这那")

# Small zh<->en expansion, shown in output, weight < 1: rules are often
# written in English while questions arrive in Chinese (measured failure).
# Edit freely for your corpus; entries are matched against query bigrams.
SYNONYMS = {"推送": ["push"], "研究": ["research"], "记忆": ["memory"],
            "索引": ["index"], "膨胀": ["inflation", "growth"],
            "召回": ["recall", "retrieval"],
            "过时": ["stale", "superseded"], "证据": ["evidence"],
            "完成": ["complete", "completed", "completion"],
            "共享": ["share", "sharing"], "文件": ["file"],
            "大小": ["size"], "相同": ["equal", "same"],
            "政策": ["policy"], "停止": ["stop", "stopped"],
            "研发": ["development"], "审计": ["audit"],
            "公式": ["formula"], "中文": ["chinese"],
            "声称": ["claim"], "新增": ["adds", "added"],
            "版本": ["version"],
            "并发": ["concurrent", "concurrency", "cas", "flock"],
            "冲突": ["conflict", "cas"],
            "恢复": ["recovery", "restore", "journal"],
            "归档": ["archive"], "预算": ["budget"],
            "失效": ["invalidation", "stale"], "守卫": ["guard"],
            "剪枝": ["pruning"]}


def tokens(text: str) -> list[str]:
    toks = re.findall(r"[a-zA-Z][a-zA-Z0-9_\-\.]{1,}", text.lower())
    toks += re.findall(r"\d+(?:\.\d+)?", text)
    for run in re.findall(r"[一-鿿]+", text):
        if len(run) == 1:
            toks.append(run)
        for i in range(len(run) - 1):
            bg = run[i:i + 2]
            if bg not in STOP_BG and not (set(bg) & STOP_CHARS):
                toks.append(bg)
    return toks


STATUS_PATTERNS = [
    ("superseded", r"superseded|已被取代|已取代|旧版|过时"),
    ("stopped", r"已停止|停止.*研发|STOPPED|已放弃|放弃.*方向"),
    ("not-pushed", r"未推送|不得推送|不推送"),
    ("unverified", r"未验证|未核实|未经.*验证|unverified"),
    ("pending", r"待.*确认|pending|等待.*授权|未决定"),
]


def status_of(text: str) -> list[str]:
    return [name for name, pat in STATUS_PATTERNS if re.search(pat, text, re.I)]


DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def date_of(path: str, text: str):
    """Latest ISO date mentioned in the path or text, as a string."""
    found = DATE_RE.findall(path) + DATE_RE.findall(text)
    return max(found) if found else None


def chunks_of(path: Path):
    """Paragraph/line chunks with 1-based line provenance. Long lines are
    split on sentence ends so one chunk is roughly one claim cluster,
    not one whole entry."""
    text = path.read_text(errors="ignore")
    out = []
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if len(line) < 12 or line.startswith(("<!--", "|---", "---")):
            continue
        pieces = [line]
        if len(line) > 700:
            pieces = [p.strip() for p in re.split(r"(?<=[。；;])", line)
                      if len(p.strip()) >= 12]
            grouped, cur = [], ""
            for p in pieces:
                if len(cur) + len(p) > 420 and cur:
                    grouped.append(cur)
                    cur = p
                else:
                    cur = cur + p if not cur else cur + " " + p
            if cur:
                grouped.append(cur)
            pieces = grouped
        for piece in pieces:
            out.append((lineno, piece))
    return out


def cjk_spaced(text: str) -> str:
    """Per-character spacing so the unicode61 FTS5 tokenizer indexes each
    Han character as a token; a spaced phrase query then matches the exact
    character sequence. Without it, Chinese phrase queries silently
    return zero (measured 0/4 -> 4/4 in the original corpus)."""
    return re.sub(r"([一-鿿])", r"\1 ", text)


# --------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------

def connect() -> sqlite3.Connection:
    c = sqlite3.connect(DB)
    # WAL: index() writes while ask/phrase read; in rollback-journal mode
    # a long index transaction locks readers out entirely. The db is a
    # derived index, rebuildable from sources, so synchronous=NORMAL is
    # an acceptable durability trade.
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA synchronous=NORMAL")
    c.execute("PRAGMA busy_timeout=5000")
    c.executescript("""
    CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, size INT, mtime_ns INT, sha TEXT);
    CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, path TEXT, line INT,
        text TEXT, sha TEXT, date TEXT, status TEXT, ntok INT);
    CREATE TABLE IF NOT EXISTS postings(term TEXT, chunk INT, tf INT);
    CREATE INDEX IF NOT EXISTS idx_post_term ON postings(term);
    CREATE INDEX IF NOT EXISTS idx_post_chunk ON postings(chunk);
    CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path);
    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
        body, columnsize=0, tokenize='unicode61');
    """)
    return c


def _delete_chunks(c: sqlite3.Connection, path: str) -> None:
    old = [r[0] for r in c.execute("SELECT id FROM chunks WHERE path=?", (path,))]
    if old:
        marks = ",".join("?" * len(old))
        c.execute(f"DELETE FROM postings WHERE chunk IN ({marks})", old)
        c.execute(f"DELETE FROM chunks_fts WHERE rowid IN ({marks})", old)
        c.execute("DELETE FROM chunks WHERE path=?", (path,))


def index() -> int:
    """Build or incrementally update the index. Returns chunk count."""
    c = connect()
    t0 = time.time()
    known = {r[0]: (r[1], r[2])
             for r in c.execute("SELECT path,size,mtime_ns FROM files")}
    files = corpus_files()
    seen, changed = set(), 0
    for f in files:
        key = str(f)
        seen.add(key)
        st = f.stat()
        if known.get(key) == (st.st_size, st.st_mtime_ns):
            continue
        changed += 1
        data = f.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        _delete_chunks(c, key)
        context = tokens(f.stem.replace("-", " ").replace("_", " ")
                         + " " + f.parent.name.replace("-", " "))
        for lineno, piece in chunks_of(f):
            toks = tokens(piece) + context
            if not toks:
                continue
            cur = c.execute(
                "INSERT INTO chunks(path,line,text,sha,date,status,ntok) "
                "VALUES(?,?,?,?,?,?,?)",
                (key, lineno, piece,
                 hashlib.sha256(piece.encode()).hexdigest()[:16],
                 date_of(key, piece), ",".join(status_of(piece)), len(toks)))
            cid = cur.lastrowid
            c.execute("INSERT INTO chunks_fts(rowid, body) VALUES(?,?)",
                      (cid, cjk_spaced(piece)))
            c.executemany("INSERT INTO postings VALUES(?,?,?)",
                          [(t, cid, n) for t, n in Counter(toks).items()])
        c.execute("INSERT OR REPLACE INTO files VALUES(?,?,?,?)",
                  (key, st.st_size, st.st_mtime_ns, sha))
        # Commit per file: one transaction for the whole run meant a
        # timeout rolled back every file, so the same changed set retried
        # and timed out forever. Per-file commit makes index resumable.
        c.commit()
    stale = [p for p in known if p not in seen]
    for p in stale:
        _delete_chunks(c, p)
        c.execute("DELETE FROM files WHERE path=?", (p,))
        c.commit()
    # Repair the phrase route if its count ever drifts from chunks.
    n_chunks = c.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    n_fts = c.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
    if n_fts != n_chunks:
        c.execute("DELETE FROM chunks_fts")
        c.executemany("INSERT INTO chunks_fts(rowid, body) VALUES(?,?)",
                      [(cid, cjk_spaced(text)) for cid, text in
                       c.execute("SELECT id, text FROM chunks")])
        print(f"phrase index rebuilt: {n_chunks} chunks (was {n_fts})")
    c.commit()
    nf = c.execute("SELECT COUNT(*) FROM files").fetchone()[0]
    print(f"files={nf} chunks={n_chunks} changed_files={changed} "
          f"removed={len(stale)} {time.time() - t0:.2f}s "
          f"db={DB.stat().st_size // 1024}KB")
    return n_chunks


def index_state_lines(c: sqlite3.Connection) -> list[str]:
    """Observable index state for abstentions: an identical "no hit" can
    mean index-stale, out-of-scope, or truly absent. Report only what is
    observable — db time, scope size, files changed since indexing —
    never assert out-of-scope existence or true absence."""
    if not DB.exists():
        return ["  index state: no database yet — run: memrecall.py index"]
    db_t = time.strftime("%Y-%m-%d %H:%M", time.localtime(DB.stat().st_mtime))
    known = {r[0]: (r[1], r[2])
             for r in c.execute("SELECT path,size,mtime_ns FROM files")}
    now = corpus_files()
    changed_files = []
    for f in now:
        st = f.stat()
        if known.get(str(f)) != (st.st_size, st.st_mtime_ns):
            changed_files.append(f.name)
    removed = len([p for p in known if p not in {str(f) for f in now}])
    lines = [f"  index state: db updated {db_t}, {len(known)} files indexed, "
             f"{len(now)} files in current scope, {len(changed_files)} new/changed "
             f"since indexing"
             + (f" ({', '.join(changed_files[:3])}"
                f"{'…' if len(changed_files) > 3 else ''})" if changed_files else "")
             + f", {removed} removed not yet cleaned.",
             "  scope: the configured corpus paths only; files outside the "
             "scope are not observable from here."]
    if changed_files:
        lines.append("  next: some files are newer than the index, so this "
                     "abstention may be staleness — run index, then ask again; "
                     "do not conclude the answer does not exist.")
    else:
        lines.append("  next: the index is fresh for its scope, so staleness "
                     "does not explain this; the answer may still exist "
                     "outside the scope, or not at all.")
    return lines


# --------------------------------------------------------------------------
# Superseded-decision annotation (optional external table)
# --------------------------------------------------------------------------

def annotate_superseded(c, results, history=False):
    """If a `superseded_links` table exists (old_path, old_line, new_path,
    new_line, new_date, new_text — materialised by whatever decision-chain
    tool you run), label hits that a later decision replaced and demote
    them (x0.5) unless history mode. The label names the replacing entry
    so a stale hit is never presented as current."""
    try:
        rows = c.execute("SELECT old_path,old_line,new_path,new_line,"
                         "new_date,new_text FROM superseded_links").fetchall()
    except Exception:
        return results
    if not rows:
        return results
    links = {}
    for op, ol, np_, nl, nd, nt in rows:
        links.setdefault((op, ol), []).append(
            dict(path=np_, line=nl, date=nd, text=nt))
    for r in results:
        hit = links.get((r["path"], r["line"]))
        if hit:
            r["superseded_by"] = hit[0]
            if not history:
                r["score"] *= 0.5
    results.sort(key=lambda r: -r["score"])
    return results


def _rel(path: str) -> str:
    try:
        return str(Path(path).relative_to(Path.cwd()))
    except ValueError:
        return path


def _superseded_label(r) -> str:
    sb = r.get("superseded_by")
    if not sb:
        return ""
    return (f"\n  ⚠ superseded by → {_rel(sb['path'])}:{sb['line']}"
            f" ({sb['date']}) {sb['text'][:90]}")


# --------------------------------------------------------------------------
# Exact-phrase route
# --------------------------------------------------------------------------

def _fts_phrase(phrase: str) -> str:
    return '"' + cjk_spaced(phrase).replace('"', '""').strip() + '"'


def phrase_search(phrases, top=8, budget=3000, verbose=True,
                  history=False, any_of=False):
    """Exact-phrase route. phrases: list of keyword phrases, ANDed in one
    chunk. any_of=True retries each phrase alone and merges; used only by
    the ask() abstention fallback with distinctive phrases, never by the
    explicit CLI default, so absent phrases still abstain honestly."""
    phrases = [p for p in phrases if p and len(p) >= 2]
    if not phrases:
        return []
    c = connect()
    if not c.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]:
        if verbose:
            print("phrase index empty — run: memrecall.py index")
        return []

    def run(expr):
        return c.execute(
            "SELECT c.path, c.line, c.text, c.sha, c.date, c.status, "
            "bm25(chunks_fts) FROM chunks_fts "
            "JOIN chunks c ON c.id = chunks_fts.rowid "
            "WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT 200",
            (expr,)).fetchall()

    rows = run(" AND ".join(_fts_phrase(p) for p in phrases))
    if not rows and any_of and len(phrases) > 1:
        seen, rows = set(), []
        for p in phrases:
            for r in run(_fts_phrase(p)):
                if r[3] not in seen:
                    seen.add(r[3])
                    rows.append(r)
    results, seen_sha = [], set()
    for path, line, text, sha, date, status, rank in rows:
        if sha in seen_sha:
            continue
        seen_sha.add(sha)
        score = -rank * tier(path)
        if "superseded" in status and not history:
            score *= 0.5
        results.append(dict(score=score, cov=1.0, path=path, line=line,
                            text=text, date=date, status=status,
                            matched=phrases, route="phrase"))
    results.sort(key=lambda r: -r["score"])
    results = annotate_superseded(c, results, history=history)
    out, used = [], 0
    for r in results:
        if len(out) >= top:
            break
        cost = len(r["text"]) + 80
        if out and used + cost > budget:
            continue
        out.append(r)
        used += cost
    if verbose:
        print(f"phrase={phrases} any_of={any_of} hits={len(results)} "
              f"pack={used}chars budget={budget}")
        for r in out:
            tags = f" [{r['status']}]" if r["status"] else ""
            d = f" {r['date']}" if r["date"] else ""
            print(f"\n{r['score']:.2f} phrase{d}{tags} {_rel(r['path'])}:{r['line']}")
            print("  " + r["text"][:360] + _superseded_label(r))
    return out


_QUESTION_WORDS = ("为什么", "怎么", "什么", "是否", "多少", "哪里", "哪个",
                   "如何", "为何", "可以", "需要", "进行", "使用", "通过",
                   "关于", "如果", "因为", "所以", "但是", "已经", "还是",
                   "或者", "以及", "我们", "一个", "没有", "这个", "那个",
                   "这样", "那样", "现在", "哪些", "吗", "呢")


def extract_phrases(query: str) -> list[str]:
    """Distinctive phrases from a natural question for the fallback route:
    Latin tokens and CJK segments split on question/particle words."""
    phrases = re.findall(r"[a-zA-Z][a-zA-Z0-9_\-\.]{1,}", query)
    for run in re.findall(r"[一-鿿]+", query):
        seg = run
        for w in _QUESTION_WORDS:
            seg = seg.replace(w, " ")
        for ch in STOP_CHARS | set("和与及或"):
            seg = seg.replace(ch, " ")
        phrases += [s for s in seg.split() if len(s) >= 2]
    return list(dict.fromkeys(phrases))


# --------------------------------------------------------------------------
# Question route
# --------------------------------------------------------------------------

def ask(query: str, top=8, budget=3000, abstain_cov=0.34, verbose=True,
        l0=False, history=False, explain=False, return_reason=False):
    """Question route: bigram BM25 + coverage + abstention gates.
    Returns a list of hit dicts (empty list = abstention). With
    return_reason=True, returns (hits, reason_or_None)."""
    def done(results, reason=None):
        return (results, reason) if return_reason else results

    c = connect()

    def phrase_fallback(reason):
        """Second route on abstention: exact phrases extracted from the
        question. Returns done(...) on hits, None to abstain as before."""
        # Distinctive phrases only: 2-char CJK segments and short Latin
        # tokens match neighbours and would break the very abstention
        # this fallback follows (measured).
        phrases = [p for p in extract_phrases(query)
                   if len(p) >= 3
                   and not re.fullmatch(r"[a-zA-Z][\w\-\.]{0,2}", p)]
        if not phrases:
            return None
        hits = phrase_search(phrases, top=top, budget=budget,
                             verbose=False, history=history)
        if not hits and len(phrases) > 1:
            hits = phrase_search(phrases, top=top, budget=budget,
                                 verbose=False, history=history, any_of=True)
        if not hits:
            return None
        if verbose:
            print(f"question route abstained ({reason}); exact-phrase route "
                  f"hit {len(hits)}, phrases={phrases}:")
            for r in hits:
                tags = f" [{r['status']}]" if r["status"] else ""
                print(f"\n{r['score']:.2f} phrase{tags} {_rel(r['path'])}:{r['line']}")
                print("  " + r["text"][:360])
        return done(hits, "phrase_fallback:" + reason)

    qterms = list(dict.fromkeys(tokens(query)))
    if not qterms:
        if verbose:
            print("no query terms")
        return done([], "no_terms")
    N, avgdl = c.execute("SELECT COUNT(*), AVG(ntok) FROM chunks").fetchone()
    if not N:
        if verbose:
            print("index empty — run: memrecall.py index")
        return done([], "empty_index")

    expanded = {}
    for t in qterms:
        for s in SYNONYMS.get(t, []):
            expanded.setdefault(s, t)
    weights = {t: 1.0 for t in qterms}
    for s in expanded:
        weights.setdefault(s, 0.8)

    scores, matched, idf_of, df_of = {}, {}, {}, {}
    for term, w in weights.items():
        rows = c.execute("SELECT chunk, tf FROM postings WHERE term=?",
                         (term,)).fetchall()
        df = len(rows)
        idf = (math.log(1 + (N - df + 0.5) / (df + 0.5)) if df
               else math.log(1 + N))
        idf_of[term] = idf
        df_of[term] = df
        if not rows or df > 0.34 * N:
            continue  # common term: no discrimination, huge postings
        for cid, tf in rows:
            scores[cid] = scores.get(cid, 0.0) + w * idf * (tf * 2.2) / (tf + 1.2)
            matched.setdefault(cid, set()).add(term)

    # Absent Chinese bigrams are usually segmentation artifacts of the
    # question's phrasing, not evidence demands; counting them in the
    # denominator punishes the right chunk. Absent Latin entities keep
    # the opposite treatment (see abstention below).
    eff_terms = [t for t in qterms
                 if not re.fullmatch(r"[一-鿿]{2}", t) or df_of.get(t, 0) > 0]
    denom = sum(idf_of[t] for t in eff_terms) or 1.0

    if not scores:
        fb = phrase_fallback("no_terms_in_corpus")
        if fb is not None:
            return fb
        if verbose:
            print(f"no reliable hit (0/{len(qterms)} query terms appear in "
                  f"the corpus): {query}")
            for ln in index_state_lines(c):
                print(ln)
        return done([], "no_terms_in_corpus")

    cand = sorted(scores.items(), key=lambda kv: -kv[1])[:200]
    results, seen_sha = [], set()
    chunk_rows = {r[0]: r[1:] for r in c.execute(
        "SELECT id,path,line,text,sha,date,status,ntok FROM chunks "
        "WHERE id IN (%s)" % ",".join("?" * len(cand)),
        [cid for cid, _ in cand])} if cand else {}
    for cid, raw in cand:
        path, line, text, sha, date, status, ntok = chunk_rows[cid]
        if sha in seen_sha:
            continue
        seen_sha.add(sha)
        cov = min(1.0, sum(idf_of[t] * weights[t]
                           for t in matched[cid]) / denom)
        # Very short chunks (headings) match easily but carry little evidence.
        score = (raw / (0.6 + 0.4 * ntok / max(avgdl, 1)) * tier(path)
                 * (0.35 + 0.65 * cov) * min(1.0, ntok / 10))
        if "superseded" in status and not history:
            score *= 0.5  # current understanding first, history demoted
        results.append(dict(score=score, cov=cov, path=path, line=line,
                            text=text, date=date, status=status,
                            matched=sorted(matched[cid])))
    results.sort(key=lambda r: -r["score"])
    best_cov = max(r["cov"] for r in results[:top]) if results else 0

    # A named entity absent from the whole corpus cannot be answered from
    # neighbours. Latin tokens >= 4 chars that appear nowhere are treated
    # as such entities.
    absent_entities = [t for t in qterms
                       if re.fullmatch(r"[a-z][a-z0-9_\-\.]{3,}", t)
                       and not df_of.get(t, 0)]

    # One matched content term is a coincidence, not evidence.
    # Expansions count as their source term.
    def concepts(r):
        return {expanded.get(t, t) for t in r["matched"]}

    top_concepts = len(concepts(results[0])) if results else 0
    if absent_entities or (len(qterms) >= 2 and top_concepts < 2) \
            or best_cov < abstain_cov:
        reason = ("entity_absent" if absent_entities else
                  "single_concept" if (len(qterms) >= 2 and top_concepts < 2)
                  else "low_coverage")
        fb = phrase_fallback(reason)
        if fb is not None:
            return fb
        if absent_entities:
            if verbose:
                print(f"no reliable hit (entity {absent_entities} is not in "
                      f"the corpus): {query}")
                print("  Neighbouring material may exist, but it cannot "
                      "stand in as evidence for that entity.")
                for ln in index_state_lines(c):
                    print(ln)
            return done([], "entity_absent")
        # Wording must match the actual reason: only low_coverage may quote
        # the coverage figure, and there best_cov < abstain_cov holds by
        # construction. (A shared message once printed "57% < 34%" for a
        # single-concept abstention whose coverage was fine.)
        single = len(qterms) >= 2 and top_concepts < 2
        if verbose:
            if single:
                print(f"no reliable hit (best hit matches a single concept "
                      f"only; query terms {qterms}): {query}")
            else:
                print(f"no reliable hit (best coverage {best_cov:.0%} < "
                      f"{abstain_cov:.0%}; query terms {qterms}): {query}")
            print("  This does not mean the answer does not exist, only "
                  "that the corpus holds insufficient evidence for it.")
            for ln in index_state_lines(c):
                print(ln)
        return done([], "single_concept" if single else "low_coverage")

    # Chinese entity-absent gate. The Latin rule above has no CJK analogue:
    # a >=4-char CJK phrase from the question can be absent as an exact
    # phrase while its bigrams match neighbours with high coverage as the
    # corpus grows (measured: coverage up to 71% for absent entities).
    # Rule, tuned on a 31-case regression set: such an absent phrase, AND
    # no distinctive phrase of the question appearing exactly in the top-3
    # chunks, means the hits are neighbours of a missing entity, not
    # evidence. Legitimate paraphrase questions survive because another
    # distinctive phrase is present exactly in the top hits.
    distinctive = [p for p in extract_phrases(query)
                   if (len(p) >= 4 and re.fullmatch(r"[一-鿿]+", p))
                   or re.fullmatch(r"[a-zA-Z][\w\-\.]{3,}", p)]
    absent_long = [p for p in distinctive
                   if re.fullmatch(r"[一-鿿]{4,}", p)
                   and not phrase_search([p], top=1, verbose=False)]
    if absent_long:
        top_text = " ".join(r["text"] for r in results[:3])
        present_candidates = [p for p in extract_phrases(query)
                              if p not in absent_long
                              and (re.fullmatch(r"[一-鿿]{2,}", p)
                                   or re.fullmatch(r"[a-zA-Z][\w\-\.]{3,}", p))]
        if not any(p in top_text for p in present_candidates):
            if verbose:
                print(f"no reliable hit (entity phrase {absent_long} is not "
                      f"in the corpus; best hits are only neighbours): {query}")
                for ln in index_state_lines(c):
                    print(ln)
            return done([], "entity_absent_zh")

    results = annotate_superseded(c, results, history=history)
    out, used = [], 0
    for r in results:
        if len(out) >= top:
            break
        cost = len(r["text"]) + 80
        if out and used + cost > budget:
            continue
        out.append(r)
        used += cost
    if verbose:
        print(f"query={query!r} terms={qterms} expanded={expanded} "
              f"hits={len(results)} pack={used}chars budget={budget}")
        for r in out:
            tags = f" [{r['status']}]" if r["status"] else ""
            d = f" {r['date']}" if r["date"] else ""
            print(f"\n{r['score']:.2f} cov={r['cov']:.0%}{d}{tags} "
                  f"{_rel(r['path'])}:{r['line']}")
            if explain:
                print(f"  matched={r['matched']}")
            print("  " + (r["text"][:90] + "…" if l0 else r["text"][:360])
                  + _superseded_label(r))
    return done(out)


# --------------------------------------------------------------------------
# Stats / audit
# --------------------------------------------------------------------------

def stats() -> None:
    c = connect()
    for row in c.execute("SELECT COUNT(*), COUNT(DISTINCT path) FROM chunks"):
        print("chunks, files:", row)
    for path, n in c.execute(
            "SELECT path, COUNT(*) FROM chunks GROUP BY path "
            "ORDER BY 2 DESC LIMIT 12"):
        print(f"  {n:5d} {_rel(path)}")
    dup = c.execute(
        "SELECT COUNT(*) FROM (SELECT sha FROM chunks "
        "GROUP BY sha HAVING COUNT(*)>1)").fetchone()[0]
    print("duplicate chunk texts:", dup)


def audit() -> None:
    """Corpus health: file inflation, duplicate chunks, status labels."""
    print("== largest corpus files ==")
    sized = []
    for f in corpus_files():
        t = f.read_text(errors="ignore")
        lines = t.splitlines()
        sized.append((len(t.encode()), f.name, len(lines),
                      max((len(l) for l in lines), default=0)))
    for size, name, nlines, max_line in sorted(sized, reverse=True)[:12]:
        print(f"{name}: {size}B lines={nlines} max_line={max_line}c")
    c = connect()
    print("== duplicate chunks across corpus ==")
    for sha, n, text in c.execute(
            """SELECT sha, COUNT(*) n, text FROM chunks
               GROUP BY sha HAVING n>1 ORDER BY n DESC LIMIT 8"""):
        paths = [r[0] for r in c.execute(
            "SELECT DISTINCT path FROM chunks WHERE sha=?", (sha,))]
        print(f"  x{n} {text[:70]}...  in {len(paths)} files")
    print("== status-labelled chunks ==")
    for status, n in c.execute(
            "SELECT status, COUNT(*) FROM chunks WHERE status!='' "
            "GROUP BY status ORDER BY 2 DESC"):
        print(f"  {status}: {n}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _pop_value(args: list[str], flag: str):
    if flag in args:
        i = args.index(flag)
        value = args[i + 1]
        del args[i:i + 2]
        return value
    return None


def main(argv: list[str]) -> int:
    global DB, CORPUS_PATHS
    args = list(argv)
    # Global options may appear anywhere: --corpus (repeatable), --db.
    while "--corpus" in args:
        CORPUS_PATHS.append(Path(_pop_value(args, "--corpus")).expanduser())
    db = _pop_value(args, "--db")
    if db:
        DB = Path(db).expanduser()
    budget = int(_pop_value(args, "--budget") or 3000)
    top = int(_pop_value(args, "--top") or 8)
    history = "--history" in args
    any_of = "--any" in args
    l0 = "--l0" in args
    explain = "--explain" in args
    phrase_flag = "--phrase" in args
    args = [a for a in args if not a.startswith("--")]
    cmd = args[0] if args else "stats"
    rest = args[1:]

    if cmd == "index":
        index()
    elif cmd == "phrase":
        hits = phrase_search(rest, top=top, budget=budget,
                             history=history, any_of=any_of)
        if not hits:
            print(f"no exact-phrase hit: {rest} (the phrase is not in the "
                  f"corpus, or not within one chunk; --any retries each "
                  f"phrase alone)")
    elif cmd == "ask":
        query = " ".join(rest)
        if phrase_flag:
            phrase_search(query.split(), top=top, budget=budget,
                          history=history, any_of=any_of)
        else:
            ask(query, top=top, budget=budget, l0=l0,
                history=history, explain=explain)
    elif cmd == "audit":
        audit()
    elif cmd == "stats":
        stats()
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
