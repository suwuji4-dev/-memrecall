#!/usr/bin/env python3
"""Self-contained tests for memrecall. Run: python3 tests/test_memrecall.py
Builds a tiny synthetic corpus in a temp dir; touches nothing else."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import memrecall


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        notes = root / "notes"
        notes.mkdir()
        (notes / "MEMORY.md").write_text(
            "# Memory\n"
            "The deploy checklist requires running the database migration "
            "before restarting the worker service.\n"
            "旧决定：多平台同步发布，已被取代，后来改为先只做一个平台。\n",
            encoding="utf-8")
        (notes / "2026-01-05.md").write_text(
            "今天把索引重建了一遍，增量更新只需要三秒，召回质量没有下降。\n"
            "The backup job runs every night and keeps seven daily snapshots "
            "on the external drive.\n",
            encoding="utf-8")
        (notes / "cooking.md").write_text(
            "番茄炒蛋的做法是先炒蛋再炒番茄，最后把两者混合调味出锅。\n",
            encoding="utf-8")

        memrecall.CORPUS_PATHS = [notes]
        memrecall.DB = root / "test.db"

        n = memrecall.index()
        assert n >= 4, f"expected >=4 chunks, got {n}"

        # Question route finds the English chunk.
        hits, reason = memrecall.ask(
            "database migration worker restart", verbose=False,
            return_reason=True)
        assert hits and "migration" in hits[0]["text"], (hits, reason)

        # Chinese question route.
        hits = memrecall.ask("索引重建 增量更新", verbose=False)
        assert hits and "增量" in hits[0]["text"], hits

        # Exact-phrase route, Chinese phrase.
        hits = memrecall.phrase_search(["番茄炒蛋"], verbose=False)
        assert hits and "番茄" in hits[0]["text"], hits

        # Absent Latin entity must abstain, not return neighbours.
        hits, reason = memrecall.ask(
            "WoopSocial billing invoice", verbose=False,
            return_reason=True)
        assert hits == [] and reason in ("entity_absent", "no_terms_in_corpus"), (hits, reason)

        # Absent Chinese entity phrase must abstain.
        hits, reason = memrecall.ask(
            "护照号码是多少", verbose=False, return_reason=True)
        assert hits == [], (hits, reason)

        # Incremental re-index is a no-op for unchanged files.
        n2 = memrecall.index()
        assert n2 == n, (n, n2)

        # Budget pack respected (first hit always included).
        hits = memrecall.ask("database migration", budget=50, verbose=False)
        assert len(hits) == 1, hits

    print("all tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
