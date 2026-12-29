"""Two writers of one store must not drop each other's records."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import coaccess
import cold
import retrieval_feedback


def test_parallel_writers_keep_every_record(tmp_path):
    feedback, pairs, archive = (tmp_path / name for name in ("feedback.json", "pairs.json", "cold.json"))

    def write(number: int) -> None:
        retrieval_feedback.record("concepts/a", "useful", path=feedback)
        coaccess.record_coaccess(["concepts/a", "concepts/b"], path=pairs)
        cold.mark_cold(f"concepts/c{number}", path=archive, audit=False)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(write, range(24)))

    assert retrieval_feedback.load(feedback)["outcomes"]["concepts/a"]["useful"] == 24
    assert coaccess.load(pairs)["pairs"]["concepts/a|concepts/b"]["count"] == 24
    assert len(cold.load_cold(archive)) == 24
    assert not list(tmp_path.glob("*.tmp"))
