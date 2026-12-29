"""The directory scan and the per-file memo every parser shares."""
from __future__ import annotations

from scripts.parsers import PROJECT_ROOT, FileMemo, scan_files, to_code_rel


def test_scan_sees_an_edit_an_addition_and_a_deletion(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.php").write_text("a")
    (tmp_path / "sub" / "b.php").write_text("b")
    (tmp_path / "c.txt").write_text("c")
    first = scan_files(tmp_path, ".php")
    assert list(first) == ["a.php", "sub/b.php"]
    assert list(scan_files(tmp_path, ".php", recursive=False)) == ["a.php"]

    (tmp_path / "a.php").write_text("longer")
    edited = scan_files(tmp_path, ".php")
    (tmp_path / "sub" / "b.php").unlink()
    deleted = scan_files(tmp_path, ".php")

    assert first != edited != deleted
    assert scan_files(tmp_path / "missing", ".php") == {}


def test_memo_parses_changed_files_only_and_forgets_deleted_ones(tmp_path):
    memo: FileMemo[str] = FileMemo()
    calls: list[str] = []

    def read() -> dict[str, str]:
        files = scan_files(tmp_path, ".php")
        return dict(memo.read(tmp_path, files, lambda src, rel: calls.append(rel) or src.decode()))

    (tmp_path / "a.php").write_text("a")
    (tmp_path / "b.php").write_text("b")
    assert read() == read() == {"a.php": "a", "b.php": "b"}
    assert calls == ["a.php", "b.php"]

    (tmp_path / "a.php").write_text("changed")
    (tmp_path / "b.php").unlink()
    assert read() == {"a.php": "changed"}
    assert calls == ["a.php", "b.php", "a.php"]


def test_unreadable_file_is_tried_again(tmp_path):
    """A locked file must not stay empty until somebody edits it."""
    memo: FileMemo[str] = FileMemo()
    files = {"a.php": (1, 1)}
    assert list(memo.read(tmp_path, files, lambda src, rel: src.decode())) == []
    (tmp_path / "a.php").write_text("a")
    assert list(memo.read(tmp_path, files, lambda src, rel: src.decode())) == [("a.php", "a")]


def test_absolute_path_maps_to_a_graph_key():
    assert to_code_rel(str(PROJECT_ROOT / "src" / "Foo.php")) == to_code_rel("src/Foo.php")
