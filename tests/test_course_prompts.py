import os
import pytest

from src import course_prompts


@pytest.fixture
def course_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    course = tmp_path / "courses" / "demo"
    course.mkdir(parents=True)
    return course


def test_load_required_returns_stripped_text(course_dir):
    (course_dir / "prompt-whisper.txt").write_text("  hello world  \n", encoding="utf-8")
    assert course_prompts.load_required("demo", "prompt-whisper.txt") == "hello world"


def test_load_required_raises_when_missing(course_dir):
    with pytest.raises(FileNotFoundError, match="未找到"):
        course_prompts.load_required("demo", "missing.txt")


def test_load_required_raises_when_empty(course_dir):
    (course_dir / "empty.txt").write_text("   \n  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="是空的"):
        course_prompts.load_required("demo", "empty.txt")


def test_load_optional_returns_none_when_missing(course_dir):
    assert course_prompts.load_optional("demo", "missing.txt") is None


def test_load_optional_returns_none_when_empty(course_dir):
    (course_dir / "empty.txt").write_text("   ", encoding="utf-8")
    assert course_prompts.load_optional("demo", "empty.txt") is None


def test_load_optional_returns_text(course_dir):
    (course_dir / "p.txt").write_text("content", encoding="utf-8")
    assert course_prompts.load_optional("demo", "p.txt") == "content"
