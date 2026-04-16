"""統一課程 prompt 檔案載入：路徑慣例 courses/<course>/<filename>。"""
from pathlib import Path
from typing import Optional


def _path(course_name: str, filename: str) -> Path:
    return Path(f"courses/{course_name}/{filename}")


def load_required(course_name: str, filename: str) -> str:
    """讀取必要的 prompt；不存在或空白即 raise。"""
    p = _path(course_name, filename)
    if not p.exists():
        raise FileNotFoundError(
            f"課程 {course_name} 未找到 {filename}，請在 {p.parent}/ 下建立此檔案"
        )
    text = p.read_text(encoding='utf-8').strip()
    if not text:
        raise ValueError(f"{filename} 是空的: {p}")
    return text


def load_optional(course_name: str, filename: str) -> Optional[str]:
    """讀取可選 prompt；不存在或空白回 None。"""
    p = _path(course_name, filename)
    if not p.exists():
        return None
    text = p.read_text(encoding='utf-8').strip()
    return text or None
