"""共用文字處理工具。"""

_cc_t2s = None
_cc_s2tw = None


def _ensure_opencc():
    global _cc_t2s, _cc_s2tw
    if _cc_t2s is None:
        from opencc import OpenCC
        _cc_t2s = OpenCC('t2s')
        _cc_s2tw = OpenCC('s2tw')


def to_traditional(text: str) -> str:
    """簡繁混雜文字 → 臺灣繁體（t2s → s2tw 兩步法）。"""
    _ensure_opencc()
    return _cc_s2tw.convert(_cc_t2s.convert(text))
