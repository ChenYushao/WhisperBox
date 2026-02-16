"""紫微斗數專用文字校正。

由 src/post_processor.py 透過 course_loader 動態載入。
"""
import re


def pattern_corrections(text: str) -> str:
    """宮位/星曜相關的 pattern 校正。"""
    gong_names = '命|財帛|官祿|事業|夫妻|子女|兄弟|父母|田宅|福德|疾厄|遷移|交友|奴僕|本|對'
    star_names = '紫微|天機|太陽|武曲|天同|廉貞|天府|太陰|貪狼|巨門|天相|天梁|七殺|破軍'

    corrections = [
        # 宮位表達方式統一（限定已知宮位名稱）
        (rf'在({gong_names})宮裡', r'在\1宮'),

        # 四化表達統一（限定四化關鍵字）
        (r'化成([祿權科忌])', r'化\1'),
        (r'轉化為([祿權科忌])', r'化\1'),

        # 常見口語化轉正式（限定已知星曜/宮位名稱）
        (rf'這個({star_names})星', r'\1星'),
        (rf'那個({gong_names})宮', r'\1宮'),
    ]

    for pattern, replacement in corrections:
        text = re.sub(pattern, replacement, text)
    return text
