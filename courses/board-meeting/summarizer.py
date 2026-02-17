"""董事會議事錄專用摘要邏輯。

由 src/summarizer.py 透過 course_loader 動態載入。
入口函式 summarize(text, base) 的 base 參數為 Summarizer 實例，
可透過 base._call_llm()、base._parse_key_value() 使用通用能力。
Prompt 已在 base.__init__ 階段載入，直接讀 base.agenda_prompt / base.header_prompt。
"""
import json
import logging
import re
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# 中文數字對照（用於「第X案」的 X）
_CN_NUMS = {
    '一': 1, '二': 2, '三': 3, '四': 4, '五': 5,
    '六': 6, '七': 7, '八': 8, '九': 9, '十': 10,
    '十一': 11, '十二': 12, '十三': 13, '十四': 14, '十五': 15,
}

# 壹貳參...序號
_FORMAL_NUMS = ['壹', '貳', '參', '肆', '伍', '陸', '柒', '捌', '玖', '拾']

# Ollama structured output JSON schemas
_HEADER_SCHEMA = {
    "type": "object",
    "properties": {
        "會議名稱": {"type": "string"},
        "時間": {"type": "string"},
        "地點": {"type": "string"},
        "出席人員": {"type": "string"},
        "列席人員": {"type": "string"},
        "主席": {"type": "string"},
        "記錄": {"type": "string"},
    },
    "required": ["會議名稱", "時間", "地點", "出席人員", "列席人員", "主席", "記錄"],
}

_AGENDA_SCHEMA = {
    "type": "object",
    "properties": {
        "提案單位": {"type": "string"},
        "案由": {"type": "string"},
        "說明": {"type": "string"},
        "結論": {"type": "string"},
    },
    "required": ["提案單位", "案由", "說明", "結論"],
}


def summarize(text: str, base) -> Optional[str]:
    """入口。回傳摘要字串，或 None 表示無法處理（由 base 走 fallback）。"""
    agendas = _split_by_agenda(text)
    if agendas:
        return _agenda_based_summarize(text, agendas, base)

    logger.info("未偵測到議案標記，回退至通用摘要")
    return None


def _split_by_agenda(text: str) -> List[Dict]:
    """按「第X案」標記切分逐字稿，標記每案屬於報告或討論。

    回傳: [{type: "報告"|"討論", index: 1, text: "..."}, ...]
    """
    lines = text.split('\n')

    # 時間戳 pattern（例如 [00:01:23 - 00:02:34]）
    timestamp_re = re.compile(r'\[[\d:. -]+\]\s*')

    # 找出所有「第X案」的位置
    # 支援：第一案、第二案...第十案、第6案、第7案
    agenda_pattern = re.compile(
        r'第([一二三四五六七八九十]+|\d+)案'
    )
    # 偵測報告/討論分界
    section_pattern = re.compile(r'(報告事項|討論事項|承認及討論事項)')

    agenda_positions = []  # [(line_idx, case_num, raw_match)]
    section_changes = []   # [(line_idx, section_type)]

    for i, line in enumerate(lines):
        # 去掉時間戳再做 pattern 匹配（避免時間戳干擾）
        clean_line = timestamp_re.sub('', line)

        sec_match = section_pattern.search(clean_line)
        if sec_match:
            sec_type = '討論' if '討論' in sec_match.group(1) else '報告'
            section_changes.append((i, sec_type))

        match = agenda_pattern.search(clean_line)
        if match:
            raw_num = match.group(1)
            if raw_num.isdigit():
                num = int(raw_num)
            else:
                num = _CN_NUMS.get(raw_num, 0)
            if num > 0:
                agenda_positions.append((i, num, match.group(0)))

    if not agenda_positions:
        return []

    # 計算每行所屬的 section（報告 or 討論）
    def _get_section_at(line_idx: int) -> str:
        section = '報告'
        for sec_idx, sec_type in section_changes:
            if sec_idx <= line_idx:
                section = sec_type
            else:
                break
        return section

    # 去重：同一案可能被提到多次（如「回到第四案」「第五案通過」）
    # 只保留每個 (section, case_num) 的首次出現
    filtered = []
    seen = set()

    for line_idx, case_num, raw_match in agenda_positions:
        section = _get_section_at(line_idx)
        key = (section, case_num)
        if key not in seen:
            seen.add(key)
            filtered.append({
                'line_idx': line_idx,
                'type': section,
                'index': case_num,
            })

    # 提取每案的文字（從該案到下一案之間），去掉時間戳送 LLM
    agendas = []
    for i, item in enumerate(filtered):
        start = item['line_idx']
        end = filtered[i + 1]['line_idx'] if i + 1 < len(filtered) else len(lines)
        raw_lines = lines[start:end]
        clean_lines = [timestamp_re.sub('', l) for l in raw_lines]
        item['text'] = '\n'.join(clean_lines)
        agendas.append(item)

    logger.info(
        "議案切分: 報告 %d 案, 討論 %d 案",
        sum(1 for a in agendas if a['type'] == '報告'),
        sum(1 for a in agendas if a['type'] == '討論'),
    )
    return agendas


def _extract_header_text(text: str, first_agenda_line: int) -> str:
    """提取會議開頭（第一案之前）的文字，去掉時間戳。"""
    timestamp_re = re.compile(r'\[[\d:. -]+\]\s*')
    lines = text.split('\n')
    clean_lines = [timestamp_re.sub('', l) for l in lines[:first_agenda_line]]
    return '\n'.join(clean_lines)


def _agenda_based_summarize(text: str, agendas: List[Dict], base) -> str:
    """按議案送 LLM 提取結構化資訊，再由程式組裝。"""
    # 1. 提取會議基本資訊
    header_text = _extract_header_text(text, agendas[0]['line_idx'])
    header_info = _extract_header(header_text, base)

    # 2. 每案獨立送 LLM
    for i, agenda in enumerate(agendas):
        label = f"{agenda['type']}事項 第{agenda['index']}案"
        logger.info("提取議案 %d/%d: %s ...", i + 1, len(agendas), label)
        agenda['extracted'] = _extract_agenda_info(agenda, base)

    # 3. 程式組裝
    return _assemble_minutes(header_info, agendas)


def _extract_header(header_text: str, base) -> Dict[str, str]:
    """送 LLM 提取會議基本資訊，使用 structured output 強制 JSON 格式。"""
    if not header_text.strip():
        return {}

    prompt = base.header_prompt
    if not prompt:
        prompt = (
            "從以下董事會會議開場逐字稿中提取基本資訊，嚴格按格式輸出：\n\n"
            "會議名稱：（如 遠智證券股份有限公司第○屆董事會第○次會議議事錄）\n"
            "時間：（民國○年○月○日 下午○時○分）\n"
            "地點：（完整地址）\n"
            "出席人員：（姓名與職稱，逗號分隔）\n"
            "列席人員：（姓名與職稱，逗號分隔）\n"
            "主席：○○○\n"
            "記錄：○○○"
        )

    result = base._call_llm(prompt, header_text, json_schema=_HEADER_SCHEMA)
    try:
        parsed = json.loads(result)
    except json.JSONDecodeError:
        logger.warning("Header JSON 解析失敗，fallback 到 KV 解析: %s", result[:200])
        parsed = base._parse_key_value(result)

    # 檢查是否有必要欄位為空，retry 一次
    empty_keys = [k for k in ('時間', '地點', '出席人員') if not parsed.get(k)]
    if empty_keys:
        logger.warning("Header 欄位為空 %s，retry 一次", empty_keys)
        retry_result = base._call_llm(prompt, header_text, json_schema=_HEADER_SCHEMA)
        try:
            retry_parsed = json.loads(retry_result)
            for k in empty_keys:
                if retry_parsed.get(k):
                    parsed[k] = retry_parsed[k]
        except json.JSONDecodeError:
            pass

    return parsed


def _extract_agenda_info(agenda: Dict, base) -> Dict[str, str]:
    """送 LLM 提取單一議案的結構化資訊，使用 structured output 強制 JSON 格式。"""
    label = f"{agenda['type']}事項 第{agenda['index']}案"
    text_len = len(agenda.get('text', ''))
    logger.info("議案 %s 逐字稿字數: %d", label, text_len)
    if text_len > 20000:
        logger.warning("議案 %s 字數超過 20,000，可能影響 LLM 品質", label)

    prompt = base.agenda_prompt
    if not prompt:
        prompt = (
            "你是專業的董事會議事錄撰寫助手。"
            "以下是某一議案的逐字稿。\n"
            "請提取以下資訊，嚴格按格式輸出，不要加任何其他內容：\n\n"
            "提案單位：（從內容中提取）\n"
            "案由：（一句話概述）\n"
            "說明：（簡要說明重點，2-3句）\n"
            "結論：（報告案寫「洽悉。」，討論案寫表決結果如「照案通過。」）"
        )

    context = f"這是{agenda['type']}事項的第{agenda['index']}案。\n\n{agenda['text']}"
    result = base._call_llm(prompt, context, json_schema=_AGENDA_SCHEMA)

    try:
        parsed = json.loads(result)
    except json.JSONDecodeError:
        logger.warning("議案 %s JSON 解析失敗，fallback 到 KV 解析: %s", label, result[:200])
        parsed = base._parse_key_value(result)

    # 檢查是否有必要欄位為空，retry 一次
    empty_keys = [k for k in ('提案單位', '案由', '說明') if not parsed.get(k)]
    if empty_keys:
        logger.warning("議案 %s 欄位為空 %s，retry 一次", label, empty_keys)
        retry_result = base._call_llm(prompt, context, json_schema=_AGENDA_SCHEMA)
        try:
            retry_parsed = json.loads(retry_result)
            for k in empty_keys:
                if retry_parsed.get(k):
                    parsed[k] = retry_parsed[k]
        except json.JSONDecodeError:
            pass

    # 確保必要欄位存在
    required_keys = {'提案單位', '案由', '說明', '結論'}
    for key in required_keys:
        if key not in parsed or not parsed[key]:
            if key == '結論':
                parsed[key] = '洽悉。' if agenda['type'] == '報告' else '照案通過。'
            else:
                parsed[key] = '待補（需人工檢查）'

    return parsed


def _assemble_minutes(header: Dict[str, str], agendas: List[Dict]) -> str:
    """用程式碼組裝最終議事錄格式。"""
    parts = []

    # 標題
    title = header.get('會議名稱', '')
    if title:
        parts.append(title)
    parts.append('')

    # 壹～伍：基本資訊
    parts.append(f"壹、時間：{header.get('時間', '待補')}")
    parts.append(f"貳、地點：{header.get('地點', '待補')}")
    parts.append(f"參、出席人員：{header.get('出席人員', '待補')}")
    parts.append(f"肆、列席人員：{header.get('列席人員', '待補')}")

    chairman = header.get('主席', '待補')
    recorder = header.get('記錄', '待補')
    parts.append(f"伍、主席：{chairman}　　記錄：{recorder}")
    parts.append('')

    # 陸、報告事項（按案號排序）
    report_agendas = sorted(
        [a for a in agendas if a['type'] == '報告'], key=lambda a: a['index']
    )
    if report_agendas:
        parts.append('陸、報告事項')
        for agenda in report_agendas:
            info = agenda.get('extracted', {})
            parts.append(f"  第{_to_cn_num(agenda['index'])}案")
            parts.append(f"    提案單位：{info.get('提案單位', '待補')}")
            parts.append(f"    案由：{info.get('案由', '待補')}")
            parts.append(f"    說明：{info.get('說明', '待補')}")
            parts.append(f"    結論：{info.get('結論', '洽悉。')}")
            parts.append('')

    # 柒、討論事項（按案號排序）
    discuss_agendas = sorted(
        [a for a in agendas if a['type'] == '討論'], key=lambda a: a['index']
    )
    discuss_label = '柒' if report_agendas else '陸'
    if discuss_agendas:
        parts.append(f'{discuss_label}、討論事項')
        for agenda in discuss_agendas:
            info = agenda.get('extracted', {})
            parts.append(f"  第{_to_cn_num(agenda['index'])}案")
            parts.append(f"    提案單位：{info.get('提案單位', '待補')}")
            parts.append(f"    案由：{info.get('案由', '待補')}")
            parts.append(f"    說明：{info.get('說明', '待補')}")
            parts.append(f"    決議：{info.get('結論', '照案通過。')}")
            parts.append('')

    # 捌、臨時動議
    motion_label = _FORMAL_NUMS[len([x for x in [report_agendas, discuss_agendas] if x]) + 5]
    parts.append(f'{motion_label}、臨時動議：無')

    # 玖、散會
    dismiss_idx = len([x for x in [report_agendas, discuss_agendas] if x]) + 6
    dismiss_label = _FORMAL_NUMS[dismiss_idx] if dismiss_idx < len(_FORMAL_NUMS) else '玖'
    parts.append(f'{dismiss_label}、散會')

    return '\n'.join(parts)


def _to_cn_num(n: int) -> str:
    """數字轉中文：1→一, 2→二, ..., 10→十, 11→十一。"""
    cn = ['', '一', '二', '三', '四', '五', '六', '七', '八', '九', '十']
    if n <= 10:
        return cn[n]
    if n <= 19:
        return f"十{cn[n - 10]}"
    return str(n)
