import json
import logging
import re
import urllib.request
import urllib.error
from pathlib import Path
from typing import Dict, List, Optional

from .config import config
from .course_loader import load_course_module

logger = logging.getLogger(__name__)

MAP_PROMPT = """你是逐字稿摘要助手。請摘要以下錄音逐字稿片段。
列出：
1. 主要議題或主題
2. 關鍵內容重點
3. 結論或重要資訊
保持客觀，使用繁體中文。"""


class Summarizer:
    def __init__(self, course_name: str):
        self.course_name = course_name
        llm_config = config.get_llm_config()
        self.model = llm_config.get('model', 'qwen3:14b')
        self.base_url = llm_config.get('base_url', 'http://localhost:11434')
        self.chunk_size = llm_config.get('chunk_size', 2000)
        self.temperature = llm_config.get('temperature', 0.3)
        self.num_predict = llm_config.get('num_predict', 4096)
        self.agenda_prompt = self._load_prompt('prompt-summarize.txt')
        self.header_prompt = self._load_prompt('prompt-summarize-header.txt')
        self._course_summarizer = load_course_module(course_name, 'summarizer')

    def _load_prompt(self, filename: str) -> Optional[str]:
        prompt_file = Path(f"courses/{self.course_name}/{filename}")
        if prompt_file.exists():
            return prompt_file.read_text(encoding='utf-8').strip()
        return None

    def summarize_text(self, text: str) -> str:
        """主入口：接受逐字稿文字，回傳摘要。"""
        if not text.strip():
            raise ValueError("逐字稿內容為空")

        logger.info("逐字稿長度: %d 字", len(text))

        # 優先使用課程專屬 summarizer
        if self._course_summarizer and hasattr(self._course_summarizer, 'summarize'):
            result = self._course_summarizer.summarize(text, self)
            if result is not None:
                return result

        # Fallback: 通用 map-reduce
        logger.info("使用通用 map-reduce 摘要")
        if len(text) <= self.chunk_size:
            fallback_prompt = self.agenda_prompt or MAP_PROMPT
            return self._call_llm(fallback_prompt, text)
        return self._map_reduce(text)

    def summarize(self, input_file: str) -> str:
        """從轉錄 JSON 檔案讀取文字並摘要。"""
        text = self._extract_text(input_file)
        return self.summarize_text(text)

    def _extract_text(self, input_file: str) -> str:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if isinstance(data, dict) and 'text' in data:
            return data['text']
        if isinstance(data, dict) and 'segments' in data:
            return ''.join(seg.get('text', '') for seg in data['segments'])
        raise ValueError(f"無法從 JSON 中提取文字: {input_file}")

    # ── 通用 KV 解析 ──

    def _parse_key_value(self, text: str) -> Dict[str, str]:
        """解析 LLM 回傳的「key：value」格式。"""
        result = {}
        current_key = None
        current_value_lines = []

        for line in text.strip().split('\n'):
            line = line.strip()
            if not line:
                continue
            # 嘗試匹配 key：value 或 key:value
            kv_match = re.match(r'^([^：:]{1,10})[：:](.*)$', line)
            if kv_match:
                # 儲存前一個 key
                if current_key:
                    result[current_key] = '\n'.join(current_value_lines).strip()
                current_key = kv_match.group(1).strip()
                current_value_lines = [kv_match.group(2).strip()]
            elif current_key:
                current_value_lines.append(line)

        if current_key:
            result[current_key] = '\n'.join(current_value_lines).strip()

        return result

    # ── Fallback: Map-Reduce ──

    def _map_reduce(self, text: str) -> str:
        chunks = self._split_text(text, self.chunk_size)
        logger.info("Map 階段: 切分為 %d 段", len(chunks))

        summaries = []
        for i, chunk in enumerate(chunks, 1):
            logger.info("Map %d/%d ...", i, len(chunks))
            summary = self._call_llm(MAP_PROMPT, chunk)
            summaries.append(summary)

        combined = "\n\n---\n\n".join(
            f"【第 {i} 段摘要】\n{s}" for i, s in enumerate(summaries, 1)
        )
        logger.info("Reduce 階段: 合併 %d 份摘要", len(summaries))
        fallback_prompt = self.agenda_prompt or MAP_PROMPT
        return self._call_llm(fallback_prompt, combined)

    def _split_text(self, text: str, chunk_size: int) -> List[str]:
        """在句號或換行邊界切分，避免切在句子中間。"""
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            if end >= len(text):
                chunks.append(text[start:])
                break
            boundary = end
            for sep in ['。\n', '。', '.\n', '.', '\n']:
                pos = text.rfind(sep, start + chunk_size // 2, end + 1)
                if pos != -1:
                    boundary = pos + len(sep)
                    break
            chunks.append(text[start:boundary])
            start = boundary
        return chunks

    # ── LLM 呼叫 ──

    def _call_llm(self, system_prompt: str, user_content: str,
                  json_schema: Optional[dict] = None) -> str:
        """呼叫 LLM。

        若提供 json_schema，使用 Ollama native /api/chat + format 參數
        做 grammar-based structured output（decode 層級強制 JSON 格式）。
        否則走 OpenAI-compatible /v1/chat/completions。

        若 system_prompt 以 /no_think 開頭，會將其移至 user_content 前面
        （qwen3 只在 user message 識別 /no_think）。
        """
        # qwen3 的 /no_think 必須在 user message 才生效
        if system_prompt.startswith('/no_think'):
            system_prompt = system_prompt[len('/no_think'):].lstrip('\n')
            user_content = f"/no_think\n{user_content}"

        if json_schema:
            return self._call_llm_native(system_prompt, user_content, json_schema)

        url = f"{self.base_url}/v1/chat/completions"
        payload = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": self.temperature,
            "max_tokens": self.num_predict,
            "stream": False,
        }).encode('utf-8')

        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = json.loads(resp.read().decode('utf-8'))
            return data['choices'][0]['message']['content']
        except urllib.error.URLError as e:
            raise ConnectionError(
                f"無法連線到 LLM server ({self.base_url}): {e}"
            ) from e

    def _call_llm_native(self, system_prompt: str, user_content: str,
                         json_schema: dict) -> str:
        """透過 Ollama native /api/chat 呼叫，使用 format 參數強制 JSON 輸出。"""
        url = f"{self.base_url}/api/chat"
        payload = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "stream": False,
            "format": json_schema,
            "think": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.num_predict,
            },
        }).encode('utf-8')

        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = json.loads(resp.read().decode('utf-8'))
            return data['message']['content']
        except urllib.error.URLError as e:
            raise ConnectionError(
                f"無法連線到 LLM server ({self.base_url}): {e}"
            ) from e
