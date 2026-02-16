import json
import logging
import urllib.request
import urllib.error
from pathlib import Path
from typing import List

from .config import config

logger = logging.getLogger(__name__)

MAP_PROMPT = """你是會議記錄助手。請摘要以下董事會錄音逐字稿片段。
列出：
1. 討論的議題
2. 關鍵發言內容
3. 做出的決議或結論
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
        self.prompt_template = self._load_prompt_template()

    def _load_prompt_template(self) -> str:
        prompt_file = Path(f"courses/{self.course_name}/prompt-summarize.txt")
        if prompt_file.exists():
            return prompt_file.read_text(encoding='utf-8').strip()
        logger.warning("找不到 %s，使用預設 reduce prompt", prompt_file)
        return "請根據以下會議內容摘要，生成正式的董事會議事錄。使用繁體中文。"

    def summarize_text(self, text: str) -> str:
        """主入口：接受逐字稿文字，回傳摘要。"""
        if not text.strip():
            raise ValueError("逐字稿內容為空")

        logger.info("逐字稿長度: %d 字", len(text))

        if len(text) <= self.chunk_size:
            return self._call_llm(self.prompt_template, text)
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

    def _map_reduce(self, text: str) -> str:
        chunks = self._split_text(text, self.chunk_size)
        logger.info("Map 階段: 切分為 %d 段", len(chunks))

        # Map: 每段摘要
        summaries = []
        for i, chunk in enumerate(chunks, 1):
            logger.info("Map %d/%d ...", i, len(chunks))
            summary = self._call_llm(MAP_PROMPT, chunk)
            summaries.append(summary)

        # Reduce: 合併生成最終議事錄
        combined = "\n\n---\n\n".join(
            f"【第 {i} 段摘要】\n{s}" for i, s in enumerate(summaries, 1)
        )
        logger.info("Reduce 階段: 合併 %d 份摘要", len(summaries))
        return self._call_llm(self.prompt_template, combined)

    def _split_text(self, text: str, chunk_size: int) -> List[str]:
        """在句號或換行邊界切分，避免切在句子中間。"""
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            if end >= len(text):
                chunks.append(text[start:])
                break
            # 往回找最近的句號或換行
            boundary = end
            for sep in ['。\n', '。', '.\n', '.', '\n']:
                pos = text.rfind(sep, start + chunk_size // 2, end + 1)
                if pos != -1:
                    boundary = pos + len(sep)
                    break
            chunks.append(text[start:boundary])
            start = boundary
        return chunks

    def _call_llm(self, system_prompt: str, user_content: str) -> str:
        """透過 OpenAI-compatible API 呼叫 LLM。"""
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
