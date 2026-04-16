"""
transcriber_qwen3.py - 使用 mlx-audio Qwen3-ASR-1.7B 轉錄中文音訊（Apple Silicon 專用）。

整檔直接轉錄，不需要外層 FFmpeg 切分。
不使用 ForcedAligner，segments 為空，適合只需要乾淨逐字稿、不需要時間戳的場景。
"""
import logging
from pathlib import Path
from typing import Dict

import numpy as np

from .transcriber import BaseTranscriber

logger = logging.getLogger(__name__)

QWEN3_ASR_MODEL = "mlx-community/Qwen3-ASR-1.7B-8bit"
_CHUNK_DURATION = 120.0  # Qwen3-ASR 建議的 chunk 長度（秒）


class Qwen3ASRTranscriber(BaseTranscriber):
    """
    使用 mlx-audio Qwen3-ASR 的轉錄後端（Apple Silicon 專用）。
    needs_external_split=False：整檔直接傳入，後端自行切成 2 分鐘子 chunk。
    回傳的 segments 為空，輸出純文字 txt。
    """
    needs_external_split: bool = False

    def __init__(self, course_name: str = None):
        super().__init__(course_name)
        self._asr_model = None
        self._system_prompt = self._load_system_prompt()

    def _load_system_prompt(self) -> str:
        if not self.course_name:
            return None
        prompt_file = Path(f"courses/{self.course_name}/prompt-qwen3.txt")
        if not prompt_file.exists():
            logger.info("未找到 prompt-qwen3.txt，不使用 system_prompt")
            return None
        prompt = prompt_file.read_text(encoding='utf-8').strip()
        logger.info("載入 system_prompt: %d 字", len(prompt))
        return prompt

    def _ensure_model_loaded(self) -> None:
        if self._asr_model is not None:
            return
        try:
            from mlx_audio.stt.utils import load_model as stt_load
            logger.info("載入 Qwen3-ASR 模型: %s", QWEN3_ASR_MODEL)
            self._asr_model = stt_load(QWEN3_ASR_MODEL)
            logger.info("Qwen3-ASR 模型載入完成")
        except Exception as e:
            logger.error("Qwen3-ASR 模型載入失敗: %s", e)
            raise

    def transcribe_full(self, audio_file: str) -> Dict:
        """整檔轉錄入口（Qwen3 路徑）。內部自行切成 2 分鐘子 chunk。"""
        self._ensure_model_loaded()
        try:
            import mlx.core as mx
            from mlx_audio.stt.utils import load_audio
            from mlx_audio.stt.models.qwen3_asr.qwen3_asr import split_audio_into_chunks

            logger.info("開始轉錄 (Qwen3-ASR): %s", audio_file)

            audio_np = np.array(load_audio(audio_file))
            chunks = split_audio_into_chunks(audio_np, sr=16000, chunk_duration=_CHUNK_DURATION)
            logger.info("分為 %d 個子 chunk", len(chunks))

            texts = []
            for i, (chunk_audio, _) in enumerate(chunks):
                logger.info("轉錄子 chunk %d/%d ...", i + 1, len(chunks))
                generate_kwargs = dict(
                    language="Chinese",
                    max_tokens=8192,
                    temperature=0.0,
                    repetition_penalty=1.1,
                    repetition_context_size=100,
                    verbose=False,
                )
                if self._system_prompt:
                    generate_kwargs["system_prompt"] = self._system_prompt
                result = self._asr_model.generate(chunk_audio, **generate_kwargs)
                texts.append(result.text.strip())

            mx.clear_cache()

            combined_text = "\n".join(t for t in texts if t)
            logger.info("轉錄完成 (Qwen3-ASR): %s", audio_file)

            return {
                "text": combined_text,
                "segments": [],
                "language": self.language,
            }

        except Exception as e:
            logger.error("轉錄失敗 %s: %s", audio_file, e)
            raise
