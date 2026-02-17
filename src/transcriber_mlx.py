import logging
from typing import Dict

from .transcriber import WhisperTranscriber

logger = logging.getLogger(__name__)


class MLXWhisperTranscriber(WhisperTranscriber):
    """
    使用 mlx-whisper 的轉錄後端（Apple Silicon 專用）。
    繼承 WhisperTranscriber，只覆寫模型載入和轉錄方法。
    """

    # mlx-whisper 模型名稱對照表
    MODEL_REPO_MAP = {
        "large-v3": "mlx-community/whisper-large-v3-mlx",
        "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
        "large-v2": "mlx-community/whisper-large-v2-mlx",
        "large": "mlx-community/whisper-large-v2-mlx",
        "medium": "mlx-community/whisper-medium-mlx",
        "small": "mlx-community/whisper-small-mlx",
        "base": "mlx-community/whisper-base-mlx",
        "tiny": "mlx-community/whisper-tiny-mlx",
    }

    def __init__(self, course_name: str = None):
        super().__init__(course_name)
        self._initialized = False

    def _ensure_model_loaded(self) -> None:
        if self._initialized:
            return
        try:
            import mlx_whisper  # noqa: F401
            import mlx.core as mx

            # 防止 word_timestamps 造成 memory leak
            mx.set_cache_limit(100_000_000)

            # mlx-whisper 不需要預載模型物件，transcribe() 時指定 path_or_hf_repo
            self._initialized = True

            repo = self._get_model_repo()
            logger.info(
                "mlx-whisper 初始化完成 (模型: %s, repo: %s)",
                self.model_name, repo,
            )

        except Exception as e:
            logger.error("mlx-whisper 初始化失敗: %s", e)
            raise

    def _get_model_repo(self) -> str:
        """將模型名稱轉換為 HuggingFace repo 路徑。"""
        repo = self.MODEL_REPO_MAP.get(self.model_name)
        if repo is None:
            # 如果不在對照表中，假設使用者直接指定了 repo 路徑
            return self.model_name
        return repo

    def transcribe_audio(self, audio_file: str, start_time: float = 0.0) -> Dict:
        self._ensure_model_loaded()
        try:
            import mlx_whisper

            logger.info("開始轉錄 (mlx-whisper): %s", audio_file)

            repo = self._get_model_repo()

            # hallucination_silence_threshold 需要特殊處理：config 無設定時傳 None
            hall_thresh = self.whisper_config.get('hallucination_silence_threshold')

            result = mlx_whisper.transcribe(
                audio_file,
                path_or_hf_repo=repo,
                language=self.language,
                initial_prompt=self._initial_prompt,
                word_timestamps=True,
                fp16=self.fp16,
                verbose=False,
                # mlx-whisper 不支援 beam search，只傳 threshold 參數
                compression_ratio_threshold=self.whisper_config.get('compression_ratio_threshold', 2.4),
                logprob_threshold=self.whisper_config.get('logprob_threshold', -1.0),
                no_speech_threshold=self.whisper_config.get('no_speech_threshold', 0.6),
                hallucination_silence_threshold=hall_thresh,
            )

            # mlx-whisper 回傳格式跟 openai-whisper 一致，直接調整時間戳
            adjusted_result = self._adjust_timestamps(result, start_time)

            # 釋放 Metal cache，防止 word_timestamps 造成記憶體持續成長
            import mlx.core as mx
            mx.clear_cache()

            logger.info("轉錄完成 (mlx-whisper): %s", audio_file)
            return adjusted_result

        except Exception as e:
            logger.error("轉錄失敗 %s: %s", audio_file, e)
            raise
