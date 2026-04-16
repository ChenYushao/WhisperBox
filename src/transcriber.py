import os
import whisper
import torch
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List
import json
from .config import config

logger = logging.getLogger(__name__)

GAP_THRESHOLD = 5.0   # 秒 — 低於此不補（正常停頓）
GAP_PADDING = 2.0     # 秒 — 前後各加 padding，給 Whisper 足夠上下文
MAX_GAP_FILLS = 20    # 最多補轉的空洞數量


class BaseTranscriber(ABC):
    """所有轉錄後端的抽象基底類別。

    needs_external_split = True  → Whisper 路徑：BatchProcessor 負責 FFmpeg 切分，
                                   後端實作 transcribe_audio(chunk, start_time)
    needs_external_split = False → Qwen3 路徑：整檔直接傳入，
                                   後端實作 transcribe_full(audio_file)
    """
    needs_external_split: bool = True

    def __init__(self, course_name: str = None):
        self.course_name = course_name
        self.language = config.get('whisper.language', 'zh')

    @abstractmethod
    def _ensure_model_loaded(self) -> None: ...

    def _backend_label(self) -> str:
        return self.__class__.__name__

    def _after_transcribe(self) -> None:
        """子類可選 hook：清 GPU cache 等。預設 no-op。"""
        pass

    # ── 轉錄 template method（兩條路徑共用框架）──

    def transcribe_audio(self, audio_file: str, start_time: float = 0.0) -> Dict:
        """Whisper 路徑：對切好的 chunk 轉錄。子類實作 _do_transcribe_chunk。"""
        self._ensure_model_loaded()
        label = self._backend_label()
        try:
            logger.info("開始轉錄 (%s): %s", label, audio_file)
            result = self._do_transcribe_chunk(audio_file, start_time)
            adjusted = self._adjust_timestamps(result, start_time)
            self._after_transcribe()
            logger.info("轉錄完成 (%s): %s", label, audio_file)
            return adjusted
        except Exception as e:
            logger.error("轉錄失敗 (%s) %s: %s", label, audio_file, e)
            raise

    def transcribe_full(self, audio_file: str) -> Dict:
        """整檔路徑：直接餵整個音檔。子類實作 _do_transcribe_full。"""
        self._ensure_model_loaded()
        label = self._backend_label()
        try:
            logger.info("開始轉錄 (%s): %s", label, audio_file)
            result = self._do_transcribe_full(audio_file)
            self._after_transcribe()
            logger.info("轉錄完成 (%s): %s", label, audio_file)
            return result
        except Exception as e:
            logger.error("轉錄失敗 (%s) %s: %s", label, audio_file, e)
            raise

    def _do_transcribe_chunk(self, audio_file: str, start_time: float) -> Dict:
        raise NotImplementedError(f"{self._backend_label()} 不支援 chunk 轉錄路徑")

    def _do_transcribe_full(self, audio_file: str) -> Dict:
        raise NotImplementedError(f"{self._backend_label()} 不支援整檔轉錄路徑")

    def _adjust_timestamps(self, result: Dict, start_offset: float) -> Dict:
        if start_offset == 0.0:
            return result
        for segment in result.get('segments', []):
            segment['start'] += start_offset
            segment['end'] += start_offset
            for word in segment.get('words', []):
                word['start'] += start_offset
                word['end'] += start_offset
        return result

    # ── 共用：儲存轉錄結果 ──

    def save_transcription(self, result: Dict, output_file: str, format_type: str = 'txt') -> None:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format_type == 'txt':
            self._save_as_txt(result, output_file)
        elif format_type == 'json':
            self._save_as_json(result, output_file)
        elif format_type == 'srt':
            self._save_as_srt(result, output_file)
        elif format_type == 'vtt':
            self._save_as_vtt(result, output_file)
        else:
            raise ValueError(f"不支援的輸出格式: {format_type}")

    def _save_as_txt(self, result: Dict, output_file: str) -> None:
        with open(output_file, 'w', encoding='utf-8') as f:
            segments = result.get('segments', [])
            if segments:
                for segment in segments:
                    start_time = self._format_timestamp_simple(segment.get('start', 0))
                    end_time = self._format_timestamp_simple(segment.get('end', 0))
                    text = segment.get('text', '').strip()
                    if text:
                        f.write(f"[{start_time} - {end_time}] {text}\n\n")
            else:
                f.write(result.get('text', ''))

    def _save_as_json(self, result: Dict, output_file: str) -> None:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

    def _save_as_srt(self, result: Dict, output_file: str) -> None:
        with open(output_file, 'w', encoding='utf-8') as f:
            for i, segment in enumerate(result.get('segments', []), 1):
                start_time = self._format_timestamp(segment['start'])
                end_time = self._format_timestamp(segment['end'])
                text = segment['text'].strip()
                f.write(f"{i}\n{start_time} --> {end_time}\n{text}\n\n")

    def _save_as_vtt(self, result: Dict, output_file: str) -> None:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("WEBVTT\n\n")
            for segment in result.get('segments', []):
                start_time = self._format_timestamp(segment['start'], vtt=True)
                end_time = self._format_timestamp(segment['end'], vtt=True)
                text = segment['text'].strip()
                f.write(f"{start_time} --> {end_time}\n{text}\n\n")

    def _format_timestamp(self, total_seconds: float, vtt: bool = False) -> str:
        hours = int(total_seconds // 3600)
        minutes = int((total_seconds % 3600) // 60)
        secs = total_seconds % 60
        if vtt:
            return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"
        else:
            return f"{hours:02d}:{minutes:02d}:{secs:06.3f}".replace('.', ',')

    def _format_timestamp_simple(self, total_seconds: float) -> str:
        hours = int(total_seconds // 3600)
        minutes = int((total_seconds % 3600) // 60)
        secs = int(total_seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    # ── Whisper 路徑預設介面（needs_external_split=False 的後端不需實作）──

    def fill_gaps(self, combined_result: Dict, audio_file: str,
                  temp_dir: str, audio_splitter) -> Dict:
        """預設 passthrough；Whisper 路徑後端覆寫此方法。"""
        return combined_result

class WhisperTranscriber(BaseTranscriber):
    needs_external_split: bool = True

    def __init__(self, course_name: str = None):
        super().__init__(course_name)
        self.whisper_config = config.get_whisper_config()
        self.model_name = self.whisper_config.get('model', 'large-v3')
        self.language = self.whisper_config.get('language', 'zh')
        self.task = self.whisper_config.get('task', 'transcribe')
        self.device = self._get_device()

        # 根據設備自動決定 FP16 設定
        self.fp16 = self._determine_fp16()

        # 設定 CPU 線程數
        self._setup_cpu_threads()

        self.model = None
        self._tokenizer = None
        self._initial_prompt = self._get_initial_prompt()

    def _get_device(self) -> str:
        device_config = self.whisper_config.get('device', 'auto')

        if device_config == 'auto':
            if torch.cuda.is_available():
                return 'cuda'
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return 'mps'  # Apple Silicon GPU
            else:
                return 'cpu'

        return device_config

    def _determine_fp16(self) -> bool:
        """根據設備類型自動決定是否使用 FP16。CPU 不支援 FP16。"""
        if self.device == 'cpu':
            return False
        return self.whisper_config.get('fp16', True)

    def _setup_cpu_threads(self) -> None:
        """
        設定和顯示 CPU 線程使用情況
        """
        # 獲取系統信息
        system_cpu_count = torch.get_num_threads()  # 系統預設線程數

        # 獲取配置設定
        processing_config = config.get_processing_config()
        threads_config = processing_config.get('cpu_threads', 'auto')

        # 決定實際使用的線程數
        if threads_config == 'auto':
            # 自動模式：使用系統核心數的一半，最少2個
            target_threads = max(2, system_cpu_count // 2)
        else:
            try:
                target_threads = int(threads_config)
                # 限制在合理範圍內
                target_threads = max(1, min(target_threads, system_cpu_count))
            except (ValueError, TypeError):
                logger.warning("無效的線程數設定 '%s'，使用自動模式", threads_config)
                target_threads = max(2, system_cpu_count // 2)

        # 設定線程數
        torch.set_num_threads(target_threads)

        # 顯示線程資訊
        actual_threads = torch.get_num_threads()
        logger.info("CPU 線程設定 - 系統: %d核, 配置: %s, 實際使用: %d線程",
                     system_cpu_count, threads_config, actual_threads)

        # 如果是 CPU 設備，提供發熱提示
        if self.device == 'cpu':
            heat_level = "高" if actual_threads >= 6 else "中" if actual_threads >= 4 else "低"
            logger.info("發熱程度預估: %s (使用 %d 線程)", heat_level, actual_threads)

    def _ensure_model_loaded(self) -> None:
        if self.model is not None:
            return
        try:
            logger.info("正在載入 Whisper 模型: %s (裝置: %s)", self.model_name, self.device)

            models_dir = config.get('paths.models_dir', 'models')
            Path(models_dir).mkdir(parents=True, exist_ok=True)

            self.model = whisper.load_model(
                self.model_name,
                device=self.device,
                download_root=models_dir
            )

            logger.info("Whisper 模型載入完成")

        except Exception as e:
            logger.error("載入 Whisper 模型失敗: %s", e)
            raise

    def _do_transcribe_chunk(self, audio_file: str, start_time: float) -> Dict:
        hall_thresh = self.whisper_config.get('hallucination_silence_threshold')
        options = {
            'language': self.language,
            'task': self.task,
            'fp16': self.fp16,
            'verbose': False,
            'word_timestamps': True,
            'initial_prompt': self._initial_prompt,
            'beam_size': self.whisper_config.get('beam_size', 5),
            'patience': self.whisper_config.get('patience', 1.0),
            'compression_ratio_threshold': self.whisper_config.get('compression_ratio_threshold', 2.4),
            'logprob_threshold': self.whisper_config.get('logprob_threshold', -1.0),
            'no_speech_threshold': self.whisper_config.get('no_speech_threshold', 0.6),
            'hallucination_silence_threshold': hall_thresh,
        }
        return self.model.transcribe(audio_file, **options)

    def _get_initial_prompt(self) -> str:
        if not self.course_name:
            return ''

        prompt_file = Path(f"courses/{self.course_name}/prompt-whisper.txt")
        if not prompt_file.exists():
            raise FileNotFoundError(
                f"課程 {self.course_name} 未找到 prompt-whisper.txt，"
                f"請在 courses/{self.course_name}/ 下建立此檔案"
            )

        prompt = prompt_file.read_text(encoding='utf-8').strip()
        if not prompt:
            raise ValueError(f"prompt-whisper.txt 是空的: {prompt_file}")

        token_count = len(self._get_tokenizer().encode(prompt))
        if token_count > 224:
            logger.warning(
                "prompt-whisper.txt 超過 224 tokens（%d tokens），"
                "Whisper 會截斷超出的部分", token_count
            )

        logger.info("initial_prompt: 從 prompt-whisper.txt 載入（%d 字 / %d tokens）",
                     len(prompt), token_count)
        return prompt

    def _get_tokenizer(self):
        """取得 Whisper tokenizer（一次性初始化）。"""
        if self._tokenizer is None:
            self._tokenizer = whisper.tokenizer.get_tokenizer(
                multilingual=True, language='zh'
            )
        return self._tokenizer

    def combine_transcriptions(self, transcriptions: List[Dict]) -> Dict:
        combined_segments = []
        last_end_time = 0.0

        for transcription in transcriptions:
            for segment in transcription.get('segments', []):
                # 跳過與前一個 chunk 重疊的段落（overlap 去重）
                if segment.get('start', 0) < last_end_time:
                    continue
                combined_segments.append(segment)
                end = segment.get('end', 0)
                if end > last_end_time:
                    last_end_time = end

        combined_text = ''.join(seg.get('text', '').strip() for seg in combined_segments)

        return {
            'text': combined_text,
            'segments': combined_segments,
            'language': self.language,
            'chunk_count': len(transcriptions)
        }

    def fill_gaps(self, combined_result: Dict, audio_file: str,
                  temp_dir: str, audio_splitter) -> Dict:
        """
        掃描合併結果中的時間空洞，從原始音檔切出空洞片段重新轉錄並插入。
        只跑一輪，不遞迴。
        """
        segments = combined_result.get('segments', [])
        if len(segments) < 2:
            return combined_result

        # 找出所有超過閾值的空洞
        gaps = []
        for i in range(len(segments) - 1):
            prev_end = segments[i].get('end', 0)
            next_start = segments[i + 1].get('start', 0)
            gap_duration = next_start - prev_end
            if gap_duration > GAP_THRESHOLD:
                gaps.append((prev_end, next_start, gap_duration))

        if not gaps:
            logger.info("未偵測到時間空洞")
            return combined_result

        logger.info("偵測到 %d 個時間空洞", len(gaps))

        # 限制補轉數量
        if len(gaps) > MAX_GAP_FILLS:
            logger.warning(
                "空洞數量 %d 超過上限 %d，只補轉前 %d 個",
                len(gaps), MAX_GAP_FILLS, MAX_GAP_FILLS
            )
            gaps = gaps[:MAX_GAP_FILLS]

        # 對每個空洞進行補轉
        gap_chunks = []
        new_segments = []
        Path(temp_dir).mkdir(parents=True, exist_ok=True)

        for idx, (gap_start, gap_end, gap_duration) in enumerate(gaps):
            logger.info(
                "補轉空洞 %d/%d: %.1fs - %.1fs（%.1f 秒）",
                idx + 1, len(gaps), gap_start, gap_end, gap_duration
            )

            # 加 padding 切出片段
            extract_start = max(0, gap_start - GAP_PADDING)
            extract_end = gap_end + GAP_PADDING
            extract_duration = extract_end - extract_start

            chunk_file = os.path.join(temp_dir, f"gap_fill_{idx:03d}.wav")
            gap_chunks.append(chunk_file)

            success = audio_splitter.extract_chunk(
                audio_file, chunk_file, extract_start, extract_duration
            )
            if not success:
                logger.warning("空洞片段切分失敗: %.1fs - %.1fs", gap_start, gap_end)
                continue

            try:
                result = self.transcribe_audio(chunk_file, start_time=extract_start)
            except Exception as e:
                logger.warning("空洞補轉失敗 %.1fs - %.1fs: %s", gap_start, gap_end, e)
                continue

            # 只保留落在原始空洞時間範圍內的 segments
            for seg in result.get('segments', []):
                seg_start = seg.get('start', 0)
                seg_end = seg.get('end', 0)
                if seg_end > gap_start and seg_start < gap_end:
                    new_segments.append(seg)

        # 清理暫存的 gap chunk 檔案
        for chunk_file in gap_chunks:
            try:
                if os.path.exists(chunk_file):
                    os.remove(chunk_file)
            except OSError:
                pass

        if not new_segments:
            logger.info("補轉未產生新的 segments")
            return combined_result

        # 合併新舊 segments 並按時間排序
        all_segments = segments + new_segments
        all_segments.sort(key=lambda s: s.get('start', 0))

        # 重建 text
        combined_text = ''.join(
            seg.get('text', '').strip() for seg in all_segments
        )

        combined_result['segments'] = all_segments
        combined_result['text'] = combined_text

        logger.info(
            "空洞補轉完成：補了 %d 個空洞，新增 %d 個 segments",
            len(gaps), len(new_segments)
        )
        return combined_result

