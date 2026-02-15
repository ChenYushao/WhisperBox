import whisper
import torch
import logging
from pathlib import Path
from typing import Dict, List, Optional
import json
from .config import config

logger = logging.getLogger(__name__)

class WhisperTranscriber:
    def __init__(self, course_name: str = None):
        self.course_name = course_name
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
        """
        根據設備類型自動決定是否使用 FP16
        CPU 不支援 FP16，GPU 可以使用 FP16
        """
        config_fp16 = self.whisper_config.get('fp16', True)
        
        if self.device == 'cpu':
            # CPU 不支援 FP16，強制使用 FP32
            return False
        elif self.device in ['cuda', 'mps']:
            # GPU 可以使用 FP16，使用配置值
            return config_fp16
        else:
            # 其他情況使用配置值
            return config_fp16
    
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
                logger.warning(f"無效的線程數設定 '{threads_config}'，使用自動模式")
                target_threads = max(2, system_cpu_count // 2)
        
        # 設定線程數
        torch.set_num_threads(target_threads)
        
        # 顯示線程資訊
        actual_threads = torch.get_num_threads()
        logger.info(f"CPU 線程設定 - 系統: {system_cpu_count}核, 配置: {threads_config}, 實際使用: {actual_threads}線程")
        
        # 如果是 CPU 設備，提供發熱提示
        if self.device == 'cpu':
            heat_level = "高" if actual_threads >= 6 else "中" if actual_threads >= 4 else "低"
            logger.info(f"發熱程度預估: {heat_level} (使用 {actual_threads} 線程)")
    
    def _ensure_model_loaded(self) -> None:
        if self.model is not None:
            return
        try:
            logger.info(f"正在載入 Whisper 模型: {self.model_name} (裝置: {self.device})")

            models_dir = config.get('paths.models_dir', 'models')
            Path(models_dir).mkdir(parents=True, exist_ok=True)

            self.model = whisper.load_model(
                self.model_name,
                device=self.device,
                download_root=models_dir
            )

            logger.info("Whisper 模型載入完成")

        except Exception as e:
            logger.error(f"載入 Whisper 模型失敗: {e}")
            raise

    def transcribe_audio(self, audio_file: str, start_time: float = 0.0) -> Dict:
        self._ensure_model_loaded()
        try:
            logger.info(f"開始轉錄: {audio_file}")

            # Whisper 轉錄選項
            options = {
                'language': self.language,
                'task': self.task,
                'fp16': self.fp16,
                'verbose': False,
                'word_timestamps': True,
                'initial_prompt': self._initial_prompt
            }
            
            # 執行轉錄
            result = self.model.transcribe(audio_file, **options)
            
            # 調整時間戳
            adjusted_result = self._adjust_timestamps(result, start_time)
            
            logger.info(f"轉錄完成: {audio_file}")
            return adjusted_result
            
        except Exception as e:
            logger.error(f"轉錄失敗 {audio_file}: {e}")
            raise
    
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
                f"prompt-whisper.txt 超過 224 tokens（{token_count} tokens），"
                f"Whisper 會截斷超出的部分"
            )

        logger.info(f"initial_prompt: 從 prompt-whisper.txt 載入（{len(prompt)} 字 / {token_count} tokens）")
        return prompt

    def _get_tokenizer(self):
        """取得 Whisper tokenizer（一次性初始化）。"""
        if not hasattr(self, '_tokenizer'):
            import whisper
            self._tokenizer = whisper.tokenizer.get_tokenizer(
                multilingual=True, language='zh'
            )
        return self._tokenizer
    
    def _adjust_timestamps(self, result: Dict, start_offset: float) -> Dict:
        if start_offset == 0.0:
            return result
        
        # 調整片段時間戳
        for segment in result.get('segments', []):
            segment['start'] += start_offset
            segment['end'] += start_offset
            
            # 調整詞彙時間戳
            for word in segment.get('words', []):
                word['start'] += start_offset
                word['end'] += start_offset
        
        return result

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
            # 檢查是否有 segments 資訊，如果有就使用時間戳格式
            segments = result.get('segments', [])
            if segments:
                # 使用時間戳格式
                for segment in segments:
                    start_time = self._format_timestamp_simple(segment.get('start', 0))
                    end_time = self._format_timestamp_simple(segment.get('end', 0))
                    text = segment.get('text', '').strip()
                    
                    if text:  # 只輸出有內容的段落
                        f.write(f"[{start_time} - {end_time}] {text}\n\n")
            else:
                # 備用方案：使用純文字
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
                
                f.write(f"{i}\n")
                f.write(f"{start_time} --> {end_time}\n")
                f.write(f"{text}\n\n")
    
    def _save_as_vtt(self, result: Dict, output_file: str) -> None:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("WEBVTT\n\n")
            
            for segment in result.get('segments', []):
                start_time = self._format_timestamp(segment['start'], vtt=True)
                end_time = self._format_timestamp(segment['end'], vtt=True)
                text = segment['text'].strip()
                
                f.write(f"{start_time} --> {end_time}\n")
                f.write(f"{text}\n\n")
    
    def _format_timestamp(self, total_seconds: float, vtt: bool = False) -> str:
        hours = int(total_seconds // 3600)
        minutes = int((total_seconds % 3600) // 60)
        secs = total_seconds % 60

        if vtt:
            return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"
        else:
            return f"{hours:02d}:{minutes:02d}:{secs:06.3f}".replace('.', ',')

    def _format_timestamp_simple(self, total_seconds: float) -> str:
        """
        簡化的時間戳格式，用於 TXT 檔案
        格式: HH:MM:SS
        """
        hours = int(total_seconds // 3600)
        minutes = int((total_seconds % 3600) // 60)
        secs = int(total_seconds % 60)

        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    
