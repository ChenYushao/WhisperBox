import whisper
import torch
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
from .config import config

logger = logging.getLogger(__name__)

class WhisperTranscriber:
    def __init__(self):
        self.whisper_config = config.get_whisper_config()
        self.model_name = self.whisper_config.get('model', 'large-v3')
        self.language = self.whisper_config.get('language', 'zh')
        self.task = self.whisper_config.get('task', 'transcribe')
        self.fp16 = self.whisper_config.get('fp16', True)
        self.device = self._get_device()
        
        self.model = None
        self._load_model()
    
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
    
    def _load_model(self) -> None:
        try:
            logger.info(f"正在載入 Whisper 模型: {self.model_name} (裝置: {self.device})")
            
            # 設定模型下載路径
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
        try:
            logger.info(f"開始轉錄: {audio_file}")
            
            # Whisper 轉錄選項
            options = {
                'language': self.language,
                'task': self.task,
                'fp16': self.fp16,
                'verbose': False,
                'word_timestamps': True,
                'initial_prompt': self._get_initial_prompt()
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
        prompts = {
            'zh': '以下是一段中文普通話錄音，內容關於紫微斗數命理學。請準確轉錄，保持專業術語的正確性。',
            'en': 'The following is a recording about Ziwei Doushu astrology. Please transcribe accurately.'
        }
        
        return prompts.get(self.language, '')
    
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
    
    def transcribe_chunks(self, chunk_info: List[Tuple[str, float, float]]) -> List[Dict]:
        transcriptions = []
        
        for chunk_file, start_time, end_time in chunk_info:
            try:
                result = self.transcribe_audio(chunk_file, start_time)
                
                # 添加區塊元資訊
                result['chunk_info'] = {
                    'file': chunk_file,
                    'start_time': start_time,
                    'end_time': end_time
                }
                
                transcriptions.append(result)
                
            except Exception as e:
                logger.error(f"區塊轉錄失敗 {chunk_file}: {e}")
                # 建立空結果以保持順序
                transcriptions.append({
                    'text': '',
                    'segments': [],
                    'language': self.language,
                    'chunk_info': {
                        'file': chunk_file,
                        'start_time': start_time,
                        'end_time': end_time,
                        'error': str(e)
                    }
                })
        
        return transcriptions
    
    def combine_transcriptions(self, transcriptions: List[Dict]) -> Dict:
        combined_text = []
        combined_segments = []
        
        for transcription in transcriptions:
            if transcription.get('text'):
                combined_text.append(transcription['text'])
            
            if transcription.get('segments'):
                combined_segments.extend(transcription['segments'])
        
        return {
            'text': ' '.join(combined_text),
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
    
    def _format_timestamp(self, seconds: float, vtt: bool = False) -> str:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        seconds = seconds % 60
        
        if vtt:
            return f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"
        else:
            return f"{hours:02d}:{minutes:02d}:{seconds:06.3f}".replace('.', ',')
    
    def get_model_info(self) -> Dict:
        return {
            'model_name': self.model_name,
            'device': self.device,
            'language': self.language,
            'task': self.task,
            'fp16': self.fp16
        }