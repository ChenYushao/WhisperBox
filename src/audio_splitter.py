import os
import subprocess
from pathlib import Path
from typing import List, Tuple
import logging
from .config import config

logger = logging.getLogger(__name__)

class AudioSplitter:
    def __init__(self):
        self.audio_config = config.get_audio_config()
        self.chunk_duration = self.audio_config.get('chunk_duration', 1800)  # 30分鐘
        self.overlap_duration = self.audio_config.get('overlap_duration', 30)  # 30秒重疊
        self.sample_rate = self.audio_config.get('sample_rate', 16000)
        self.format = self.audio_config.get('format', 'wav')
    
    def split_audio(self, input_file: str, output_dir: str, course_name: str) -> List[str]:
        input_path = Path(input_file)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 取得音檔資訊
        duration = self._get_audio_duration(input_file)
        logger.info(f"音檔總長度: {duration:.2f} 秒")
        
        # 計算需要切分的區塊數
        chunks = []
        start_time = 0
        chunk_index = 0
        
        while start_time < duration:
            end_time = min(start_time + self.chunk_duration, duration)
            
            # 產生輸出檔案名稱
            base_name = input_path.stem
            output_file = output_path / f"{base_name}_chunk_{chunk_index:03d}.{self.format}"
            
            # 切分音檔
            success = self._extract_chunk(
                input_file, 
                str(output_file), 
                start_time, 
                end_time - start_time
            )
            
            if success:
                chunks.append(str(output_file))
                logger.info(f"已建立區塊 {chunk_index}: {start_time:.1f}s - {end_time:.1f}s")
            else:
                logger.error(f"切分失敗: 區塊 {chunk_index}")
                break
            
            # 下一個區塊的開始時間（含重疊）
            start_time = end_time - self.overlap_duration
            chunk_index += 1
            
            # 如果剩餘時間太短，直接處理完整區塊
            if duration - start_time < self.overlap_duration:
                break
        
        logger.info(f"音檔切分完成，共 {len(chunks)} 個區塊")
        return chunks
    
    def _get_audio_duration(self, audio_file: str) -> float:
        try:
            cmd = [
                'ffprobe', 
                '-v', 'quiet',
                '-show_entries', 'format=duration',
                '-of', 'default=noprint_wrappers=1:nokey=1',
                audio_file
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            return float(result.stdout.strip())
            
        except (subprocess.CalledProcessError, ValueError) as e:
            logger.error(f"無法取得音檔長度: {e}")
            raise
    
    def _extract_chunk(self, input_file: str, output_file: str, start_time: float, duration: float) -> bool:
        try:
            cmd = [
                'ffmpeg',
                '-i', input_file,
                '-ss', str(start_time),
                '-t', str(duration),
                '-ar', str(self.sample_rate),
                '-ac', '1',  # 單聲道
                '-f', self.format,
                '-y',  # 覆蓋輸出檔案
                output_file
            ]
            
            # 靜音模式執行
            result = subprocess.run(
                cmd, 
                capture_output=True, 
                text=True, 
                check=True
            )
            
            # 檢查輸出檔案是否存在且有內容
            if os.path.exists(output_file) and os.path.getsize(output_file) > 0:
                return True
            else:
                logger.error(f"輸出檔案無效: {output_file}")
                return False
                
        except subprocess.CalledProcessError as e:
            logger.error(f"FFmpeg 錯誤: {e}")
            logger.error(f"FFmpeg stderr: {e.stderr}")
            return False
    
    def cleanup_chunks(self, chunk_files: List[str]) -> None:
        if not config.get('processing.temp_cleanup', False):
            return
        
        for chunk_file in chunk_files:
            try:
                if os.path.exists(chunk_file):
                    os.remove(chunk_file)
                    logger.debug(f"已清理暫存檔: {chunk_file}")
            except OSError as e:
                logger.warning(f"清理暫存檔失敗 {chunk_file}: {e}")
    
    def preprocess_audio(self, input_file: str, output_file: str) -> bool:
        try:
            # 音檔前處理：標準化音量、去除靜音
            cmd = [
                'ffmpeg',
                '-i', input_file,
                '-af', 'volume=1.0,silenceremove=start_periods=1:start_silence=0.5:start_threshold=-50dB',
                '-ar', str(self.sample_rate),
                '-ac', '1',
                '-f', self.format,
                '-y',
                output_file
            ]
            
            subprocess.run(cmd, capture_output=True, text=True, check=True)
            return True
            
        except subprocess.CalledProcessError as e:
            logger.error(f"音檔前處理失敗: {e}")
            return False
    
    def get_chunk_info(self, chunk_files: List[str]) -> List[Tuple[str, float, float]]:
        chunk_info = []
        current_time = 0.0
        
        for i, chunk_file in enumerate(chunk_files):
            try:
                duration = self._get_audio_duration(chunk_file)
                start_time = current_time
                end_time = start_time + duration
                
                chunk_info.append((chunk_file, start_time, end_time))
                current_time = end_time - self.overlap_duration
                
            except Exception as e:
                logger.error(f"無法取得區塊資訊 {chunk_file}: {e}")
        
        return chunk_info