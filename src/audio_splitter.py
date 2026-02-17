import os
import subprocess
from pathlib import Path
from typing import List, Tuple
import logging
import re
from .config import config

logger = logging.getLogger(__name__)

SUPPORTED_AUDIO_FORMATS = {'.mp3', '.wav', '.m4a', '.flac', '.aac', '.ogg'}

class AudioSplitter:
    def __init__(self):
        self.audio_config = config.get_audio_config()
        self.chunk_duration = self.audio_config.get('chunk_duration', 1800)  # 30分鐘
        self.overlap_duration = self.audio_config.get('overlap_duration', 30)  # 30秒重疊
        self.sample_rate = self.audio_config.get('sample_rate', 16000)
        self.format = self.audio_config.get('format', 'wav')

        # 靜音檢測設定
        self.silence_config = self.audio_config.get('silence_detection', {})
        self.silence_enabled = self.silence_config.get('enabled', False)
        self.silence_threshold = self.silence_config.get('threshold', -35)
        self.silence_min_duration = self.silence_config.get('min_duration', 1.5)
        self.silence_search_window = self.silence_config.get('search_window', 120)

    def split_audio(self, input_file: str, output_dir: str) -> List[Tuple[str, float, float]]:
        """
        切分音檔並回傳每個區塊的檔案路徑與在原始音檔中的起止時間。

        Returns:
            List of (chunk_file_path, start_time_in_original, end_time_in_original)
        """
        input_path = Path(input_file)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # 取得音檔資訊
        duration = self._get_audio_duration(input_file)
        logger.info("音檔總長度: %.2f 秒", duration)

        # 計算需要切分的區塊數
        chunks = []
        start_time = 0
        chunk_index = 0

        # 預先偵測靜音點 (如果啟用)
        silence_points = []
        if self.silence_enabled:
            logger.info("正在偵測靜音點...")
            silence_points = self._detect_silence(input_file)
            logger.info("偵測到 %d 個靜音點", len(silence_points))

        base_name = input_path.stem

        while start_time < duration:
            target_end_time = start_time + self.chunk_duration

            # 智能選擇切分點
            if self.silence_enabled and target_end_time < duration:
                optimal_end_time = self._find_optimal_split_point(
                    target_end_time, silence_points, duration
                )
                end_time = optimal_end_time
                logger.info("智能切分：目標 %.1fs → 最佳 %.1fs", target_end_time, end_time)
            else:
                end_time = min(target_end_time, duration)

            # 產生輸出檔案名稱
            output_file = output_path / f"{base_name}_chunk_{chunk_index:03d}.{self.format}"

            # 切分音檔
            success = self.extract_chunk(
                input_file,
                str(output_file),
                start_time,
                end_time - start_time
            )

            if success:
                chunks.append((str(output_file), start_time, end_time))
                logger.info("已建立區塊 %d: %.1fs - %.1fs", chunk_index, start_time, end_time)
            else:
                logger.error("切分失敗: 區塊 %d", chunk_index)
                break

            # 如果已經到達音檔結尾，停止切分
            if end_time >= duration:
                break

            # 下一個區塊的開始時間（含重疊）
            next_start_time = end_time - self.overlap_duration

            # 防止重複切分：如果下一個區塊的開始時間沒有前進，停止切分
            if next_start_time <= start_time:
                break

            # 如果剩餘時間太短（小於重疊時間），停止切分
            if duration - next_start_time < self.overlap_duration:
                break

            start_time = next_start_time
            chunk_index += 1

        logger.info("音檔切分完成，共 %d 個區塊", len(chunks))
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
            logger.error("無法取得音檔長度: %s", e)
            raise

    def extract_chunk(self, input_file: str, output_file: str, start_time: float, duration: float) -> bool:
        try:
            cmd = [
                'ffmpeg',
                '-ss', str(start_time),
                '-i', input_file,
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
                logger.error("輸出檔案無效: %s", output_file)
                return False

        except subprocess.CalledProcessError as e:
            logger.error("FFmpeg 錯誤: %s", e)
            logger.error("FFmpeg stderr: %s", e.stderr)
            return False

    def cleanup_chunks(self, chunks: List[Tuple[str, float, float]]) -> None:
        for chunk_file, _, _ in chunks:
            try:
                if os.path.exists(chunk_file):
                    os.remove(chunk_file)
                    logger.debug("已清理暫存檔: %s", chunk_file)
            except OSError as e:
                logger.warning("清理暫存檔失敗 %s: %s", chunk_file, e)

    def _detect_silence(self, audio_file: str) -> List[float]:
        """
        使用 FFmpeg 偵測音檔中的靜音點
        返回靜音開始時間的列表
        """
        try:
            cmd = [
                'ffmpeg',
                '-i', audio_file,
                '-af', f'silencedetect=noise={self.silence_threshold}dB:duration={self.silence_min_duration}',
                '-f', 'null',
                '-'
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False  # 不拋出異常，因為這個指令總是返回非零
            )

            # 解析 stderr 中的靜音偵測結果
            silence_points = []
            for line in result.stderr.split('\n'):
                if 'silence_start' in line:
                    # 例：[silencedetect @ ...] silence_start: 123.456
                    match = re.search(r'silence_start:\s*([0-9.]+)', line)
                    if match:
                        silence_time = float(match.group(1))
                        silence_points.append(silence_time)

            return sorted(silence_points)

        except Exception as e:
            logger.warning("靜音偵測失敗，將使用硬切分: %s", e)
            return []

    def _find_optimal_split_point(self, target_time: float, silence_points: List[float],
                                  total_duration: float) -> float:
        """
        在目標時間附近尋找最佳的靜音切分點
        """
        if not silence_points:
            return min(target_time, total_duration)

        # 搜尋窗口：目標時間前後各 search_window 秒
        search_start = max(0, target_time - self.silence_search_window)
        search_end = min(total_duration, target_time + self.silence_search_window)

        # 找到搜尋範圍內的靜音點
        candidates = [
            point for point in silence_points
            if search_start <= point <= search_end
        ]

        if not candidates:
            # 沒找到靜音點，使用硬切分
            logger.debug("在 %.1fs-%.1fs 範圍內未找到靜音點，使用硬切分",
                         search_start, search_end)
            return min(target_time, total_duration)

        # 選擇最接近目標時間的靜音點
        best_point = min(candidates, key=lambda x: abs(x - target_time))

        logger.debug("在 %d 個候選點中選擇 %.1fs (距目標 %.1fs)",
                     len(candidates), best_point, abs(best_point - target_time))
        return best_point
