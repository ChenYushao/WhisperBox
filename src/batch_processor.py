import os
import asyncio
import threading
from pathlib import Path
from typing import List, Dict, Optional
import logging
from dataclasses import dataclass
from .config import config
from .audio_splitter import AudioSplitter, SUPPORTED_AUDIO_FORMATS
from .transcriber import WhisperTranscriber
from .status_tracker import StatusTracker

logger = logging.getLogger(__name__)

@dataclass
class ProcessingTask:
    audio_file: str
    course_name: str
    task_id: str
    priority: int = 0

class BatchProcessor:
    def __init__(self, course_name: str, backend: str = None, suffix: str = ''):
        self.course_name = course_name
        self.suffix = suffix
        self.processing_config = config.get_processing_config()
        self.max_concurrent = self.processing_config.get('max_concurrent', 4)
        self.resume_on_failure = self.processing_config.get('resume_on_failure', True)

        self.audio_splitter = AudioSplitter()

        self.backend = backend or config.get('whisper.backend', 'openai-whisper')
        if self.backend == 'mlx-whisper':
            from .transcriber_mlx import MLXWhisperTranscriber
            self.transcriber = MLXWhisperTranscriber(course_name=course_name)
        elif self.backend == 'qwen3-asr':
            from .transcriber_qwen3 import Qwen3ASRTranscriber
            self.transcriber = Qwen3ASRTranscriber(course_name=course_name)
        else:
            self.transcriber = WhisperTranscriber(course_name=course_name)
        self._transcribe_lock = threading.Lock()  # Whisper model 不是 thread-safe
        self.status_tracker = StatusTracker()

        self.course_config = config.get_course_config(course_name)
        self.course_dir = f"courses/{course_name}"

    async def process_batch(self, tasks: List[ProcessingTask]) -> Dict[str, Dict]:
        logger.info("開始批次處理 %d 個檔案", len(tasks))

        # 初始化狀態追蹤
        for task in tasks:
            self.status_tracker.init_task(task.task_id, {
                'audio_file': task.audio_file,
                'course_name': task.course_name,
                'status': 'pending'
            })

        # 使用信號量控制並發數量
        semaphore = asyncio.Semaphore(self.max_concurrent)

        # 建立處理任務
        processing_tasks = [
            self._process_single_task(semaphore, task)
            for task in tasks
        ]

        # 並行執行所有任務
        results = await asyncio.gather(*processing_tasks, return_exceptions=True)

        # 整理結果
        final_results = {}
        for task, result in zip(tasks, results):
            if isinstance(result, Exception):
                logger.error("任務失敗 %s: %s", task.task_id, result)
                final_results[task.task_id] = {'success': False, 'error': str(result)}
            else:
                final_results[task.task_id] = {'success': True, 'output': result}

        logger.info("批次處理完成，成功: %d 個",
                     sum(1 for r in results if not isinstance(r, Exception)))

        self.status_tracker.flush()
        return final_results

    async def _process_single_task(self, semaphore: asyncio.Semaphore, task: ProcessingTask) -> str:
        async with semaphore:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                None,
                self._process_task_sync,
                task
            )

    def _process_task_sync(self, task: ProcessingTask) -> str:
        try:
            logger.info("處理任務: %s", task.task_id)

            # 更新狀態為處理中
            self.status_tracker.update_task_status(task.task_id, 'processing', {
                'stage': 'starting'
            })

            # 檢查是否需要恢復處理
            if self.resume_on_failure:
                existing_result = self._check_existing_result(task)
                if existing_result:
                    logger.info("發現已完成的結果: %s", task.task_id)
                    self.status_tracker.update_task_status(task.task_id, 'completed', {
                        'output_file': existing_result,
                        'stage': 'completed',
                        'skipped': True
                    })
                    return existing_result

            base_name = Path(task.audio_file).stem
            raw_output_dir = f"{self.course_dir}/output/raw"

            if self.transcriber.needs_external_split:
                combined_result, json_output_file = self._run_whisper_path(task, base_name, raw_output_dir)
            else:
                combined_result, json_output_file = self._run_qwen3_path(task, base_name, raw_output_dir)

            # 更新狀態為完成
            self.status_tracker.update_task_status(task.task_id, 'completed', {
                'output_file': f"{raw_output_dir}/{base_name}{self.suffix}.txt",
                'json_file': json_output_file,
                'transcription_length': len(combined_result.get('text', ''))
            })

            logger.info("任務完成: %s", task.task_id)
            return json_output_file

        except Exception as e:
            # 更新狀態為失敗
            self.status_tracker.update_task_status(task.task_id, 'failed', {
                'error': str(e)
            })
            logger.error("任務失敗 %s: %s", task.task_id, e)
            raise

    def _run_whisper_path(self, task: ProcessingTask, base_name: str, raw_output_dir: str):
        """Whisper 路徑：FFmpeg 切分 → chunk 轉錄 → 合併 → gap fill。"""
        temp_dir = f"{self.course_dir}/temp/{base_name}"
        Path(temp_dir).mkdir(parents=True, exist_ok=True)

        # 步驟1: 音檔切分
        self.status_tracker.update_task_status(task.task_id, 'processing', {'stage': 'splitting'})
        chunks = self.audio_splitter.split_audio(task.audio_file, temp_dir)
        if not chunks:
            raise RuntimeError(f"音檔切分失敗: {task.audio_file}")

        # 步驟2: 逐 chunk 轉錄
        chunks_output_dir = f"{raw_output_dir}/chunks"
        Path(chunks_output_dir).mkdir(parents=True, exist_ok=True)
        self.status_tracker.update_task_status(task.task_id, 'processing', {
            'stage': 'transcribing', 'total_chunks': len(chunks), 'completed_chunks': 0
        })

        retry_count = self.processing_config.get('chunk_retry_count', 1)
        transcriptions = []
        failed_chunks = []
        for i, (chunk_file, start_time, end_time) in enumerate(chunks):
            result = self._transcribe_chunk_with_retry(chunk_file, start_time, i, len(chunks), retry_count)

            if result is None:
                failed_chunks.append((i, start_time, end_time, 'all retries exhausted'))
                transcriptions.append({'text': '', 'segments': []})
                continue

            transcriptions.append(result)
            chunk_output_file = f"{chunks_output_dir}/{base_name}_chunk_{i:03d}.txt"
            chunk_json_file = f"{chunks_output_dir}/{base_name}_chunk_{i:03d}.json"
            self.transcriber.save_transcription(result, chunk_output_file, 'txt')
            self.transcriber.save_transcription(result, chunk_json_file, 'json')
            logger.info("Chunk %d/%d 完成: %s", i + 1, len(chunks), chunk_output_file)

            self.status_tracker.update_task_status(task.task_id, 'processing', {
                'stage': 'transcribing', 'total_chunks': len(chunks), 'completed_chunks': i + 1
            })

        # 步驟3: 合併
        self.status_tracker.update_task_status(task.task_id, 'processing', {'stage': 'combining'})
        combined_result = self.transcriber.combine_transcriptions(transcriptions)

        # 步驟4: 補轉空洞
        self.status_tracker.update_task_status(task.task_id, 'processing', {'stage': 'fill_gaps'})
        with self._transcribe_lock:
            combined_result = self.transcriber.fill_gaps(
                combined_result, task.audio_file, temp_dir, self.audio_splitter
            )

        # 儲存
        raw_output_file = f"{raw_output_dir}/{base_name}{self.suffix}.txt"
        json_output_file = f"{raw_output_dir}/{base_name}{self.suffix}.json"
        self.transcriber.save_transcription(combined_result, raw_output_file, 'txt')
        self.transcriber.save_transcription(combined_result, json_output_file, 'json')

        # 清理暫存
        if config.get('processing.temp_cleanup', False):
            self.audio_splitter.cleanup_chunks(chunks)
            try:
                os.rmdir(temp_dir)
            except OSError:
                pass

        if failed_chunks:
            failed_ranges = [f"chunk {i}（{s:.0f}s-{e:.0f}s）" for i, s, e, _ in failed_chunks]
            logger.warning(
                "任務 %s 有 %d 個區塊失敗，逐字稿中會有空洞: %s",
                task.task_id, len(failed_chunks), ', '.join(failed_ranges)
            )

        return combined_result, json_output_file

    def _transcribe_chunk_with_retry(self, chunk_file: str, start_time: float,
                                      chunk_idx: int, total: int, retry_count: int) -> Optional[Dict]:
        """轉錄單一 chunk，失敗時依 retry_count 重試。全失敗回傳 None。"""
        for attempt in range(retry_count + 1):
            try:
                with self._transcribe_lock:
                    return self.transcriber.transcribe_audio(chunk_file, start_time)
            except Exception as e:
                if attempt < retry_count:
                    logger.warning(
                        "Chunk %d/%d 轉錄失敗（第 %d 次嘗試），重試: %s",
                        chunk_idx + 1, total, attempt + 1, e,
                    )
                else:
                    logger.error(
                        "Chunk %d/%d 轉錄失敗（已重試 %d 次）%s: %s",
                        chunk_idx + 1, total, retry_count, chunk_file, e,
                    )
        return None

    def _run_qwen3_path(self, task: ProcessingTask, base_name: str, raw_output_dir: str):
        """Qwen3 路徑：整檔直接轉錄，無外層切分。"""
        self.status_tracker.update_task_status(task.task_id, 'processing', {'stage': 'transcribing'})

        with self._transcribe_lock:
            combined_result = self.transcriber.transcribe_full(task.audio_file)

        Path(raw_output_dir).mkdir(parents=True, exist_ok=True)
        raw_output_file = f"{raw_output_dir}/{base_name}{self.suffix}.txt"
        json_output_file = f"{raw_output_dir}/{base_name}{self.suffix}.json"
        self.transcriber.save_transcription(combined_result, raw_output_file, 'txt')
        self.transcriber.save_transcription(combined_result, json_output_file, 'json')

        return combined_result, json_output_file

    def _check_existing_result(self, task: ProcessingTask) -> Optional[str]:
        base_name = Path(task.audio_file).stem
        json_output_file = f"{self.course_dir}/output/raw/{base_name}{self.suffix}.json"

        if os.path.exists(json_output_file):
            try:
                if os.path.getsize(json_output_file) > 0:
                    return json_output_file
            except OSError:
                pass

        return None

    def scan_input_directory(self, input_dir: str) -> List[ProcessingTask]:
        input_path = Path(input_dir)
        if not input_path.exists():
            raise FileNotFoundError(f"輸入目錄不存在: {input_dir}")

        tasks = []

        # 掃描音檔：input/ 直接下的檔案 + 子目錄內的檔案
        audio_files = []
        for ext in SUPPORTED_AUDIO_FORMATS:
            audio_files.extend(input_path.glob(f"*{ext}"))
            audio_files.extend(input_path.glob(f"*/*{ext}"))
        audio_files.sort(key=lambda f: (f.parent.name, f.name))

        # 檢查檔名衝突：不同目錄下的同名檔案會導致 raw 輸出互相覆蓋
        seen_stems = {}
        for af in audio_files:
            if af.stem in seen_stems:
                raise ValueError(
                    f"檔名衝突: '{af.stem}' 同時存在於 '{seen_stems[af.stem].parent}'"
                    f" 和 '{af.parent}'，請重新命名其中一個檔案"
                )
            seen_stems[af.stem] = af

        # 建立處理任務
        for audio_file in audio_files:
            # 子目錄內的檔案: task_id 帶上目錄名
            if audio_file.parent != input_path:
                session_name = audio_file.parent.name
                task_id = f"{self.course_name}_{session_name}_{audio_file.stem}"
            else:
                task_id = f"{self.course_name}_{audio_file.stem}"

            tasks.append(ProcessingTask(
                audio_file=str(audio_file),
                course_name=self.course_name,
                task_id=task_id
            ))

        logger.info("掃描到 %d 個音檔待處理", len(tasks))
        return tasks

    def resume_failed_tasks(self) -> List[ProcessingTask]:
        all_status = self.status_tracker.get_all_status()
        failed_tasks = []

        for task_id, status_data in all_status.items():
            if status_data.get('status') == 'failed':
                # 重建任務物件
                task = ProcessingTask(
                    audio_file=status_data.get('audio_file', ''),
                    course_name=status_data.get('course_name', self.course_name),
                    task_id=task_id
                )
                failed_tasks.append(task)

        return failed_tasks
