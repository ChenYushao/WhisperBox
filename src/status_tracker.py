import json
import os
import tempfile
import datetime
import threading
from pathlib import Path
from typing import Dict, Any, Optional
import logging
from .config import config

logger = logging.getLogger(__name__)

MAX_HISTORY_ENTRIES = 1000

class StatusTracker:
    def __init__(self, status_dir: str = None):
        self.status_dir = status_dir or config.get('paths.status_dir', 'status')
        Path(self.status_dir).mkdir(parents=True, exist_ok=True)

        self.status_file = os.path.join(self.status_dir, 'processing_status.json')
        self.history_file = os.path.join(self.status_dir, 'processing_history.json')

        self._lock = threading.Lock()
        self._status_cache = None
        self._history_buffer = []
        self._ensure_status_file()

    def _ensure_status_file(self) -> None:
        if not os.path.exists(self.status_file):
            self._save_status({})
            self._flush_status()

        if not os.path.exists(self.history_file):
            self._save_history([])

    def _load_status(self) -> Dict[str, Any]:
        if self._status_cache is not None:
            return self._status_cache
        try:
            with open(self.status_file, 'r', encoding='utf-8') as f:
                self._status_cache = json.load(f)
                return self._status_cache
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.warning("載入狀態檔案失敗: %s", e)
            self._status_cache = {}
            return self._status_cache

    def _save_status(self, status_data: Dict[str, Any]) -> None:
        self._status_cache = status_data

    def _flush_status(self) -> None:
        if self._status_cache is None:
            return
        try:
            self._atomic_write_json(self.status_file, self._status_cache)
        except Exception as e:
            logger.error("儲存狀態檔案失敗: %s", e)

    @staticmethod
    def _atomic_write_json(path: str, data: Any) -> None:
        """寫到同目錄的 .tmp 後 os.replace 蓋過去；POSIX 上 rename 是 atomic，避免 crash 留下半寫檔案。"""
        dirname = os.path.dirname(path) or '.'
        fd, tmp_path = tempfile.mkstemp(prefix='.', suffix='.tmp', dir=dirname)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
        except Exception:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise

    def _flush_history(self) -> None:
        if not self._history_buffer:
            return
        history = self._load_history()
        history.extend(self._history_buffer)
        self._history_buffer = []
        self._save_history(history)

    def flush(self) -> None:
        with self._lock:
            self._flush_status()
            self._flush_history()

    def _load_history(self) -> list:
        try:
            with open(self.history_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.warning("載入歷史檔案失敗: %s", e)
            return []

    def _save_history(self, history_data: list) -> None:
        try:
            if len(history_data) > MAX_HISTORY_ENTRIES:
                history_data = history_data[-MAX_HISTORY_ENTRIES:]
            self._atomic_write_json(self.history_file, history_data)
        except Exception as e:
            logger.error("儲存歷史檔案失敗: %s", e)

    def init_task(self, task_id: str, task_info: Dict[str, Any]) -> None:
        with self._lock:
            status_data = self._load_status()

            status_data[task_id] = {
                'task_id': task_id,
                'status': 'initialized',
                'created_at': datetime.datetime.now().isoformat(),
                'updated_at': datetime.datetime.now().isoformat(),
                'progress': 0.0,
                'stage': 'init',
                'details': {},
                **task_info
            }

            self._save_status(status_data)
            self._flush_status()

            # 記錄到歷史（緩衝）
            self._history_buffer.append({
                'task_id': task_id,
                'status': 'initialized',
                'timestamp': datetime.datetime.now().isoformat(),
                'details': task_info or {}
            })

        logger.debug("任務初始化: %s", task_id)

    def update_task_status(self, task_id: str, status: str, details: Dict[str, Any] = None) -> None:
        with self._lock:
            status_data = self._load_status()

            if task_id not in status_data:
                logger.warning("任務不存在: %s", task_id)
                return

            # 更新狀態
            status_data[task_id]['status'] = status
            status_data[task_id]['updated_at'] = datetime.datetime.now().isoformat()

            if details:
                status_data[task_id]['details'].update(details)

                # 更新進度和階段
                if 'stage' in details:
                    status_data[task_id]['stage'] = details['stage']

                # 計算進度百分比（failed 時保留原進度值）
                progress = self._calculate_progress(status, details)
                if progress is not None:
                    status_data[task_id]['progress'] = progress

            self._save_status(status_data)

            # 歷史緩衝
            self._history_buffer.append({
                'task_id': task_id,
                'status': status,
                'timestamp': datetime.datetime.now().isoformat(),
                'details': details or {}
            })

            # 只在階段轉換或任務結束時寫入磁碟
            if status in ('completed', 'failed') or (details and 'stage' in details):
                self._flush_status()
                self._flush_history()

        logger.debug("任務狀態更新: %s -> %s", task_id, status)

    def _calculate_progress(self, status: str, details: Dict[str, Any]) -> float:
        if status == 'completed':
            return 100.0
        elif status == 'failed':
            return None  # 保留原進度值
        elif status == 'processing':
            stage = details.get('stage', '')

            # 根據不同階段估算進度
            stage_progress = {
                'starting': 5.0,
                'splitting': 15.0,
                'transcribing': 70.0,
                'combining': 85.0,
                'fill_gaps': 90.0,
            }

            base_progress = stage_progress.get(stage, 10.0)

            # 如果是轉錄階段，根據完成的區塊數計算詳細進度
            if stage == 'transcribing':
                total_chunks = details.get('total_chunks', 1)
                completed_chunks = details.get('completed_chunks', 0)

                if total_chunks > 0:
                    chunk_progress = (completed_chunks / total_chunks) * 60  # 轉錄階段佔60%
                    base_progress = 10.0 + chunk_progress  # 10%基礎進度 + 區塊進度

            return min(base_progress, 99.0)  # 最高99%，完成時才100%

        return 0.0

    def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            status_data = self._load_status()
            return status_data.get(task_id)

    def get_all_status(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return self._load_status()

    def cleanup_completed_tasks(self, days_old: int = 7) -> int:
        with self._lock:
            status_data = self._load_status()
            cutoff_date = datetime.datetime.now() - datetime.timedelta(days=days_old)

            tasks_to_remove = []

            for task_id, task_data in status_data.items():
                if task_data.get('status') in ['completed', 'failed']:
                    updated_at_str = task_data.get('updated_at', '')
                    if not updated_at_str:
                        continue
                    try:
                        updated_at = datetime.datetime.fromisoformat(updated_at_str)
                    except ValueError:
                        continue
                    if updated_at < cutoff_date:
                        tasks_to_remove.append(task_id)

            # 移除舊任務
            for task_id in tasks_to_remove:
                del status_data[task_id]

            if tasks_to_remove:
                self._save_status(status_data)
                self._flush_status()
                logger.info("清理了 %d 個舊任務記錄", len(tasks_to_remove))

        return len(tasks_to_remove)

    def get_processing_summary(self) -> Dict[str, Any]:
        with self._lock:
            all_status = self._load_status()

        summary = {
            'total_tasks': len(all_status),
            'status_breakdown': {},
            'active_tasks': [],
            'recent_completions': [],
            'failed_tasks': []
        }

        # 統計各狀態數量
        for task_id, task_data in all_status.items():
            status = task_data.get('status', 'unknown')
            summary['status_breakdown'][status] = summary['status_breakdown'].get(status, 0) + 1

            # 收集活動中任務
            if status == 'processing':
                summary['active_tasks'].append({
                    'task_id': task_id,
                    'stage': task_data.get('stage'),
                    'progress': task_data.get('progress', 0)
                })

            # 收集失敗任務
            elif status == 'failed':
                summary['failed_tasks'].append({
                    'task_id': task_id,
                    'error': task_data.get('details', {}).get('error', 'Unknown error'),
                    'updated_at': task_data.get('updated_at')
                })

        # 收集最近完成的任務
        completed_tasks = [
            (task_id, task_data)
            for task_id, task_data in all_status.items()
            if task_data.get('status') == 'completed'
        ]

        # 按更新時間排序，取最近5個
        completed_tasks.sort(key=lambda x: x[1].get('updated_at', ''), reverse=True)
        summary['recent_completions'] = [
            {
                'task_id': task_id,
                'completed_at': task_data.get('updated_at'),
                'output_file': task_data.get('details', {}).get('output_file')
            }
            for task_id, task_data in completed_tasks[:5]
        ]

        return summary

    def export_status_report(self, output_file: str = None) -> str:
        if output_file is None:
            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            output_file = os.path.join(self.status_dir, f'status_report_{timestamp}.json')

        report = {
            'generated_at': datetime.datetime.now().isoformat(),
            'summary': self.get_processing_summary(),
            'all_tasks': self.get_all_status(),
            'recent_history': self._load_history()[-100:]  # 最近100筆歷史
        }

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        logger.info("狀態報告已輸出: %s", output_file)
        return output_file
