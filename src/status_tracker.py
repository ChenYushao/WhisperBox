import json
import os
import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import logging
from .config import config

logger = logging.getLogger(__name__)

class StatusTracker:
    def __init__(self):
        self.status_dir = config.get('paths.status_dir', 'status')
        Path(self.status_dir).mkdir(parents=True, exist_ok=True)
        
        self.status_file = os.path.join(self.status_dir, 'processing_status.json')
        self.history_file = os.path.join(self.status_dir, 'processing_history.json')
        
        self._ensure_status_file()
    
    def _ensure_status_file(self) -> None:
        if not os.path.exists(self.status_file):
            self._save_status({})
        
        if not os.path.exists(self.history_file):
            self._save_history([])
    
    def _load_status(self) -> Dict[str, Any]:
        try:
            with open(self.status_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.warning(f"載入狀態檔案失敗: {e}")
            return {}
    
    def _save_status(self, status_data: Dict[str, Any]) -> None:
        try:
            with open(self.status_file, 'w', encoding='utf-8') as f:
                json.dump(status_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"儲存狀態檔案失敗: {e}")
    
    def _load_history(self) -> list:
        try:
            with open(self.history_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.warning(f"載入歷史檔案失敗: {e}")
            return []
    
    def _save_history(self, history_data: list) -> None:
        try:
            # 限制歷史記錄數量，保留最近1000筆
            if len(history_data) > 1000:
                history_data = history_data[-1000:]
            
            with open(self.history_file, 'w', encoding='utf-8') as f:
                json.dump(history_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"儲存歷史檔案失敗: {e}")
    
    def init_task(self, task_id: str, task_info: Dict[str, Any]) -> None:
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
        
        # 記錄到歷史
        self._add_to_history(task_id, 'initialized', task_info)
        
        logger.debug(f"任務初始化: {task_id}")
    
    def update_task_status(self, task_id: str, status: str, details: Dict[str, Any] = None) -> None:
        status_data = self._load_status()
        
        if task_id not in status_data:
            logger.warning(f"任務不存在: {task_id}")
            return
        
        # 更新狀態
        status_data[task_id]['status'] = status
        status_data[task_id]['updated_at'] = datetime.datetime.now().isoformat()
        
        if details:
            status_data[task_id]['details'].update(details)
            
            # 更新進度和階段
            if 'stage' in details:
                status_data[task_id]['stage'] = details['stage']
            
            # 計算進度百分比
            progress = self._calculate_progress(status, details)
            status_data[task_id]['progress'] = progress
        
        self._save_status(status_data)
        
        # 記錄到歷史
        self._add_to_history(task_id, status, details)
        
        logger.debug(f"任務狀態更新: {task_id} -> {status}")
    
    def _calculate_progress(self, status: str, details: Dict[str, Any]) -> float:
        if status == 'completed':
            return 100.0
        elif status == 'failed':
            return 0.0
        elif status == 'processing':
            stage = details.get('stage', '')
            
            # 根據不同階段估算進度
            stage_progress = {
                'starting': 5.0,
                'splitting': 15.0,
                'transcribing': 70.0,
                'combining': 85.0,
                'post_processing': 95.0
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
    
    def _add_to_history(self, task_id: str, status: str, details: Dict[str, Any] = None) -> None:
        history = self._load_history()
        
        history_entry = {
            'task_id': task_id,
            'status': status,
            'timestamp': datetime.datetime.now().isoformat(),
            'details': details or {}
        }
        
        history.append(history_entry)
        self._save_history(history)
    
    def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        status_data = self._load_status()
        return status_data.get(task_id)
    
    def get_all_status(self) -> Dict[str, Dict[str, Any]]:
        return self._load_status()
    
    def get_tasks_by_status(self, status: str) -> Dict[str, Dict[str, Any]]:
        all_status = self._load_status()
        return {
            task_id: task_data 
            for task_id, task_data in all_status.items() 
            if task_data.get('status') == status
        }
    
    def get_task_history(self, task_id: str) -> list:
        history = self._load_history()
        return [entry for entry in history if entry.get('task_id') == task_id]
    
    def cleanup_completed_tasks(self, days_old: int = 7) -> int:
        status_data = self._load_status()
        cutoff_date = datetime.datetime.now() - datetime.timedelta(days=days_old)
        
        tasks_to_remove = []
        
        for task_id, task_data in status_data.items():
            if task_data.get('status') in ['completed', 'failed']:
                updated_at = datetime.datetime.fromisoformat(task_data.get('updated_at', ''))
                if updated_at < cutoff_date:
                    tasks_to_remove.append(task_id)
        
        # 移除舊任務
        for task_id in tasks_to_remove:
            del status_data[task_id]
        
        if tasks_to_remove:
            self._save_status(status_data)
            logger.info(f"清理了 {len(tasks_to_remove)} 個舊任務記錄")
        
        return len(tasks_to_remove)
    
    def get_processing_summary(self) -> Dict[str, Any]:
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
        
        logger.info(f"狀態報告已輸出: {output_file}")
        return output_file