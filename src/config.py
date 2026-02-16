import os
import yaml
from pathlib import Path
from typing import Dict, Any

class Config:
    def __init__(self, config_path: str = None):
        if config_path is None:
            config_path = self._find_config_file()
        
        self.config_path = config_path
        self._config = self._load_config()
    
    def _find_config_file(self) -> str:
        possible_paths = [
            "config/default.yaml",
            "../config/default.yaml",
            os.path.join(os.path.dirname(__file__), "../config/default.yaml")
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                return path
        
        raise FileNotFoundError("找不到配置檔案 default.yaml")
    
    def _load_config(self) -> Dict[str, Any]:
        with open(self.config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # 環境變數覆蓋
        self._apply_env_overrides(config)
        return config
    
    def _apply_env_overrides(self, config: Dict[str, Any]) -> None:
        # Whisper 相關環境變數
        if os.getenv('WHISPER_MODEL'):
            config['whisper']['model'] = os.getenv('WHISPER_MODEL')
        if os.getenv('WHISPER_DEVICE'):
            config['whisper']['device'] = os.getenv('WHISPER_DEVICE')
        
        # 處理相關環境變數
        if os.getenv('MAX_CONCURRENT'):
            config['processing']['max_concurrent'] = int(os.getenv('MAX_CONCURRENT'))
    
    def get(self, key: str, default=None):
        keys = key.split('.')
        value = self._config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def get_whisper_config(self) -> Dict[str, Any]:
        return self._config.get('whisper', {})
    
    def get_audio_config(self) -> Dict[str, Any]:
        return self._config.get('audio', {})
    
    def get_processing_config(self) -> Dict[str, Any]:
        return self._config.get('processing', {})
    
    def get_course_config(self, course_name: str) -> Dict[str, Any]:
        """取得課程設定，自動探測慣例檔案路徑。

        慣例：courses/<name>/keywords.json
        檔案存在就自動填入對應 key，yaml 中的明確設定優先。
        """
        base = self._config.get('courses', {}).get(course_name, {})
        result = dict(base)  # shallow copy，不汙染原始 config
        course_dir = Path(f"courses/{course_name}")

        # 慣例檔案 → config key 對應
        convention_files = {
            'keywords_file': 'keywords.json',
        }

        for key, filename in convention_files.items():
            if key not in result:
                path = course_dir / filename
                if path.exists():
                    result[key] = str(path)

        return result
    
    def get_llm_config(self) -> Dict[str, Any]:
        return self._config.get('llm', {})

    def get_paths_config(self) -> Dict[str, Any]:
        return self._config.get('paths', {})
    
    def ensure_directories(self) -> None:
        paths = self.get_paths_config()
        
        for path_key, path_value in paths.items():
            if path_key.endswith('_dir'):
                Path(path_value).mkdir(parents=True, exist_ok=True)
        
        # 確保日誌目錄存在
        log_dir = self.get('paths.log_dir', 'logs')
        if log_dir:
            Path(log_dir).mkdir(parents=True, exist_ok=True)

# 全域配置實例
config = Config()