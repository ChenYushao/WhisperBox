# WhisperBox

專為課程音檔轉錄設計的中文語音轉文字處理工具。針對教育內容進行優化，特別是紫微斗數等專業課程，具備術語校正和後處理功能。

## 主要功能

- 🎯 **智能音檔切分**：基於靜音檢測的智能切分，避免切斷句子
- 🧠 **高精度轉錄**：使用 OpenAI Whisper Large-v3 模型，專為中文優化
- 📝 **術語校正**：內建專業術語庫，自動校正常見轉錄錯誤
- ⚡ **並行處理**：支援多檔案並行轉錄，提升處理效率
- 📊 **狀態追蹤**：完整的任務狀態管理和進度監控
- 🔧 **多格式輸出**：支援 TXT、JSON、SRT、VTT 等格式

## 快速開始

### 環境需求

- **uv**：現代 Python 專案管理工具
- **FFmpeg**：音檔處理系統依賴
- **Python 3.8+**：由 uv 自動管理

### 安裝步驟

1. **安裝系統依賴**
```bash
# macOS
brew install uv ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. **初始化專案**
```bash
cd WhisperBox
uv sync  # 自動安裝所有依賴
```

### 基本使用

1. **準備音檔**
```bash
mkdir -p courses/my-course/input
# 將音檔放入 courses/my-course/input/ 目錄
```

2. **開始轉錄**
```bash
# 基本轉錄
uv run python -m src.main process my-course

# 包含後處理和術語校正
uv run python -m src.main process my-course --post-process
```

3. **查看狀態**
```bash
uv run python -m src.main status
```

## 主要指令

### 處理指令
```bash
# 基本音檔處理
uv run python -m src.main process <課程名稱>

# 包含後處理（推薦）
uv run python -m src.main process <課程名稱> --post-process

# 恢復失敗的任務
uv run python -m src.main process <課程名稱> --resume

# 處理並生成摘要
uv run python -m src.main process <課程名稱> --post-process --generate-summary
```

### 狀態管理
```bash
# 查看整體狀態
uv run python -m src.main status

# 查看特定任務
uv run python -m src.main status --task-id <任務ID>

# 列出可用課程
uv run python -m src.main list-courses

# 清理舊記錄
uv run python -m src.main cleanup --days 7
```

## 專案結構

```
WhisperBox/
├── src/                    # 核心程式碼
│   ├── main.py            # CLI 入口點
│   ├── transcriber.py     # Whisper 轉錄邏輯
│   ├── audio_splitter.py  # 智能音檔切分
│   ├── post_processor.py  # 後處理和術語校正
│   └── config.py          # 配置管理
├── config/                 # 配置檔案
│   └── default.yaml       # 主要配置
├── courses/               # 課程目錄
│   └── <課程名稱>/
│       ├── input/         # 原始音檔
│       ├── output/        # 轉錄結果
│       ├── keywords/      # 專業術語庫
│       └── status/        # 任務狀態
└── pyproject.toml         # 專案配置和依賴
```

## 配置優化

### 硬體優化（M4 Pro 示例）
```yaml
# config/default.yaml
processing:
  max_concurrent: 1        # 保守使用資源
  
whisper:
  device: "mps"            # Apple Silicon GPU 加速
  
audio:
  silence_detection:
    enabled: true          # 智能靜音切分
    threshold: -35         # 靜音閾值 (dB)
    search_window: 120     # 搜索窗口 (秒)
```

### 專業術語庫
在 `courses/<課程名稱>/keywords/keywords.txt` 中定義專業術語：
```
# 紫微斗數術語
紫微星
天機星
太陽星
命宮
財帛宮
```

## 輸出格式

- **TXT**：純文字格式，適合閱讀和編輯
- **JSON**：完整轉錄資訊，包含時間戳和片段
- **SRT**：字幕格式，適合影片
- **VTT**：Web 字幕格式

## 效能建議

- 🖥️ **使用 GPU**：Apple Silicon (MPS) 或 NVIDIA (CUDA) 可大幅提升速度
- 🧠 **記憶體管理**：適當設定並行數量避免記憶體不足
- 🧹 **定期清理**：使用 cleanup 指令清理舊任務記錄
- 🎯 **模型選擇**：根據精度需求選擇 Whisper 模型版本

## 故障排除

### 常見問題

1. **音檔格式不支援**
   - 確認 FFmpeg 正確安裝
   - 檢查音檔格式是否為常見格式（MP3、WAV、M4A）

2. **GPU 不可用**
   - macOS：確認系統版本支援 MPS
   - Linux：檢查 CUDA 安裝和版本

3. **記憶體不足**
   - 降低 `max_concurrent` 設定值
   - 考慮使用較小的 Whisper 模型

### 日誌查看
```bash
# 查看詳細日誌
tail -f logs/whisperbox.log
```

## 貢獻指南

歡迎提交 Issue 和 Pull Request 來改善這個專案。

## 授權

本專案採用 MIT 授權條款。