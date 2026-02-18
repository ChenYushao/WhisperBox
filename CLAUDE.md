# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 專案概述

WhisperBox 是一個專為課程音檔轉錄設計的中文語音轉文字處理工具。專門針對教育內容進行優化，特別是紫微斗數等專業課程，具備術語校正和後處理功能。

## 主要指令

### 基本處理指令
```bash
# 處理指定課程的音檔
uv run python -m src.main process <課程名稱>

# 處理並執行後處理（術語校正）
uv run python -m src.main process <課程名稱> --post-process

# 恢復失敗的任務
uv run python -m src.main process <課程名稱> --resume

```

### 狀態管理指令
```bash
# 查看整體處理狀態
uv run python -m src.main status

# 查看特定任務狀態
uv run python -m src.main status --task-id <任務ID>

# 列出所有可用課程
uv run python -m src.main list-courses

# 清理舊任務記錄（預設保留7天）
uv run python -m src.main cleanup --days 7

# 匯出狀態報告
uv run python -m src.main export --output <輸出檔案路徑>
```

### 環境設定
```bash
# 安裝專案依賴（使用 uv 自動管理虛擬環境）
uv sync

# 或者首次初始化專案
uv init --app
uv add openai-whisper torch PyYAML

# 開發工具（可選）
uv run pytest                    # 執行測試
uv run black src/               # 格式化程式碼
uv run flake8 src/              # 程式碼品質檢查
```

## 核心系統架構

### 處理流程
1. **AudioSplitter**: 將長音檔切分成30分鐘區塊，支援重疊處理
2. **WhisperTranscriber**: 使用 OpenAI Whisper 進行語音轉錄，支援批次並行處理
3. **PostProcessor**: 術語校正、標點符號優化、格式化處理
4. **StatusTracker**: 完整的任務狀態追蹤和管理

### 主要模組
- `src/main.py`: CLI 入口點和指令處理
- `src/batch_processor.py`: 批次處理控制器，管理並行任務
- `src/transcriber.py`: Whisper 轉錄核心邏輯
- `src/audio_splitter.py`: 音檔切分和前處理
- `src/post_processor.py`: 文字後處理和術語校正
- `src/status_tracker.py`: 任務狀態管理
- `src/config.py`: 設定檔管理

## 設定系統

### 主要設定檔
- `config/default.yaml`: 主要設定檔，包含 Whisper 模型、音檔處理、並行控制等參數
- `courses/<課程名稱>/keywords/keywords.txt`: 課程專屬關鍵字和術語庫

### 重要設定項目
```yaml
whisper:
  model: "large-v3"        # Whisper 模型版本
  language: "zh"           # 語言設定
  device: "auto"           # 運算裝置 (auto/cpu/cuda/mps)

processing:
  max_concurrent: 4        # 最大並行處理數
  resume_on_failure: true  # 自動恢復失敗任務
  temp_cleanup: false      # 是否清理暫存檔案

audio:
  chunk_duration: 1800     # 切分區塊長度（秒）
  overlap_duration: 30     # 區塊重疊時間（秒）
```

## 目錄結構

```
courses/<課程名稱>/
├── input/                 # 原始音檔和 PDF
├── temp/                  # 處理過程暫存檔
├── output/
│   ├── raw/              # 原始轉錄結果 (.txt, .json)
│   ├── processed/        # 後處理結果
│   └── combined/         # 整合版本
├── keywords.json          # 術語校正規則（common_mistakes, regex_corrections）
├── prompt-whisper.txt     # Whisper initial_prompt
└── status/              # 任務狀態記錄
```

## 專業術語處理

### 支援的課程類型
- `ziwei-astrology`: 紫微斗數課程，內建專業術語庫包含：
  - 星曜名稱：紫微、天機、太陽、武曲等
  - 宮位名稱：命宮、財帛宮、官祿宮等
  - 四化系統：化祿、化權、化科、化忌
  - 輔助星曜：左輔、右弼、文昌、文曲等

### 術語校正功能
- 自動識別和校正常見同音字錯誤
- 基於 PDF 內容進行輔助校正
- 統一術語表達方式和格式

## 輸出格式

- **TXT**: 純文字格式，適合閱讀和編輯
- **JSON**: 包含完整轉錄資訊、時間戳、片段資料
- **SRT**: 字幕格式，包含時間軸
- **VTT**: Web 字幕格式

## 常見工作流程

### 新增課程處理
1. 在 `courses/` 下建立課程目錄
2. 將音檔放入 `input/` 目錄
3. 設定課程專屬關鍵字檔案（可選）
4. 執行處理指令

### 失敗任務恢復
1. 使用 `uv run python -m src.main status` 查看失敗任務
2. 使用 `--resume` 參數重新處理失敗任務
3. 檢查日誌檔案了解失敗原因

### 大量檔案處理
1. 利用 `max_concurrent` 設定控制並行數量
2. 使用狀態追蹤功能監控進度
3. 定期清理完成的任務記錄

## 依賴需求

### 環境管理
- `uv`: 現代 Python 專案和依賴管理工具（推薦安裝方式：`brew install uv`）
- uv 會自動管理 Python 版本和虛擬環境

### 核心依賴（透過 pyproject.toml 管理）
- `openai-whisper`: 語音轉錄核心
- `torch`: 深度學習框架
- `PyYAML`: 設定檔處理

### 系統需求
- Python 3.8+（uv 可自動安裝管理）
- FFmpeg（音檔處理，需手動安裝：`brew install ffmpeg`）
- Apple Silicon GPU（MPS）或 CUDA（可選，GPU 加速）

## 效能優化建議

- 使用 GPU 可大幅提升轉錄速度
- 適當設定並行數量避免記憶體不足
- 定期清理暫存檔案和狀態記錄
- 針對不同音檔品質調整 Whisper 模型版本

## Claude Code 協作提醒

- NEVER add Claude Code attribution comments or footers to commit messages without explicit user request
- 除非用戶明確要求，否則不要在 commit 訊息中自動加入 Claude Code 署名或標註