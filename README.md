# WhisperBox

專為課程音檔轉錄設計的中文語音轉文字處理工具。支援 Whisper 轉錄、OpenCC 簡轉繁後處理、術語校正，以及 Ollama LLM 摘要。

## 功能特色

- **語音轉錄** — 支援 OpenAI Whisper 及 mlx-whisper（Apple Silicon 加速），長音檔自動切分（30 分鐘區塊 + 靜音檢測）
- **後處理** — OpenCC 簡轉繁（t2s → s2tw 兩步法）、課程專屬術語校正、同音字錯誤修復
- **LLM 摘要** — 透過 Ollama（OpenAI-compatible API）對逐字稿進行 Map-Reduce 摘要
- **課程專屬擴展** — 每個課程可自訂 prompt、keywords.json、甚至自訂 `post_processing.py` / `summarizer.py`
- **狀態追蹤** — 完整的任務狀態管理，支援失敗任務恢復

## 環境需求

- [uv](https://docs.astral.sh/uv/) — Python 專案管理工具
- [FFmpeg](https://ffmpeg.org/) — 音檔處理
- [Ollama](https://ollama.com/)（選用）— LLM 摘要功能需要

```bash
# macOS
brew install uv ffmpeg

# Ollama（摘要功能需要）
brew install ollama
ollama pull qwen3:14b
```

## 安裝

```bash
cd WhisperBox
uv sync

# Apple Silicon 使用 mlx-whisper 加速（選用）
uv sync --extra mlx
```

## 快速開始

```bash
# 1. 準備課程目錄，將音檔放入 input/
mkdir -p courses/my-course/input
cp *.mp3 courses/my-course/input/

# 2. 轉錄（預設會執行後處理）
uv run python -m src.main process my-course

# 3. 單獨對已轉錄結果執行後處理
uv run python -m src.main post-process my-course

# 4. 對轉錄結果生成 LLM 摘要
uv run python -m src.main summarize my-course
```

## CLI 指令參考

### `process` — 轉錄音檔

```bash
uv run python -m src.main process <課程名稱> [options]
```

| Flag | 說明 |
|------|------|
| `--no-post-process` | 跳過後處理（術語校正等） |
| `--resume` | 恢復失敗的任務 |
| `--force` | 強制重新轉錄（刪除已存在的輸出檔案） |
| `--files FILE [FILE ...]` | 只處理指定的音檔（檔名，不需完整路徑） |

課程設定 `summarize: true` 時，轉錄完成後會自動執行 LLM 摘要。

### `post-process` — 單獨執行後處理

```bash
uv run python -m src.main post-process <課程名稱> [--files FILE ...]
```

讀取 `output/raw/*.json`，執行 OpenCC 簡轉繁 + 術語校正，輸出到 `output/processed/`。

### `summarize` — 生成 LLM 摘要

```bash
uv run python -m src.main summarize <課程名稱> [--files FILE ...]
```

合併轉錄結果為逐字稿（`output/transcript/`），再透過 Ollama 生成摘要（`output/summary/`）。

### `status` — 查看處理狀態

```bash
uv run python -m src.main status [--task-id <任務ID>]
```

### `list-courses` — 列出所有課程

```bash
uv run python -m src.main list-courses
```

### `cleanup` — 清理舊任務記錄

```bash
uv run python -m src.main cleanup [--days 7]
```

### `export` — 輸出狀態報告

```bash
uv run python -m src.main export [--output <檔案路徑>]
```

## 課程目錄結構

```
courses/<課程名稱>/
├── input/                          # 原始音檔（支援子目錄分 session）
│   └── <session>/                  # 子目錄內的檔案視為同一 session
├── temp/                           # 音檔切分暫存
├── output/
│   ├── raw/                        # Whisper 原始轉錄結果 (.txt, .json)
│   │   └── chunks/                 # 切分區塊的個別轉錄
│   ├── processed/                  # 後處理結果（簡轉繁 + 術語校正）
│   ├── transcript/                 # 合併逐字稿（摘要用）
│   ├── summary/                    # LLM 摘要結果
│   └── statistics/                 # 術語使用統計
├── keywords.json                   # 術語庫（同音字校正規則）
├── prompt-whisper.txt              # Whisper initial_prompt（選用）
├── prompt-summarize.txt            # LLM 摘要 prompt（選用）
├── prompt-summarize-header.txt     # LLM 摘要 header prompt（選用）
├── post_processing.py              # 自訂後處理邏輯（選用）
└── summarizer.py                   # 自訂摘要邏輯（選用）
```

## 設定

主要設定檔：`config/default.yaml`

```yaml
whisper:
  backend: "openai-whisper"  # "openai-whisper" 或 "mlx-whisper"（Apple Silicon）
  model: "large-v3"
  language: "zh"
  device: "auto"             # auto / cpu / cuda / mps

audio:
  chunk_duration: 1800    # 切分區塊長度（秒）
  overlap_duration: 30    # 區塊重疊時間（秒）
  silence_detection:
    enabled: true         # 啟用靜音檢測，在靜音點切分
    threshold: -35        # 靜音閾值 (dB)
    search_window: 120    # 在目標時間前後搜尋靜音的範圍（秒）

processing:
  max_concurrent: 1       # 同時處理的檔案數
  cpu_threads: 1          # CPU 線程數（"auto" 使用系統核心數的一半）

llm:
  model: "qwen3:14b"
  base_url: "http://localhost:11434"  # Ollama 或任何 OpenAI-compatible server
  chunk_size: 2000                    # Map 分段字數
  temperature: 0.3

courses:
  my-course:
    post_process: true               # 是否執行後處理（預設 true）
    terminology_correction: true     # 是否執行術語校正
    summarize: true                  # process 完成後自動摘要
```

### 課程專屬設定

每個課程可在其目錄下放置以下檔案來自訂行為：

- **`keywords.json`** — 術語校正規則，格式為 `{ "common_mistakes": { "正確詞": ["錯誤變體1", "錯誤變體2"] } }`
- **`prompt-whisper.txt`** — 作為 Whisper 的 `initial_prompt`，引導轉錄時的用詞
- **`prompt-summarize.txt`** / **`prompt-summarize-header.txt`** — 自訂 LLM 摘要的 prompt
- **`post_processing.py`** — 自訂後處理邏輯，由 `course_loader` 動態載入
- **`summarizer.py`** — 自訂摘要邏輯，由 `course_loader` 動態載入

## 新增課程

1. 建立課程目錄，將音檔放入 `input/`：
   ```bash
   mkdir -p courses/new-course/input
   ```

2. （選用）建立 `keywords.json` 定義術語校正規則

3. （選用）建立 `prompt-whisper.txt` 引導 Whisper 轉錄

4. 在 `config/default.yaml` 的 `courses` 區塊加入課程設定

5. 執行轉錄：
   ```bash
   uv run python -m src.main process new-course
   ```
