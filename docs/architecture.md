# WhisperBox 技術架構文件

> 對象：開發者、遷移/維護人員  
> 目的：說明系統設計、模組職責、資料流、擴充方式與已知限制

---

## 整體架構概覽

WhisperBox 是一個以 Python 實作的非同步批次音訊轉錄管線。不同轉錄後端的音訊處理方式不同，管線在轉錄前分成兩條路徑：

```
                    ┌─ Whisper 路徑 ─ FFmpeg 切分 → chunk 轉錄 → 合併/補洞 ─┐
音訊檔案 ──────────┤                                                          ├─→ 後處理 → LLM 摘要 → 輸出
                    └─ Qwen3 路徑 ── 整檔直接轉錄 ──────────────────────────┘
```

系統由五個主要子系統組成，彼此透過明確定義的 Python 物件介面協作：

| 子系統 | 主要模組 | 職責 |
|---|---|---|
| 設定管理 | `config.py` | 讀取 YAML、環境變數覆蓋、慣例路徑探測 |
| 音訊處理 | `audio_splitter.py` | 以 FFmpeg 切分音訊、靜音偵測切分點 |
| 轉錄後端 | `transcriber*.py` | 驅動 Whisper / mlx-whisper / Qwen3-ASR |
| 批次控制 | `batch_processor.py` | asyncio 並行控制、狀態追蹤、gap fill |
| 後處理管線 | `post_processor.py`, `summarizer.py`, `text_utils.py` | 術語校正、繁化、LLM 摘要 |
| CLI 入口 | `main.py` | 指令解析、流程串接 |
| 工具層 | `status_tracker.py`, `course_loader.py` | 狀態持久化、課程模組動態載入 |

---

## 模組說明

### `config.py` — 設定管理

**單例物件**：`config = Config()` 在模組層級初始化，全域共用。

- `config.get('a.b.c')` 支援點號路徑取值
- 環境變數覆蓋：`WHISPER_MODEL`, `WHISPER_DEVICE`, `MAX_CONCURRENT`
- `get_course_config(course_name)` 會自動探測 `courses/<name>/keywords.json`，不需要在 YAML 裡手動宣告
- `ensure_directories()` 在 CLI 啟動時呼叫，確保 `models/`, `status/`, `logs/` 存在

**注意**：`Config` 在 import 時就初始化，若 `config/default.yaml` 不在工作目錄下會直接拋 `FileNotFoundError`。

---

### `audio_splitter.py` — 音訊切分

依賴：系統 `ffmpeg` 與 `ffprobe` 指令（不是 Python 套件）。

**主要方法**：

```python
split_audio(input_file, output_dir) -> List[Tuple[file_path, start_sec, end_sec]]
extract_chunk(input_file, output_file, start_time, duration) -> bool
```

**切分邏輯**：
- 預設每塊 30 分鐘，區塊間重疊 30 秒（overlap 由 `combine_transcriptions` 去重）
- 若 `silence_detection.enabled = true`，先用 `ffmpeg silencedetect` 掃描靜音點，在目標切分時間前後 `search_window` 秒內找最近的靜音點作為切分點，避免切在說話中間
- 輸出固定為 16kHz 單聲道 WAV

**已知限制**：靜音偵測依賴 FFmpeg stderr 輸出格式解析，若 FFmpeg 版本輸出格式有差異可能失效，失敗時 fallback 為硬切分。

---

### 轉錄後端 — `transcriber.py` / `transcriber_mlx.py` / `transcriber_qwen3.py`

三個後端實作共同的抽象介面 `BaseTranscriber`，但走不同的音訊處理路徑。

#### 後端選擇

`BatchProcessor.__init__` 根據 `config.get('whisper.backend')` 決定實例化哪個類別：

| `whisper.backend` 值 | 類別 | 路徑 |
|---|---|---|
| `openai-whisper` | `WhisperTranscriber` | Whisper 路徑（外層切分） |
| `mlx-whisper` | `MLXWhisperTranscriber` | Whisper 路徑（外層切分） |
| `qwen3-asr` | `Qwen3ASRTranscriber` | Qwen3 路徑（整檔直接轉） |

#### 抽象介面（`BaseTranscriber`）

```python
class BaseTranscriber(ABC):
    needs_external_split: bool  # 類別屬性，決定 BatchProcessor 走哪條路徑

    # Whisper 路徑使用（needs_external_split=True）
    def transcribe_audio(audio_file, start_time=0.0) -> Dict
    def combine_transcriptions(transcriptions) -> Dict
    def fill_gaps(combined_result, audio_file, temp_dir, audio_splitter) -> Dict  # 預設 passthrough

    # Qwen3 路徑使用（needs_external_split=False）
    def transcribe_full(audio_file) -> Dict

    # 共用
    def save_transcription(result, output_file, format_type)
```

`BatchProcessor` 根據 `transcriber.needs_external_split` 判斷路徑，不再用 backend 名稱做 if/elif。

#### 回傳格式

```python
{
  "text": str,          # 完整逐字稿
  "segments": [         # Qwen3 路徑為空 []
    {
      "start": float,   # 絕對秒數（已加 start_time offset）
      "end": float,
      "text": str,
      "words": [...]    # word-level timestamps（word_timestamps=True 時有）
    }
  ],
  "language": str,
  "chunk_count": int    # combine 後才有
}
```

#### Lazy loading

所有後端都用 `_ensure_model_loaded()` 做延遲載入，模型只在第一次轉錄呼叫時載入。

#### Prompt 機制

- Whisper / mlx-whisper：讀取 `courses/<name>/prompt-whisper.txt` 作為 `initial_prompt`（限 224 tokens，超過會警告並截斷）
- Qwen3-ASR：讀取 `courses/<name>/prompt-qwen3.txt` 作為 `system_prompt`，不存在則不使用

#### Gap Fill（空洞補轉）

`fill_gaps()` 在 chunks 合併後執行一次非遞迴補轉，**只適用於 Whisper 路徑**：
- 掃描相鄰 segments 之間超過 `GAP_THRESHOLD=5.0` 秒的空洞
- 最多補轉 `MAX_GAP_FILLS=20` 個空洞（超過只補前 20 個）
- 補轉時前後各加 `GAP_PADDING=2.0` 秒 padding，給模型上下文
- `BaseTranscriber` 預設實作為 passthrough（直接回傳輸入），Qwen3 後端不覆寫此方法

---

### `batch_processor.py` — 批次控制

**並行模型**：asyncio `Semaphore` 控制最大並行數（`max_concurrent`），每個任務透過 `loop.run_in_executor(None, ...)` 跑在 thread pool 中（因為轉錄模型是同步 blocking 呼叫）。

**路徑分派**：`_process_task_sync()` 在開始時根據 `transcriber.needs_external_split` 決定走哪條路：
- `True`（Whisper 路徑）：呼叫 `AudioSplitter.split_audio()` → 逐 chunk 轉錄 → 合併 → gap fill
- `False`（Qwen3 路徑）：直接呼叫 `transcriber.transcribe_full(audio_file)`，跳過所有 FFmpeg 切分步驟

**Whisper thread safety**：模型非 thread-safe，`_transcribe_lock` 確保同時只有一個 thread 在呼叫轉錄方法。實際上 `max_concurrent > 1` 時，切分可以並行，但轉錄仍是序列的。

**任務去重邏輯**：
1. `scan_input_directory` 掃描 `input/` 直接下與一層子目錄的音訊檔
2. 子目錄內的檔案共用 session 名稱（子目錄名），直接在 `input/` 下的每個檔案獨立為一個 session
3. 跨目錄同名 stem 會在掃描時直接 `raise ValueError`（避免 raw output 互蓋）
4. `--resume` 時從 `StatusTracker` 重建失敗任務，再與 scan 結果去重

**`--force` 旗標行為**：
- 刪除 `output/raw/<stem>.{json,txt}`
- 刪除 `output/transcript/` 和 `output/summary/` 下所有檔案
- 不刪除 `output/chunks/`（per-chunk 暫存）

---

### `post_processor.py` — 後處理管線

`process_transcription(json_file)` 的執行順序：

1. 讀入 raw JSON，用時間戳做標點符號插入（`_process_segments_based_punctuation`）
2. 基本清理：壓縮空白、移除日韓文假名幻覺、清理重複標點
3. **OpenCC 繁化**：`t2s` → `s2tw` 兩步（先統一轉簡體再轉台灣繁體，解決簡繁混雜時詞組辭典失效的問題）
4. Regex 術語校正（`regex_corrections`，長詞優先）
5. 精確術語校正（`common_mistakes`，長詞優先）
6. 課程專屬 pattern corrections（`courses/<name>/post_processing.py::pattern_corrections(text)`）
7. 最終格式化

輸出：
- `output/processed/<stem>.txt`
- `output/processed/<stem>.json`（保留 segment 結構，text 已校正）
- `output/statistics/<stem>_key_usage_stats.{json,txt}`
- `output/statistics/<stem>_pinyin_suggestions.{json,txt}`（若 `pinyin_discovery: true`）

**Keywords 格式**（`courses/<name>/keywords.json`）：

```json
{
  "common_mistakes": {
    "正確術語": ["錯誤寫法A", "錯誤寫法B"]
  },
  "regex_corrections": {
    "正確術語": "regex_pattern"
  }
}
```

---

### `summarizer.py` — LLM 摘要

- 透過 HTTP 呼叫 Ollama 或任何 OpenAI-compatible API
- 預設使用 `qwen3:14b`（`config.llm.model`）
- 長文件使用 map-reduce：先對每個 `chunk_size` 字的片段分別摘要，再對所有摘要做 reduce
- 支援課程專屬摘要邏輯：`courses/<name>/summarizer.py::summarize(text, summarizer_instance)` 若回傳非 None，跳過通用 map-reduce
- 支援結構化輸出：`_call_llm(..., json_schema=...)` 使用 Ollama native `/api/chat` + `format` 參數做 grammar-based JSON

**Qwen3 `/no_think` 處理**：若 `system_prompt` 以 `/no_think` 開頭，自動移至 user message（Qwen3 只在 user message 識別此 token）。

---

### `status_tracker.py` — 狀態持久化

- 狀態儲存於 `status/processing_status.json`（write-through cache，in-memory 合併後寫入）
- 歷史記錄儲存於 `status/processing_history.json`（上限 1000 筆，超過截斷舊記錄）
- `threading.Lock` 保護並發寫入
- 寫入策略：在階段轉換（`stage` 變更）或任務結束（`completed`/`failed`）時才 flush 磁碟，減少 I/O

進度百分比對照：

| 階段 | 進度 |
|---|---|
| starting | 5% |
| splitting | 15% |
| transcribing | 10%–70%（依完成 chunk 數線性） |
| combining | 85% |
| fill_gaps | 90% |
| completed | 100% |

---

### `course_loader.py` — 課程模組動態載入

```python
load_course_module(course_name, module_name) -> module | None
```

用 `importlib` 動態載入 `courses/<name>/<module_name>.py`，失敗（包含 import error）時靜默回傳 `None`，不中斷主流程。

目前支援的擴充點：

| 檔案 | 呼叫時機 | 介面 |
|---|---|---|
| `post_processing.py` | 後處理步驟 6 | `pattern_corrections(text: str) -> str` |
| `summarizer.py` | LLM 摘要 | `summarize(text: str, summarizer: Summarizer) -> str \| None` |

---

### `text_utils.py` — 共用繁化工具

```python
to_traditional(text: str) -> str  # t2s → s2tw 兩步法
```

OpenCC 實例在模組層級懶初始化（`_cc_t2s`, `_cc_s2tw`），執行期只建一次。

---

## 完整資料流

```
process <course>
    │
    ├─ scan_input_directory()         # 掃描 input/ 及一層子目錄
    │    └─ ProcessingTask[]
    │
    ├─ process_batch()                # asyncio.gather
    │    └─ _process_task_sync()      # 在 thread pool 執行
    │         │
    │         ├─ [needs_external_split=True] Whisper 路徑
    │         │    ├─ AudioSplitter.split_audio()
    │         │    │    └─ List[(chunk.wav, start, end)]
    │         │    ├─ for each chunk:
    │         │    │    └─ transcriber.transcribe_audio(chunk, start_time)
    │         │    │         └─ {text, segments, ...}  ← 時間戳已加 offset
    │         │    ├─ combine_transcriptions()   # overlap 去重，合併 segments
    │         │    └─ fill_gaps()               # 補轉時間空洞
    │         │
    │         ├─ [needs_external_split=False] Qwen3 路徑
    │         │    └─ transcriber.transcribe_full(audio_file)
    │         │         └─ {text, segments:[], ...}   ← 無時間戳
    │         │
    │         └─ save_transcription()      # output/raw/<stem>.{txt,json}
    │
    ├─ PostProcessor.process_transcription()   # 每個 raw JSON
    │    └─ output/processed/<stem>.{txt,json}
    │
    └─ （若 summarize: true）
         ├─ _group_by_session()            # 依子目錄分組
         ├─ _merge_transcripts()           # 合併 JSON，累積時間戳
         └─ Summarizer.summarize_text()    # LLM 摘要
              └─ output/summary/<session>_summary.txt
```

---

## 擴充指南

### 新增轉錄後端

**Whisper 路徑（有時間戳、需外層切分）：**

1. 在 `src/` 建立 `transcriber_<name>.py`，繼承 `WhisperTranscriber`
2. 覆寫 `_ensure_model_loaded()` 和 `transcribe_audio(chunk, start_time)`
3. 設定 `needs_external_split = True`（已是基底類別預設）
4. 在 `batch_processor.py` 的 `__init__` 加入 elif 判斷

**Qwen3 路徑（無時間戳、整檔直接轉）：**

1. 在 `src/` 建立 `transcriber_<name>.py`，繼承 `BaseTranscriber`
2. 實作 `transcribe_full(audio_file) -> Dict`（segments 回傳空 []）
3. 設定 `needs_external_split = False`
4. 在 `batch_processor.py` 的 `__init__` 加入 elif 判斷

### 新增課程

1. 建立 `courses/<name>/` 目錄結構（見下方）
2. 在 `config/default.yaml` 的 `courses:` 下加入課程設定（可選，有 `keywords.json` 時會自動探測）
3. 建立對應後端的 prompt 檔案

**必要檔案**：
```
courses/<name>/
├── input/                    # 音訊檔
├── prompt-whisper.txt        # Whisper/MLX 路徑必填
└── keywords.json             # 術語校正規則（可選）
```

**可選擴充**：
```
courses/<name>/
├── prompt-qwen3.txt          # Qwen3-ASR system_prompt
├── prompt-summarize.txt      # LLM 摘要 reduce 階段 prompt
├── prompt-summarize-header.txt
├── post_processing.py        # 自訂 pattern corrections
└── summarizer.py             # 自訂摘要邏輯
```

### 新增課程專屬後處理

在 `courses/<name>/post_processing.py` 實作：

```python
def pattern_corrections(text: str) -> str:
    # 對 text 做任意字串處理，回傳處理後的文字
    return text
```

---

## 設定參考

主要可調參數（`config/default.yaml`）：

| 路徑 | 說明 | 影響 |
|---|---|---|
| `whisper.backend` | 轉錄後端 | 決定實例化哪個 Transcriber |
| `whisper.model` | 模型版本 | 準確度 vs 速度 |
| `whisper.compression_ratio_threshold` | 重複/幻覺偵測閾值 | 越小越嚴，過小會丟棄正確段落 |
| `whisper.hallucination_silence_threshold` | 靜音幻覺丟棄門檻（秒） | 靜音超過此值產生的文字被丟棄 |
| `audio.chunk_duration` | 每塊長度（秒） | 記憶體使用 vs 斷句品質 |
| `audio.overlap_duration` | 區塊重疊（秒） | 防止句子被切斷 |
| `audio.silence_detection.enabled` | 智能切分點 | 開啟後切分點落在靜音處 |
| `processing.max_concurrent` | 最大並行數 | 實際上轉錄仍序列（lock），主要影響切分並行 |
| `processing.temp_cleanup` | 自動清理暫存 WAV | 磁碟空間 vs 重試方便性 |
| `llm.model` | 摘要 LLM 模型 | 需與 Ollama server 上有的模型一致 |
| `llm.base_url` | LLM server URL | 可換成任意 OpenAI-compatible API |

---

## 已知限制與注意事項

- **Whisper 非 thread-safe**：`_transcribe_lock` 讓轉錄實際上是序列的，`max_concurrent > 1` 不會加速轉錄，只有音訊切分階段會並行（Qwen3 路徑同理）
- **Qwen3 路徑無時間戳**：`segments` 為空，後處理的標點插入邏輯（基於時間戳）退化為純文字操作；`_merge_transcripts` 合併多檔時也不含時間戳資訊
- **prompt-whisper.txt 必填（Whisper 路徑）**：`WhisperTranscriber._get_initial_prompt()` 在找不到檔案時會拋 `FileNotFoundError`，不會靜默略過
- **StatusTracker 跨 run 共享**：`status/processing_status.json` 跨多次執行累積，`--resume` 會讀取所有歷史失敗任務，務必在需要全新執行時使用 `cleanup` 或手動清空
- **task_id 不含 backend suffix**：task_id 格式為 `<course>_<stem>` 或 `<course>_<session>_<stem>`，不同 backend 跑相同課程會覆蓋同一個 task 的狀態記錄（`--backends` 旗標的 `suffix` 只影響輸出檔名）
