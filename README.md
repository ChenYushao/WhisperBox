# WhisperBox

語音轉文字處理工具，專為課程音檔轉錄設計。

## 目錄結構

```
├── src/                    # 核心程式碼
├── courses/               # 課程資料
│   └── ziwei-astrology/   # 紫微斗數課程
│       ├── input/         # 原始音檔和PDF
│       ├── temp/          # 處理過程檔案
│       ├── output/        # 轉錄結果
│       │   ├── raw/       # 原始轉錄
│       │   ├── processed/ # 後處理結果
│       │   └── combined/  # 整合版本
│       └── keywords/      # 專業術語庫
├── models/                # Whisper 模型
├── config/                # 配置檔案
└── status/                # 處理狀態追蹤
```

## 功能特色

- 支援大檔案切分處理（3小時音檔）
- 批次處理多個檔案
- 專業術語後處理
- 音檔與PDF內容整合
- 處理進度追蹤