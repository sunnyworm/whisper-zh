# voice-to-text

語音轉文字工具，針對 Apple Silicon Mac 與繁體中文最佳化。

**處理流程：**
語音檔 → [mlx-whisper] 轉錄 → [Ollama] 斷句 → [OpenCC] 台灣繁體

## 需求

- Apple Silicon Mac（M1 以上）
- Python 3.10+
- [Ollama](https://ollama.com) 已安裝並執行

## 安裝

```bash
pip install -r requirements.txt
ollama pull gemma3:4b
```

## 使用

```bash
python transcribe.py recording.mp3
```

輸出：
- `recording.txt` — 最終結果（繁體、有標點）
- `recording_raw.txt` — 原始轉錄備份

## 說明

| 元件 | 用途 |
|------|------|
| [mlx-whisper](https://github.com/ml-explore/mlx-examples) | Apple Silicon 最佳化的語音辨識 |
| [Ollama](https://ollama.com) + gemma3:4b | 本機 LLM 斷句與標點 |
| [OpenCC](https://github.com/BYVoid/OpenCC) | 簡體轉台灣繁體 |

第一次執行會自動下載 Whisper `large-v3` 模型（約 3GB）。
