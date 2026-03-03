#!/usr/bin/env python3
# transcribe.py

import mlx_whisper
import ollama
import opencc
import sys
from pathlib import Path

OLLAMA_MODEL = "gemma3:4b"
CHUNK_SIZE = 800  # 每次送給 LLM 的字元數
converter = opencc.OpenCC("s2twp")  # 簡體 → 台灣繁體


def add_punctuation(raw_text: str) -> str:
    print("斷句中...")
    chunks = [raw_text[i:i+CHUNK_SIZE] for i in range(0, len(raw_text), CHUNK_SIZE)]
    results = []

    for i, chunk in enumerate(chunks, 1):
        print(f"  第 {i}/{len(chunks)} 段...")
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{
                "role": "user",
                "content": (
                    "以下是語音辨識的原始輸出，請幫我：\n"
                    "1. 加上適當的標點符號與段落斷句\n"
                    "2. 移除明顯的重複錯誤（如同一句話連續重複多次）\n"
                    "只輸出處理後的文字，不要加任何說明或標題。\n\n"
                    f"{chunk}"
                ),
            }],
        )
        results.append(response.message.content.strip())

    return "\n\n".join(results)


def transcribe(file_path: str):
    path = Path(file_path)
    if not path.exists():
        print(f"找不到檔案：{file_path}")
        return

    print(f"轉錄中：{path.name} ...")
    result = mlx_whisper.transcribe(
        str(path),
        path_or_hf_repo="mlx-community/whisper-large-v3-mlx",
        language="zh",
        condition_on_previous_text=False,  # 減少重複幻覺
        initial_prompt="以下是繁體中文會議錄音的逐字稿。",
    )

    raw_text = result["text"].strip()

    # 儲存原始轉錄備份
    raw_path = path.with_name(path.stem + "_raw.txt")
    raw_path.write_text(raw_text, encoding="utf-8")
    print(f"原始轉錄已儲存至：{raw_path}")

    # 斷句
    punctuated = add_punctuation(raw_text)

    # 簡繁轉換
    print("簡繁轉換中...")
    final_text = converter.convert(punctuated)

    out_path = path.with_suffix(".txt")
    out_path.write_text(final_text, encoding="utf-8")
    print(f"\n=== 完成 ===")
    print(f"最終結果已儲存至：{out_path}")
    print("\n--- 預覽 ---")
    print(final_text[:500])


if __name__ == "__main__":
    if len(sys.argv) < 2:
        file_path = input("請輸入 mp3 檔案路徑：").strip()
    else:
        file_path = sys.argv[1]

    transcribe(file_path)
