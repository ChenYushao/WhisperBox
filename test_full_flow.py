#!/usr/bin/env python3
"""
測試完整轉錄流程：切30分鐘音檔 + 轉錄 + 後處理
一個指令完成所有測試
"""

import os
import asyncio
import subprocess
import time
from pathlib import Path
from datetime import datetime

from src.config import config
from src.batch_processor import BatchProcessor, ProcessingTask
from src.post_processor import PostProcessor

def print_section(title):
    print(f"\n{'='*50}")
    print(f" {title}")
    print(f"{'='*50}")

def run_ffmpeg_command(cmd, description):
    """執行 FFmpeg 指令"""
    try:
        print(f"執行: {description}")
        print(f"指令: {' '.join(cmd)}")
        
        result = subprocess.run(
            cmd, 
            capture_output=True, 
            text=True, 
            check=True
        )
        
        print("✓ 完成")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"✗ 錯誤: {e}")
        print(f"stderr: {e.stderr}")
        return False

def get_file_info(file_path):
    """獲取檔案資訊"""
    if not os.path.exists(file_path):
        return "檔案不存在"
    
    size = os.path.getsize(file_path)
    size_mb = size / (1024 * 1024)
    
    if file_path.endswith('.txt'):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            return f"{size_mb:.2f} MB, {len(lines)} 行"
        except:
            return f"{size_mb:.2f} MB"
    else:
        return f"{size_mb:.2f} MB"

def preview_file(file_path, lines=10):
    """預覽檔案前幾行"""
    if not os.path.exists(file_path):
        print("檔案不存在")
        return
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            preview_lines = []
            for i, line in enumerate(f):
                if i >= lines:
                    break
                preview_lines.append(line.rstrip())
        
        print(f"\n檔案預覽 ({file_path}):")
        print("-" * 40)
        for line in preview_lines:
            print(line)
        if len(preview_lines) == lines:
            print("... (更多內容)")
        print("-" * 40)
        
    except Exception as e:
        print(f"無法預覽檔案: {e}")

async def main():
    course_name = "ziwei-astrology"
    input_dir = f"courses/{course_name}/input"
    
    print_section("WhisperBox 30分鐘測試流程")
    print(f"開始時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 1. 尋找原始音檔
    print_section("1. 尋找原始音檔")
    
    input_path = Path(input_dir)
    audio_extensions = {'.mp3', '.wav', '.m4a', '.flac', '.aac', '.ogg'}
    
    original_files = []
    for ext in audio_extensions:
        original_files.extend(input_path.glob(f"*{ext}"))
    
    if not original_files:
        print("✗ 找不到音檔檔案")
        return
    
    # 找最大的檔案（通常是完整版）
    original_file = max(original_files, key=lambda f: f.stat().st_size)
    print(f"✓ 找到原始音檔: {original_file.name}")
    print(f"  檔案大小: {get_file_info(str(original_file))}")
    
    # 2. 切分30分鐘
    print_section("2. 切分前30分鐘")
    
    test_file = input_path / "test_30min.mp3"
    
    # 如果測試檔案已存在，詢問是否覆蓋
    if test_file.exists():
        print(f"測試檔案已存在: {test_file}")
        choice = input("是否重新切分? (y/N): ").lower().strip()
        if choice == 'y':
            os.remove(test_file)
        else:
            print("使用現有測試檔案")
    
    if not test_file.exists():
        cmd = [
            'ffmpeg',
            '-i', str(original_file),
            '-t', '1800',  # 30分鐘 = 1800秒
            '-c', 'copy',  # 不重新編碼，速度更快
            '-y',
            str(test_file)
        ]
        
        success = run_ffmpeg_command(cmd, "切分前30分鐘")
        if not success:
            print("✗ 音檔切分失敗")
            return
    
    print(f"✓ 測試檔案: {test_file.name}")
    print(f"  檔案大小: {get_file_info(str(test_file))}")
    
    # 3. 執行轉錄
    print_section("3. 開始轉錄處理")
    
    start_time = time.time()
    
    # 初始化處理器
    batch_processor = BatchProcessor(course_name)
    post_processor = PostProcessor(course_name)
    
    # 創建處理任務
    task_id = f"{course_name}_test_30min"
    task = ProcessingTask(
        audio_file=str(test_file),
        course_name=course_name,
        task_id=task_id
    )
    
    print(f"執行轉錄任務: {task_id}")
    print("配置資訊:")
    print(f"  - CPU 線程數: {config.get('processing.cpu_threads', 'auto')}")
    print(f"  - Whisper 模型: {config.get('whisper.model', 'large-v3')}")
    print(f"  - 設備: {config.get('whisper.device', 'cpu')}")
    
    # 執行批次處理
    try:
        results = await batch_processor.process_batch([task])
        transcription_time = time.time() - start_time
        
        if task_id not in results or not results[task_id]['success']:
            err = results[task_id]['error'] if task_id in results else '未知錯誤'
            print(f"✗ 轉錄失敗: {err}")
            return

        raw_file = results[task_id]['output']
        print(f"✓ 轉錄完成，耗時: {transcription_time:.1f} 秒")
        print(f"  原始結果: {raw_file}")
        
    except Exception as e:
        print(f"✗ 轉錄過程發生錯誤: {e}")
        return
    
    # 4. 後處理
    print_section("4. 執行後處理")
    
    try:
        processed_file = post_processor.process_transcription(raw_file)
        print(f"✓ 後處理完成")
        print(f"  處理結果: {processed_file}")
        
    except Exception as e:
        print(f"✗ 後處理失敗: {e}")
        processed_file = None
    
    total_time = time.time() - start_time
    
    # 5. 結果展示
    print_section("5. 結果展示")
    
    # 檢查各階段輸出
    chunks_dir = f"courses/{course_name}/output/raw/chunks"
    
    print("檔案結果:")
    
    # Chunks 檔案
    chunk_files = list(Path(chunks_dir).glob("test_30min_chunk_*.txt"))
    print(f"\n即時輸出 (chunks): {len(chunk_files)} 個檔案")
    for chunk_file in sorted(chunk_files):
        print(f"  {chunk_file.name}: {get_file_info(str(chunk_file))}")
    
    # 原始結果
    print(f"\n原始結果: {get_file_info(raw_file)}")
    
    # 後處理結果
    if processed_file:
        print(f"後處理結果: {get_file_info(processed_file)}")
    
    print(f"\n總處理時間: {total_time:.1f} 秒")
    print(f"處理速度比: {1800/total_time:.1f}x (30分鐘音檔用了{total_time/60:.1f}分鐘)")
    
    # 6. 檔案預覽
    print_section("6. 檔案內容預覽")
    
    # 預覽第一個 chunk（即時輸出格式）
    if chunk_files:
        print("\n=== 即時輸出範例 (含時間戳) ===")
        preview_file(str(chunk_files[0]), 15)
    
    # 預覽最終結果
    if processed_file and os.path.exists(processed_file):
        print("\n=== 最終處理結果 ===")
        preview_file(processed_file, 20)
    
    # 7. 清理選項
    print_section("7. 清理檔案")
    
    print("測試完成！")
    choice = input("\n是否刪除測試檔案 test_30min.mp3? (y/N): ").lower().strip()
    if choice == 'y':
        if test_file.exists():
            os.remove(test_file)
            print("✓ 已刪除測試檔案")
    else:
        print("保留測試檔案")
    
    print(f"\n測試結束時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("所有結果檔案保留在 output 目錄中")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\n中斷測試")
    except Exception as e:
        print(f"\n測試過程發生錯誤: {e}")
        import traceback
        traceback.print_exc()