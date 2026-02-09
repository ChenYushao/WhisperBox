#!/usr/bin/env python3
"""
測試後處理功能的簡單腳本
"""

from src.post_processor import PostProcessor
import os

def test_post_process():
    # 創建後處理器
    processor = PostProcessor("ziwei-astrology")
    
    # 測試檔案路徑（選擇一個較短的chunk來測試）
    test_file = "courses/ziwei-astrology/output/raw/chunks/test_30min_chunk_000.json"
    
    if not os.path.exists(test_file):
        print(f"測試檔案不存在: {test_file}")
        return
    
    print(f"開始測試後處理: {test_file}")
    
    try:
        # 執行後處理
        result_file = processor.process_transcription(test_file)
        print(f"後處理完成!")
        print(f"輸出檔案: {result_file}")
        
        # 讀取並顯示結果
        if os.path.exists(result_file):
            with open(result_file, 'r', encoding='utf-8') as f:
                content = f.read()
                print("\n=== 處理後的內容 ===")
                print(content[:500])  # 顯示前500字符
                if len(content) > 500:
                    print("...(內容較長，僅顯示前500字符)")
        
    except Exception as e:
        print(f"後處理失敗: {e}")

if __name__ == "__main__":
    test_post_process()