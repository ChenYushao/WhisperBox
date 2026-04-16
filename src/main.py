#!/usr/bin/env python3

import argparse
import asyncio
import json
import logging
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from .config import config
from .audio_splitter import SUPPORTED_AUDIO_FORMATS
from .batch_processor import BatchProcessor
from .post_processor import PostProcessor
from .status_tracker import StatusTracker
from .summarizer import Summarizer
from .text_utils import to_traditional

logger = logging.getLogger(__name__)

def setup_logging(course_name: Optional[str] = None):
    # 防止重複呼叫時加入重複 handler
    root_logger = logging.getLogger()
    if root_logger.handlers:
        return

    log_config = config.get('logging', {})

    log_level = getattr(logging, log_config.get('level', 'INFO').upper())
    log_format = log_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # 設定根日誌器
    logging.basicConfig(
        level=log_level,
        format=log_format,
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )

    # 動態產生日誌檔案名稱
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = course_name if course_name else "system"
    log_filename = f"{prefix}_{timestamp}.log"
    
    # 確保日誌目錄存在
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # 設定日誌檔案處理器
    log_file = log_dir / log_filename
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setFormatter(logging.Formatter(log_format))
    logging.getLogger().addHandler(file_handler)
    
    # 設定 FFmpeg 和 Whisper 的日誌等級
    logging.getLogger('whisper').setLevel(logging.WARNING)
    logging.getLogger('ffmpeg').setLevel(logging.WARNING)

def _group_by_session(successful_tasks, input_dir: str):
    """將轉錄結果按 session 分組。子目錄內的檔案同屬一個 session，
    直接在 input/ 下的檔案各自獨立。"""
    input_path = Path(input_dir)
    sessions = defaultdict(list)

    # 建立 {file_stem: subdir_name} lookup map，避免 O(n*m) 掃描
    stem_to_session = {}
    if input_path.exists():
        for subdir in input_path.iterdir():
            if subdir.is_dir():
                for audio in subdir.iterdir():
                    stem_to_session[audio.stem] = subdir.name

    for task_id, json_file in successful_tasks:
        json_path = Path(json_file)
        file_stem = json_path.stem

        session_name = stem_to_session.get(file_stem, file_stem)
        sessions[session_name].append((task_id, json_file))

    # 每個 session 內按檔名排序
    for session_name in sessions:
        sessions[session_name].sort(key=lambda x: Path(x[1]).stem)

    return dict(sessions)


def _merge_transcripts(json_files: list) -> str:
    """合併多個轉錄 JSON 的文字內容，帶時間戳。
    按檔案順序串接（不做時間排序，因為各檔時間戳各自從 0 開始）。"""
    lines = []
    cumulative_offset = 0.0

    for json_file in json_files:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        segments = data.get('segments', [])

        max_end = 0.0
        for seg in segments:
            start = seg.get('start', 0) + cumulative_offset
            end = seg.get('end', 0) + cumulative_offset
            text = seg.get('text', '').strip()
            if text:
                h1, m1, s1 = int(start // 3600), int((start % 3600) // 60), int(start % 60)
                h2, m2, s2 = int(end // 3600), int((end % 3600) // 60), int(end % 60)
                lines.append(f"[{h1:02d}:{m1:02d}:{s1:02d} - {h2:02d}:{m2:02d}:{s2:02d}] {text}")
            raw_end = seg.get('end', 0)
            if raw_end > max_end:
                max_end = raw_end

        # 下一個檔案的時間接續上一個檔案的結尾
        cumulative_offset += max_end

    return "\n\n".join(lines)


def _summarize_sessions(sessions: dict, summarizer,
                        transcript_dir: Path, summary_dir: Path) -> int:
    """共用的 session 摘要邏輯。回傳成功數。"""
    success_count = 0
    for session_name, session_tasks in sessions.items():
        try:
            json_files = [jf for _, jf in session_tasks]

            # 優先讀已存在的 transcript（避免重新合併）
            transcript_file = transcript_dir / f"{session_name}.txt"
            if transcript_file.exists():
                print(f"讀取逐字稿: {transcript_file}")
                merged_transcript = transcript_file.read_text(encoding='utf-8')
            else:
                print(f"合併逐字稿: {session_name} ({len(json_files)} 個檔案)")
                merged_transcript = _merge_transcripts(json_files)
                transcript_file.write_text(merged_transcript, encoding='utf-8')
                print(f"✓ 逐字稿: {transcript_file}")

            # LLM 摘要
            print(f"摘要中: {session_name} ...")
            summary_text = summarizer.summarize_text(merged_transcript)
            summary_text = to_traditional(summary_text)

            summary_file = summary_dir / f"{session_name}_summary.txt"
            summary_file.write_text(summary_text, encoding='utf-8')
            print(f"✓ 摘要: {summary_file}")
            success_count += 1
        except Exception as e:
            print(f"✗ {session_name} 摘要失敗: {e}")
            logger.exception("摘要失敗: %s", session_name)

    return success_count


async def process_course(args):
    course_name = args.course
    input_dir = f"courses/{course_name}/input"
    
    if not os.path.exists(input_dir):
        print(f"錯誤: 課程目錄不存在 - {input_dir}")
        return 1
    
    backends = getattr(args, 'backends', None) or [None]

    for backend in backends:
        if backend:
            print(f"\n{'='*40}\nBackend: {backend}\n{'='*40}")
        await _process_course_with_backend(args, course_name, input_dir, backend)

    return 0


async def _process_course_with_backend(args, course_name: str, input_dir: str, backend: str):
    backends = getattr(args, 'backends', None) or []
    suffix = f'_{backend}' if backends and backend else ''

    # 初始化處理器
    processor = BatchProcessor(course_name, backend=backend, suffix=suffix)

    try:
        # 掃描輸入目錄
        print(f"掃描課程目錄: {input_dir}")
        tasks = processor.scan_input_directory(input_dir)
        
        file_stems = {Path(f).stem for f in args.files} if args.files else None
        if file_stems:
            tasks = [t for t in tasks if Path(t.audio_file).stem in file_stems]

        if not tasks:
            print("沒有找到音檔")
            return 0

        print(f"找到 {len(tasks)} 個音檔待處理")

        # 強制重轉：刪除已存在的輸出檔案（含 transcript / summary）
        if args.force:
            output_base = Path(f"courses/{course_name}/output")
            removed = 0
            for task in tasks:
                stem = Path(task.audio_file).stem
                for ext in ('.json', '.txt'):
                    f = output_base / "raw" / f"{stem}{ext}"
                    if f.exists():
                        f.unlink()
                        removed += 1
            # 清除 transcript / summary（以 session 或檔名命名，直接清整個目錄內容）
            for subdir in ('transcript', 'summary'):
                d = output_base / subdir
                if d.exists():
                    for f in d.iterdir():
                        if f.is_file():
                            f.unlink()
                            removed += 1
            if removed:
                print(f"已刪除 {removed} 個舊輸出檔案")

        # 恢復失敗的任務（套用相同的 --files 過濾，避免重複任務）
        if args.resume:
            failed_tasks = processor.resume_failed_tasks()
            if file_stems:
                failed_tasks = [t for t in failed_tasks if Path(t.audio_file).stem in file_stems]
            if failed_tasks:
                print(f"發現 {len(failed_tasks)} 個失敗任務，將重新處理")
                tasks.extend(failed_tasks)

        # 去除重複任務（同一 task_id 只跑一次，保留首次出現）
        seen_ids: set = set()
        deduped: list = []
        for t in tasks:
            if t.task_id not in seen_ids:
                seen_ids.add(t.task_id)
                deduped.append(t)
        tasks = deduped

        # 開始批次處理
        print("開始批次轉錄處理...")
        results = await processor.process_batch(tasks)
        
        # 顯示轉錄結果
        successful_tasks = []
        for task_id, result in results.items():
            if not result['success']:
                print(f"✗ {task_id}: {result['error']}")
            else:
                successful_tasks.append((task_id, result['output']))
                print(f"✓ {task_id}: {result['output']}")

        course_config = config.get_course_config(course_name)

        # 後處理（CLI --no-post-process 時跳過，否則一律執行）
        should_post_process = not args.no_post_process
        if should_post_process and successful_tasks:
            post_processor = PostProcessor(course_name)
            print("\n開始後處理...")

            processed_tasks = []
            for task_id, json_file in successful_tasks:
                try:
                    processed_file = post_processor.process_transcription(json_file)
                    print(f"✓ 後處理完成: {processed_file}")
                    # 將路徑替換為 processed JSON（供後續 summarize 使用）
                    processed_json = Path(f"courses/{course_name}/output/processed/{Path(json_file).stem}.json")
                    if processed_json.exists():
                        processed_tasks.append((task_id, str(processed_json)))
                    else:
                        processed_tasks.append((task_id, json_file))
                except Exception as e:
                    print(f"✗ 後處理失敗 {task_id}: {e}")
                    processed_tasks.append((task_id, json_file))
            successful_tasks = processed_tasks

        # LLM 摘要（課程設定 summarize: true 時自動執行）
        if course_config.get('summarize') and successful_tasks:
            print("\n開始合併逐字稿與 LLM 摘要...")
            transcript_dir = Path(f"courses/{course_name}/output/transcript")
            summary_dir = Path(f"courses/{course_name}/output/summary")
            transcript_dir.mkdir(parents=True, exist_ok=True)
            summary_dir.mkdir(parents=True, exist_ok=True)

            sessions = _group_by_session(successful_tasks, input_dir)
            summarizer = Summarizer(course_name)
            _summarize_sessions(sessions, summarizer,
                                transcript_dir, summary_dir)

        # 顯示處理摘要
        summary = processor.status_tracker.get_processing_summary()
        print(f"\n處理摘要:")
        print(f"總任務數: {summary['total_tasks']}")
        print(f"成功: {summary['status_breakdown'].get('completed', 0)}")
        print(f"失敗: {summary['status_breakdown'].get('failed', 0)}")
        
        return 0
        
    except KeyboardInterrupt:
        print("\n處理被中斷")
        return 1
    except Exception as e:
        print(f"處理過程發生錯誤: {e}")
        logger.exception("處理過程發生錯誤")
        return 1

def show_status(args):
    status_tracker = StatusTracker()
    
    if args.task_id:
        # 顯示特定任務狀態
        task_status = status_tracker.get_task_status(args.task_id)
        if task_status:
            print(f"任務: {args.task_id}")
            print(f"狀態: {task_status.get('status')}")
            print(f"階段: {task_status.get('stage')}")
            print(f"進度: {task_status.get('progress', 0):.1f}%")
            print(f"更新時間: {task_status.get('updated_at')}")
            
            details = task_status.get('details', {})
            if details:
                print("詳細資訊:")
                for key, value in details.items():
                    print(f"  {key}: {value}")
        else:
            print(f"找不到任務: {args.task_id}")
    else:
        # 顯示整體狀態摘要
        summary = status_tracker.get_processing_summary()
        
        print("WhisperBox 處理狀態摘要")
        print("=" * 40)
        print(f"總任務數: {summary['total_tasks']}")
        print()
        
        print("狀態統計:")
        for status, count in summary['status_breakdown'].items():
            print(f"  {status}: {count}")
        print()
        
        # 活動中任務
        if summary['active_tasks']:
            print("處理中任務:")
            for task in summary['active_tasks']:
                print(f"  {task['task_id']}: {task['stage']} ({task['progress']:.1f}%)")
            print()
        
        # 最近完成
        if summary['recent_completions']:
            print("最近完成:")
            for task in summary['recent_completions']:
                print(f"  {task['task_id']}: {task['completed_at']}")
            print()
        
        # 失敗任務
        if summary['failed_tasks']:
            print("失敗任務:")
            for task in summary['failed_tasks']:
                print(f"  {task['task_id']}: {task['error']}")

def cleanup(args):
    status_tracker = StatusTracker()
    
    days = args.days or 7
    removed_count = status_tracker.cleanup_completed_tasks(days)
    
    print(f"清理了 {removed_count} 個 {days} 天前的舊任務記錄")

def export_report(args):
    status_tracker = StatusTracker()
    
    output_file = args.output
    report_file = status_tracker.export_status_report(output_file)
    
    print(f"狀態報告已輸出到: {report_file}")

def post_process_course(args):
    course_name = args.course
    raw_dir = Path(f"courses/{course_name}/output/raw")

    if not raw_dir.exists():
        print(f"錯誤: 找不到轉錄輸出目錄 - {raw_dir}")
        return 1

    json_files = sorted(raw_dir.glob("*.json"))

    if args.files:
        file_stems = {Path(f).stem for f in args.files}
        json_files = [f for f in json_files if f.stem in file_stems]

    if not json_files:
        print("沒有找到已轉錄的 JSON 檔案")
        return 0

    print(f"找到 {len(json_files)} 個檔案待後處理")

    post_processor = PostProcessor(course_name)
    success_count = 0

    for json_file in json_files:
        try:
            processed_file = post_processor.process_transcription(str(json_file))
            print(f"✓ {json_file.stem} → {processed_file}")
            success_count += 1
        except Exception as e:
            print(f"✗ {json_file.stem}: {e}")

    print(f"\n完成: {success_count}/{len(json_files)} 個檔案")
    return 0 if success_count == len(json_files) else 1

def summarize_course(args):
    course_name = args.course
    input_dir = f"courses/{course_name}/input"
    processed_dir = Path(f"courses/{course_name}/output/processed")
    raw_dir = Path(f"courses/{course_name}/output/raw")

    # 優先讀 processed，fallback 到 raw
    if processed_dir.exists() and list(processed_dir.glob("*.json")):
        source_dir = processed_dir
        print(f"使用後處理結果: {processed_dir}")
    elif raw_dir.exists():
        source_dir = raw_dir
        print(f"使用原始轉錄結果: {raw_dir}")
    else:
        print(f"錯誤: 找不到轉錄輸出目錄")
        print(f"請先執行: uv run python -m src.main process {course_name}")
        return 1

    json_files = sorted(source_dir.glob("*.json"))
    if not json_files:
        print("沒有找到已轉錄的 JSON 檔案")
        return 0

    # 建立 (fake_task_id, json_path) 的列表，供 _group_by_session 使用
    tasks_for_grouping = [(f.stem, str(f)) for f in json_files]

    if args.files:
        file_stems = {Path(f).stem for f in args.files}
        tasks_for_grouping = [(tid, jf) for tid, jf in tasks_for_grouping if Path(jf).stem in file_stems]

    if not tasks_for_grouping:
        print("沒有找到匹配的 JSON 檔案")
        return 0

    sessions = _group_by_session(tasks_for_grouping, input_dir)
    transcript_dir = Path(f"courses/{course_name}/output/transcript")
    summary_dir = Path(f"courses/{course_name}/output/summary")
    transcript_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    # --force: 刪除舊的 transcript 和 summary，強制重新合併與摘要
    if args.force:
        removed = 0
        for d in (transcript_dir, summary_dir):
            for f in d.iterdir():
                if f.is_file():
                    f.unlink()
                    removed += 1
        if removed:
            print(f"已刪除 {removed} 個舊檔案")

    summarizer = Summarizer(course_name)
    success_count = _summarize_sessions(
        sessions, summarizer, transcript_dir, summary_dir
    )

    print(f"\n完成: {success_count}/{len(sessions)} 個 session")
    return 0 if success_count == len(sessions) else 1


def gap_fill_course(args):
    """對已存在的 raw JSON 重跑 fill_gaps，不重轉整檔。"""
    course_name = args.course
    raw_dir = Path(f"courses/{course_name}/output/raw")
    input_dir = Path(f"courses/{course_name}/input")

    if not raw_dir.exists():
        print(f"錯誤: 找不到轉錄輸出目錄 - {raw_dir}")
        return 1

    # 建立 stem → audio path lookup（含子目錄）
    audio_lookup = {}
    for ext in SUPPORTED_AUDIO_FORMATS:
        for p in input_dir.rglob(f"*{ext}"):
            audio_lookup[p.stem] = str(p)

    json_files = sorted(raw_dir.glob("*.json"))
    if args.files:
        file_stems = {Path(f).stem for f in args.files}
        json_files = [f for f in json_files if f.stem in file_stems]

    if not json_files:
        print("沒有找到轉錄 JSON 檔案")
        return 0

    processor = BatchProcessor(course_name, backend=args.backend)
    transcriber = processor.transcriber
    if not transcriber.needs_external_split:
        print(f"錯誤: backend {processor.backend} 不支援 gap-fill（無時間戳）")
        return 1

    success = 0
    for json_file in json_files:
        stem = json_file.stem
        # 處理可能的 backend suffix（_mlx-whisper 等）
        audio_file = audio_lookup.get(stem)
        if audio_file is None:
            for sep in ('_mlx-whisper', '_openai-whisper', '_qwen3-asr'):
                if stem.endswith(sep):
                    audio_file = audio_lookup.get(stem[:-len(sep)])
                    break
        if audio_file is None:
            print(f"✗ {stem}: 找不到對應音檔")
            continue

        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        before = len(data.get('segments', []))

        temp_dir = f"courses/{course_name}/temp/{stem}"
        Path(temp_dir).mkdir(parents=True, exist_ok=True)
        try:
            updated = transcriber.fill_gaps(data, audio_file, temp_dir, processor.audio_splitter)
            after = len(updated.get('segments', []))
            with open(json_file, 'w', encoding='utf-8') as f:
                json.dump(updated, f, ensure_ascii=False, indent=2)
            transcriber.save_transcription(updated, str(json_file.with_suffix('.txt')), 'txt')
            print(f"✓ {stem}: segments {before} → {after}")
            success += 1
        except Exception as e:
            print(f"✗ {stem}: {e}")
            logger.exception("gap-fill 失敗: %s", stem)

    print(f"\n完成: {success}/{len(json_files)}")
    return 0 if success == len(json_files) else 1


def compare_backends(args):
    """比較兩個 backend 的轉錄輸出（字數、行數、相似度）。"""
    import difflib

    course_name = args.course
    raw_dir = Path(f"courses/{course_name}/output/raw")
    if not raw_dir.exists():
        print(f"錯誤: 找不到轉錄輸出目錄 - {raw_dir}")
        return 1

    if len(args.backends) != 2:
        print("錯誤: --backends 需要恰好 2 個 backend 名稱")
        return 1
    a, b = args.backends

    files_a = sorted(raw_dir.glob(f"*_{a}.txt"))
    if not files_a:
        print(f"沒有找到 {a} 的輸出檔案")
        return 1

    print(f"比較 {a} vs {b}")
    print("-" * 60)
    matched = 0
    for file_a in files_a:
        stem = file_a.stem.removesuffix(f"_{a}")
        file_b = raw_dir / f"{stem}_{b}.txt"
        if not file_b.exists():
            print(f"  {stem}: {b} 缺少對應檔案，略過")
            continue

        text_a = file_a.read_text(encoding='utf-8')
        text_b = file_b.read_text(encoding='utf-8')
        ratio = difflib.SequenceMatcher(None, text_a, text_b).ratio()

        print(f"  {stem}:")
        print(f"    {a}: {len(text_a):,} 字 / {len(text_a.splitlines())} 行")
        print(f"    {b}: {len(text_b):,} 字 / {len(text_b.splitlines())} 行")
        print(f"    similarity: {ratio:.1%}, 字數差: {len(text_b) - len(text_a):+d}")
        matched += 1

    if matched == 0:
        print(f"沒有共同檔案可比較")
        return 1
    return 0


def list_courses(args):
    courses_dir = Path("courses")
    
    if not courses_dir.exists():
        print("courses 目錄不存在")
        return
    
    print("可用課程:")
    for course_dir in courses_dir.iterdir():
        if course_dir.is_dir():
            input_dir = course_dir / "input"
            audio_files = []
            
            if input_dir.exists():
                for ext in SUPPORTED_AUDIO_FORMATS:
                    audio_files.extend(input_dir.glob(f"*{ext}"))
                    audio_files.extend(input_dir.glob(f"*/*{ext}"))

            print(f"  {course_dir.name}: {len(audio_files)} 個音檔")

def main():
    parser = argparse.ArgumentParser(
        description="WhisperBox - 語音轉文字處理工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用範例:
  # 處理紫微斗數課程
  python -m src.main process ziwei-astrology
  
  # 跳過後處理
  python -m src.main process ziwei-astrology --no-post-process
  
  # 恢復失敗的任務
  python -m src.main process ziwei-astrology --resume
  
  # 查看狀態
  python -m src.main status
  
  # 列出所有課程
  python -m src.main list-courses
        """)
    
    subparsers = parser.add_subparsers(dest='command', help='可用指令')
    
    # process 指令
    process_parser = subparsers.add_parser('process', help='處理課程音檔')
    process_parser.add_argument('course', help='課程名稱')
    process_parser.add_argument('--no-post-process', action='store_true', help='跳過後處理（術語校正等）')
    process_parser.add_argument('--resume', action='store_true', help='恢復失敗的任務')
    process_parser.add_argument('--force', action='store_true', help='強制重新轉錄（刪除已存在的輸出檔案）')
    process_parser.add_argument('--files', nargs='+', help='指定要處理的音檔名稱（不需完整路徑）')
    process_parser.add_argument('--backends', nargs='+', help='依序跑多個 backend 並比較產出（如 mlx-whisper qwen3-asr）')
    
    # post-process 指令
    pp_parser = subparsers.add_parser('post-process', help='只執行後處理（術語校正等）')
    pp_parser.add_argument('course', help='課程名稱')
    pp_parser.add_argument('--files', nargs='+', help='指定要處理的檔案名稱')

    # summarize 指令
    sum_parser = subparsers.add_parser('summarize', help='對轉錄結果生成 LLM 摘要')
    sum_parser.add_argument('course', help='課程名稱')
    sum_parser.add_argument('--force', action='store_true', help='重新合併逐字稿並重新摘要')
    sum_parser.add_argument('--files', nargs='+', help='指定要摘要的檔案名稱')

    # gap-fill 指令
    gf_parser = subparsers.add_parser('gap-fill', help='對已轉錄結果重跑空洞補轉')
    gf_parser.add_argument('course', help='課程名稱')
    gf_parser.add_argument('--files', nargs='+', help='指定要處理的檔案名稱')
    gf_parser.add_argument('--backend', default=None, help='使用指定 backend（預設讀 config）')

    # compare 指令
    cmp_parser = subparsers.add_parser('compare', help='比較兩個 backend 的輸出（字數/相似度）')
    cmp_parser.add_argument('course', help='課程名稱')
    cmp_parser.add_argument('--backends', nargs='+', required=True, help='要比較的 2 個 backend 名稱')

    # status 指令
    status_parser = subparsers.add_parser('status', help='查看處理狀態')
    status_parser.add_argument('--task-id', help='查看特定任務狀態')
    
    # cleanup 指令
    cleanup_parser = subparsers.add_parser('cleanup', help='清理舊任務記錄')
    cleanup_parser.add_argument('--days', type=int, default=7, help='保留天數 (預設: 7)')
    
    # export 指令
    export_parser = subparsers.add_parser('export', help='輸出狀態報告')
    export_parser.add_argument('--output', help='輸出檔案路徑')
    
    # list-courses 指令
    list_parser = subparsers.add_parser('list-courses', help='列出所有課程')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 1
    
    # 設定日誌（針對 process 指令傳入課程名稱）
    course_name = getattr(args, 'course', None) if args.command in ('process', 'post-process', 'summarize') else None
    setup_logging(course_name)
    
    # 確保必要目錄存在
    config.ensure_directories()
    
    # 執行指令
    try:
        if args.command == 'process':
            return asyncio.run(process_course(args))
        elif args.command == 'post-process':
            return post_process_course(args)
        elif args.command == 'summarize':
            return summarize_course(args)
        elif args.command == 'gap-fill':
            return gap_fill_course(args)
        elif args.command == 'compare':
            return compare_backends(args)
        elif args.command == 'status':
            show_status(args)
            return 0
        elif args.command == 'cleanup':
            cleanup(args)
            return 0
        elif args.command == 'export':
            export_report(args)
            return 0
        elif args.command == 'list-courses':
            list_courses(args)
            return 0
        else:
            print(f"未知指令: {args.command}")
            return 1
    except Exception as e:
        logger.exception("執行指令失敗: %s", args.command)
        print(f"執行失敗: {e}")
        return 1

if __name__ == '__main__':
    sys.exit(main())