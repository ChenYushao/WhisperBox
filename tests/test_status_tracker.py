import json
import os
import pytest

from src.status_tracker import StatusTracker


@pytest.fixture
def tracker(tmp_path):
    return StatusTracker(status_dir=str(tmp_path))


def test_init_task_persists_to_disk(tracker, tmp_path):
    tracker.init_task("t1", {"audio_file": "a.wav"})
    tracker.flush()

    with open(tmp_path / "processing_status.json") as f:
        data = json.load(f)
    assert data["t1"]["status"] == "initialized"
    assert data["t1"]["audio_file"] == "a.wav"


def test_update_progresses_through_stages(tracker):
    tracker.init_task("t1", {"audio_file": "a.wav"})
    tracker.update_task_status("t1", "processing", {"stage": "splitting"})
    tracker.update_task_status("t1", "processing", {
        "stage": "transcribing", "total_chunks": 10, "completed_chunks": 5,
    })
    status = tracker.get_task_status("t1")
    assert status["stage"] == "transcribing"
    assert 0 < status["progress"] < 100


def test_completed_sets_progress_100(tracker):
    tracker.init_task("t1", {})
    tracker.update_task_status("t1", "completed", {"output_file": "out.txt"})
    assert tracker.get_task_status("t1")["progress"] == 100.0


def test_atomic_write_no_tmp_leftover(tracker, tmp_path):
    tracker.init_task("t1", {})
    tracker.update_task_status("t1", "completed", {})
    tracker.flush()
    leftovers = [p for p in os.listdir(tmp_path) if ".tmp" in p]
    assert leftovers == []


def test_atomic_write_recovers_from_simulated_crash(tmp_path):
    """模擬寫入過程中 crash：留下 .tmp 但原 status 檔案不被破壞。"""
    tracker = StatusTracker(status_dir=str(tmp_path))
    tracker.init_task("t1", {"audio_file": "a.wav"})
    tracker.update_task_status("t1", "completed", {})  # flush 一次
    tracker.flush()

    # 模擬：手動丟一個 .tmp 殘檔到目錄
    crash_tmp = tmp_path / ".crash.tmp"
    crash_tmp.write_text("half-written {")

    # 新 tracker 仍能讀取原檔
    new_tracker = StatusTracker(status_dir=str(tmp_path))
    status = new_tracker.get_task_status("t1")
    assert status is not None
    assert status["status"] == "completed"


def test_update_unknown_task_warns_no_crash(tracker):
    # 不存在的 task_id 不該 raise
    tracker.update_task_status("nonexistent", "processing", {"stage": "x"})
    assert tracker.get_task_status("nonexistent") is None


def test_cleanup_removes_old_completed_tasks(tracker):
    import datetime
    tracker.init_task("old", {})
    tracker.update_task_status("old", "completed", {})
    # 篡改 updated_at 為很久以前
    status_data = tracker._load_status()
    status_data["old"]["updated_at"] = (
        datetime.datetime.now() - datetime.timedelta(days=30)
    ).isoformat()

    removed = tracker.cleanup_completed_tasks(days_old=7)
    assert removed == 1
    assert tracker.get_task_status("old") is None
