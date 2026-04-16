"""測試 BatchProcessor._transcribe_chunk_with_retry 的重試邏輯。"""
import threading
import pytest

from src.batch_processor import BatchProcessor


@pytest.fixture
def bp(monkeypatch):
    """建構一個不載入真實模型的 BatchProcessor。"""
    bp = BatchProcessor.__new__(BatchProcessor)
    bp.processing_config = {}
    bp._transcribe_lock = threading.Lock()
    return bp


def test_returns_result_on_first_success(bp):
    class OkTranscriber:
        def transcribe_audio(self, *a, **kw):
            return {'text': 'ok'}
    bp.transcriber = OkTranscriber()
    assert bp._transcribe_chunk_with_retry('x.wav', 0.0, 0, 1, retry_count=2) == {'text': 'ok'}


def test_retries_then_succeeds(bp):
    state = {'n': 0}

    class FlakyTranscriber:
        def transcribe_audio(self, *a, **kw):
            state['n'] += 1
            if state['n'] < 3:
                raise RuntimeError('flaky')
            return {'text': 'finally'}
    bp.transcriber = FlakyTranscriber()
    result = bp._transcribe_chunk_with_retry('x.wav', 0.0, 0, 1, retry_count=2)
    assert result == {'text': 'finally'}
    assert state['n'] == 3


def test_returns_none_when_all_retries_exhausted(bp):
    state = {'n': 0}

    class BrokenTranscriber:
        def transcribe_audio(self, *a, **kw):
            state['n'] += 1
            raise RuntimeError('always fails')
    bp.transcriber = BrokenTranscriber()
    assert bp._transcribe_chunk_with_retry('x.wav', 0.0, 0, 1, retry_count=2) is None
    assert state['n'] == 3  # 1 initial + 2 retries


def test_retry_count_zero_means_no_retry(bp):
    state = {'n': 0}

    class BrokenTranscriber:
        def transcribe_audio(self, *a, **kw):
            state['n'] += 1
            raise RuntimeError('boom')
    bp.transcriber = BrokenTranscriber()
    assert bp._transcribe_chunk_with_retry('x.wav', 0.0, 0, 1, retry_count=0) is None
    assert state['n'] == 1
