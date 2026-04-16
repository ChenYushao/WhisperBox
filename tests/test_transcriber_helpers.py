"""不載入真實模型，測試 BaseTranscriber 的純函式邏輯。"""
import json
import pytest

from src.transcriber import BaseTranscriber


class _FakeTranscriber(BaseTranscriber):
    """測試用：無模型載入、回傳預設結果。"""
    def _ensure_model_loaded(self):
        pass

    def _do_transcribe_chunk(self, audio_file, start_time):
        return {
            'text': 'hello',
            'segments': [{'start': 0.0, 'end': 1.0, 'text': 'hello'}],
        }


@pytest.fixture
def t():
    return _FakeTranscriber(course_name=None)


def test_adjust_timestamps_zero_offset_returns_unchanged(t):
    result = {'segments': [{'start': 1.0, 'end': 2.0}]}
    out = t._adjust_timestamps(result, 0.0)
    assert out['segments'][0]['start'] == 1.0


def test_adjust_timestamps_shifts_segments_and_words(t):
    result = {
        'segments': [{
            'start': 1.0, 'end': 2.0,
            'words': [{'start': 1.2, 'end': 1.8}],
        }],
    }
    out = t._adjust_timestamps(result, 100.0)
    assert out['segments'][0]['start'] == 101.0
    assert out['segments'][0]['end'] == 102.0
    assert out['segments'][0]['words'][0]['start'] == 101.2


def test_format_timestamp_simple(t):
    assert t._format_timestamp_simple(0) == "00:00:00"
    assert t._format_timestamp_simple(3661.5) == "01:01:01"


def test_format_timestamp_srt(t):
    assert t._format_timestamp(3661.5) == "01:01:01,500"


def test_format_timestamp_vtt(t):
    assert t._format_timestamp(3661.5, vtt=True) == "01:01:01.500"


def test_save_transcription_txt_with_segments(t, tmp_path):
    result = {
        'text': 'hello world',
        'segments': [
            {'start': 0.0, 'end': 1.0, 'text': 'hello'},
            {'start': 1.0, 'end': 2.0, 'text': 'world'},
        ],
    }
    out = tmp_path / "out.txt"
    t.save_transcription(result, str(out), 'txt')
    content = out.read_text(encoding='utf-8')
    assert "[00:00:00 - 00:00:01] hello" in content
    assert "[00:00:01 - 00:00:02] world" in content


def test_save_transcription_txt_falls_back_to_text_when_no_segments(t, tmp_path):
    result = {'text': 'plain text', 'segments': []}
    out = tmp_path / "out.txt"
    t.save_transcription(result, str(out), 'txt')
    assert out.read_text(encoding='utf-8') == 'plain text'


def test_save_transcription_json(t, tmp_path):
    result = {'text': '中文', 'segments': []}
    out = tmp_path / "out.json"
    t.save_transcription(result, str(out), 'json')
    loaded = json.loads(out.read_text(encoding='utf-8'))
    assert loaded == result


def test_save_transcription_invalid_format_raises(t, tmp_path):
    with pytest.raises(ValueError, match="不支援的輸出格式"):
        t.save_transcription({}, str(tmp_path / "x"), 'unsupported')


def test_template_method_calls_after_transcribe_hook(t):
    calls = []
    t._after_transcribe = lambda: calls.append('after')
    t.transcribe_audio('any.wav', start_time=0.0)
    assert calls == ['after']


def test_template_method_propagates_exception(t):
    t._do_transcribe_chunk = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        t.transcribe_audio('any.wav', start_time=0.0)


def test_unsupported_path_raises_not_implemented(t):
    with pytest.raises(NotImplementedError, match="不支援整檔"):
        t.transcribe_full('any.wav')
