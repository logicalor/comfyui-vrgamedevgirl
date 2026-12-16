"""Exact cue extraction, padding, identity and decision regression tests."""
import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'builder' / 'audio_affect_providers' / 'runner'))
sys.path.insert(0, str(ROOT.parent))
runner = importlib.import_module('vrgdg_audio_affect_runner.smad')
vm = importlib.import_module(f'{ROOT.name}.builder.audio_affect_speech')
smad = importlib.import_module(f'{ROOT.name}.builder.audio_affect_providers.smad')


def test_runner_extracts_exact_range_then_right_pads_silence():
    samples = np.arange(16000 * 8, dtype=np.float32)
    captured = []
    def fake(windows, audio, model, temperature):
        captured.append(audio.copy())
        return ([{'probabilities': {'speech_noise': 0.8, 'speech_music': 0.1,
                                   'singing_music': 0.05, 'none': 0.05}}], [])
    with patch.object(runner, 'collect_predictions', fake):
        result, issues = runner.collect_padded_cues([{'start_us': 2_000_000, 'end_us': 3_000_000}], samples, None, 1)
    np.testing.assert_array_equal(captured[0][:16000], samples[32000:48000])
    assert len(captured[0]) == 64000
    assert np.count_nonzero(captured[0][16000:]) == 0
    assert result[0]['start_us'] == 2_000_000 and not issues


def test_only_matching_padded_prediction_classifies_short_cue():
    probabilities = {'speech_noise': 0.8, 'speech_music': 0.1, 'singing_music': 0.05, 'none': 0.05}
    voice = {'valid': True, 'mode': 'spoken', 'probability': 0.8, 'probabilities': probabilities}
    record = {'voice_windows': [], 'padded_cues': [{'start_us': 2_000_000, 'end_us': 3_000_000,
                                                     'padding_us': 3_000_000, 'voice': voice}]}
    result = vm.measure_range(record, 2_000_000, 3_000_000)
    assert result['mode'] == 'spoken' and result['performance_hint'] == 'speaking'
    assert result['method'] == 'cue_silence_padding' and result['padding_us'] == 3_000_000
    assert 'padded with silence' in result['reason']
    assert vm.measure_range(record, 2_000_001, 3_000_000)['status'] == 'short_section'
    assert vm.measure_range({'voice_windows': []}, 2_000_000, 3_000_000)['status'] == 'short_section'


def test_cue_ranges_contribute_to_cache_identity():
    a = vm.vocal_mode_analysis_id('a' * 64, {}, cue_digest='a')
    b = vm.vocal_mode_analysis_id('a' * 64, {}, cue_digest='b')
    assert a != b
    assert a != vm.vocal_mode_analysis_id('a' * 64, {})


def test_invalid_padded_prediction_is_not_converted_to_valid():
    planned = {'index': 0, 'start_us': 1, 'end_us': 2, 'support_start_us': 1, 'support_end_us': 2, 'pad_us': 0}
    assert not smad.voice_windows_from_predictions([None], [planned])[0]['voice']['valid']
