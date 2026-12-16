"""Episode 8.1: additive planner cue-map provenance does not change consumer output."""

import ast
import copy
import importlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
TESTS = ROOT / "tests"
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

shot_prompt = importlib.import_module(f"{ROOT.name}.minimax.shot_prompt")
prompt_assembly = importlib.import_module(f"{ROOT.name}.minimax.prompt_assembly")
from test_storyboard_scene_card_context import load_prompt_functions  # noqa: E402


def _load_cue_map_notes():
    source = (ROOT / "llm/video_prompt_generation.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    node = next(item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == "_builder_t2v_cue_map_notes")
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "video_prompt_cue_notes", "exec"), namespace)
    return namespace["_builder_t2v_cue_map_notes"]


BASE_CUES = [
    {
        "type": "vocal", "text": "first line", "action_note": "",
        "singer_id": "", "singer_name": "",
        "start": 0.0, "end": 2.0, "vocal_start": 0.1, "vocal_end": 1.9,
    },
    {
        "type": "vocal", "text": "second line", "action_note": "",
        "singer_id": "", "singer_name": "",
        "start": 2.5, "end": 5.0, "vocal_start": 2.6, "vocal_end": 4.9,
    },
]

ADDITIVE_CUES = [
    {
        **BASE_CUES[0],
        "start_us": 0, "end_us": 2_000_000, "vocal_start_us": 100_000, "vocal_end_us": 1_900_000,
        "source_cue_id": "c0001", "source_fragment_id": "f_c0001_whole",
        "source_word_ids": ["c0001:w0001", "c0001:w0002"],
        "words": [
            {"source_word_id": "c0001:w0001", "text": "first", "start": 0.1, "end": 0.9, "start_us": 100_000, "end_us": 900_000},
            {"source_word_id": "c0001:w0002", "text": "line", "start": 1.0, "end": 1.9, "start_us": 1_000_000, "end_us": 1_900_000},
        ],
    },
    {
        **BASE_CUES[1],
        "start_us": 2_500_000, "end_us": 5_000_000, "vocal_start_us": 2_600_000, "vocal_end_us": 4_900_000,
        "source_cue_id": "c0002", "source_fragment_id": "f_c0002_whole",
        "source_word_ids": ["c0002:w0001", "c0002:w0002"],
        "words": [
            {"source_word_id": "c0002:w0001", "text": "second", "start": 2.6, "end": 3.4, "start_us": 2_600_000, "end_us": 3_400_000},
            {"source_word_id": "c0002:w0002", "text": "line", "start": 3.5, "end": 4.9, "start_us": 3_500_000, "end_us": 4_900_000},
        ],
    },
]


def scene_with(cues):
    return {
        "id": "seg_p_consumer_001",
        "start": 0.0,
        "end": 5.0,
        "label": "Open",
        "notes": "",
        "lyric_text": "first line\nsecond line",
        "lyric_performance_mode": "cue_map",
        "lyric_shot_word_timing_enabled": False,
        "lyric_cue_map": copy.deepcopy(cues),
        "source": "scene_plan",
        "scene_plan": {
            "schema_version": 1,
            "plan_id": "plan_consumer",
            "plan_revision": 1,
            "plan_hash": "p" * 64,
            "source_snapshot_hash": "s" * 64,
            "source_fragments": [],
            "duration_notices": [],
            "beat_alignment": {},
        },
    }


class ConsumerContractTests(unittest.TestCase):
    def setUp(self):
        self.legacy = scene_with(BASE_CUES)
        self.additive = scene_with(ADDITIVE_CUES)
        self.session = {"video_type": "singing", "builder_storyboard_defaults": {}}

    def test_timed_cue_rows_are_unchanged_by_additive_provenance(self):
        self.assertEqual(shot_prompt.timed_cue_rows(self.additive), shot_prompt.timed_cue_rows(self.legacy))
        self.assertEqual(shot_prompt.timed_cue_rows(self.additive)[0]["singer_id"], "")
        self.assertEqual(shot_prompt.timed_cue_rows(self.additive)[0]["singer_name"], "")

    def test_scene_cut_plan_is_unchanged_by_additive_provenance(self):
        self.assertEqual(
            prompt_assembly.scene_cut_plan(self.additive, self.session),
            prompt_assembly.scene_cut_plan(self.legacy, self.session),
        )

    def test_storyboard_timed_lyric_contract_is_unchanged(self):
        namespace = load_prompt_functions()
        contract = namespace["_storyboard_timed_lyric_contract"]
        self.assertEqual(contract(self.additive), contract(self.legacy))
        self.assertEqual(self.additive["scene_plan"]["plan_id"], "plan_consumer")
        self.assertNotIn("intent", self.additive["scene_plan"])
        self.assertNotIn("rationale", self.additive["scene_plan"])

    def test_spoken_cues_identify_a_speaker(self):
        notes = _load_cue_map_notes()("", BASE_CUES, performance_mode="speaking")
        self.assertIn("AUTHORITATIVE SPEAKER CUE MAP", notes)
        self.assertIn("only speaker", notes)
        self.assertNotIn("singer", notes)

    def test_video_prompt_cue_text_is_unchanged(self):
        notes = _load_cue_map_notes()
        for omit_lyrics in (False, True):
            self.assertEqual(
                notes("", self.additive["lyric_cue_map"], omit_lyrics=omit_lyrics),
                notes("", self.legacy["lyric_cue_map"], omit_lyrics=omit_lyrics),
            )

    def test_intentional_instrumental_scene_produces_no_singing_rows(self):
        scene = scene_with([])
        scene["lyric_text"] = "[instrumental]"
        scene["lyric_no_lip_sync"] = True
        scene["lyric_instrumental"] = True
        scene["lyric_singers"] = []
        self.assertEqual(shot_prompt.timed_cue_rows(scene), [])
        namespace = load_prompt_functions()
        self.assertEqual(namespace["_storyboard_timed_lyric_contract"](scene), "")
        notes = _load_cue_map_notes()
        self.assertEqual(notes("base notes", scene["lyric_cue_map"]), "base notes")

    def test_additive_consumers_do_not_mutate_the_scene(self):
        before = copy.deepcopy(self.additive)
        shot_prompt.timed_cue_rows(self.additive)
        prompt_assembly.scene_cut_plan(self.additive, self.session)
        self.assertEqual(self.additive, before)


if __name__ == "__main__":
    unittest.main()
