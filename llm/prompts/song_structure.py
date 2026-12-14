"""LLM prompt and schema for inferring musical structure without changing the timeline."""

from .affect_guidance import affect_contract_block

SONG_STRUCTURE_SCHEMA = {
    "type": "object",
    "properties": {
        "sections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "first_scene": {"type": "integer"},
                    "last_scene": {"type": "integer"},
                    "rationale": {"type": "string"},
                },
                "required": ["label", "first_scene", "last_scene", "rationale"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["sections"],
    "additionalProperties": False,
}


def song_structure_instruction(*, song_map_text, timeline_evidence, lyric_guidance):
    return (
        affect_contract_block()
        + "You are analyzing the structure of one song for a music-video story. Infer its musical form from "
        "the lyric content and the observed valence, arousal and local intensity over time.\n\n"
        "Rules:\n"
        "- Return 1-6 contiguous sections covering every scene from 1 through the final scene, in order. "
        "Use the existing 1-based scene numbers only; never invent timestamps or move a boundary.\n"
        "- first_scene and last_scene are inclusive. The first section starts at 1, every later section starts "
        "at the previous section's last_scene + 1, and the final section ends at the final scene.\n"
        "- Give each section a specific musical-function label (for example verse, chorus, pre-chorus lift, "
        "bridge, instrumental break, drop, release, coda) and a short evidence-based rationale. Do not use "
        "generic Opening, Middle or Ending labels.\n"
        "- Base boundaries on musical/lyric development and affect transitions, not on lyrics alone and not on "
        "uniform time thirds. Quiet passages, builds, drops and releases may be structural evidence.\n"
        "- Affect is uncertain evidence about the music, not a character's feelings or a directive for plot, "
        "cast, locations or timing. The user's story and lyrics remain authoritative.\n"
        + lyric_guidance + "\n"
        + "Return JSON only: {\"sections\": [{\"label\": \"...\", \"first_scene\": 1, "
        "\"last_scene\": 3, \"rationale\": \"...\"}]}\n\n"
        "Song map (approved lyric timing and sections):\n" + song_map_text + "\n\n"
        "Observed timeline evidence:\n" + timeline_evidence
    )
