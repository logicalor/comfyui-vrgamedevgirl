"""Shared Affect Evidence Interpretation Contract for Story Mode LLM prompts.

This is a prompt-side reasoning contract, not a new provider or an automation layer. It teaches the model
how to interpret affect evidence before making structural or tonal suggestions. Versioned so prompt tests
and future evaluation can identify the reasoning contract in use.
"""

AFFECT_INTERPRETATION_VERSION = "affect-interpretation-v1"

AFFECT_INTERPRETATION_CONTRACT = """
AFFECT EVIDENCE INTERPRETATION CONTRACT (affect-interpretation-v1)

Purpose: use musical affect as uncertain evidence for tone, pacing and optional performance/mood ideas.
Do not convert numbers into plot, cast, locations, lyric timing, camera direction or accepted user direction.

EVIDENCE SEMANTICS
- Valence is a modeled unpleasant-to-pleasant dimension, not happiness or a character's emotion. Arousal is
  modeled activation, not narrative importance, quality, or a guarantee of excitement. Local intensity is a
  separate RMS/onset-based measure; it need not agree with modeled arousal. Vocal activity is not the singer's
  emotional state. Mood scores are model activations, not calibrated story-mood assignments.
- Native VA values use a 1-9 model scale. Normalized intensity is relative to the current track, not an
  absolute scale that should be compared literally across songs. Never equate coverage with accuracy.
- Model windows are coarse context (usually 30-45 s). Local intensity is finer (about 1 s). Use real support
  only: padding and invalid frames have no emotion. Do not assign a precise emotion to an individual word.
- Out-of-range values are abstentions, not values to clamp. Missing evidence stays missing; never substitute
  a neutral score. Provider disagreement reduces confidence and must not be hidden or averaged away.

REASONING PROCEDURE
1. Check coverage, validity and whether the evidence is fresh. If it is weak or missing, say so and do not
   invent an interpretation.
2. Prefer changes over time: means/ranges, rising/falling/mixed trends, transitions and section shape. An
   isolated score is weaker evidence than a transition or a repeated pattern.
3. Compare the observed transition with the lyric and neighboring sections. Lyrics and the user's direction
   outrank affect. The relationship may support the lyric or deliberately contrast it; do not force agreement.
4. Form at most two creative options only when evidence supports them. Name the observation behind each
   option, then its coverage/uncertainty. An option is a possibility for tone or performance, not an emotional
   diagnosis or an accepted mood.

INTERPRETATION EXAMPLES
- Mid valence + high arousal + rising intensity can support driving, determined or tense energy. It does not
  mean the story should become happier.
- Low valence + low arousal + stable intensity can support reflective restraint or intimacy. It does not prove
  sadness, emptiness or a tragic turn.
- A hopeful lyric with falling valence and high activity may support fragile hope, urgency or deliberate irony.
  Choose only if the story permits it; never claim that the singer or character feels that way.
- A sad lyric with high activity may call for explosive grief, cold restraint or deliberate contrast. The lyric
  and the user's direction decide which reading is appropriate.

OUTPUT PATTERN
For each structural section or creative suggestion use: OBSERVATION (what changed and when) → INTERPRETATION
(what tonal/performance possibility it suggests) → EVIDENCE LIMIT (coverage, disagreement or abstention) →
OPTION (one or two non-binding choices). Keep accepted story direction and approved lyric timings unchanged.
""".strip()


def affect_contract_block() -> str:
    """Return the shared contract in a prompt-safe block for affect-aware instructions."""
    return AFFECT_INTERPRETATION_CONTRACT + "\n\n"
