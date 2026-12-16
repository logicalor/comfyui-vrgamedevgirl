// A conservative text review, not a semantic or timing validator. Never edits scene content.
const WIDE = /\b(?:wide(?:[- ]angle)?(?:[- ](?:master|shot|view|framing))?|long shot|full[- ]body|distant shot|establishing shot)\b/i;
const NEGATED_WIDE = /\b(?:no|never|avoid|without|not|don't|do not|not a)\s+(?:any\s+|a\s+|the\s+)?(?:wide|long shot|full[- ]body|distant|establishing)/i;
const VOCAL = /\b(?:sing(?:s|ing)?|sang|sung|lip[- ]sync(?:s|ing)?|vocaliz(?:e|es|ing)|perform(?:s|ing)? the (?:lyric|vocal))\b/i;

export function reviewVocalFraming(scene, instruction, plan = {}) {
  // Free-form project instructions may mean something else: only identify the specific recognizable rule.
  const rule = String(instruction || "");
  if (!/\b(?:close[- ]?up|close framing|medium close)\b/i.test(rule) ||
      !/\b(?:wide|long shot)\b/i.test(rule) || !/\b(?:sing(?:s|ing)?|lip[- ]sync(?:s|ing)?)\b/i.test(rule)) return [];
  const mode = String(scene.performance_mode || plan.performance_mode || "").toLowerCase();
  const noVocal = scene.lyric_no_lip_sync || scene.lyric_instrumental || ["instrumental", "no_lip_sync", "story"].includes(mode);
  const likelyVocal = !noVocal && (mode === "singing" || mode === "speaking" || VOCAL.test(`${plan.story_slice || ""} ${plan.interaction || ""}`));
  const fields = [
    ["Shot type", scene.shot_type], ["Scene override", scene.scene_override], ["Director note", scene.timeline_note],
    ["Video note", scene.i2v_notes], ["Planning note", scene.notes], ["Scene plan", plan.story_slice],
    ["Scene direction", plan.user_note], ["Story beat", scene.story_beat],
    ["MiniMax prompt", scene.minimax_h3_prompt], ["Video prompt", scene.i2v_prompt],
  ];
  const findings = [];
  for (const [source, value] of fields) {
    const text = String(value || "");
    // Shot labels and sentence boundaries keep an instrumental wide shot separate from a vocal close-up.
    const passages = text.split(/(?=\[Shot\s+\d+\])|(?<=[.!?])\s+|\n+/i);
    for (const passage of passages) {
      const trimmed = passage.trim();
      if (!trimmed || !WIDE.test(trimmed) || NEGATED_WIDE.test(trimmed)) continue;
      if (!likelyVocal && !VOCAL.test(trimmed)) continue;
      findings.push({ source, excerpt: trimmed.slice(0, 300), explicitVocal: VOCAL.test(trimmed) });
    }
  }
  return findings;
}
