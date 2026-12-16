# Lip-sync close-up

Use **Lip-sync close-up** beside the MiniMax prompt controls to generate a performance take from an existing scene. A preview shows the replacement text before you apply it. Applying it edits the prompt only. It leaves the project's camera defaults, cue map and selected video intact. Save the prompt before rendering. If you have a separate Pass 2 prompt, check it for conflicting instructions too.

The control uses MiniMax H3 Reference to Video with Input Audio, one character image and an optional location image. Select speaking or singing, enable lyric text and assign timed lines to the same performer. Video references, RefMods and automatic continuity prompt generation are outside this preset. The template currently marks the words as English.

The prompt holds one eye-level close-up with one speaker label. It gives each phrase a start time and lets the recording guide its ending. For an intact planner line whose text and scene-relative boundaries still match the saved source fragment, the Builder uses the line interval when planning the performance. Other rows retain the narrower word times when available. This protects against treating an entire shot as a vocal interval. Original timing data remains available for editing.

Preview with **Seed Hunt** before spending time on refinement. Check for lip movement on every phrase, natural pauses, a visible face and a consistent identity. Compare the draft and final take with audio. A change in mouth shape alone cannot verify phoneme sync. To keep a complex camera sequence, use the close-up as a separate take and cut it into the matching vocal shots at the same frame offsets.
