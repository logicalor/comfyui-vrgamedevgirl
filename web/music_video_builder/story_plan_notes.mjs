// Generated notes are applied only to the explicitly replanned scenes, and never
// over an edit made while the model was running.
const NOTE_FIELDS = ["timeline_note", "i2v_notes", "notes"];

export function snapshotSceneNotes(segments, ids) {
  const wanted = new Set(ids);
  return Object.fromEntries(segments.filter((scene) => wanted.has(scene.id)).map((scene) => [
    scene.id, Object.fromEntries(NOTE_FIELDS.map((key) => [key, String(scene[key] || "")])),
  ]));
}

export function applyGeneratedSceneNotes(segments, updates, snapshot) {
  const changed = [], skipped = [];
  for (const scene of segments) {
    const next = updates?.[scene.id], before = snapshot?.[scene.id];
    if (!next || !before) continue;
    if (NOTE_FIELDS.some((key) => String(scene[key] || "") !== before[key]) ||
        NOTE_FIELDS.some((key) => typeof next[key] !== "string" || !next[key].trim())) {
      skipped.push(scene.id);
      continue;
    }
    for (const key of NOTE_FIELDS) scene[key] = next[key];
    changed.push(scene.id);
  }
  return { changed, skipped };
}
