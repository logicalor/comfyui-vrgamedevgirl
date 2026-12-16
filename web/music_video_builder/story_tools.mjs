// The model chooses a query or supplies creative shot directions. IDs, timing,
// vocal text, validation and writes belong to the Builder.
import { shotLimit, shotBudgetIssue, cueBudgetIssues, createShotPlan, FPS, localCues, sceneFrames, shotId, shotRanges, shotSegment, shotStates } from "./shot_plan.mjs";
import { miniMaxH3PunctuatedCueText } from "./minimax_prompt.mjs";
import { isInstrumentalLyricText } from "./prompt_text.mjs";
import { storyPrint } from "./story_staleness.mjs";
import { approvedTimingPayloadForSegment } from "./lyric_cues.mjs";

export const storyTools = {
  get_scene_timing: "Scene timing", get_word_alignment: "Approved words",
  get_affect_timeline: "Musical affect", get_cast_and_locations: "Cast & places",
  validate_shot_plan: "Validate shots", check_lip_sync_coverage: "Lip-sync coverage",
  check_continuity: "Continuity QC", create_shot_plan: "Propose shots",
};
const clean = s => String(s || "").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
const vocal = s => !s.lyric_instrumental && !isInstrumentalLyricText(s.lyric_text) && !s.lyric_no_lip_sync && !s.no_character_present && ["singing", "speaking"].includes(s.performance_mode);
const time = n => Number(n.toFixed(6));

export function sceneWords(scene, snapshot) {
  try {
    if (scene.lyric_instrumental || isInstrumentalLyricText(scene.lyric_text)) return { words: [], instrumental: true };
    if (scene.custom_audio_path) throw Error("Custom audio uses a different timing source.");
    if (!snapshot?.snapshot_ready) throw Error(snapshot?.blocking_reason?.message || "No approved word snapshot.");
    const hash = scene.scene_plan?.source_snapshot_hash;
    if (hash && hash !== snapshot.source_snapshot_hash) throw Error("Approved timing has changed since scene planning.");
    const data = approvedTimingPayloadForSegment(snapshot.source, scene);
    if (!data) throw Error("No complete word alignment matching the scene lyrics.");
    const ids = new Set(scene.scene_plan?.source_fragments?.map(f => f.source_cue_id));
    const bad = snapshot.source.cues.some(c => (ids.size ? ids.has(c.source_cue_id)
      : c.start_us < scene.end * 1e6 && c.end_us > scene.start * 1e6) &&
      (c.text_agreement === false || c.boundary_conflict || (c.words_status && c.words_status !== "complete")));
    if (bad) throw Error("Approved cue has a text, boundary or word coverage conflict.");
    const words = data.segments.flatMap(s => s.words);
    if (words.some(w => !w.text || !(w.end > w.start))) throw Error("Incomplete word timing.");
    return { words, source: snapshot.source_snapshot_hash };
  } catch (e) { return { words: [], reason: e.message }; }
}

function baseline(scene, cues, words, context) {
  return storyPrint([scene.id, scene.start, scene.end, scene.lyric_text, scene.performance_mode, scene.lyric_no_lip_sync,
    scene.no_character_present, scene.minimax_h3_prompt, scene.story_beat, scene.shot_plan, cues, words, context]);
}

function makePlan(scene, shots, cues, refs) {
  const source = (scene.minimax_h3_prompt || "").trim();
  const plan = { id: shotId(), source, prefix: "detailed_description:", suffix: "",
    shots: shots.map(s => ({ id: shotId(), start: s.start, body: s.body.trim(), match: s.match || "",
      contextFrames: s.contextFrames || 0, selected: -1, takes: [] })) };
  const ranges = shotRanges(scene, plan);
  for (const [i, shot] of plan.shots.entries()) {
    if (!shot.body || /<\/?d>|\[shot\s+\d+\]/i.test(shot.body + shot.match)) throw Error("Expected visual directions without dialogue or shot headers.");
    if (!vocal(scene)) continue;
    for (const cue of localCues(cues, ranges[i])) {
      if (cue.crosses) throw Error("Cut splits the phrase “" + cue.text + "”. Request a different cut.");
      const people = refs.filter(r => r.person);
      const person = people.find(r => (cue.singer_id && r.id === cue.singer_id) ||
        (cue.singer_name && clean(r.name) === clean(cue.singer_name))) || (people.length === 1 ? people[0] : null);
      if (!person && people.length > 1) throw Error("Assign a performer to “" + cue.text + "” first.");
      const label = person?.token || cue.singer_name || "The performer";
      const text = miniMaxH3PunctuatedCueText(cue.text);
      const verb = scene.performance_mode === "speaking" ? "says" : "sings";
      const offset = ranges[i].offset;
      shot.body += " " + label + " " + verb + " <d>[English] " + text + "</d> in sync with <Audio 1> during " +
        time(offset + cue.start) + "s–" + time(offset + cue.end) + "s.";
    }
  }
  return plan;
}

export function auditShots(scene, plan, cues, alignment, context, validate, settings, limit = shotLimit()) {
  const errors = [], warnings = [], cuts = [];
  try {
    settings?.(scene);
  } catch (e) { errors.push(e.message); }
  const lines = cues.filter(c => c.type !== "instrumental");
  if (vocal(scene)) {
    if (scene.lyric_text && !lines.length && !scene.lyric_instrumental) errors.push("Missing vocal cue map.");
    if (lines.some(c => !c.text || (c.vocal_start ?? c.start) == null ||
      !((c.vocal_end ?? c.end) > (c.vocal_start ?? c.start)) || (c.vocal_start ?? c.start) < 0 ||
      (c.vocal_end ?? c.end) > scene.end - scene.start + 0.001)) errors.push("Incomplete or out-of-scene vocal cue.");
    if (lines.length && clean(lines.map(c => c.text).join(" ")) !== clean(scene.lyric_text)) warnings.push("Cue text differs from scene lyrics.");
    if (!alignment.words.length) warnings.push(alignment.reason || "Word timing unavailable.");
    const missed = alignment.words.filter(w => !lines.some(c => (c.vocal_start ?? c.start) <= w.start + 0.001 &&
      (c.vocal_end ?? c.end) >= w.end - 0.001));
    if (missed.length) warnings.push("Words outside mapped vocal windows: " + missed.map(w => w.text).join(", "));
  }
  if (!plan) return { errors: [...errors, "No shot breakdown."], warnings, cuts };
  try {
    const ranges = shotRanges(scene, plan);
    for (const r of ranges.slice(1)) {
      cuts.push(r.from);
      const hit = alignment.words.find(w => w.start < r.offset - 1e-6 && w.end > r.offset + 1e-6);
      if (hit && vocal(scene)) errors.push("Frame " + r.from + " splits “" + hit.text + "”.");
    }
    const states = shotStates(scene, plan, cues, context);
    for (const [i, { input, error, waiting }] of states.entries()) {
      try {
        if (error) throw error;
        const issue = shotBudgetIssue(scene, input, limit);
        if (issue) throw Error(issue);
        if (waiting) warnings.push("Shot " + (i + 1) + " needs the preceding take for masked continuation.");
        const tags = [...input.prompt.matchAll(/<d>([\s\S]*?)<\/d>/gi)].map(m => clean(m[1].replace(/^\s*\[[^\]]+\]/, "")));
        if (vocal(scene) && (tags.length !== input.cues.length || tags.some((t, n) => t !== clean(input.cues[n].text)))) {
          throw Error("Dialogue differs from the assigned words.");
        }
        if (!vocal(scene) && tags.length) warnings.push("Dialogue present without on-camera performance.");
        validate?.(shotSegment(scene, input), input.prompt);
      } catch (e) { errors.push("Shot " + (i + 1) + " · " + e.message); }
    }
  } catch (e) { errors.push(e.message); }
  return { errors: [...new Set(errors)], warnings, cuts };
}

export function createStoryTools({ getDevelopment, segments, layer, refs, shotCues, shotContext, shotReferences, shotImages,
  checkShotSettings, validateShotPrompt, getSnapshot, getAffect, guard, mini, pushHistory, render, save }) {
  const list = () => segments().slice().sort((a, b) => a.start - b.start);
  function scope(first, last) {
    guard();
    const all = list();
    if (first === 0 && last === 0) { first = 1; last = all.length; }
    if (!Number.isInteger(first) || !Number.isInteger(last) || first < 1 || first > last || last > all.length) {
      throw Error("Choose a range within the " + all.length + " timeline scenes.");
    }
    return all.slice(first - 1, last).map((scene, i) => ({ scene, number: first + i, prior: all[first + i - 2] }));
  }
  function references(scene) {
    const packs = shotReferences?.(scene);
    return (packs || shotImages?.(scene) || []).map((r, i) => {
      const person = packs ? r.category === "character" : r.kind === "subject" && ["", "character", "creature"].includes(r.reference_type || "");
      return { name: packs ? r.name : r.label, id: r.source_id || r.card_id || r.id, person,
        token: person ? "<Subject " + (i + 1) + ">" : packs ? r.label : "<Picture " + (i + 1) + ">" };
    });
  }
  const snapshot = async () => {
    try { return await getSnapshot(); }
    catch (error) { return { blocking_reason: { message: error.message } }; }
  };
  function inspect(scene, data, plan) {
    const alignment = sceneWords(scene, data);
    const cues = shotCues?.(scene) || [];
    const context = shotContext?.(scene);
    const limit = shotLimit(getDevelopment?.());
    const entry = layer().story_scene_plan?.find(e => e.scene_id === scene.id);
    return { alignment, cues, signature: baseline(scene, cues, alignment, [context, limit, entry, scene.notes, scene.director_note]),
      audit: auditShots(scene, plan, cues, alignment, context, validateShotPrompt, checkShotSettings, limit) };
  }
  async function query(tool, first, last, pending = []) {
    if (!Object.hasOwn(storyTools, tool) || tool === "create_shot_plan") throw Error("Unknown project query.");
    const rows = scope(first, last);
    const data = ["get_scene_timing", "get_cast_and_locations", "get_affect_timeline"].includes(tool) ? null : await snapshot();
    const affect = tool === "get_affect_timeline" ? await getAffect() : null;
    guard();
    const catalog = refs();
    const story = layer();
    const entries = new Map((story.story_scene_plan || []).map(e => [e.scene_id, e]));
    const result = { tool, timeline_scenes: list().length, fps: FPS, scenes: [] };
    if (tool === "get_cast_and_locations") {
      const card = c => ({ id: c.id, name: c.name, description: c.description, pack: c.refmod?.name });
      result.cast = catalog.subjects.map(card);
      result.places = catalog.locations.map(card);
    }
    for (const { scene: s, number, prior } of rows) {
      const row = { number, start: s.start, end: s.end, frames: sceneFrames(s) };
      result.scenes.push(row);
      const entry = entries.get(s.id);
      if (tool === "get_scene_timing") {
        Object.assign(row, { lyrics: s.lyric_text, performance: s.performance_mode, relative_cues: shotCues?.(s) || [] });
      } else if (tool === "get_affect_timeline") {
        const found = affect.scenes?.find(a => a.scene_id === s.id && Math.round(s.start * 1e6) === a.start_us && Math.round(s.end * 1e6) === a.end_us);
        const c = found?.context;
        if (!affect.enabled || !affect.source_fresh || !c) row.unavailable = affect.reason || "No fresh analysis for this range.";
        else Object.assign(row, { valence: c.valence_native_mean, arousal: c.arousal_native_mean,
          moods: Object.entries(c.mood_scores_weighted || {}).sort((a,b) => b[1] - a[1]).slice(0, 3) });
      } else if (tool === "get_cast_and_locations") {
        Object.assign(row, { cast_ids: catalog.subject_scene_map?.[s.id], place_id: catalog.scene_map?.[s.id], references: references(s) });
      } else if (tool === "get_word_alignment") {
        const alignment = sceneWords(s, data);
        row.absolute_words = alignment.words.map(w => [w.text, time(s.start + w.start), time(s.start + w.end)]);
        if (alignment.instrumental) row.performance = "instrumental";
        if (alignment.reason) row.unavailable = alignment.reason;
      } else {
        try {
          const proposal = pending.find(p => p.id === s.id && p.plan);
          let plan = proposal?.plan || s.shot_plan;
          row.source = proposal ? "proposed" : plan ? "saved" : "scene prompt";
          if (!plan && s.minimax_h3_prompt?.trim()) plan = createShotPlan(s, s.minimax_h3_prompt);
          const info = inspect(s, data, plan);
          Object.assign(row, info.audit, { words_checked: info.alignment.words.length, cues: info.cues.length });
          if (tool === "check_lip_sync_coverage") {
            row.performance = s.performance_mode;
            row.on_camera_vocals = vocal(s);
            row.relative_vocal_windows = info.cues.filter(c => c.type !== "instrumental")
              .map(c => [c.text, c.vocal_start ?? c.start, c.vocal_end ?? c.end]);
          }
          if (proposal && info.signature !== proposal.signature) row.errors.push("Proposal is stale.");
          if (tool === "check_continuity") {
            const gap = prior && Math.round(s.start * FPS) - Math.round(prior.end * FPS);
            if (gap) row.errors.push("Timeline gap or overlap of " + gap + " frames.");
            if (entry?.continues_previous && (!prior || catalog.scene_map?.[s.id] !== catalog.scene_map?.[prior.id])) row.warnings.push("Continued scene changes location or lacks a predecessor.");
            Object.assign(row, { spot: entry?.spot, cast: catalog.subject_scene_map?.[s.id], place: catalog.scene_map?.[s.id],
              continuation: entry?.continues_previous, transition: entry?.continuation_direction,
              action: entry?.story_slice || s.story_beat, matches: plan?.shots.map(t => t.match).filter(Boolean) });
          }
        } catch (error) { row.errors = [error.message]; }
      }
    }
    return result;
  }
  async function propose({ scene, number, prior }, data, request, direction, previous, pending) {
    guard();
    if (!mini()) throw Error("Shot planning needs MiniMax H3.");
    const { cues, alignment, signature } = inspect(scene, data, null);
    const refs = references(scene);
    const entry = layer().story_scene_plan?.find(e => e.scene_id === scene.id);
    const limit = shotLimit(getDevelopment?.());
    const issues = cueBudgetIssues(scene.scene_plan?.source_fragments, limit);
    if (issues.length) throw Error(issues.join(" "));
    const input = { number, max_generation_frames: limit, start: scene.start, end: scene.end, frames: sceneFrames(scene), performance: scene.performance_mode,
      on_camera_vocals: vocal(scene), cues, alignment, references: refs, beat: scene.story_beat,
      action: entry?.story_slice, location: entry?.spot, prompt: scene.minimax_h3_prompt, notes: scene.notes || scene.director_note,
      current_shots: (pending?.plan || scene.shot_plan)?.shots.map(({ start, body, match, contextFrames }) => ({ start, body, match, contextFrames })),
      previous_errors: pending?.errors };
    input.protected_srt_intervals = scene.scene_plan?.source_fragments?.map(f =>
      [time(f.start_us / 1e6 - scene.start), time(f.end_us / 1e6 - scene.start)]);
    const result = await request({ mode: "shots", scene: input, previous: previous || prior?.story_beat, direction });
    guard();
    const plan = makePlan(scene, result.shots, cues, refs);
    const checked = inspect(scene, data, plan);
    if (signature !== checked.signature) throw Error("Scene changed during planning.");
    return { id: scene.id, number, start: scene.start, end: scene.end, signature, plan, ...checked.audit,
      existing: scene.shot_plan?.shots.length || 0, takes: scene.shot_plan?.shots.reduce((n, s) => n + s.takes.length, 0) || 0 };
  }
  async function apply(selected, development) {
    if (!mini() || !selected.length || new Set(selected.map(p => p.id)).size !== selected.length) throw Error("Select MiniMax shot plans to apply.");
    const data = await snapshot();
    guard();
    const all = list();
    if (all.some(s => s.video_status === "running")) throw Error("Wait for the current render to finish.");
    const changes = selected.map(p => {
      const scene = all[p.number - 1];
      if (!scene || scene.id !== p.id || !p.plan || p.errors.length) throw Error("Review scene " + p.number + " again.");
      const check = inspect(scene, data, p.plan);
      if (check.signature !== p.signature || check.audit.errors.length || scene.video_status === "running") {
        throw Error("Scene " + p.number + " changed or is busy. Recheck before applying.");
      }
      return { scene, before: scene.shot_plan, plan: structuredClone(p.plan) };
    });
    pushHistory();
    for (const { scene, plan } of changes) scene.shot_plan = plan;
    try { await save(development); }
    catch (error) {
      for (const { scene, before, plan } of changes) if (scene.shot_plan === plan) scene.shot_plan = before;
      throw error;
    }
    render();
  }
  return { query, scope, snapshot, propose, apply, count: () => list().length };
}
