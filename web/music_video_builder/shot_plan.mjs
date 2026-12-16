// Cut frames are offsets from the scene's rounded timeline boundary. Keep the
// two outside audio boundaries exact, including a partial frame at song end.
export const FPS = 24;
export const SHOT_CONTEXT_FRAMES = [39, 90, 141, 192];
// Mirror minimax/latent_manager.py. Shots request no additional handles.
// Reserve the entire masked window even if a previous take has tail padding.
export const H3_MAX_FRAMES = 362;
export function shotLimit(development) {
  const n = development?.shotMaxFrames;
  return Number.isInteger(n) && n >= 5 && n <= H3_MAX_FRAMES && (n - 5) % 17 === 0 ? n : H3_MAX_FRAMES;
}
export function generationFrames(seconds, context = 0) {
  const frames = Math.ceil(seconds * FPS - 1e-8) + context;
  return Math.max(5, 5 + 17 * Math.ceil((frames - 5) / 17));
}
export function cueBudgetIssues(cues, limit) {
  return (cues || []).flatMap(c => {
    const needed = generationFrames((c.end_us - c.start_us) / 1e6);
    return needed > limit ? ["Protected cue “" + (c.text || c.source_cue_id) + "” needs " + needed +
      " frames. " + (needed > H3_MAX_FRAMES ? "Review its timing in Timing Stems." : "Increase the shot limit or review its timing.")] : [];
  });
}
export function shotBudgetIssue(scene, input, limit) {
  const cut = scene.scene_plan?.source_fragments?.find(f => [input.start, input.end].some(t =>
    t > scene.start && t < scene.end && f.start_us < Math.round(t * 1e6) && f.end_us > Math.round(t * 1e6)));
  if (cut) return "Cut splits approved SRT cue " + cut.source_cue_id + ". Move it outside the cue.";
  const needed = generationFrames(input.end - input.start, input.contextFrames);
  if (needed > limit) return "Requires " + needed + " H3 frames including " + (input.contextFrames || 0) +
    " context frames and padding. Limit " + limit + ". Shorten the shot" + (input.contextFrames ? " or reduce context." : ".");
  return "";
}
const frame = seconds => Math.round(Number(seconds) * FPS);
export const sceneFrames = scene => frame(scene.end) - frame(scene.start);
export const shotId = () => crypto.getRandomValues(new Uint32Array(4)).join("-");
function stamp(seconds) {
  const ms = Math.round(seconds * 1000);
  return String(Math.floor(ms / 60000)).padStart(2, "0") + ":" + ((ms % 60000) / 1000).toFixed(3).padStart(6, "0");
}

export function createShotPlan(scene, source) {
  const text = source.trim();
  const header = text.indexOf("detailed_description:");
  const matches = [...text.matchAll(/^\s*\[Shot\s+(\d+)\]\s*/gim)].filter(m => m.index >= header);
  const first = matches[0]?.index ?? (header < 0 ? 0 : header + "detailed_description:".length);
  const footer = text.slice(first).search(/^\s*(overall_soundscape|non_diegetic_music):/im);
  const end = footer < 0 ? text.length : first + footer;
  const shots = (matches.length ? matches : [{ index: first, 0: "", 1: "1" }]).map((m, i) => {
    if (Number(m[1]) !== i + 1) throw Error("Number the shot blocks consecutively, starting at 1.");
    let body = text.slice(m.index + m[0].length, matches[i + 1]?.index ?? end).trim();
    let start = 0;
    if (i) {
      const time = body.match(/^At\s+(\d+):(\d\d(?:\.\d+)?),\s*/i);
      if (!time) throw Error("Shot " + (i + 1) + " needs a cut time such as At 00:02.000,");
      start = frame(Number(scene.start) + Number(time[1]) * 60 + Number(time[2])) - frame(scene.start);
      body = body.slice(time[0].length).replace(/^the camera cuts\.\s*/i, "")
        .replace(/^continuing directly from the previous shot['’]s final moment,\s*/i, "");
    }
    return { id: shotId(), start, body, match: "", takes: [], selected: -1 };
  });
  const prefix = text.slice(0, first).trim();
  const plan = { id: shotId(), source: text, prefix: header < 0 ? "detailed_description:\n" + prefix : prefix,
    suffix: text.slice(end).trim(), shots };
  shotRanges(scene, plan);
  return plan;
}

export function shotRanges(scene, plan) {
  const total = sceneFrames(scene);
  if (!Number.isFinite(total) || !plan?.shots?.length || plan.shots[0].start !== 0) throw Error("Invalid shot plan.");
  const at = f => f === 0 ? Number(scene.start) : f === total ? Number(scene.end) : (frame(scene.start) + f) / FPS;
  return plan.shots.map((shot, i) => {
    const from = shot.start;
    const to = plan.shots[i + 1]?.start ?? total;
    if (!Number.isInteger(from) || !Number.isInteger(to) || to - from < 2) {
      throw Error("Shot " + (i + 1) + " needs at least two frames. Check cut order and scene length.");
    }
    return { from, to, start: at(from), end: at(to), offset: at(from) - Number(scene.start) };
  });
}

export function localCues(cues, range) {
  const duration = range.end - range.start;
  const local = t => Math.max(0, Math.min(duration, t - range.offset));
  return cues.filter(c => c.type !== "instrumental" && (c.vocal_start ?? c.start) != null &&
    (c.vocal_start ?? c.start) < range.offset + duration - 1e-6 && (c.vocal_end ?? c.end) > range.offset + 1e-6)
    .map(c => {
      const start = c.vocal_start ?? c.start, end = c.vocal_end ?? c.end;
      return { ...c, start: local(start), end: local(end), vocal_start: local(start), vocal_end: local(end),
        crosses: start < range.offset - 0.00001 || end > range.offset + duration + 0.00001 };
    });
}

// Retain the director's text in scene time. Only the submitted prompt uses
// shot-local time, so nudging a cut repeatedly cannot accumulate rounding.
export function shotInput(scene, plan, i, cues) {
  const range = shotRanges(scene, plan)[i];
  const shot = plan.shots[i];
  const local = localCues(cues, range);
  if (local.some(c => c.crosses)) throw Error("Cut crosses a vocal phrase. Move it outside the phrase before rendering.");
  if (!shot.body.trim()) throw Error("Enter direction for shot " + (i + 1) + ".");
  if (cues.some(c => c.type !== "instrumental" && (c.vocal_start ?? c.start) != null) &&
      (shot.body.match(/<d>/gi) || []).length !== local.length && !scene.lyric_no_lip_sync && !scene.no_character_present &&
      ["speaking", "singing"].includes(scene.performance_mode)) {
    throw Error("Check the dialogue tags against the timed lines in this shot.");
  }
  const body = shot.body.replace(/\b(\d+):(\d{2}\.\d{3})\b/g, (_, m, s) => {
    const t = Number(m) * 60 + Number(s) - range.offset;
    if (t < -0.001 || t > range.end - range.start) throw Error("A timecode falls outside shot " + (i + 1) + ".");
    return stamp(Math.max(0, t));
  }).replace(/(<d>(?:(?!<\/d>)[\s\S])*<\/d>\s+in sync with <Audio 1>) during ([\d.]+)s\s*[–-]\s*[\d.]+s/gi,
    (all, line, start, position, source) => {
      const n = (source.slice(0, position).match(/<d>/gi) || []).length;
      const t = local[n]?.start ?? Number(start) - range.offset;
      if (!Number.isFinite(t) || t < 0 || t >= range.end - range.start) throw Error("Check the vocal timing in shot " + (i + 1) + ".");
      return line + " at " + stamp(t);
    });
  const match = shot.match.trim().replace(/([^.!?…])$/, "$1.");
  const prompt = [plan.prefix.trim(), "[Shot 1] " + body.trim(), match, plan.suffix.trim()].filter(Boolean).join("\n\n");
  if ((prompt.match(/\[Shot\s+\d+\]/gi) || []).length !== 1) throw Error("Use one shot per direction field.");
  const seed = shot.seed == null || shot.seed === "" ? null : Number(shot.seed);
  if (seed !== null && (!Number.isSafeInteger(seed) || seed < 0)) throw Error("Use a non-negative integer seed.");
  const input = { ...range, prompt, cues: local, seed };
  if (shot.filterReferences) input.filterReferences = true;
  if (shot.contextFrames) {
    if (!i || !SHOT_CONTEXT_FRAMES.includes(shot.contextFrames)) throw Error("Invalid masked shot transition.");
    input.contextFrames = shot.contextFrames;
    input.previousPath = currentTake(plan.shots[i - 1])?.path || "";
  }
  return input;
}

export function currentTake(shot) {
  return shot.takes[shot.selected] || null;
}

export function takeMatches(take, input, context) {
  return Boolean(take?.path && take.start === input.start && take.end === input.end &&
    Boolean(take.filterReferences) === Boolean(input.filterReferences) &&
    (take.contextFrames || 0) === (input.contextFrames || 0) &&
    (!input.contextFrames || (input.previousPath && input.previousPath === take.previousPath)) &&
    (take.seed ?? null) === input.seed && take.prompt === input.prompt && take.context === context && JSON.stringify(take.cues) === JSON.stringify(input.cues));
}

// A change propagates through continued shots only, up to the next independent cut.
// Takes saved before latent support used the plan's shared video folder.
export function shotStates(scene, plan, cues, context) {
  const states = [];
  for (const [i, shot] of plan.shots.entries()) {
    const take = currentTake(shot);
    try {
      const input = shotInput(scene, plan, i, cues);
      const prior = states[i - 1];
      const waiting = Boolean(input.contextFrames && !prior.ready);
      if (input.contextFrames && prior.input) {
        // H3 can round up to the next 17-frame boundary. A continued source
        // can also have a protected head. Use the measured length when known.
        const bound = prior.input.to - prior.input.from + (prior.input.contextFrames || 0) + 17;
        const available = (prior.ready && prior.take?.latentFrames) || bound;
        if (input.contextFrames > available) {
          throw Error("Shot " + i + " is too short for " + input.contextFrames +
            " frames of context. " + (available >= 39 ? "Choose a smaller context." : "Lengthen it or use an independent cut."));
        }
      }
      const matches = takeMatches(take, input, context);
      const needsLatent = Boolean(matches && plan.shots[i + 1]?.contextFrames && !take.latentReady &&
        !/[/\\]takes[/\\]\d+(?:-\d+){3}[/\\]rendered_scene_videos[/\\]/.test(take.path));
      states.push({ take, input, waiting, needsLatent, ready: matches && !waiting && !needsLatent });
    } catch (error) {
      states.push({ take, error, ready: false });
    }
  }
  return states;
}

export function shotSegment(scene, input) {
  return { ...scene, start: input.start, end: input.end, scene_plan: null, shot_plan: undefined,
    lyric_cue_map: input.cues, lyric_text: input.cues.map(c => c.text).join(" "),
    lyric_performance_mode: input.cues.length ? "cue_map" : "together", lyric_shot_word_timing_enabled: false,
    shotFilterReferences: Boolean(input.filterReferences),
    minimax_h3_prompt: input.prompt, minimax_h3_pass2_prompt: input.prompt };
}

export function stitchShots(inputs, paths, folder, audioPath, audioStart) {
  return { scene_paths: paths, project_folder: folder, audio_path: audioPath, audio_start: audioStart,
    audio_duration: inputs.at(-1).end - inputs[0].start, timeline_fps: FPS, output_prefix: "shot_assembly",
    scene_timing_items: inputs.map(({ from, to }) => ({ start: from / FPS, end: to / FPS })) };
}
