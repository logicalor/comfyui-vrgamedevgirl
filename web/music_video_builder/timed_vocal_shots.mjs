// Timings are scene-relative seconds. A cue crossing a cut continues; its words are not restarted.
export function timedVocalShot(description, cues, shotStart, shotEnd, performerForCue, mode, formatCue = value => value) {
  const vocal = /\b(?:sings?|singing|sang|sung|speaking|speaks?|says?|saying|lip[ -]?sync\w*|lyrics?|vocals?|dialogue)\b/i;
  // Protect quoted words and decimal points while splitting the shot into sentences.
  const text = String(description || "").replace(/<d>[\s\S]*?<\/d>/gi, "[vocal cue]")
    .replace(/(\d)\.(?=\d)/g, "$1VRGDGDECIMAL");
  const sentences = (text.match(/[^.!?…]+[.!?…]+|[^.!?…]+$/g) || []).map(sentence => sentence.replace(/VRGDGDECIMAL/g, ".").trim());
  const direction = [];
  let inlineCue;
  const articulation = "The speaker's lips and jaw clearly articulate each syllable with the recorded voice.";
  for (const cue of cues) {
    if (cue.type === "instrumental") continue;
    const start = Number(cue.vocal_start ?? cue.start);
    const end = Number(cue.vocal_end ?? cue.end);
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start || start >= shotEnd || end <= shotStart) continue;
    const actor = performerForCue(cue);
    const startHere = start >= shotStart;
    const from = Math.max(start, shotStart);
    const to = Math.min(end, shotEnd);
    const time = `${Number(from.toFixed(3))}s–${Number(to.toFixed(3))}s`;
    const verb = mode === "speaking" ? "says" : "sings";
    const continuation = mode === "speaking" ? "continues speaking" : "continues singing";
    const words = formatCue(String(cue.text || "").trim());
    if (startHere && words) {
      const crossesCut = end > shotEnd;
      if (!crossesCut && mode === "speaking") inlineCue = { start, words };
      direction.push(crossesCut
        ? `${actor} begins to ${mode === "speaking" ? "say" : "sing"} <d>[English] ${words}</d> in sync with <Audio 1> during ${time}; the cue continues across the cut, without finishing early.`
        : `${actor} ${verb} <d>[English] ${words}</d> in sync with <Audio 1> during ${time}.`);
    } else {
      direction.push(`${actor} ${continuation} the same cue in sync with <Audio 1> during ${time}, without restarting it.`);
    }
  }
  // Only neutralize held mouth poses when a single speaker is unambiguous.
  // A listener in a group shot may intentionally keep their lips together.
  const roles = new Set(cues.filter(cue => cue.type !== "instrumental").map(performerForCue));
  const [solo] = roles;
  const soloShot = mode === "speaking" && roles.size === 1 && /^<Subject \d+>$/.test(solo)
    && (text.match(/<Subject \d+>/g) || []).every(label => label === solo);
  // For one unambiguous utterance, replace only its vocal clause. Stripping
  // the whole sentence also strips the gestures that lead into and out of it.
  const inline = soloShot && inlineCue && direction.length === 1
    && text.split("[vocal cue]").length === 2 && text.includes(solo);
  let restored = false;
  const visual = [];
  let insertAt = -1;
  for (const sentence of sentences) {
    const action = soloShot ? sentence
      .replace(/, closed-mouth beat/gi, " beat")
      .replace(/\bclosed[- ]mouth (?=beat|smile|grin|knowing|expression)/gi, "")
      .replace(/\bclosed mouth holds/gi, "expression holds")
      .replace(/\b(?:the )?mouth closes,\s*/gi, "")
      .replace(/\bcloses (?:the |their |her |his )?mouth and /gi, "")
      .replace(/(?:,? and |, )(?:the )?(?:lips|mouth) (?:relaxed )?closed(?=[.,;!]|$)/gi, "")
      : sentence;
    if (inline && action.includes("[vocal cue]")) {
      const spoken = spokenAction(action, solo, inlineCue);
      if (spoken) {
        visual.push(spoken);
        restored = true;
        continue;
      }
    }
    if (sentence.includes("[vocal cue]") || vocal.test(sentence)
        || sentence === articulation) {
      if (insertAt < 0) insertAt = visual.length;
      continue;
    }
    visual.push(action);
  }
  if (!restored && direction.length) {
    if (mode === "speaking") direction.push(articulation);
    // Keep vocal action before subsequent reactions in the original description.
    visual.splice(insertAt < 0 ? visual.length : insertAt, 0, ...direction);
  }
  return visual.filter(Boolean).join(" ").replace(/\s+/g, " ").trim();
}

// Keep surrounding blocking and facial reactions. An unrecognized delivery
// or a cue that spans a cut uses the existing timed fallback instead.
function spokenAction(sentence, actor, { start, words }) {
  const clause = /\b(?:speaks|says)(?: at \d+:\d{2}\.\d+,)? \[vocal cue\] in sync with <Audio 1>(?:, lips and jaw (?:clear|articulating naturally))?(?=[,.!?;]|$)/i;
  const match = clause.exec(sentence);
  if (!match || !sentence.slice(0, match.index).includes(actor)) return null;
  const millis = Math.round(start * 1000);
  const minutes = String(Math.floor(millis / 60000)).padStart(2, "0");
  const seconds = ((millis % 60000) / 1000).toFixed(3).padStart(6, "0");
  const labelled = /\(S\d+\)/.test(sentence) ? sentence : sentence.replace(actor, actor + " (S1)");
  return labelled
    .replace(clause, () => `speaks at ${minutes}:${seconds}, <d>[English] ${words}</d> in sync with <Audio 1>, lips and jaw articulating naturally`);
}

export function hasTimedVocalCues(cues) {
  return cues.some(cue => cue.type !== "instrumental" && (cue.vocal_start ?? cue.start) != null
    && (cue.vocal_end ?? cue.end) != null && Number.isFinite(Number(cue.vocal_start ?? cue.start))
    && Number(cue.vocal_end ?? cue.end) > Number(cue.vocal_start ?? cue.start));
}

// A cue's words appear once, in the shot where it starts. A later overlapping shot is continuation only.
export function timedCueStartsInShot(cues, shotStart, shotEnd) {
  return cues.filter(cue => {
    if (cue.type === "instrumental") return false;
    const start = Number(cue.vocal_start ?? cue.start);
    const end = Number(cue.vocal_end ?? cue.end);
    return Number.isFinite(start) && Number.isFinite(end) && end > start && start >= shotStart && start < shotEnd;
  });
}

// Keep a little lead-in and tail around each known vocal interval. If there is no
// legal gap for a cut, omit it rather than cutting a vocal or creating a tiny shot.
export function protectVocalCuts(cuts, cues, duration, padding = 0.2, minShot = 0.3) {
  if (!Number.isFinite(duration) || duration <= 0) return [];
  const intervals = cues.filter(cue => cue.type !== 'instrumental').map(cue => {
    const a = cue.vocal_start ?? cue.start;
    const b = cue.vocal_end ?? cue.end;
    if (a == null || b == null || !Number.isFinite(Number(a)) || !Number.isFinite(Number(b)) || Number(b) <= Number(a)) return null;
    return [Math.max(0, Number(a) - padding), Math.min(duration, Number(b) + padding)];
  }).filter(Boolean).sort((a, b) => a[0] - b[0]);
  if (!intervals.length) return [...cuts];
  const merged = [];
  for (const interval of intervals) {
    if (merged.length && interval[0] <= merged.at(-1)[1]) merged.at(-1)[1] = Math.max(merged.at(-1)[1], interval[1]);
    else merged.push([...interval]);
  }
  const gaps = [];
  let start = minShot;
  for (const [left, right] of merged) {
    if (left >= start) gaps.push([start, left]);
    start = Math.max(start, right);
  }
  if (start <= duration - minShot) gaps.push([start, duration - minShot]);
  const result = [];
  for (const raw of cuts.map(Number).filter(Number.isFinite).sort((a, b) => a - b)) {
    const low = result.length ? result.at(-1) + minShot : minShot;
    const candidates = gaps.map(([a, b]) => [Math.max(a, low), Math.min(b, duration - minShot)])
      .filter(([a, b]) => a <= b)
      .map(([a, b]) => Math.min(b, Math.max(a, raw)))
      .sort((a, b) => Math.abs(a - raw) - Math.abs(b - raw) || a - b);
    if (candidates.length) result.push(Math.round(candidates[0] * 1000) / 1000);
  }
  return result;
}
