import { makeButton } from "./controls.mjs";

const CUE_SIGNATURE_FIELDS = ["type", "text", "action_note", "singer_id", "singer_name", "start", "end", "vocal_start", "vocal_end"];

function cleanCues(cues = []) {
  return (Array.isArray(cues) ? cues : []).map((cue) => Object.fromEntries(
    CUE_SIGNATURE_FIELDS.map((key) => [key, cue?.[key] ?? (key === "action_note" || key.endsWith("_name") || key.endsWith("_id") || key === "text" || key === "type" ? "" : null)]),
  ));
}

function signature(mode, exact, cues) {
  return JSON.stringify({ mode, exact, cues: cleanCues(cues) });
}

export function approvedTimingSignatureForSegment(segment, normalizeLyricCueMapForSegment) {
  return signature(
    String(segment?.lyric_performance_mode || "together"),
    Boolean(segment?.lyric_shot_word_timing_enabled),
    normalizeLyricCueMapForSegment(segment, undefined, { preserveBlank: true }),
  );
}

function newSignature(cues) {
  return signature("cue_map", true, cues);
}

function vocalSummary(cues = []) {
  const lines = cues.map((cue, index) => {
    if (cue?.type === "instrumental") return null;
    const start = Number(cue?.vocal_start);
    const end = Number(cue?.vocal_end);
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) return null;
    return `Shot ${index + 1} “${String(cue?.text || "")}”: ${start.toFixed(3)}–${end.toFixed(3)}s`;
  }).filter(Boolean);
  return lines.length ? lines.join("\n") : "No vocal cues";
}

function shotSummary(cues = []) {
  return cues.map((cue, index) => {
    const start = Number(cue?.start);
    const end = Number(cue?.end);
    const range = Number.isFinite(start) && Number.isFinite(end)
      ? `${start.toFixed(3)}–${end.toFixed(3)}s` : "untimed";
    return `Shot ${index + 1} ${cue?.type === "instrumental" ? "instrumental" : "vocal"}: ${range}`;
  }).join("\n") || "No cue rows";
}

function changeText(previousCues, nextCues) {
  const before = vocalSummary(previousCues);
  const after = vocalSummary(nextCues);
  const vocalPart = before === after ? "" : `Vocal timings:\nBefore:\n${before}\n\nAfter:\n${after}`;
  const beforeShots = shotSummary(previousCues);
  const afterShots = shotSummary(nextCues);
  const shotPart = beforeShots === afterShots ? "" : `Shot map:\nBefore:\n${beforeShots}\n\nAfter:\n${afterShots}`;
  return [vocalPart, shotPart].filter(Boolean).join("\n\n");
}

function sceneLabel(segment, index, sceneDisplayName, segmentIndexInfo) {
  return sceneDisplayName
    ? sceneDisplayName(segment, segmentIndexInfo ? segmentIndexInfo(segment).index : index)
    : String(segment?.label || `Scene ${index + 1}`);
}

export function buildApprovedTimingRefreshPlan({
  segments = [], source = {}, sourceSnapshotHash = "", normalizeVideoType, isInstrumentalLyricText,
  flattenLyricForPrompt, approvedTimingPayloadForSegment, buildShotAlignedSingerCueMap,
  normalizeLyricCueMapForSegment, selectedPerformerSubjectsForSegment, sceneDisplayName,
  segmentIndexInfo, videoType = "singing",
}) {
  const rows = (Array.isArray(segments) ? segments : []).filter(Boolean).map((segment, index) => {
    const label = sceneLabel(segment, index, sceneDisplayName, segmentIndexInfo);
    const base = {
      sceneId: String(segment.id || `scene_${index + 1}`),
      segment,
      label,
      previousCues: normalizeLyricCueMapForSegment(segment, undefined, { preserveBlank: true }).map((cue) => ({ ...cue })),
      existingSignature: approvedTimingSignatureForSegment(segment, normalizeLyricCueMapForSegment),
      cues: [],
      changeText: "",
      status: "needs_review",
      reason: "",
    };
    if (String(segment.custom_audio_path || "").trim()) {
      return { ...base, status: "custom_audio", reason: "Custom scene audio is preserved; the project-track approval does not describe it." };
    }
    if (segment.no_character_present || segment.lyric_no_lip_sync
      || normalizeVideoType(segment.performance_mode || videoType) !== "singing"
      || isInstrumentalLyricText(segment.lyric_text) || !flattenLyricForPrompt(segment.lyric_text)) {
      return { ...base, status: "not_eligible", reason: "Not an eligible singing scene with lyric text." };
    }
    const performers = selectedPerformerSubjectsForSegment(segment) || [];
    if (!performers.length) {
      return { ...base, reason: "Map a singer/performer to this scene before refreshing timing." };
    }
    const expectedHash = String(segment.scene_plan?.source_snapshot_hash || "").trim();
    if (expectedHash && expectedHash !== String(sourceSnapshotHash || "").trim()) {
      return { ...base, reason: "The scene plan's approved source has changed. Review or rebuild that plan instead of borrowing new words." };
    }
    try {
      const payload = approvedTimingPayloadForSegment(source, segment);
      if (!payload) {
        return { ...base, reason: "No matching approved words cover this exact lyric text, or those approved cues have no words. The current map is preserved." };
      }
      const cues = buildShotAlignedSingerCueMap(segment, payload.segments || [], performers[0]).map((cue) => ({ ...cue }));
      if (!cues.length) return { ...base, reason: "The approved words did not produce a usable shot cue map." };
      const nextSignature = newSignature(cues);
      const change = changeText(base.previousCues, cues);
      if (nextSignature === base.existingSignature) {
        return { ...base, cues, status: "unchanged", reason: "Already matches the approved words and current shot plan." };
      }
      return { ...base, cues, changeText: change, status: "ready", reason: "Approved words are available. Apply to replace this cue map." };
    } catch (error) {
      return { ...base, reason: String(error?.message || error) };
    }
  });
  const summary = rows.reduce((counts, row) => {
    counts[row.status] = (counts[row.status] || 0) + 1;
    return counts;
  }, { ready: 0, unchanged: 0, custom_audio: 0, needs_review: 0, not_eligible: 0 });
  return { sourceSnapshotHash: String(sourceSnapshotHash || ""), rows, summary };
}

export async function applyApprovedTimingRefreshPlan({
  plan, selectedIds = [], normalizeLyricCueMapForSegment, pushHistory,
  renderMiniMaxSpeakerAssignmentPanel, syncInspector, render, saveSession,
}) {
  const selected = new Set(selectedIds.map(String));
  const rows = plan.rows.filter((row) => row.status === "ready" && selected.has(row.sceneId));
  if (!rows.length) return [];
  // Any edit after preview invalidates the whole apply. Never mix an old preview with newer maps.
  for (const row of rows) {
    if (approvedTimingSignatureForSegment(row.segment, normalizeLyricCueMapForSegment) !== row.existingSignature) {
      throw new Error(`${row.label} changed after the timing preview. No scenes were applied; build a fresh preview.`);
    }
  }
  const backups = rows.map((row) => ({
    row,
    lyric_cue_map: row.segment.lyric_cue_map,
    lyric_performance_mode: row.segment.lyric_performance_mode,
    lyric_shot_word_timing_enabled: row.segment.lyric_shot_word_timing_enabled,
  }));
  pushHistory?.();
  const redraw = () => {
    renderMiniMaxSpeakerAssignmentPanel?.();
    syncInspector?.();
    render?.();
  };
  try {
    rows.forEach((row) => {
      row.segment.lyric_cue_map = row.cues.map((cue) => ({ ...cue }));
      row.segment.lyric_performance_mode = "cue_map";
      row.segment.lyric_shot_word_timing_enabled = true;
    });
    redraw();
    await saveSession();
    return rows.map((row) => row.sceneId);
  } catch (error) {
    backups.forEach(({ row, lyric_cue_map, lyric_performance_mode, lyric_shot_word_timing_enabled }) => {
      row.segment.lyric_cue_map = lyric_cue_map;
      row.segment.lyric_performance_mode = lyric_performance_mode;
      row.segment.lyric_shot_word_timing_enabled = lyric_shot_word_timing_enabled;
    });
    redraw();
    throw error;
  }
}

const STATUS_LABELS = {
  ready: "Ready",
  unchanged: "Already correct",
  custom_audio: "Custom audio preserved",
  needs_review: "Needs review",
  not_eligible: "Not eligible",
};

export function showApprovedTimingRefreshDialog({ plan, onApply, onRegenerate, onClose }) {
  const backdrop = document.createElement("div");
  backdrop.style.cssText = "position:fixed;inset:0;z-index:100020;background:rgba(0,0,0,.68);display:flex;align-items:center;justify-content:center;padding:18px;";
  const box = document.createElement("section");
  box.setAttribute("role", "dialog");
  box.setAttribute("aria-modal", "true");
  box.setAttribute("aria-labelledby", "approved-timing-refresh-title");
  box.style.cssText = "width:min(780px,100%);max-height:86vh;overflow:auto;background:#09090b;color:#fafafa;border:1px solid #155e75;border-radius:10px;padding:18px;display:flex;flex-direction:column;gap:12px;box-shadow:0 20px 70px rgba(0,0,0,.5);";
  const title = document.createElement("h2");
  title.id = "approved-timing-refresh-title";
  title.textContent = "Refresh Approved Timings";
  title.style.margin = "0";
  const summary = document.createElement("div");
  const counts = plan.summary || {};
  summary.textContent = `${counts.ready || 0} ready · ${counts.unchanged || 0} already correct · ${counts.custom_audio || 0} custom audio · ${counts.needs_review || 0} needs review · ${counts.not_eligible || 0} not eligible. Ready rows are selected by default.`;
  summary.style.cssText = "color:#a5f3fc;font-size:12px;line-height:1.5;";
  const list = document.createElement("div");
  list.style.cssText = "display:flex;flex-direction:column;gap:8px;";
  const checkboxes = [];
  plan.rows.forEach((row) => {
    const card = document.createElement("div");
    card.style.cssText = "border:1px solid #334155;border-radius:7px;background:#0f172a;padding:10px;display:flex;flex-direction:column;gap:6px;";
    const heading = document.createElement("div");
    heading.style.cssText = "display:flex;align-items:center;gap:8px;flex-wrap:wrap;";
    let checkbox = null;
    if (row.status === "ready") {
      checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.checked = true;
      checkbox.dataset.sceneId = row.sceneId;
      checkbox.setAttribute("aria-label", `Apply approved timing to ${row.label}`);
      checkboxes.push(checkbox);
    }
    const name = document.createElement("strong");
    name.textContent = row.label;
    const status = document.createElement("span");
    status.textContent = STATUS_LABELS[row.status] || row.status;
    status.style.cssText = `font-size:11px;color:${row.status === "ready" ? "#86efac" : row.status === "needs_review" ? "#fca5a5" : "#94a3b8"};`;
    heading.append(...(checkbox ? [checkbox] : []), name, status);
    const reason = document.createElement("div");
    reason.textContent = row.reason;
    reason.style.cssText = "color:#cbd5e1;font-size:12px;line-height:1.45;";
    card.append(heading, reason);
    if (row.changeText) {
      const details = document.createElement("details");
      const toggle = document.createElement("summary");
      toggle.textContent = "Before / after vocal timings";
      const text = document.createElement("pre");
      text.textContent = row.changeText;
      text.style.cssText = "white-space:pre-wrap;font:11px/1.45 var(--font-mono, monospace);color:#e2e8f0;";
      details.append(toggle, text);
      card.append(details);
    }
    list.append(card);
  });
  const statusLine = document.createElement("div");
  statusLine.setAttribute("role", "status");
  statusLine.style.cssText = "font-size:12px;line-height:1.45;color:#a5f3fc;";
  const errorLine = document.createElement("div");
  errorLine.setAttribute("role", "alert");
  errorLine.style.cssText = "font-size:12px;line-height:1.45;color:#fca5a5;";
  const actions = document.createElement("div");
  actions.style.cssText = "display:flex;gap:8px;flex-wrap:wrap;justify-content:flex-end;";
  const apply = makeButton("Apply Selected Changes", "primary");
  const regenerate = makeButton("Regenerate Prompts for Changed Scenes", "primary");
  const close = makeButton("Close");
  regenerate.style.display = "none";
  apply.disabled = !checkboxes.length;
  actions.append(apply, regenerate, close);
  box.append(title, summary, list, statusLine, errorLine, actions);
  backdrop.append(box);
  document.body.append(backdrop);

  let busy = false;
  let appliedIds = [];
  const destroy = () => {
    if (busy) return;
    backdrop.remove();
    onClose?.();
  };
  close.onclick = destroy;
  backdrop.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      destroy();
    }
  });
  apply.onclick = async () => {
    const selectedIds = checkboxes.filter((item) => item.checked).map((item) => item.dataset.sceneId);
    if (!selectedIds.length) return;
    busy = true;
    errorLine.textContent = "";
    apply.disabled = true;
    regenerate.disabled = true;
    close.disabled = true;
    checkboxes.forEach((item) => { item.disabled = true; });
    try {
      appliedIds = await onApply(selectedIds);
      statusLine.textContent = `Applied approved timing to ${appliedIds.length} scene${appliedIds.length === 1 ? "" : "s"}. No prompts or videos were rendered.`;
      regenerate.style.display = appliedIds.length ? "" : "none";
    } catch (error) {
      errorLine.textContent = String(error?.message || error);
      checkboxes.forEach((item) => { item.disabled = false; });
      apply.disabled = false;
    } finally {
      busy = false;
      regenerate.disabled = false;
      close.disabled = false;
    }
  };
  regenerate.onclick = async () => {
    if (!appliedIds.length) return;
    busy = true;
    errorLine.textContent = "";
    regenerate.disabled = true;
    close.disabled = true;
    try {
      const result = await onRegenerate(appliedIds);
      statusLine.textContent = `Prompt regeneration: ${result.created} created, ${result.failed} failed. Cue maps were not retimed and no videos were rendered.${result.failures?.length ? `\n${result.failures.join("\n")}` : ""}`;
      regenerate.style.display = "none";
    } catch (error) {
      errorLine.textContent = String(error?.message || error);
      regenerate.disabled = false;
    } finally {
      busy = false;
      close.disabled = false;
    }
  };
  (checkboxes.length ? apply : close).focus();
  return { close: destroy, element: backdrop };
}
