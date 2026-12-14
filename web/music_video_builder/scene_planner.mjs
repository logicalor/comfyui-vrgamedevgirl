import { postJson } from "./comfy_api.mjs";
import { makeButton, makeCheckbox, makeField, makeInput, makeSelect, toast } from "./controls.mjs";

// The LLM SRT Scene Planner panel. The deterministic compiler owns time, lyrics and cue maps; this
// module owns only presentation, local state, route calls and review. It never applies scenes itself.

export const SCENE_PLANNER_PREFIX = "/vrgdg/music_builder/timing_stems/planner";
export const SCENE_PLANNER_STATES = Object.freeze([
  "blocked", "ready", "planning", "plan_ready", "alternative_compiling", "plan_stale",
  "error_keep_previous", "applying", "applied",
]);
export const DEFAULT_SCENE_LENGTH_SETTINGS = Object.freeze({
  minSeconds: 1,
  targetSeconds: 8,
  varianceSeconds: 2,
});

function finiteNumber(value, fallback) {
  const number = Number(value);
  return Number.isFinite(number) ? number : fallback;
}

function roundSeconds(value) {
  return Math.round(Number(value || 0) * 1000) / 1000;
}

export function normalizeSceneLengthSettings(value) {
  const saved = value && typeof value === "object" && !Array.isArray(value) ? value : {};
  const nested = saved.sceneLengthSettings && typeof saved.sceneLengthSettings === "object"
    ? saved.sceneLengthSettings
    : saved;
  const microseconds = (value) => (Number.isFinite(Number(value)) ? Number(value) / 1_000_000 : undefined);
  const minSeconds = Math.max(0.1, finiteNumber(
    nested.minSeconds ?? nested.minSceneSeconds ?? microseconds(nested.min_us),
    DEFAULT_SCENE_LENGTH_SETTINGS.minSeconds,
  ));
  const targetSeconds = Math.max(minSeconds, finiteNumber(
    nested.targetSeconds ?? nested.maxSceneSeconds ?? microseconds(nested.target_us),
    DEFAULT_SCENE_LENGTH_SETTINGS.targetSeconds,
  ));
  const varianceSeconds = Math.max(0, finiteNumber(
    nested.varianceSeconds ?? nested.sceneVarianceSeconds ?? microseconds(nested.variance_us),
    DEFAULT_SCENE_LENGTH_SETTINGS.varianceSeconds,
  ));
  return {
    minSeconds: roundSeconds(minSeconds),
    targetSeconds: roundSeconds(targetSeconds),
    varianceSeconds: roundSeconds(varianceSeconds),
  };
}

export function plannerDurationContext(settings) {
  const length = normalizeSceneLengthSettings(settings);
  const hardMaxSeconds = roundSeconds(length.targetSeconds + length.varianceSeconds);
  return {
    ...length,
    hardMaxSeconds,
    text: `Min ${length.minSeconds.toFixed(3)}s · Target ${length.targetSeconds.toFixed(3)}s · Hard max ${hardMaxSeconds.toFixed(3)}s`,
  };
}

export function formatPlannerSeconds(value, digits = 3) {
  const number = Number(value);
  return Number.isFinite(number) ? `${number.toFixed(digits)}s` : "—";
}

export function plannerStateName({
  planning = false, alternativeCompiling = false, applying = false, snapshotReady = false,
  plan = null, error = "", force = "",
} = {}) {
  if (force && SCENE_PLANNER_STATES.includes(force)) return force;
  if (applying) return "applying";
  if (planning) return "planning";
  if (alternativeCompiling) return "alternative_compiling";
  if (!snapshotReady) return "blocked";
  const planStatus = String(plan?.status || "");
  const freshness = String(plan?.freshness?.status || "");
  if (planStatus === "applied") return "applied";
  if (planStatus === "stale" || freshness === "stale") return "plan_stale";
  if (error && plan) return "error_keep_previous";
  if (plan) return "plan_ready";
  return "ready";
}

export function plannerStateLabel(state) {
  return ({
    blocked: "Blocked",
    ready: "Ready to plan",
    planning: "Planning…",
    plan_ready: "Plan ready",
    alternative_compiling: "Compiling alternative…",
    plan_stale: "Plan is stale",
    error_keep_previous: "Error — previous plan kept",
    applying: "Applying…",
    applied: "Applied",
  })[String(state || "")] || "Ready to plan";
}

export function plannerBlockingReason(state) {
  if (!state || typeof state !== "object") return "Planner state is unavailable.";
  if (state.blocking_reason && typeof state.blocking_reason === "object") {
    return String(state.blocking_reason.error || state.blocking_reason.message || "Planning is blocked.");
  }
  const approval = state.approval && typeof state.approval === "object" ? state.approval : null;
  if (!approval || approval.exists === false) return "Approve a stem's timing first.";
  if (approval.stale) {
    return `The approved timing is stale: ${approval.stale_reason || "a stem changed after approval."} Re-approve the timing to plan scenes.`;
  }
  if (approval.has_word_snapshot === false) {
    return "This approval has no approved word snapshot. Re-approve the timing to create it before planning.";
  }
  if (state.settings_error) {
    return String(state.settings_error.error || state.settings_error.message || "The saved duration settings are invalid.");
  }
  if (state.snapshot_ready === false) return "The approved source is not ready for planning.";
  return "";
}

export function plannerCanPlan(state, { planning = false } = {}) {
  return Boolean(state && state.snapshot_ready && !planning && !plannerBlockingReason(state));
}

export function plannerPlanFresh(plan) {
  const status = String(plan?.status || "fresh");
  const freshness = String(plan?.freshness?.status || "fresh");
  return status !== "stale" && freshness !== "stale";
}

export function plannerSoftChanges(plan) {
  return Array.isArray(plan?.freshness?.soft_changes) ? plan.freshness.soft_changes : [];
}

export function plannerHardChanges(plan) {
  return Array.isArray(plan?.freshness?.hard_changes) ? plan.freshness.hard_changes : [];
}

export function plannerStatusMessage(view = {}) {
  const stateName = plannerStateName(view);
  if (stateName === "planning") return "Planning scenes with the selected Builder LLM Runner…";
  if (stateName === "alternative_compiling") return "Recompiling one boundary…";
  if (stateName === "applying") return "Applying the current plan…";
  if (stateName === "plan_stale") return "The plan is stale. Regenerate it before applying.";
  if (stateName === "applied") return "This plan has been applied.";
  if (stateName === "plan_ready") return "Review the two lanes, then apply explicitly.";
  if (stateName === "blocked") return plannerBlockingReason(view.state);
  return "Plan scenes with the selected Builder LLM Runner.";
}

export function scenePlannerPlanPayload({ projectFolder, expectedSaveRevision, guidance = "", useBeats = true } = {}) {
  const revision = Number(expectedSaveRevision);
  if (!Number.isInteger(revision) || revision < 0) throw new Error("Save the project, then plan again.");
  return {
    project_folder: String(projectFolder || ""),
    expected_save_revision: revision,
    guidance: String(guidance || ""),
    use_beats: Boolean(useBeats),
  };
}

export function scenePlannerAlternativesPayload({ projectFolder, planId, boundaryIndex } = {}) {
  return {
    project_folder: String(projectFolder || ""),
    plan_id: String(planId || ""),
    boundary_index: Number(boundaryIndex),
  };
}

export function scenePlannerAlternativePayload({ projectFolder, planId, boundaryIndex, cutId } = {}) {
  return {
    ...scenePlannerAlternativesPayload({ projectFolder, planId, boundaryIndex }),
    cut_id: String(cutId || ""),
  };
}

export function scenePlannerApplyPreviewPayload({ projectFolder, planId, expectedSaveRevision, guidance = "", useBeats = true } = {}) {
  return {
    project_folder: String(projectFolder || ""),
    plan_id: String(planId || ""),
    expected_save_revision: Number(expectedSaveRevision),
    guidance: String(guidance || ""),
    use_beats: Boolean(useBeats),
  };
}

export function scenePlannerApplyPayload({ projectFolder, plan, expectedSaveRevision, confirm = false, acknowledgeReplace = false, acknowledgeOverlays = false, guidance = "", useBeats = true } = {}) {
  const hashes = plan?.hashes || {};
  return {
    project_folder: String(projectFolder || ""),
    plan_id: String(plan?.plan_id || ""),
    plan_hash: String(hashes.plan_hash || ""),
    source_snapshot_hash: String(hashes.source_snapshot_hash || ""),
    planning_input_hash: String(hashes.planning_input_hash || ""),
    expected_save_revision: Number(expectedSaveRevision),
    confirm: confirm === true,
    acknowledge_replace: acknowledgeReplace === true,
    acknowledge_overlays: acknowledgeOverlays === true,
    guidance: String(guidance || ""),
    use_beats: Boolean(useBeats),
  };
}

export function scenePlannerApplyCommitPayload({ projectFolder, planId, planHash, applyToken, expectedSaveRevision, guidance = "", useBeats = true } = {}) {
  return {
    project_folder: String(projectFolder || ""),
    plan_id: String(planId || ""),
    plan_hash: String(planHash || ""),
    apply_token: String(applyToken || ""),
    expected_save_revision: Number(expectedSaveRevision),
    guidance: String(guidance || ""),
    use_beats: Boolean(useBeats),
  };
}

function boundaryBeatMap(plan) {
  const map = new Map();
  for (const cut of plan?.compiled?.boundaries || []) {
    if (!cut || !Number.isFinite(Number(cut.time_us))) continue;
    map.set(Number(cut.time_us), Array.isArray(cut.kinds) ? cut.kinds : []);
  }
  return map;
}

export function plannerCueRows(plan) {
  const cues = Array.isArray(plan?.source_snapshot?.cues) ? plan.source_snapshot.cues : [];
  const fragments = new Map();
  for (const scene of plan?.compiled?.scenes || []) {
    for (const fragment of scene?.source_fragments || []) {
      const key = String(fragment.source_cue_id || "");
      if (!fragments.has(key)) fragments.set(key, []);
      fragments.get(key).push({ sceneOrdinal: Number(scene.ordinal || 0), fragment });
    }
  }
  const beatMap = boundaryBeatMap(plan);
  let previousEndUs = 0;
  return cues.map((cue, index) => {
    const startUs = Number(cue.start_us || 0);
    const endUs = Number(cue.end_us || 0);
    const words = Array.isArray(cue.words) ? cue.words : [];
    const cueFragments = fragments.get(String(cue.source_cue_id || "")) || [];
    const gapSeconds = startUs > previousEndUs ? roundSeconds((startUs - previousEndUs) / 1_000_000) : 0;
    previousEndUs = Math.max(previousEndUs, endUs);
    return {
      sourceCueId: String(cue.source_cue_id || ""),
      index: Number(cue.index || index + 1),
      text: String(cue.text || ""),
      startSeconds: startUs / 1_000_000,
      endSeconds: endUs / 1_000_000,
      durationSeconds: roundSeconds((endUs - startUs) / 1_000_000),
      gapBeforeSeconds: gapSeconds,
      wordCount: words.length,
      wordsStatus: String(cue.words_status || (words.length ? "complete" : "none")),
      beatStart: Boolean(beatMap.get(startUs)?.includes("beat")),
      beatEnd: Boolean(beatMap.get(endUs)?.includes("beat")),
      sceneOrdinals: [...new Set(cueFragments.map((item) => item.sceneOrdinal))],
      fragmentIds: cueFragments.map((item) => String(item.fragment.fragment_id || "")),
    };
  });
}

export function plannerSceneRows(plan) {
  return (plan?.compiled?.scenes || []).map((scene) => {
    const fragments = Array.isArray(scene.source_fragments) ? scene.source_fragments : [];
    const notices = Array.isArray(scene.notices) ? scene.notices : [];
    const beat = scene.beat_alignment && typeof scene.beat_alignment === "object" ? scene.beat_alignment : {};
    return {
      ordinal: Number(scene.ordinal || 0),
      sceneId: String(scene.scene_id || ""),
      startSeconds: Number(scene.start_us || 0) / 1_000_000,
      endSeconds: Number(scene.end_us || 0) / 1_000_000,
      durationSeconds: Number(scene.duration_us || 0) / 1_000_000,
      startCutId: String(scene.start_cut_id || ""),
      endCutId: String(scene.end_cut_id || ""),
      label: String(scene.label || ""),
      lyricText: String(scene.lyric_text || ""),
      fragmentCount: fragments.length,
      fragmentIds: fragments.map((fragment) => String(fragment.fragment_id || "")),
      sourceCueIds: fragments.map((fragment) => String(fragment.source_cue_id || "")),
      notices,
      noticeText: notices.map((notice) => String(notice?.message || notice?.code || "")).filter(Boolean).join("\n"),
      beatStart: Boolean(beat.start),
      beatEnd: Boolean(beat.end),
      beatIds: Array.isArray(beat.beat_ids) ? beat.beat_ids : [],
    };
  });
}

export function plannerSceneDetailRows(plan, ordinal) {
  const scene = (plan?.compiled?.scenes || []).find((item) => Number(item.ordinal) === Number(ordinal));
  if (!scene) return { ordinal: Number(ordinal), fragments: [], cueMap: [], notices: [] };
  return {
    ordinal: Number(scene.ordinal || 0),
    fragments: (scene.source_fragments || []).map((fragment) => ({
      fragmentId: String(fragment.fragment_id || ""),
      cueId: String(fragment.source_cue_id || ""),
      kind: String(fragment.kind || ""),
      startSeconds: Number(fragment.start_us || 0) / 1_000_000,
      endSeconds: Number(fragment.end_us || 0) / 1_000_000,
      text: String(fragment.text || ""),
      wordIds: Array.isArray(fragment.source_word_ids) ? fragment.source_word_ids : [],
      originalStartSeconds: Number(fragment.original_cue_start_us || 0) / 1_000_000,
      originalEndSeconds: Number(fragment.original_cue_end_us || 0) / 1_000_000,
    })),
    cueMap: (scene.lyric_cue_map || []).map((entry) => ({
      type: String(entry.type || "vocal"),
      text: String(entry.text || ""),
      startSeconds: Number(entry.start || 0),
      endSeconds: Number(entry.end || 0),
      vocalStartSeconds: entry.vocal_start === null || entry.vocal_start === undefined ? null : Number(entry.vocal_start),
      vocalEndSeconds: entry.vocal_end === null || entry.vocal_end === undefined ? null : Number(entry.vocal_end),
      cueId: String(entry.source_cue_id || ""),
      fragmentId: String(entry.source_fragment_id || ""),
      wordIds: Array.isArray(entry.source_word_ids) ? entry.source_word_ids : [],
      words: (entry.words || []).map((word) => ({
        id: String(word.source_word_id || ""),
        text: String(word.text || ""),
        startSeconds: Number(word.start || 0),
        endSeconds: Number(word.end || 0),
      })),
    })),
    notices: (scene.notices || []).map((notice) => ({
      code: String(notice?.code || ""),
      message: String(notice?.message || ""),
    })),
  };
}

export function plannerBoundaryRows(plan) {
  return (plan?.compiled?.boundaries || []).map((cut, index) => ({
    boundaryIndex: index,
    cutId: String(cut.cut_id || ""),
    timeSeconds: Number(cut.time_us || 0) / 1_000_000,
    kinds: Array.isArray(cut.kinds) ? cut.kinds : [],
  }));
}

export function plannerAlternativeOptions(result) {
  return (result?.alternatives || []).map((item) => {
    const reason = String(item.reason || "");
    const kindText = Array.isArray(item.kinds) ? item.kinds.join(", ") : "";
    const label = [
      `${formatPlannerSeconds(Number(item.time_us || 0) / 1_000_000)} · ${kindText || "cut"}`,
      item.valid ? "" : `— ${reason || "invalid"}`,
    ].filter(Boolean).join(" ");
    return {
      cutId: String(item.cut_id || ""),
      timeSeconds: Number(item.time_us || 0) / 1_000_000,
      kinds: Array.isArray(item.kinds) ? item.kinds : [],
      valid: item.valid !== false,
      reason,
      code: String(item.code || ""),
      label,
      disabled: item.valid === false,
    };
  });
}

export function plannerTextTimeline(plan) {
  return {
    scenes: plannerSceneRows(plan),
    cues: plannerCueRows(plan),
    boundaries: plannerBoundaryRows(plan),
  };
}

// ----------------------------------------------------------------------------------------------------------------------
// Panel renderer
// ----------------------------------------------------------------------------------------------------------------------

function domElement(document, tag, text = "", className = "") {
  const element = document.createElement(tag);
  if (text !== "") element.textContent = String(text);
  if (className) element.className = className;
  return element;
}

function tableElement(document, caption, headers, rows) {
  const wrapper = document.createElement("div");
  wrapper.style.cssText = "overflow-x:auto;";
  const table = document.createElement("table");
  table.style.cssText = "border-collapse:collapse;width:100%;font-size:12px;color:#e2e8f0;";
  const cap = document.createElement("caption");
  cap.textContent = caption;
  cap.style.cssText = "text-align:left;color:#a5f3fc;font-weight:700;padding:4px 0;";
  table.append(cap);
  const head = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const header of headers) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = header;
    cell.style.cssText = "text-align:left;border-bottom:1px solid #334155;padding:4px 6px;color:#bae6fd;";
    headRow.append(cell);
  }
  head.append(headRow);
  const body = document.createElement("tbody");
  for (const row of rows) {
    const tr = document.createElement("tr");
    for (const value of row) {
      const cell = document.createElement("td");
      cell.textContent = String(value ?? "");
      cell.style.cssText = "vertical-align:top;border-bottom:1px solid #1e293b;padding:4px 6px;";
      tr.append(cell);
    }
    body.append(tr);
  }
  table.append(head, body);
  wrapper.append(table);
  return wrapper;
}

function laneBlocks(document, items, labelFor, tone = "scene") {
  const lane = document.createElement("div");
  lane.setAttribute("role", "list");
  lane.setAttribute("aria-label", `${tone} lane`);
  lane.style.cssText = "position:relative;display:flex;gap:2px;min-height:42px;border:1px solid #334155;border-radius:6px;background:#020617;padding:3px;";
  for (const item of items) {
    const block = document.createElement("div");
    block.setAttribute("role", "listitem");
    block.style.cssText = `flex:${Math.max(1, item.durationSeconds || 0.001)} 1 0;min-width:2px;border-radius:4px;padding:3px 5px;overflow:hidden;background:${tone === "cue" ? "#083344" : "#164e63"};color:#e0f2fe;font-size:11px;line-height:1.2;`;
    block.textContent = labelFor(item);
    block.title = labelFor(item);
    lane.append(block);
  }
  return lane;
}

export function createScenePlannerPanel(options = {}) {
  const document = options.document || globalThis.document;
  const request = options.postJson || postJson;
  const projectFolder = String(typeof options.projectFolder === "function" ? options.projectFolder() : options.projectFolder || "");
  const getExpectedSaveRevision = typeof options.getExpectedSaveRevision === "function"
    ? options.getExpectedSaveRevision
    : () => 0;
  const onApply = typeof options.onApply === "function" ? options.onApply : null;
  const waitForSaveIdle = typeof options.waitForSaveIdle === "function" ? options.waitForSaveIdle : null;
  const ui = options.controls || { makeButton, makeCheckbox, makeField, makeInput, makeSelect, toast };
  const element = document.createElement("div");
  element.className = "vrgdg-scene-planner";
  element.style.cssText = "display:flex;flex-direction:column;gap:9px;";

  const view = {
    state: null,
    plan: null,
    planResult: null,
    alternatives: {},
    boundaryBusy: "",
    loading: false,
    planning: false,
    alternativeCompiling: false,
    applying: false,
    applyingPlanId: "",
    operationGeneration: 0,
    error: "",
    confirmation: false,
    preview: null,
    previewPlanId: "",
    previewLoading: false,
    guidance: "",
    useBeats: true,
    selectedScene: 0,
    focusPreview: false,
    focusGuidance: false,
    destroyed: false,
  };

  const status = domElement(document, "div", "", "vrgdg-scene-planner-status");
  status.setAttribute("role", "status");
  status.setAttribute("aria-live", "polite");
  status.style.cssText = "font-size:12px;color:#a5f3fc;min-height:16px;";
  const alert = domElement(document, "div", "", "vrgdg-scene-planner-error");
  alert.setAttribute("role", "alert");
  alert.style.cssText = "font-size:12px;color:#fecaca;white-space:pre-wrap;";
  alert.style.display = "none";

  function currentStateName() {
    return plannerStateName({
      planning: view.planning,
      alternativeCompiling: view.alternativeCompiling,
      applying: view.applying,
      snapshotReady: Boolean(view.state?.snapshot_ready),
      plan: view.plan || view.planResult?.plan || view.state?.current_plan || null,
      error: view.error,
    });
  }

  function setError(message) {
    view.error = String(message || "");
    alert.textContent = view.error;
    alert.style.display = view.error ? "block" : "none";
  }

  function expectedRevision() {
    const number = Number(getExpectedSaveRevision());
    return Number.isInteger(number) && number >= 0 ? number : 0;
  }

  function resetPreview() {
    view.preview = null;
    view.previewPlanId = "";
    view.previewLoading = false;
  }

  function operationCurrent(generation) {
    return !view.destroyed && generation === view.operationGeneration;
  }

  function planChangingBlocked() {
    return view.planning || view.alternativeCompiling || view.applying;
  }

  function currentPlanObject() {
    return view.plan || view.planResult?.plan || null;
  }

  // The replacement preview is read-only. It is loaded when the person confirms, so the warning counts
  // and the acknowledge_replace flag come from the server rather than from the panel's own guess.
  async function loadApplyPreview(plan) {
    if (!plan || view.previewLoading || view.applying) return;
    const planId = String(plan.plan_id || "");
    if (!planId || view.previewPlanId === planId) return;
    const generation = view.operationGeneration;
    view.previewLoading = true;
    setError("");
    render();
    try {
      const preview = await request(`${SCENE_PLANNER_PREFIX}/apply_preview`, scenePlannerApplyPreviewPayload({
        projectFolder,
        planId,
        expectedSaveRevision: expectedRevision(),
        guidance: view.guidance,
        useBeats: view.useBeats,
      }), 60000);
      if (!operationCurrent(generation) || view.applying) return;
      view.preview = preview;
      view.previewPlanId = planId;
    } catch (error) {
      if (!operationCurrent(generation) || view.applying) return;
      resetPreview();
      view.confirmation = false;
      setError(error?.message || error);
    } finally {
      view.previewLoading = false;
      if (!view.destroyed) render();
    }
  }

  async function refresh() {
    if (view.destroyed || planChangingBlocked()) return;
    const generation = ++view.operationGeneration;
    view.loading = true;
    setError("");
    render();
    try {
      const state = await request(`${SCENE_PLANNER_PREFIX}/state`, {
        project_folder: projectFolder,
        guidance: view.guidance,
        use_beats: view.useBeats,
      });
      if (!operationCurrent(generation)) return;
      view.state = state;
      if (view.state?.beats && typeof view.state.beats.use_beats === "boolean") {
        view.useBeats = view.state.beats.use_beats;
      }
      const currentPlanId = view.state?.current_plan?.plan_id || "";
      if (view.plan && String(view.plan.plan_id || "") !== String(currentPlanId)) {
        // The stored current plan changed outside this panel (another tab or an apply): do not show a
        // stale local preview as if it were current.
        view.plan = null;
        view.planResult = null;
        view.alternatives = {};
        view.confirmation = false;
        resetPreview();
      } else if (view.plan && !plannerPlanFresh(view.state?.current_plan)) {
        // The same plan is now stale (source/audio/settings changed). Keep it visible and disable apply,
        // but the replacement confirmation must be re-made against the new inputs.
        view.alternatives = {};
        view.confirmation = false;
        resetPreview();
      }
    } catch (error) {
      if (!operationCurrent(generation)) return;
      setError(error?.message || error);
    } finally {
      view.loading = false;
      if (!view.destroyed) render();
    }
  }

  async function planScenes() {
    if (planChangingBlocked()) return;
    const blocked = plannerBlockingReason(view.state);
    if (blocked) {
      setError(blocked);
      render();
      return;
    }
    const generation = ++view.operationGeneration;
    view.applyingPlanId = "";
    view.planning = true;
    setError("");
    render();
    try {
      if (waitForSaveIdle) await waitForSaveIdle();
      if (!operationCurrent(generation)) return;
      const payload = scenePlannerPlanPayload({
        projectFolder,
        expectedSaveRevision: expectedRevision(),
        guidance: view.guidance,
        useBeats: view.useBeats,
      });
      const result = await request(`${SCENE_PLANNER_PREFIX}/plan`, payload, 300000);
      if (!operationCurrent(generation)) return;
      view.planResult = result.plan ? result : null;
      view.plan = result.plan || null;
      view.alternatives = {};
      view.confirmation = false;
      resetPreview();
      view.selectedScene = Number(result.plan?.compiled?.scenes?.[0]?.ordinal || 0);
      view.focusPreview = true;
      view.state = {
        ...(view.state || {}),
        current_plan: {
          plan_id: result.plan_id,
          revision: result.revision,
          plan_hash: result.plan_hash,
          status: result.plan?.status || "fresh",
          scene_count: result.scene_count,
          freshness: { status: "fresh", hard_changes: [], soft_changes: [] },
        },
        beats: result.beat ? { use_beats: result.beat.use_beats, beat_status: result.beat.status, warning: result.beat.warning, beat_count: result.beat.count } : view.state?.beats,
      };
    } catch (error) {
      if (operationCurrent(generation)) setError(error?.message || error);
    } finally {
      if (operationCurrent(generation)) {
        view.planning = false;
        render();
      }
    }
  }

  async function loadAlternatives(boundaryIndex) {
    const plan = currentPlanObject();
    if (!plan || view.applying || view.alternativeCompiling || view.planning || view.boundaryBusy) return;
    const generation = view.operationGeneration;
    const planId = String(plan.plan_id || "");
    view.boundaryBusy = String(boundaryIndex);
    setError("");
    render();
    try {
      const result = await request(`${SCENE_PLANNER_PREFIX}/alternatives`, scenePlannerAlternativesPayload({
        projectFolder,
        planId,
        boundaryIndex,
      }));
      if (!operationCurrent(generation) || view.applying) return;
      if (String(currentPlanObject()?.plan_id || "") !== planId) return;
      view.alternatives[String(boundaryIndex)] = result;
    } catch (error) {
      if (!operationCurrent(generation) || view.applying) return;
      setError(error?.message || error);
    } finally {
      view.boundaryBusy = "";
      if (!view.destroyed) render();
    }
  }

  async function chooseAlternative(boundaryIndex, cutId) {
    const plan = currentPlanObject();
    if (!plan || !cutId || view.applying || view.alternativeCompiling || view.planning) return;
    const generation = ++view.operationGeneration;
    const planId = String(plan.plan_id || "");
    view.alternativeCompiling = true;
    view.applyingPlanId = "";
    setError("");
    render();
    try {
      const result = await request(`${SCENE_PLANNER_PREFIX}/alternative`, scenePlannerAlternativePayload({
        projectFolder,
        planId,
        boundaryIndex,
        cutId,
      }), 120000);
      if (!operationCurrent(generation) || view.applying) return;
      view.planResult = result.plan ? result : null;
      view.plan = result.plan || null;
      view.alternatives = {};
      view.confirmation = false;
      resetPreview();
      view.selectedScene = Number(result.plan?.compiled?.scenes?.[0]?.ordinal || 0);
      view.focusPreview = true;
      view.state = {
        ...(view.state || {}),
        current_plan: {
          plan_id: result.plan_id,
          revision: result.revision,
          plan_hash: result.plan_hash,
          status: result.plan?.status || "fresh",
          scene_count: result.scene_count,
          freshness: { status: "fresh", hard_changes: [], soft_changes: [] },
        },
      };
    } catch (error) {
      if (operationCurrent(generation)) setError(error?.message || error);
    } finally {
      if (operationCurrent(generation)) {
        view.alternativeCompiling = false;
        render();
      }
    }
  }

  function applyCurrentPlan() {
    if (!onApply || planChangingBlocked()) return;
    const plan = currentPlanObject();
    if (!plan || !String(plan.plan_id || "") || !plannerPlanFresh(view.state?.current_plan || plan) || !view.confirmation) return;
    const appliedPlanId = String(plan.plan_id);
    const generation = ++view.operationGeneration;
    view.applying = true;
    view.applyingPlanId = appliedPlanId;
    setError("");
    render();
    Promise.resolve()
      .then(() => onApply({
        plan,
        result: view.planResult,
        expectedSaveRevision: expectedRevision(),
        replaceSummary: view.state?.current_plan || null,
        guidance: view.guidance,
        useBeats: view.useBeats,
      }))
      .then(() => {
        // The Builder apply flow owns the commit. Only the plan captured for this apply may be marked
        // applied; a late response from any older generation is ignored.
        if (!operationCurrent(generation)) return;
        const activePlanId = String(currentPlanObject()?.plan_id || "");
        if (activePlanId !== appliedPlanId || view.applyingPlanId !== appliedPlanId) return;
        if (view.plan) view.plan = { ...view.plan, status: "applied" };
        if (view.planResult?.plan) {
          view.planResult = { ...view.planResult, plan: { ...view.planResult.plan, status: "applied" } };
        }
        if (view.state?.current_plan) {
          view.state = { ...view.state, current_plan: { ...view.state.current_plan, status: "applied" } };
        }
        view.confirmation = false;
        resetPreview();
        render();
      })
      .catch((error) => {
        if (!operationCurrent(generation)) return;
        setError(error?.message || error);
        render();
      })
      .finally(() => {
        if (!operationCurrent(generation)) return;
        view.applying = false;
        view.applyingPlanId = "";
        render();
      });
  }

  function render() {
    if (view.destroyed) return;
    element.replaceChildren();
    const stateName = currentStateName();
    status.textContent = plannerStatusMessage({
      state: view.state,
      plan: view.plan || view.planResult?.plan || view.state?.current_plan,
      planning: view.planning,
      alternativeCompiling: view.alternativeCompiling,
      applying: view.applying,
      snapshotReady: Boolean(view.state?.snapshot_ready),
      error: view.error,
    });
    alert.style.display = view.error ? "block" : "none";
    alert.textContent = view.error;

    const heading = domElement(document, "div", "Plan scenes with LLM");
    heading.style.cssText = "font-size:13px;font-weight:800;color:#e0f2fe;";
    heading.tabIndex = -1;
    heading.setAttribute("data-scene-planner-heading", "true");
    element.append(heading);

    const blocked = plannerBlockingReason(view.state);
    if (blocked) {
      const warning = domElement(document, "div", blocked);
      warning.style.cssText = "font-size:12px;line-height:1.45;border:1px solid #92400e;border-radius:7px;background:#451a03;color:#fed7aa;padding:8px;";
      element.append(warning);
    }

    const guidance = document.createElement("textarea");
    guidance.value = String(view.guidance || "");
    guidance.rows = 3;
    guidance.setAttribute("aria-label", "Planning guidance");
    guidance.placeholder = "Optional guidance for the scene planner";
    const controlsBusy = view.planning || view.alternativeCompiling || view.applying;
    guidance.style.cssText = "width:100%;box-sizing:border-box;resize:vertical;border:1px solid #3f3f46;border-radius:7px;background:#09090b;color:#f8fafc;padding:8px;font-size:12px;line-height:1.45;";
    guidance.disabled = controlsBusy;
    guidance.addEventListener("input", () => {
      if (controlsBusy) return;
      view.guidance = guidance.value;
      // Guidance is soft context: keep the plan visible, but any replacement/overlay confirmation must
      // be re-made and the freshness panel must show the soft drift before apply is available again.
      view.confirmation = false;
      resetPreview();
      view.focusGuidance = true;
      render();
    });
    guidance.addEventListener("change", () => {
      if (!controlsBusy) void refresh();
    });
    element.append(ui.makeField("Planning guidance (optional)", guidance));

    const beatControl = ui.makeCheckbox("Use musical beat markers", view.useBeats);
    beatControl.input.disabled = controlsBusy;
    beatControl.input.addEventListener("change", () => {
      if (controlsBusy) return;
      view.useBeats = Boolean(beatControl.input.checked);
      // The beat toggle is a hard freshness input. Reset any confirmation immediately, then re-read
      // state with the current toggle so the plan is marked stale when its planning input changed.
      view.confirmation = false;
      resetPreview();
      void refresh();
    });
    element.append(beatControl.wrapper);

    const context = plannerDurationContext(view.state?.settings);
    const contextText = domElement(document, "div", `Planning context: ${context.text} (read-only; edit in Transcribe Lyrics)`);
    contextText.style.cssText = "font-size:12px;color:#a1a1aa;";
    element.append(contextText);
    const beatState = view.state?.beats && typeof view.state.beats === "object" ? view.state.beats : null;
    if (beatState) {
      const beatText = `${beatState.use_beats ? "Beats enabled" : "Beats disabled"} · ${beatState.beat_status || "unknown"}`
        + (Number.isFinite(Number(beatState.beat_count)) ? ` · ${Number(beatState.beat_count)} marker(s)` : "");
      const beatLine = domElement(document, "div", beatText + (beatState.warning ? ` · ${beatState.warning}` : ""));
      beatLine.style.cssText = `font-size:12px;color:${beatState.warning ? "#fde68a" : "#94a3b8"};`;
      element.append(beatLine);
    }

    const planSummary = view.state?.current_plan || null;
    const planButton = ui.makeButton(planSummary || view.planResult || view.plan ? "Regenerate plan" : "Plan scenes with LLM", "primary");
    planButton.disabled = Boolean(blocked) || view.planning || view.alternativeCompiling || view.applying;
    planButton.title = blocked || (view.planning ? "A plan request is already running." : "Send one full-song planning request.");
    planButton.onclick = () => { void planScenes(); };
    element.append(planButton);

    if (planSummary) {
      const summary = domElement(document, "div", `Plan revision ${planSummary.revision || "?"} · ${planSummary.scene_count || 0} scene(s) · ${planSummary.status || "fresh"}`);
      summary.style.cssText = "font-size:12px;color:#cffafe;font-weight:700;";
      element.append(summary);
      for (const change of plannerHardChanges(planSummary)) {
        const line = domElement(document, "div", `Stale: ${change.message || change.field || "input changed"}.`);
        line.style.cssText = "font-size:12px;color:#fecaca;";
        element.append(line);
      }
      for (const change of plannerSoftChanges(planSummary)) {
        const line = domElement(document, "div", `${change.message || "Guidance or Timeline Notes changed"} Regenerate to use the new context.`);
        line.style.cssText = "font-size:12px;color:#fde68a;";
        element.append(line);
      }
      if (!plannerPlanFresh(planSummary)) {
        const stale = domElement(document, "div", "This plan cannot be applied until it is regenerated.");
        stale.style.cssText = "font-size:12px;color:#fecaca;";
        element.append(stale);
      }
    }

    if (view.plan || view.planResult?.plan) {
      renderReview(element, view.plan || view.planResult.plan);
    } else if (planSummary && !view.loading) {
      const note = domElement(document, "div", "The stored plan summary is available, but its full scene review is not loaded. Regenerate to review the plan.");
      note.style.cssText = "font-size:12px;color:#a1a1aa;";
      element.append(note);
    }

    const currentPlan = view.plan || view.planResult?.plan || null;
    const planWarnings = Array.isArray(view.planResult?.warnings)
      ? view.planResult.warnings
      : Array.isArray(currentPlan?.compiled?.warnings) ? currentPlan.compiled.warnings : [];
    for (const warning of planWarnings) {
      const line = domElement(document, "div", String(warning?.message || warning || ""));
      line.style.cssText = "font-size:12px;color:#fde68a;";
      element.append(line);
    }

    if (view.preview && String(view.previewPlanId) === String(currentPlan?.plan_id || "")) {
      const replacement = view.preview.replacement && typeof view.preview.replacement === "object" ? view.preview.replacement : {};
      const previewLine = domElement(document, "div", `Replacement preview: ${replacement.summary || "No existing base scenes will be removed."}`);
      previewLine.style.cssText = "font-size:12px;color:#fde68a;white-space:pre-wrap;";
      element.append(previewLine);
      const confirmationRequired = view.preview.confirmation?.required === true;
      if (confirmationRequired) {
        const detail = domElement(document, "div", `${replacement.existing_scene_count || 0} existing base scene(s) will be replaced. Rendered media, prompts and scene audio files stay on disk.`);
        detail.style.cssText = "font-size:12px;color:#fecaca;";
        element.append(detail);
      }
      for (const warning of Array.isArray(view.preview.warnings) ? view.preview.warnings : []) {
        const line = domElement(document, "div", String(warning?.message || warning || ""));
        line.style.cssText = "font-size:12px;color:#fde68a;";
        element.append(line);
      }
    }

    const applyControl = ui.makeCheckbox("I reviewed this plan and want to replace the base timeline", view.confirmation);
    applyControl.input.disabled = controlsBusy;
    applyControl.input.addEventListener("change", () => {
      if (controlsBusy) return;
      view.confirmation = Boolean(applyControl.input.checked);
      if (view.confirmation && currentPlan) void loadApplyPreview(currentPlan);
      render();
    });
    element.append(applyControl.wrapper);
    const applyButton = ui.makeButton("Apply current plan", "primary");
    const applyStatus = String((planSummary || view.plan || {}).status || "fresh");
    const previewReady = Boolean(currentPlan) && String(view.previewPlanId) === String(currentPlan?.plan_id || "");
    const applyReady = Boolean(view.plan || view.planResult?.plan)
      && applyStatus !== "applied"
      && Boolean(plannerPlanFresh(planSummary || view.plan))
      && view.confirmation
      && previewReady
      && Boolean(onApply);
    applyButton.disabled = !applyReady || view.applying || view.planning || view.alternativeCompiling;
    applyButton.title = onApply
      ? (applyReady ? "Apply the reviewed plan through the Builder timeline save boundary." : "Confirm the review and ensure the plan is fresh before applying.")
      : "Apply is completed by the Builder timeline step.";
    applyButton.onclick = () => { applyCurrentPlan(); };
    element.append(applyButton);

    element.append(status, alert);
    if (view.focusGuidance && typeof guidance.focus === "function") {
      view.focusGuidance = false;
      guidance.focus();
    }
    if (view.focusPreview && typeof heading.focus === "function") {
      view.focusPreview = false;
      heading.focus();
    }
  }

  function renderReview(container, plan) {
    const scenes = plannerSceneRows(plan);
    const cues = plannerCueRows(plan);
    const boundaries = plannerBoundaryRows(plan);
    const cuesById = new Map(cues.map((cue) => [cue.sourceCueId, cue]));

    const sceneHeading = domElement(document, "div", "Scene lane");
    sceneHeading.style.cssText = "font-size:12px;font-weight:800;color:#bae6fd;";
    container.append(sceneHeading);
    container.append(laneBlocks(document, scenes, (scene) => `${scene.ordinal} · ${formatPlannerSeconds(scene.durationSeconds)}`, "scene"));
    container.append(tableElement(document, "Scene table", ["#", "Start", "End", "Duration", "Cue fragments", "Notices", "Beats"], scenes.map((scene) => [
      scene.ordinal,
      formatPlannerSeconds(scene.startSeconds),
      formatPlannerSeconds(scene.endSeconds),
      formatPlannerSeconds(scene.durationSeconds),
      scene.fragmentIds.join(", "),
      scene.noticeText,
      [scene.beatStart ? "start" : "", scene.beatEnd ? "end" : ""].filter(Boolean).join(", "),
    ])));

    const cueHeading = domElement(document, "div", "Lyric-cue lane (read-only)");
    cueHeading.style.cssText = "font-size:12px;font-weight:800;color:#bae6fd;";
    container.append(cueHeading);
    container.append(laneBlocks(document, cues, (cue) => `${cue.sourceCueId} · ${formatPlannerSeconds(cue.durationSeconds)}`, "cue"));
    container.append(tableElement(document, "Cue table", ["Cue", "Index", "Text", "Start", "End", "Gap before", "Words", "Scenes", "Beat start/end"], cues.map((cue) => [
      cue.sourceCueId,
      cue.index,
      cue.text,
      formatPlannerSeconds(cue.startSeconds),
      formatPlannerSeconds(cue.endSeconds),
      formatPlannerSeconds(cue.gapBeforeSeconds),
      `${cue.wordsStatus} (${cue.wordCount})`,
      cue.sceneOrdinals.join(", "),
      [cue.beatStart ? "start" : "", cue.beatEnd ? "end" : ""].filter(Boolean).join(", "),
    ])));

    const sceneDetail = document.createElement("details");
    sceneDetail.open = true;
    const summary = document.createElement("summary");
    summary.textContent = "Scene provenance and derived lyric mappings";
    sceneDetail.append(summary);
    const selector = ui.makeSelect(scenes.map((scene) => ({ value: String(scene.ordinal), label: `Scene ${scene.ordinal}` })), String(scenes[0]?.ordinal || ""));
    selector.setAttribute("aria-label", "Choose a scene to inspect");
    selector.addEventListener("change", () => {
      view.selectedScene = Number(selector.value);
      render();
    });
    sceneDetail.append(ui.makeField("Inspect scene", selector));
    const selected = plannerSceneDetailRows(plan, view.selectedScene || scenes[0]?.ordinal);
    sceneDetail.append(tableElement(document, "Source fragments", ["Fragment", "Cue", "Kind", "Start", "End", "Words", "Text"], selected.fragments.map((fragment) => [
      fragment.fragmentId, fragment.cueId, fragment.kind, formatPlannerSeconds(fragment.startSeconds), formatPlannerSeconds(fragment.endSeconds), fragment.wordIds.join(", "), fragment.text,
    ])));
    sceneDetail.append(tableElement(document, "Derived scene-relative cue map", ["Type", "Text", "Start", "End", "Vocal start", "Vocal end", "Cue", "Fragment", "Words"], selected.cueMap.map((entry) => [
      entry.type, entry.text, formatPlannerSeconds(entry.startSeconds), formatPlannerSeconds(entry.endSeconds),
      entry.vocalStartSeconds === null ? "" : formatPlannerSeconds(entry.vocalStartSeconds),
      entry.vocalEndSeconds === null ? "" : formatPlannerSeconds(entry.vocalEndSeconds),
      entry.cueId, entry.fragmentId, entry.wordIds.join(", "),
    ])));
    for (const notice of selected.notices) {
      const line = domElement(document, "div", `${notice.code}: ${notice.message}`);
      line.style.cssText = "font-size:12px;color:#fde68a;";
      sceneDetail.append(line);
    }
    container.append(sceneDetail);

    if (boundaries.length) {
      const boundaryWrap = document.createElement("div");
      boundaryWrap.style.cssText = "display:flex;flex-direction:column;gap:6px;";
      const boundaryHeading = domElement(document, "div", "Boundary alternatives (no LLM)");
      boundaryHeading.style.cssText = "font-size:12px;font-weight:800;color:#bae6fd;";
      boundaryWrap.append(boundaryHeading);
      boundaries.forEach((boundary) => {
        const existing = view.alternatives[String(boundary.boundaryIndex)];
        const options = [{ value: "", label: `Boundary ${boundary.boundaryIndex + 1}: ${boundary.cutId} ${formatPlannerSeconds(boundary.timeSeconds)}` }];
        if (!existing) options.push({ value: "__load__", label: "Load legal alternatives…" });
        for (const option of plannerAlternativeOptions(existing)) {
          options.push({ value: option.cutId, label: option.label, disabled: option.disabled });
        }
        const select = ui.makeSelect(options, "");
        select.setAttribute("aria-label", `Alternative cut for boundary ${boundary.boundaryIndex + 1}`);
        const helpId = `vrgdg-scene-planner-boundary-help-${boundary.boundaryIndex}`;
        select.setAttribute("aria-describedby", helpId);
        select.disabled = Boolean(view.applying) || Boolean(view.alternativeCompiling) || Boolean(view.boundaryBusy);
        options.forEach((option, index) => {
          if (option?.disabled && select.options?.[index]) select.options[index].disabled = true;
        });
        select.addEventListener("change", () => {
          const value = String(select.value || "");
          if (value === "__load__") {
            void loadAlternatives(boundary.boundaryIndex);
          } else if (value) {
            const option = plannerAlternativeOptions(existing).find((item) => item.cutId === value);
            if (option?.disabled) {
              setError(option.reason || "That alternative is not legal.");
              render();
              return;
            }
            void chooseAlternative(boundary.boundaryIndex, value);
          }
        });
        const field = ui.makeField(`Boundary ${boundary.boundaryIndex + 1}`, select);
        const describe = domElement(document, "div", existing ? "" : "", "vrgdg-scene-planner-boundary-help");
        describe.id = helpId;
        describe.style.cssText = "font-size:11px;color:#94a3b8;";
        if (existing) {
          const invalid = plannerAlternativeOptions(existing).filter((item) => item.disabled);
          describe.textContent = invalid.length
            ? `Invalid alternatives: ${invalid.map((item) => `${item.cutId}: ${item.reason || item.code}`).join("; ")}`
            : "All listed alternatives compile.";
        }
        field.append(describe);
        boundaryWrap.append(field);
      });
      container.append(boundaryWrap);
    }
  }

  render();
  void refresh();
  return {
    element,
    refresh,
    state: () => ({ ...view }),
    destroy: () => { view.destroyed = true; element.remove?.(); },
  };
}
