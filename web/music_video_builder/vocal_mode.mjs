// Measured vocal mode (singing vs. speaking) — Story Builder review panel.
//
// This panel is the user's control surface for the SMAD evidence:
//   * the project opt-in for using the evidence in the Scene Plan,
//   * the provider/analysis status, with the backend's exact reason when a model is not available,
//   * an explicit Analyze action,
//   * a read-only review of every scene, its basis and each approved cue's own measurement,
//   * an explicit "Use <mode>" action per scene, which routes through the host's plan-save path so the
//     user's choice becomes a manual performance that a replan keeps.
//
// It never writes the session, the story layer, a prompt, a beat or a performance on its own. Without a
// click there is no write, and an unavailable provider is reported, never worked around.

export const VOCAL_MODE_ROUTES = {
  state: "/vrgdg/music_builder/audio_affect/vocal_mode",
  analyze: "/vrgdg/music_builder/audio_affect/vocal_mode/analyze",
  preferences: "/vrgdg/music_builder/audio_affect/preferences",
};

const MODE_LABELS = {
  sung: "sung",
  spoken: "spoken",
  instrumental: "no voice",
  mixed: "mixed",
  unknown: "not established",
};

const STATUS_LABELS = {
  ok: "measured",
  low_confidence: "measured (low confidence)",
  partial: "partial cue account",
  incomplete: "cue has no usable vocal window",
  mixed: "mixed, no single performance",
  uncertain: "not established",
  insufficient_coverage: "not enough covered audio",
  short_section: "short cue needs padded analysis",
  lyric_conflict: "model found no voice; lyric text present",
};

const PERFORMANCE_LABELS = { singing: "Singing", speaking: "Speaking", no_lip_sync: "Story only", instrumental: "Instrumental" };

const text = (value) => String(value ?? "").trim();
const number = (value, fallback = 0) => {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
};

export function formatClock(us) {
  const total = Math.max(0, number(us)) / 1_000_000;
  const minutes = Math.floor(total / 60);
  const seconds = total - minutes * 60;
  return `${minutes}:${seconds.toFixed(2).padStart(5, "0")}`;
}

export function sceneModeLabel(mode) {
  return MODE_LABELS[text(mode).toLowerCase()] || "not established";
}

export function sceneStatusLabel(status) {
  return STATUS_LABELS[text(status).toLowerCase()] || "no measurement";
}

function normalizeCue(cue) {
  const value = cue && typeof cue === "object" ? cue : {};
  return {
    cueId: text(value.cue_id),
    text: text(value.text),
    startUs: number(value.start_us),
    endUs: number(value.end_us),
    mode: text(value.mode) || "unknown",
    status: text(value.status) || "uncertain",
    confidence: value.confidence === null || value.confidence === undefined ? null : number(value.confidence),
    performanceHint: text(value.performance_hint),
    reason: text(value.reason),
    method: text(value.method),
    paddingUs: number(value.padding_us),
    precisionUs: number(value.precision_us),
    limitations: Array.isArray(value.limitations) ? value.limitations.map(text).filter(Boolean) : [],
  };
}

function normalizeScene(scene) {
  const value = scene && typeof scene === "object" ? scene : {};
  const cues = Array.isArray(value.cues) ? value.cues.map(normalizeCue) : [];
  return {
    sceneId: text(value.scene_id),
    basis: text(value.basis) || "scene_windows",
    mode: text(value.mode) || "unknown",
    status: text(value.status) || "uncertain",
    reason: text(value.reason),
    confidence: value.confidence === null || value.confidence === undefined ? null : number(value.confidence),
    coverage: number(value.coverage),
    windowCount: number(value.window_count),
    cueCount: number(value.cue_count, cues.length),
    performanceHint: text(value.performance_hint),
    observation: text(value.observation_text),
    precisionUs: number(value.precision_us),
    limitations: Array.isArray(value.limitations) ? value.limitations.map(text).filter(Boolean) : [],
    complete: value.complete === true,
    partial: value.partial === true || value.complete !== true,
    binding: text(value.binding),
    bound: value.bound === true,
    cues,
  };
}

export function normalizeVocalModeState(payload) {
  const value = payload && typeof payload === "object" ? payload : {};
  const provider = value.provider && typeof value.provider === "object" ? value.provider : {};
  const record = value.record_summary && typeof value.record_summary === "object" ? value.record_summary : null;
  return {
    enabled: value.enabled === true,
    available: value.available === true,
    reason: text(value.reason),
    providerAvailable: value.provider_available === true,
    providerReason: text(value.provider_reason),
    providerCode: text(provider.code),
    providerId: text(provider.id),
    providerLabel: text(provider.label) || "SMAD speech/singing",
    analysisId: text(value.analysis_id),
    sourceFresh: value.source_fresh === true,
    reanalyzeReason: text(value.reanalyze_reason),
    windowUs: number(value.window_us),
    // Where cue timings came from, and the measurement's own precision. A 4 s window estimate is never
    // presented as frame-accurate cue timing.
    lyricSource: text(value.lyric_source),
    lyricBinding: text(value.lyric_binding),
    lyricAvailable: value.lyric_available === true,
    lyricStale: value.lyric_stale === true,
    lyricReason: text(value.lyric_reason),
    precisionUs: number(value.precision_us) || number(value.window_us) || 4_000_000,
    limitations: Array.isArray(value.limitations) ? value.limitations.map(text).filter(Boolean) : [],
    record,
    scenes: Array.isArray(value.scenes) ? value.scenes.map(normalizeScene) : [],
  };
}

/** The one status line the panel shows. An unavailable model is named, never glossed over. */
export function vocalModeStatus(state) {
  const value = state || normalizeVocalModeState({});
  if (!value.providerAvailable) {
    return {
      tone: "warn",
      text: value.providerReason
        ? `Vocal mode needs the pinned SMAD model, which is not available: ${value.providerReason}`
        : "Vocal mode needs the pinned SMAD model, which is not available in this build.",
    };
  }
  if (!value.analysisId) {
    return { tone: "muted", text: "No vocal mode analysis yet. Analyze the main audio to measure singing and speaking." };
  }
  if (!value.sourceFresh) {
    return {
      tone: "warn",
      text: value.reanalyzeReason
        ? `This analysis no longer matches the main audio: ${value.reanalyzeReason}`
        : "This analysis no longer matches the main audio. Analyze again.",
    };
  }
  if (!value.available) {
    return { tone: "warn", text: value.reason || "Vocal mode evidence is not available for these scenes." };
  }
  const measured = value.scenes.filter((scene) => scene.status === "ok" || scene.status === "low_confidence").length;
  return {
    tone: "ok",
    text: `Current analysis · ${measured} of ${value.scenes.length} scene(s) measured`
      + (value.enabled ? " · used by the Scene Plan" : " · not used by the Scene Plan (opt-in is off)"),
  };
}

function element(tag, css = "", content = "") {
  const node = document.createElement(tag);
  if (css) node.style.cssText = css;
  if (content) node.textContent = String(content);
  return node;
}

function button(label, css = "") {
  const node = element("button", `border:1px solid #334155;border-radius:6px;padding:4px 9px;font-size:11px;font-weight:800;cursor:pointer;background:#0f172a;color:#e2e8f0;${css}`);
  node.type = "button";
  node.textContent = label;
  return node;
}

const TONE_COLORS = { ok: "#22c55e", warn: "#f59e0b", muted: "#94a3b8", error: "#f87171" };

export function createVocalModeController({
  getJson,
  postJson,
  projectFolder = () => "",
  onUsePerformance = null,
  doc = null,
} = {}) {
  if (typeof getJson !== "function" || typeof postJson !== "function") {
    throw new Error("createVocalModeController needs getJson and postJson.");
  }
  const folder = () => text(typeof projectFolder === "function" ? projectFolder() : projectFolder);
  const rootDoc = () => doc || (typeof document !== "undefined" ? document : null);
  let snapshot = normalizeVocalModeState({});
  let loading = false;
  let analyzing = false;
  let saving = false;
  let error = "";
  let notice = "";
  let disposed = false;
  let measurementsExpanded = false;
  const pendingPerformance = new Map();
  const listeners = new Set();
  const mounts = new Set();

  function view() {
    return { snapshot, loading, analyzing, saving, error, notice, status: vocalModeStatus(snapshot) };
  }

  function notify() {
    for (const listener of [...listeners]) {
      if (disposed) return;
      try {
        listener(view());
      } catch (failure) {
        console.warn("[VRGDG Vocal Mode] Listener failed", failure);
      }
    }
    // A mounted section repaints itself, so a load or analyze updates the tab without a full re-render
    // (which would drop the user's scroll position and any half-typed field).
    for (const entry of [...mounts]) {
      if (disposed) return;
      // Real DOM exposes `parentNode`/`isConnected`, not `parent`. A tab re-render detaches the old holder,
      // so a section that was attached and has since left the document stops being repainted.
      const attached = Boolean(entry.node)
        && entry.node.isConnected !== false
        && Boolean(entry.node.parentNode);
      if (!attached && entry.wasAttached) {
        mounts.delete(entry);
        continue;
      }
      entry.wasAttached = attached;
      try {
        renderInto(entry.node, entry.options);
      } catch (failure) {
        console.warn("[VRGDG Vocal Mode] Section repaint failed", failure);
      }
    }
  }

  function subscribe(listener) {
    listeners.add(listener);
    return () => listeners.delete(listener);
  }

  const message = (failure, fallback) => {
    const detail = text(failure?.message || failure);
    return detail ? `${fallback} ${detail}` : fallback;
  };

  async function load() {
    if (disposed) return view();
    const project = folder();
    if (!project) {
      snapshot = normalizeVocalModeState({});
      error = "";
      notify();
      return view();
    }
    loading = true;
    error = "";
    notify();
    try {
      const payload = await getJson(`${VOCAL_MODE_ROUTES.state}?project_folder=${encodeURIComponent(project)}`);
      snapshot = normalizeVocalModeState(payload);
    } catch (failure) {
      error = message(failure, "Could not read the vocal mode state.");
    } finally {
      loading = false;
      notify();
    }
    return view();
  }

  async function analyze({ mainAudioSha256 = "" } = {}) {
    const project = folder();
    if (!project) {
      error = "Choose a project folder first.";
      notify();
      return view();
    }
    if (!snapshot.providerAvailable) {
      // No model, no workaround: name the reason and do nothing.
      error = vocalModeStatus(snapshot).text;
      notify();
      return view();
    }
    analyzing = true;
    error = "";
    notice = "";
    notify();
    try {
      const body = { project_folder: project };
      if (text(mainAudioSha256)) body.main_audio_sha256 = text(mainAudioSha256);
      const payload = await postJson(VOCAL_MODE_ROUTES.analyze, body);
      if (payload?.created === true && text(payload?.recovered_from)) {
        notice = "Analysis complete. It measured more of this audio than the previous partial analysis, which "
          + "is kept for inspection.";
      } else if (payload?.created === true) {
        notice = "Analysis complete. Review the measured scenes below.";
      } else {
        notice = text(payload?.reason)
          || "This audio was already analysed; the existing record was reused.";
      }
      await load();
    } catch (failure) {
      error = message(failure, "The vocal mode analysis failed.");
    } finally {
      analyzing = false;
      notify();
    }
    return view();
  }

  async function setEnabled(enabled) {
    const project = folder();
    if (!project || saving) return view();
    saving = true;
    error = "";
    notify();
    try {
      // Only this preference is written. No analysis is started, and no scene or prompt is touched.
      await postJson(VOCAL_MODE_ROUTES.preferences, {
        project_folder: project,
        use_vocal_mode_in_story_build: enabled === true,
      });
      snapshot = { ...snapshot, enabled: enabled === true };
      notice = enabled === true
        ? "The Scene Plan may now use measured vocal mode as evidence."
        : "The Scene Plan no longer uses measured vocal mode.";
    } catch (failure) {
      error = message(failure, "Could not save the vocal mode preference.");
    } finally {
      saving = false;
      notify();
    }
    return view();
  }

  async function usePerformance(sceneId, hint) {
    if (typeof onUsePerformance !== "function") return view();
    if (!PERFORMANCE_LABELS[text(hint)]) return view();
    saving = true;
    error = "";
    notify();
    try {
      await onUsePerformance(text(sceneId), text(hint));
      pendingPerformance.delete(text(sceneId));
      notice = `Saved "Use ${PERFORMANCE_LABELS[text(hint)]}" for that scene as your own choice.`;
    } catch (failure) {
      error = message(failure, "Could not save the performance.");
    } finally {
      saving = false;
      notify();
    }
    return view();
  }

  function cueRow(cue) {
    const row = element("div", "display:flex;gap:6px;font-size:11px;color:#cbd5e1;line-height:1.4;");
    const when = `${formatClock(cue.startUs)}-${formatClock(cue.endUs)}`;
    const label = `${when} · ${sceneModeLabel(cue.mode)} · ${sceneStatusLabel(cue.status)}`;
    row.append(element("span", "color:#94a3b8;white-space:nowrap;", label));
    if (cue.method === "cue_silence_padding") row.append(element("span", "color:#94a3b8;", "silence-padded"));
    if (cue.text) row.append(element("span", "color:#e2e8f0;", `“${cue.text}”`));
    return row;
  }

  function sceneRow(scene, numberById, currentPerformance) {
    const card = element("section", "border:1px solid #1e293b;border-radius:8px;padding:7px 9px;margin:6px 0;background:#0b1220;");
    const heading = element("div", "display:flex;gap:8px;align-items:center;font-size:12px;font-weight:800;color:#e2e8f0;");
    const label = numberById?.[scene.sceneId] ? `Scene ${numberById[scene.sceneId]}` : scene.sceneId || "Scene";
    heading.append(element("span", "", label));
    heading.append(element("span", "font-weight:700;color:#93c5fd;", sceneModeLabel(scene.mode)));
    heading.append(element("span", "font-weight:600;color:#94a3b8;", sceneStatusLabel(scene.status)));
    const basis = scene.basis === "approved_cues"
      ? `from ${scene.cueCount} approved cue(s)`
      : "whole scene (no timed lyrics)";
    heading.append(element("span", "font-weight:600;color:#64748b;", basis));
    if (scene.partial) {
      heading.append(element("span", "font-weight:900;color:#fbbf24;", "INCOMPLETE"));
    }
    card.append(heading);
    const detail = `covered ${Math.round(scene.coverage * 100)}%`
      + (scene.confidence === null ? "" : ` · mean class confidence ${scene.confidence.toFixed(2)}`)
      + ` · ${scene.windowCount} window(s)`;
    card.append(element("div", "font-size:11px;color:#94a3b8;", detail));
    if (scene.cues.length) {
      card.append(element("div", "font-size:11px;color:#64748b;",
        "measured on 4 s windows: long-cue estimates include surrounding context; short cues use the exact cue "
        + "with silence padding. Neither method proves a vocal boundary or classification."));
    }
    if (scene.reason) card.append(element("div", "font-size:11px;color:#94a3b8;font-style:italic;", scene.reason));
    for (const cue of scene.cues) card.append(cueRow(cue));
    const actions = element("div", "display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:6px;");
    const selectLabel = element("label", "font-size:11px;color:#cbd5e1;display:flex;gap:6px;align-items:center;", "Scene performance");
    const select = element("select", "background:#0f172a;color:#e2e8f0;border:1px solid #475569;border-radius:6px;padding:4px 8px;font-size:12px;");
    select.setAttribute("aria-label", `${numberById?.[scene.sceneId] ? `Scene ${numberById[scene.sceneId]}` : "Scene"} performance override`);
    const initial = pendingPerformance.get(scene.sceneId) || currentPerformance || scene.performanceHint || "";
    const placeholder = element("option", "", "Select performance");
    placeholder.value = "";
    select.append(placeholder);
    for (const [value, name] of Object.entries(PERFORMANCE_LABELS)) {
      const option = element("option", "", name);
      option.value = value;
      select.append(option);
    }
    select.value = PERFORMANCE_LABELS[initial] ? initial : "";
    const action = button("Save choice");
    action.disabled = saving || !select.value;
    select.disabled = saving;
    select.onchange = () => {
      pendingPerformance.set(scene.sceneId, select.value);
      action.disabled = !select.value;
    };
    action.onclick = () => { usePerformance(scene.sceneId, select.value); };
    selectLabel.append(select);
    actions.append(selectLabel, action);
    if (!scene.performanceHint) actions.append(element("span", "font-size:11px;color:#64748b;", "No single measured consensus."));
    else if (currentPerformance) actions.append(element("span", "font-size:11px;color:#64748b;", "Manual choice saved."));
    else actions.append(element("span", "font-size:11px;color:#64748b;", "Measured choice preselected; save to override."));
    card.append(actions);
    return card;
  }

  /** Build the panel element for one render of the Scenes tab. State lives in this controller. */
  function buildSection({ numberById = {}, scenes = null, manualPerformance = {} } = {}) {
    rootDoc();
    const current = view();
    const section = element("section", "margin:10px 0;padding:10px;border:1px solid #1e3a5f;border-radius:10px;background:#0a1424;");
    const title = element("div", "display:flex;gap:8px;align-items:center;font-size:13px;font-weight:900;color:#e2e8f0;");
    title.append(element("span", "", "Vocal mode (measured singing vs. speaking)"));
    section.append(title);
    const status = vocalModeStatus(snapshot);
    const statusLine = element("div", "font-size:11px;line-height:1.45;margin:4px 0;", status.text);
    statusLine.style.color = TONE_COLORS[status.tone] || TONE_COLORS.muted;
    statusLine.setAttribute("role", status.tone === "warn" ? "alert" : "status");
    section.append(statusLine);

    const toggleRow = element("label", "display:flex;gap:6px;align-items:center;font-size:11px;color:#cbd5e1;margin:6px 0;");
    const toggle = element("input");
    toggle.type = "checkbox";
    toggle.checked = snapshot.enabled === true;
    toggle.disabled = saving;
    toggle.onchange = () => { setEnabled(toggle.checked); };
    toggleRow.append(toggle, element("span", "", "Use measured vocal mode in the Scene Plan"));
    section.append(toggleRow);

    const actions = element("div", "display:flex;gap:8px;align-items:center;margin:6px 0;");
    const analyzeButton = button(analyzing ? "Analyzing…" : "Analyze vocal mode");
    analyzeButton.disabled = analyzing || !snapshot.providerAvailable || !folder();
    analyzeButton.title = snapshot.providerAvailable
      ? "Measure the main audio with the pinned SMAD model. Writes only an analysis record."
      : status.text;
    analyzeButton.onclick = () => { analyze(); };
    actions.append(analyzeButton);
    const refresh = button("Refresh");
    refresh.disabled = loading;
    refresh.onclick = () => { load(); };
    actions.append(refresh);
    section.append(actions);

    if (error) {
      const errorLine = element("div", "font-size:11px;color:#fecaca;margin:4px 0;", error);
      errorLine.setAttribute("role", "alert");
      section.append(errorLine);
    } else if (notice) {
      section.append(element("div", "font-size:11px;color:#bae6fd;margin:4px 0;", notice));
    }

    if (!snapshot.providerAvailable) {
      section.append(element("div", "font-size:11px;color:#94a3b8;line-height:1.45;margin-top:6px;",
        "The panel stays available so the opt-in and the reason remain visible; analysis cannot run until the "
        + "pinned model is installed."));
      return section;
    }
    if (!snapshot.analysisId) {
      section.append(element("div", "font-size:11px;color:#94a3b8;margin-top:6px;",
        "Nothing has been measured yet. Analyze the main audio to review the scenes."));
      return section;
    }
    if (!snapshot.sourceFresh) {
      section.append(element("div", "font-size:11px;color:#94a3b8;margin-top:6px;",
        "The saved audio changed, so this analysis is not shown against the scenes. Analyze again."));
      return section;
    }
    const record = snapshot.record
      ? `Analysis ${snapshot.analysisId.slice(0, 16)}… · ${snapshot.record.status || ""} · `
        + `${snapshot.record.window_count || 0} windows of ${(snapshot.windowUs || 4_000_000) / 1_000_000} s`
      : `Analysis ${snapshot.analysisId.slice(0, 16)}…`;
    section.append(element("div", "font-size:11px;color:#64748b;margin:4px 0;", record));
    const lyricLabel = snapshot.lyricSource === "timing_stems_snapshot"
      ? "Cue timings from the approved Timing Stems snapshot"
      : snapshot.lyricSource === "builder_lyric_cue_map"
        ? "Cue timings from the saved lyric cue map"
        : "No approved timed lyric cues are in use";
    section.append(element("div", "font-size:11px;color:#64748b;margin:2px 0;", lyricLabel));
    if (snapshot.lyricStale) {
      section.append(element("div", "font-size:11px;color:#fbbf24;margin:2px 0;",
        "The approved timing was made for different audio, so no cue evidence is used (not the approval's "
        + "cues and not the saved lyric cue map). Re-approve the timing for the current song to restore it."));
    } else if (snapshot.lyricBinding && snapshot.lyricBinding !== "verified") {
      section.append(element("div", "font-size:11px;color:#fbbf24;margin:2px 0;",
        "Cue timings are provisional: this project records no audio hash for the saved cue map, so it cannot "
        + "be proven to belong to the current audio. No scene-wide performance is offered from them."));
    }
    if (!snapshot.lyricAvailable && snapshot.lyricReason) {
      section.append(element("div", "font-size:11px;color:#94a3b8;margin:2px 0;",
        `Whole-scene measurement only: ${snapshot.lyricReason}`));
    }
    if (snapshot.limitations.length) {
      const limits = element("details", "margin:4px 0;font-size:11px;color:#94a3b8;");
      limits.append(element("summary", "cursor:pointer;", "How precise is this?"));
      for (const line of snapshot.limitations) limits.append(element("div", "margin-top:2px;", line));
      section.append(limits);
    }
    const list = element("details", "margin-top:6px;");
    list.open = measurementsExpanded;
    list.ontoggle = () => { measurementsExpanded = list.open; };
    const rows = Array.isArray(scenes) && scenes.length
      ? scenes.map((scene) => snapshot.scenes.find((item) => item.sceneId === text(scene.id || scene.scene_id)))
        .filter(Boolean)
      : snapshot.scenes;
    list.append(element("summary", "cursor:pointer;color:#cbd5e1;font-size:12px;font-weight:800;", `Scene measurements (${rows.length})`));
    if (!rows.length) {
      list.append(element("div", "font-size:11px;color:#94a3b8;", "No saved scene segments are available to review."));
    }
    for (const scene of rows) list.append(sceneRow(scene, numberById, manualPerformance[scene.sceneId]));
    section.append(list);
    return section;
  }

  function dispose() {
    disposed = true;
    mounts.clear();
    listeners.clear();
  }

  function renderInto(node, options) {
    // Real DOM `children` is a read-only HTMLCollection: clearing it by assignment throws in a module
    // (strict mode). `replaceChildren` is the supported way to swap the panel's contents in place.
    const fresh = buildSection(options);
    if (typeof node.replaceChildren === "function") {
      node.replaceChildren(fresh);
      return;
    }
    // Test doubles without `replaceChildren` expose a plain array; only then is assignment correct.
    if (Array.isArray(node.children) && typeof node.removeChild !== "function") {
      node.children = [];
    } else {
      while (node.firstChild) node.removeChild(node.firstChild);
    }
    node.appendChild(fresh);
  }

  /** Mount the panel into a container and keep it repainting as state changes. */
  function mount(node, options = {}) {
    const entry = { node, options };
    mounts.add(entry);
    renderInto(node, options);
    return () => mounts.delete(entry);
  }

  return { view, load, analyze, setEnabled, usePerformance, buildSection, mount, subscribe, dispose };
}
