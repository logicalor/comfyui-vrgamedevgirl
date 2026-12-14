// Audio Affect review UI tests: the pure view model, the controller with fake API/DOM, and the Story
// Builder integration. No browser, no network, no analysis: every response below is synthetic.
//
// Run: node --test tests/audio_affect_ui.mjs
import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { test } from "node:test";

// ComfyUI's own scripts are not available outside the browser.
registerHooks({
  resolve(specifier, context, nextResolve) {
    if (/scripts\/(app|api)\.js$/.test(specifier)) {
      return { url: "data:text/javascript,export const app = {}; export const api = (globalThis.fakeComfyApi ||= {});", shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
  load(url, context, nextLoad) {
    if (url.includes("/web/") && url.endsWith(".js")) return { ...nextLoad(url, { ...context, format: "module" }), format: "module" };
    return nextLoad(url, context);
  },
});

class FakeElement {
  constructor(tagName) {
    this.tagName = String(tagName).toUpperCase();
    this.children = [];
    this.style = { cssText: "" };
    this.dataset = {};
    this.listeners = {};
    this.value = "";
    this.parent = null;
    this.ownText = "";
    this.id = "";
    this.title = "";
    this.disabled = false;
    this.checked = false;
    this.type = "";
    this.placeholder = "";
  }
  append(...nodes) {
    for (const node of nodes) {
      const child = typeof node === "string" ? Object.assign(new FakeElement("#text"), { ownText: node }) : node;
      child.parent = this;
      this.children.push(child);
    }
  }
  appendChild(node) { this.append(node); return node; }
  insertBefore(node) { this.append(node); return node; }
  remove() { if (this.parent) this.parent.children = this.parent.children.filter((child) => child !== this); }
  set textContent(value) { this.children = []; this.ownText = String(value); }
  get textContent() { return this.ownText + this.children.map((child) => child.textContent).join(""); }
  set innerHTML(value) { this.children = []; this.ownText = String(value).replace(/<[^>]+>/g, " "); }
  get innerHTML() { return this.ownText; }
  get options() { return this.children.filter((child) => child.tagName === "OPTION"); }
  get selectedOptions() { return this.options.filter((option) => option.value === this.value); }
  addEventListener(name, handler) { (this.listeners[name] ||= []).push(handler); }
  removeEventListener() {}
  setAttribute(name, value) { this[name] = value; }
  getAttribute(name) { return this[name]; }
  querySelector() { return null; }
  querySelectorAll() { return []; }
  closest() { return null; }
  focus() { this.focused = true; }
  click() { this.onclick?.(); }
  all() { return [this, ...this.children.flatMap((child) => child.all())]; }
}

const fakeDocument = {
  body: new FakeElement("body"),
  head: new FakeElement("head"),
  createElement: (tag) => new FakeElement(tag),
  createElementNS: (_ns, tag) => new FakeElement(tag),
  createTextNode: (text) => Object.assign(new FakeElement("#text"), { ownText: String(text) }),
  getElementById: () => null,
  addEventListener() {},
  activeElement: null,
};
globalThis.HTMLElement = FakeElement;
globalThis.document = fakeDocument;
globalThis.window = globalThis;
globalThis.addEventListener = () => {};
globalThis.dispatchEvent = () => true;
globalThis.localStorage = { getItem: () => null, setItem() {} };

const {
  AUDIO_AFFECT_ROUTES, createAudioAffectController, normalizeAudioAffectState, providerOptions,
  sceneAffectEvidence, signalPoints, contextPoints,
  normalizeLyricAlignment, lyricCuesForScene, lyricCueSummary, normalizeMusicalBrief,
} = await import("../web/music_video_builder/audio_affect.mjs");

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));
const textOf = (node) => node.textContent;

// ---------------------------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------------------------

const HASH = "a".repeat(64);
const PROVIDERS = [
  { id: "local_signal", label: "Local signal analyzer", available: true, reason: "" },
  { id: "music2emo", label: "Music2Emotion", available: false, reason: "Not implemented in this slice." },
];

function statePayload({
  prefs = {}, record = null, sourceFresh = true, runningJob = null, vocalJoined = false,
  source = { available: true, basename: "song.wav", content_sha256: HASH, duration_us: 30_000_000, sample_rate: 44100 },
  jobs = null, history = null,
} = {}) {
  return {
    ok: true,
    project_folder: "C:/proj",
    preferences: {
      provider_id: "local_signal", include_vocal: false, use_affect_in_story_build: false,
      preferences_revision: 1, signal_version: "s1", ...prefs,
    },
    current: {
      main_analysis_id: record?.analysis_id || "",
      vocal_analysis_id: null,
      preferences_revision: 1,
    },
    main_record: record,
    main_error: "",
    vocal_error: "",
    source,
    source_fresh: sourceFresh,
    vocal_joined: vocalJoined,
    history: history || (record ? [{ analysis_id: record.analysis_id, created_at: "2026-12-11T10:00:00Z", status: record.status, kind: "main", main_audio_sha256: HASH }] : []),
    jobs: jobs || (runningJob ? [runningJob] : []),
    providers: PROVIDERS,
  };
}

function recordFixture({ context = [] } = {}) {
  return {
    analysis_id: "main_1234567890abcdef",
    status: "complete",
    source: { main_audio_sha256: HASH, main_audio_duration_us: 30_000_000 },
    signal_windows: [
      { start_us: 0, end_us: 1_000_000, local: { rms: 0.1, onset_density: 1, attack: 0.2 }, coverage: { valid_signal_frames: 1 } },
      { start_us: 1_000_000, end_us: 2_000_000, local: { rms: 0.3, onset_density: 2, attack: 0.5 }, coverage: { valid_signal_frames: 1 } },
      { start_us: 2_000_000, end_us: 3_000_000, local: { rms: 0.2, onset_density: 0, attack: 0.1 }, coverage: { valid_signal_frames: 0 } },
    ],
    context_windows: context,
    warnings: [],
    errors: [],
  };
}

function sceneEntry({ sceneId = "seg_1", quality = "partial", contextRatio = 0, signalRatio = 0.8 } = {}) {
  return {
    scene_id: sceneId,
    start_us: 0,
    end_us: 5_000_000,
    context: { status: "insufficient_coverage", valence_native_mean: null, arousal_native_mean: null },
    local_intensity: { mean: 0.5, p05: 0.1, p95: 0.9, trend: "stable", endpoint_delta: 0.02, trend_window_count: 2 },
    coverage: { context_ratio: contextRatio, signal_ratio: signalRatio, quality },
    observation_text: "Observed audio affect (estimated, non-binding): no modeled context coverage; local intensity is stable.",
  };
}

function musicalBriefFixture() {
  return {
    available: true,
    reason: "",
    analysis_id: "main_1234567890abcdef",
    brief_text: "Track overview\nvalence 5.20, arousal 7.10; intensity 0.28→0.61; mood themes dark (0.84), energetic (0.76).\n\nOpening 0:00.0–0:10.0; valence 5.10, arousal 6.80; V rising (+0.30); intensity 0.28→0.61 (rising; mean 0.44).\n\nNotable moments\n• 1:42.0 — modeled arousal peaks at 7.80 on the native 1–9 scale.\n\nArc reading: restraint building toward release. Ending intensity 0.61 exceeds opening 0.28.\n\nCreative options (not rules)\n• Let pressure accumulate toward 1:42.0.\n• Use the final section for release or deliberate contrast.\n\nModel estimates only · context coverage 100%, signal coverage 100%.",
    track_summary: "valence 5.20, arousal 7.10; mood themes dark (0.84), energetic (0.76).",
    arc_hint: "restraint building toward release",
    arc_rationale: "Ending intensity 0.61 exceeds opening 0.28.",
    creative_implications: ["Let pressure accumulate toward 1:42.0.", "Use the final section for release or deliberate contrast."],
    notable_moments: [{ kind: "arousal_peak", start_us: 102_000_000, text: "1:42.0 — modeled arousal peaks at 7.80 on the native 1–9 scale." }],
    structure: {
      source: "llm_inferred",
      reason: "",
      sections: [
        { label: "Verse", start_us: 0, end_us: 10_000_000, rationale: "Restrained lyric setup" },
        { label: "Chorus lift", start_us: 10_000_000, end_us: 20_000_000, rationale: "Rising intensity" },
        { label: "Coda", start_us: 20_000_000, end_us: 30_000_000, rationale: "Release" },
      ],
    },
    mood_top: [{ label: "energetic", score: 0.8 }],
    coverage: { context_ratio: 0.9, signal_ratio: 1 },
    sections: [
      { label: "Opening", start_us: 0, end_us: 10_000_000, summary: "Opening 0:00.0–0:10.0; valence 5.10, arousal 6.80; V rising (+0.30); intensity 0.28→0.61 (rising; mean 0.44).", evidence: { observation_text: "restrained" } },
      { label: "Middle", start_us: 10_000_000, end_us: 20_000_000, summary: "Middle 0:10.0–0:20.0; valence 5.30, arousal 7.20; intensity 0.44→0.72 (rising; mean 0.58).", evidence: { observation_text: "building" } },
      { label: "Ending", start_us: 20_000_000, end_us: 30_000_000, summary: "Ending 0:20.0–0:30.0; valence 5.00, arousal 7.00; intensity 0.72→0.61 (falling; mean 0.66).", evidence: { observation_text: "release" } },
    ],
    lyric_approval: { approved: false, code: "NO_APPROVAL" },
  };
}

function alignmentFixture() {
  return {
    musical_brief: musicalBriefFixture(),
    approved: true,
    available: true,
    reason: "",
    story_build_enabled: true,
    approval: { revision: "approval-v1", cue_count: 2 },
    audio: { content_sha256: HASH, duration_us: 30_000_000 },
    analysis_id: "main_1234567890abcdef",
    source_fresh: true,
    vocal_fresh: true,
    cues: [
      {
        cue_id: "c0001", position: 1, start_us: 1_000_000, end_us: 3_000_000,
        text: "first line", stem_label: "Lead", words_status: "complete",
        words: [
          { start_us: 1_000_000, end_us: 1_800_000, text: "first" },
          { start_us: 2_000_000, end_us: 2_900_000, text: "line" },
        ],
        evidence: {
          status: "ok",
          observation_text: "Observed audio affect (estimated, non-binding): high-valence, high-activity surrounding context; local intensity rises.",
          context: { status: "ok", valence_native_mean: 6.0, arousal_native_mean: 7.0 },
          local_intensity: { trend: "rising", mean: 0.6 },
          coverage: { context_ratio: 1, signal_ratio: 0.8, quality: "partial" },
        },
      },
      {
        cue_id: "c0002", position: 2, start_us: 4_000_000, end_us: 6_000_000,
        text: "second line", stem_label: "Lead", words_status: "complete", words: [],
        evidence: {
          status: "insufficient_coverage", observation_text: "",
          context: {}, local_intensity: {}, coverage: { quality: "insufficient_coverage" },
        },
      },
    ],
    scenes: [{
      scene_id: "seg_1", start_us: 0, end_us: 6_000_000, cue_ids: ["c0001", "c0002"],
      evidence: { observation_text: "Observed audio affect (estimated, non-binding): high-valence, high-activity surrounding context; local intensity rises." },
    }],
  };
}

function fakeApi({ state = () => statePayload(), scenes = () => ({ ok: true, enabled: false, scenes: [] }), alignment = null, preferences = null, analyze = null, cancel = null } = {}) {
  const calls = [];
  const getJson = async (url) => {
    calls.push({ method: "GET", url });
    if (url.includes(AUDIO_AFFECT_ROUTES.state)) {
      const result = state(calls) ?? statePayload();
      if (result instanceof Error) throw result;
      return result;
    }
    if (url.includes(AUDIO_AFFECT_ROUTES.lyricAlignment)) {
      const result = alignment?.(calls) ?? {
        approved: false, available: false, reason: "No approved lyric timing in this fixture.",
        approval: { code: "NO_APPROVAL" }, cues: [], scenes: [],
      };
      if (result instanceof Error) throw result;
      return result;
    }
    if (url.includes(AUDIO_AFFECT_ROUTES.scenes)) {
      const result = scenes(calls);
      if (result instanceof Error) throw result;
      return result;
    }
    throw new Error(`Unexpected GET ${url}`);
  };
  const postJson = async (url, body) => {
    calls.push({ method: "POST", url, body });
    let result = null;
    if (url.includes(AUDIO_AFFECT_ROUTES.preferences)) result = preferences?.(body, calls);
    else if (url.includes(AUDIO_AFFECT_ROUTES.analyze)) result = analyze?.(body, calls);
    else if (url.includes(AUDIO_AFFECT_ROUTES.cancel)) result = cancel?.(body, calls);
    if (result instanceof Error) throw result;
    if (!result) throw new Error(`Unexpected POST ${url}`);
    return result;
  };
  return { calls, getJson, postJson };
}

function apiError(code, message, details = {}) {
  return Object.assign(new Error(message), { data: { ok: false, code, error: message, details } });
}

function fakeScheduler() {
  let nextId = 1;
  const pending = new Map();
  return {
    pending,
    setTimeout(fn, ms) { const id = nextId++; pending.set(id, { fn, ms }); return id; },
    clearTimeout(id) { pending.delete(id); },
    async run() {
      const items = [...pending.entries()];
      pending.clear();
      for (const [, item] of items) await item.fn();
      await tick();
    },
  };
}

function mount(controller, options = {}) {
  const mountPoint = new FakeElement("div");
  mountPoint.append(controller.renderSongSection(options));
  return mountPoint;
}

const findByText = (root, text) => root.all().find((node) => node.textContent.trim() === text);
const allButtons = (root) => root.all().filter((node) => node.tagName === "BUTTON");

// ---------------------------------------------------------------------------------------------
// Pure view model
// ---------------------------------------------------------------------------------------------

test("state normalization keeps explicit opt-out and missing-analysis facts", () => {
  const snapshot = normalizeAudioAffectState(statePayload());
  assert.equal(snapshot.optedIn, false);
  assert.equal(snapshot.hasAnalysis, false);
  assert.equal(snapshot.sourceFresh, true);
  assert.equal(snapshot.source.available, true);
  assert.equal(snapshot.preferences.provider_id, "local_signal");
  assert.equal(snapshot.mainRecord, null);
  assert.equal(snapshot.runningJob, null);
});

test("providers mark future models unavailable and keep a stored future provider visible", () => {
  const snapshot = normalizeAudioAffectState(statePayload({ prefs: { provider_id: "music2emo" } }));
  const info = providerOptions(snapshot);
  assert.equal(info.selectedAvailable, false);
  assert.equal(info.selected, "music2emo");
  assert.deepEqual(info.options.filter((option) => option.disabled).map((option) => option.value), ["music2emo"]);
  assert.match(info.selectedReason, /Not implemented/);
});

test("signal points use the backend p05-p95 relative RMS and skip windows with no valid frames", () => {
  const points = signalPoints(recordFixture());
  assert.equal(points.count, 2);
  assert.deepEqual(points.points.map((point) => point.rmsRelative), [0, 1]);
  assert.deepEqual(points.rmsAbsoluteRange.map((value) => Number(value.toFixed(4))), [0.1, 0.3]);
  assert.equal(Number(points.rmsP05P95[0].toFixed(4)), 0.11, "p05 of the two window RMS values");
  assert.equal(Number(points.rmsP05P95[1].toFixed(4)), 0.29, "p95 of the two window RMS values");
  assert.equal(points.points[1].center, 1.5);
});

test("the chart normalization is the same p05-p95 scale the backend uses", () => {
  const points = signalPoints({
    signal_windows: [0.1, 0.2, 0.3].map((rms, index) => ({
      start_us: index * 1_000_000, end_us: (index + 1) * 1_000_000,
      local: { rms, onset_density: 0, attack: 0 }, coverage: { valid_signal_frames: 1 },
    })),
  });
  assert.equal(Number(points.rmsP05P95[0].toFixed(4)), 0.11);
  assert.equal(Number(points.rmsP05P95[1].toFixed(4)), 0.29);
  assert.deepEqual(points.points.map((point) => Number(point.rmsRelative.toFixed(3))), [0, 0.5, 1]);
});

test("jobs and the latest job are ordered by their own timestamps, not the analysis hash", () => {
  const jobs = [
    { analysis_id: "main_" + "a".repeat(64), run_id: "1".repeat(32), status: "complete", started_at: "2026-01-01T00:00:00Z" },
    { analysis_id: "main_" + "f".repeat(64), run_id: "2".repeat(32), status: "complete", started_at: "2026-03-01T00:00:00Z" },
    { analysis_id: "main_" + "b".repeat(64), run_id: "3".repeat(32), status: "complete", started_at: "2026-02-01T00:00:00Z" },
  ];
  const snapshot = normalizeAudioAffectState(statePayload({ jobs, history: [
    { analysis_id: "main_" + "f".repeat(64), created_at: "2026-03-01T00:00:00Z", status: "complete", kind: "main" },
    { analysis_id: "main_" + "a".repeat(64), created_at: "2026-01-01T00:00:00Z", status: "complete", kind: "main" },
  ] }));
  assert.equal(snapshot.latestJob.analysis_id, "main_" + "f".repeat(64));
  assert.equal(snapshot.latestJob.run_id, "2".repeat(32), "the per-run id is preserved in the job view");
  assert.deepEqual(snapshot.jobs.map((job) => job.started_at), [
    "2026-03-01T00:00:00Z", "2026-02-01T00:00:00Z", "2026-01-01T00:00:00Z",
  ]);
  assert.deepEqual(snapshot.history.map((entry) => entry.analysis_id), ["main_" + "f".repeat(64), "main_" + "a".repeat(64)],
    "the backend's newest-first history order is preserved");
});

test("context points map native 1-9 to a display -1..1 and ignore invalid frames", () => {
  const record = recordFixture({ context: [
    { start_us: 0, end_us: 1_000_000, context: { valence_native: 5, arousal_native: 9 }, coverage: { valid_model_frames: 1 } },
    { start_us: 1_000_000, end_us: 2_000_000, context: { valence_native: 1, arousal_native: 5 }, coverage: { valid_model_frames: 0 } },
  ] });
  const points = contextPoints(record);
  assert.equal(points.length, 1);
  assert.deepEqual([points[0].valence, points[0].arousal], [0, 1]);
});

test("scene evidence never invents zero coverage or a mood, and names every state", () => {
  const missing = sceneAffectEvidence(null);
  assert.equal(missing.state, "missing");
  assert.match(missing.lines[0], /No Audio Affect evidence/);

  const entry = sceneEntry({ quality: "uncalibrated", contextRatio: 1, signalRatio: 1 });
  delete entry.coverage.context_ratio;
  const model = sceneAffectEvidence(entry);
  assert.ok(model.chips.some((chip) => chip.label.includes("Context coverage not reported")));
  assert.ok(model.chips.some((chip) => /Uncalibrated/.test(chip.label)));
  assert.ok(model.lines.some((line) => /No modeled context evidence/.test(line)));
  assert.ok(model.lines.some((line) => /never overwrites the accepted mood/.test(line)));
  assert.equal(model.lines.some((line) => /valence 0\.00/.test(line)), false);
});

// ---------------------------------------------------------------------------------------------
// Song section: initial state, preferences, analyze, poll, cancel, errors
// ---------------------------------------------------------------------------------------------

test("song section starts in an explicit opt-out with no analysis and no automatic run", async () => {
  const api = fakeApi();
  const controller = createAudioAffectController({ ...api, projectFolder: () => "C:/proj", scheduler: fakeScheduler() });
  const root = mount(controller, { segments: [{ id: "seg_1", start: 0, end: 5 }] });
  await tick();
  const text = textOf(root);
  assert.match(text, /Audio Affect \(experimental\)/);
  assert.match(text, /No Audio Affect analysis has been run/);
  assert.equal(root.all().some((node) => node.getAttribute?.("role") === "status"), true);
  const boxes = root.all().filter((node) => node.type === "checkbox");
  assert.equal(boxes.length, 2);
  assert.deepEqual(boxes.map((box) => box.checked), [false, false], "include-vocal and Story Build default to off");
  assert.equal(api.calls.filter((call) => call.url.includes("/analyze")).length, 0, "nothing is analyzed on render");
  const analyze = findByText(root, "Analyze Audio Affect");
  assert.equal(analyze.disabled, false);
  controller.destroy();
});

test("preferences save on their own and never start an analysis", async () => {
  let prefs = { provider_id: "local_signal", include_vocal: false, use_affect_in_story_build: false, preferences_revision: 1 };
  const api = fakeApi({
    preferences: (body) => {
      prefs = { ...prefs, ...body, preferences_revision: prefs.preferences_revision + 1 };
      return { ok: true, preferences: prefs, providers: PROVIDERS };
    },
  });
  const controller = createAudioAffectController({ ...api, projectFolder: () => "C:/proj", scheduler: fakeScheduler() });
  const root = mount(controller);
  await tick();
  const boxes = root.all().filter((node) => node.type === "checkbox");
  boxes[1].checked = true;
  await boxes[1].onchange();
  assert.match(textOf(root), /no prompt, beat or mood is rewritten/);
  boxes[0].checked = true;
  await boxes[0].onchange();
  const posts = api.calls.filter((call) => call.method === "POST");
  assert.deepEqual(posts.map((call) => Object.keys(call.body).sort()), [
    ["project_folder", "use_affect_in_story_build"].sort(),
    ["include_vocal", "project_folder"].sort(),
  ]);
  assert.equal(posts[0].body.use_affect_in_story_build, true);
  assert.equal(posts[1].body.include_vocal, true);
  assert.equal(api.calls.filter((call) => call.url.includes("/analyze")).length, 0);
  assert.match(textOf(root), /Preferences saved/);
  controller.destroy();
});

test("choosing an unavailable provider is refused before any request", async () => {
  const api = fakeApi();
  const controller = createAudioAffectController({ ...api, projectFolder: () => "C:/proj", scheduler: fakeScheduler() });
  const root = mount(controller);
  await tick();
  const select = root.all().find((node) => node.tagName === "SELECT");
  assert.equal(select.options.find((option) => option.value === "music2emo").disabled, true);
  select.value = "music2emo";
  await select.onchange();
  assert.equal(api.calls.filter((call) => call.method === "POST").length, 0);
  assert.match(textOf(root), /not implemented yet/);
  controller.destroy();
});

test("analyze posts the project and the current hash once, and no duplicate job is started", async () => {
  const runningJob = {
    analysis_id: "main_job_1", status: "running", started_at: "2026-12-11T10:00:00Z",
    source_hashes: { main_audio_sha256: HASH }, result: { phase: "measuring" }, error: "",
  };
  let stateCalls = 0;
  const api = fakeApi({
    state: () => {
      stateCalls += 1;
      return statePayload({ runningJob: stateCalls > 1 ? runningJob : null });
    },
    analyze: () => ({ ok: true, job: runningJob, analysis_id: "main_job_1", providers: PROVIDERS }),
  });
  const scheduler = fakeScheduler();
  const controller = createAudioAffectController({ ...api, projectFolder: () => "C:/proj", scheduler });
  const root = mount(controller);
  await tick();
  const analyze = findByText(root, "Analyze Audio Affect");
  await analyze.onclick();
  await tick();
  const posts = api.calls.filter((call) => call.url.includes("/analyze"));
  assert.equal(posts.length, 1);
  assert.deepEqual(posts[0].body, {
    project_folder: "C:/proj", main_audio_sha256: HASH, provider_id: "local_signal", include_vocal: false,
  });
  assert.match(textOf(root), /is running/);
  assert.equal(findByText(root, "Analyze Audio Affect").disabled, true);
  await controller.analyze();
  assert.equal(api.calls.filter((call) => call.url.includes("/analyze")).length, 1, "a second call is ignored");
  assert.equal(scheduler.pending.size, 1, "one poll is scheduled");
  controller.destroy();
  assert.equal(scheduler.pending.size, 0, "destroy clears the poll");
});

test("polling refreshes the job, stops on completion and invalidates scene evidence", async () => {
  let running = false;
  const runningJob = {
    analysis_id: "main_job_1", status: "running", started_at: "2026-12-11T10:00:00Z",
    source_hashes: { main_audio_sha256: HASH }, result: { phase: "measuring" }, error: "",
  };
  const api = fakeApi({
    state: () => (running
      ? statePayload({ runningJob })
      : statePayload({ record: recordFixture() })),
    analyze: () => { running = true; return { ok: true, job: runningJob, providers: PROVIDERS }; },
  });
  const scheduler = fakeScheduler();
  const controller = createAudioAffectController({ ...api, projectFolder: () => "C:/proj", scheduler });
  const root = mount(controller);
  await tick();
  await controller.analyze();
  assert.equal(scheduler.pending.size, 1);
  running = false;
  await scheduler.run();
  assert.match(textOf(root), /A current analysis is available/);
  assert.equal(scheduler.pending.size, 0, "no poll remains after the job completes");
  assert.equal(controller.scenes, null, "scenes are refetched only when the Scenes tab asks");
  controller.destroy();
});

test("a reopened window resumes polling an already-running job without starting a new one", async () => {
  const runningJob = {
    analysis_id: "main_job_1", status: "running", started_at: "2026-12-11T10:00:00Z",
    source_hashes: { main_audio_sha256: HASH }, result: {}, error: "",
  };
  const api = fakeApi({ state: () => statePayload({ runningJob }) });
  const scheduler = fakeScheduler();
  const controller = createAudioAffectController({ ...api, projectFolder: () => "C:/proj", scheduler });
  const root = mount(controller);
  await tick();
  assert.equal(scheduler.pending.size, 1, "the running job is polled");
  assert.equal(api.calls.filter((call) => call.url.includes("/analyze")).length, 0, "no analysis is restarted");
  assert.match(textOf(root), /is running/);
  controller.destroy();
});

test("cancel posts the running analysis id and stops polling", async () => {
  const runningJob = {
    analysis_id: "main_job_1", status: "running", started_at: "2026-12-11T10:00:00Z",
    source_hashes: { main_audio_sha256: HASH }, result: {}, error: "",
  };
  let running = true;
  const api = fakeApi({
    state: () => statePayload(running ? { runningJob } : {}),
    analyze: () => ({ ok: true, job: runningJob, providers: PROVIDERS }),
    cancel: (body) => { running = false; return { ok: true, analysis_id: body.analysis_id, status: "cancelled", signalled: true, reason: "signalled" }; },
  });
  const scheduler = fakeScheduler();
  const controller = createAudioAffectController({ ...api, projectFolder: () => "C:/proj", scheduler });
  const root = mount(controller);
  await tick();
  await controller.analyze();
  const cancel = findByText(root, "Cancel Analysis");
  assert.notEqual(cancel.style.display, "none");
  await cancel.onclick();
  await tick();
  const post = api.calls.find((call) => call.url.includes("/cancel"));
  assert.deepEqual(post.body, { project_folder: "C:/proj", analysis_id: "main_job_1" });
  assert.match(textOf(root), /Analysis cancelled/);
  assert.equal(scheduler.pending.size, 0);
  controller.destroy();
});

test("state and analyze errors are visible and named", async () => {
  let failState = true;
  let analyzeError = null;
  const api = fakeApi({
    state: () => (failState ? new Error("state offline") : statePayload()),
    analyze: () => analyzeError,
  });
  const controller = createAudioAffectController({ ...api, projectFolder: () => "C:/proj", scheduler: fakeScheduler() });
  const root = mount(controller);
  await tick();
  const alert = root.all().find((node) => node.getAttribute?.("role") === "alert");
  assert.match(alert.textContent, /Could not read Audio Affect state: state offline/);

  failState = false;
  await controller.refreshState();
  analyzeError = apiError("QUEUE_BUSY", "queue busy", { queue: { reasons: ["The Builder/ComfyUI queue is not empty."] } });
  await controller.analyze();
  assert.match(alert.textContent, /paused because a render queue is busy/);
  assert.match(alert.textContent, /Builder\/ComfyUI queue is not empty/);

  analyzeError = apiError("SOURCE_CHANGED", "changed");
  await controller.analyze();
  assert.match(alert.textContent, /The song changed since the state was read/);
  controller.destroy();
});

test("a song change while the job runs stops polling and says why", async () => {
  const runningJob = {
    analysis_id: "main_job_1", status: "running", started_at: "2026-12-11T10:00:00Z",
    source_hashes: { main_audio_sha256: HASH }, result: {}, error: "",
  };
  let stateCalls = 0;
  const api = fakeApi({
    state: () => {
      stateCalls += 1;
      if (stateCalls === 1) return statePayload();
      if (stateCalls === 2) return statePayload({ runningJob });
      // The song bytes changed after the job started.
      return statePayload({ runningJob, source: { available: true, basename: "song.wav", content_sha256: "b".repeat(64), duration_us: 30_000_000 } });
    },
    analyze: () => ({ ok: true, job: runningJob, providers: PROVIDERS }),
  });
  const scheduler = fakeScheduler();
  const controller = createAudioAffectController({ ...api, projectFolder: () => "C:/proj", scheduler });
  const root = mount(controller);
  await tick();
  await controller.analyze();
  await scheduler.run();
  await scheduler.run();
  assert.match(textOf(root), /The song changed while the analysis was running/);
  assert.equal(scheduler.pending.size, 0, "polling stops on a source change");
  controller.destroy();
});

// ---------------------------------------------------------------------------------------------
// Curves, explicit empty states and accessible fallback
// ---------------------------------------------------------------------------------------------

test("curves come from returned windows with an accessible table fallback", async () => {
  const api = fakeApi({ state: () => statePayload({ record: recordFixture({ context: [
    { start_us: 0, end_us: 1_000_000, context: { valence_native: 6, arousal_native: 4 }, coverage: { valid_model_frames: 1 } },
    { start_us: 1_000_000, end_us: 2_000_000, context: { valence_native: 4, arousal_native: 6 }, coverage: { valid_model_frames: 1 } },
  ] }) }) });
  const controller = createAudioAffectController({ ...api, projectFolder: () => "C:/proj", scheduler: fakeScheduler() });
  const root = mount(controller, { segments: [{ id: "seg_1", start: 0, end: 2 }, { id: "seg_2", start: 2, end: 4 }] });
  await tick();
  const figures = root.all().filter((node) => node.tagName === "FIGURE");
  assert.equal(figures.length, 2, "local signal and modeled context each get a figure");
  assert.match(figures[0].getAttribute("aria-label"), /Local signal over 2 windows/);
  assert.match(figures[0].getAttribute("aria-label"), /2 scene boundaries/);
  const tables = root.all().filter((node) => node.tagName === "TABLE");
  assert.equal(tables.length, 2, "both curves have a numbers table");
  assert.ok(tablesHaveRows(tables[0]));
  assert.ok(tablesHaveRows(tables[1]));
  assert.match(textOf(root), /RMS p05–p95 in this track/);
  assert.match(textOf(root), /Absolute RMS range/);
  assert.match(textOf(root), /Uncalibrated: these local-signal and trend settings are versioned defaults/);
  assert.match(textOf(root), /Valence/);
  controller.destroy();
});

function tablesHaveRows(table) {
  return table.all().filter((node) => node.tagName === "TR").length > 1;
}

test("missing context windows are stated, never drawn as neutral data", async () => {
  const api = fakeApi({ state: () => statePayload({ record: recordFixture() }) });
  const controller = createAudioAffectController({ ...api, projectFolder: () => "C:/proj", scheduler: fakeScheduler() });
  const root = mount(controller);
  await tick();
  assert.match(textOf(root), /No modeled context windows/);
  assert.equal(root.all().filter((node) => node.tagName === "FIGURE").length, 1, "only the local signal figure exists");
  assert.equal(root.all().filter((node) => node.tagName === "TABLE").length, 1);
  controller.destroy();
});

test("stale and unverified freshness are visible, not neutral", async () => {
  const staleApi = fakeApi({ state: () => statePayload({ record: recordFixture(), sourceFresh: false }) });
  const stale = createAudioAffectController({ ...staleApi, projectFolder: () => "C:/proj", scheduler: fakeScheduler() });
  const staleRoot = mount(stale);
  await tick();
  assert.match(textOf(staleRoot), /Stale analysis: the song changed after this analysis/);
  stale.destroy();

  const unknownApi = fakeApi({ state: () => statePayload({ record: recordFixture(), sourceFresh: null }) });
  const unknown = createAudioAffectController({ ...unknownApi, projectFolder: () => "C:/proj", scheduler: fakeScheduler() });
  const unknownRoot = mount(unknown);
  await tick();
  assert.match(textOf(unknownRoot), /Freshness could not be verified/);
  unknown.destroy();
});

// ---------------------------------------------------------------------------------------------
// Scene slots
// ---------------------------------------------------------------------------------------------

function sceneSlots(ids = ["seg_1", "seg_2"]) {
  const slots = new Map();
  for (const id of ids) slots.set(id, new FakeElement("div"));
  return slots;
}

test("scene evidence is shown only when Story Build is opted in", async () => {
  const api = fakeApi({ scenes: () => ({ ok: true, enabled: false, scenes: [], reason: "Use affect in Story Build is disabled." }) });
  const controller = createAudioAffectController({ ...api, projectFolder: () => "C:/proj", scheduler: fakeScheduler() });
  await controller.refreshState();
  const slots = sceneSlots();
  const banner = new FakeElement("div");
  await controller.attachSceneSlots(slots, { banner });
  assert.equal(textOf(slots.get("seg_1")), "", "an opt-out shows no evidence");
  assert.equal(textOf(banner), "", "an opt-out shows no banner");
  controller.destroy();
});

test("scene evidence shows observed affect and coverage without touching accepted mood", async () => {
  const moodInput = new FakeElement("input");
  moodInput.value = "calm";
  const api = fakeApi({
    scenes: () => ({ ok: true, enabled: true, scenes: [sceneEntry(), sceneEntry({ sceneId: "seg_2", quality: "uncalibrated", contextRatio: 1, signalRatio: 1 })], reason: "" }),
  });
  const controller = createAudioAffectController({ ...api, projectFolder: () => "C:/proj", scheduler: fakeScheduler() });
  await controller.refreshState();
  const slots = sceneSlots();
  await controller.attachSceneSlots(slots, { banner: new FakeElement("div") });
  const first = textOf(slots.get("seg_1"));
  assert.match(first, /Observed affect \(estimated\)/);
  assert.match(first, /Context coverage 0%/);
  assert.match(first, /Signal coverage 80%/);
  assert.match(first, /Partial coverage/);
  assert.match(first, /never overwrites the accepted mood/);
  assert.match(textOf(slots.get("seg_2")), /Uncalibrated/);
  assert.equal(moodInput.value, "calm", "the view module never writes the mood field");
  assert.equal(api.calls.filter((call) => call.method === "POST").length, 0, "reading evidence writes nothing");
  controller.destroy();
});

test("a scene with no evidence entry says so explicitly", async () => {
  const api = fakeApi({ scenes: () => ({ ok: true, enabled: true, scenes: [sceneEntry()], reason: "" }) });
  const controller = createAudioAffectController({ ...api, projectFolder: () => "C:/proj", scheduler: fakeScheduler() });
  await controller.refreshState();
  const slots = sceneSlots(["seg_1", "seg_9"]);
  await controller.attachSceneSlots(slots, { banner: new FakeElement("div") });
  assert.match(textOf(slots.get("seg_9")), /No affect evidence for this scene/);
  controller.destroy();
});

test("scene fetch failures are visible in the banner and the slot", async () => {
  const api = fakeApi({ scenes: () => new Error("scenes offline") });
  const controller = createAudioAffectController({ ...api, projectFolder: () => "C:/proj", scheduler: fakeScheduler() });
  await controller.refreshState();
  const slots = sceneSlots();
  const banner = new FakeElement("div");
  await controller.attachSceneSlots(slots, { banner });
  assert.match(textOf(banner), /Could not read scene affect evidence: scenes offline/);
  assert.match(textOf(slots.get("seg_1")), /Could not read scene affect evidence/);
  controller.destroy();
});

test("an opted-in tab with no analysis explains what to do", async () => {
  const api = fakeApi({ scenes: () => ({ ok: true, enabled: true, scenes: [], reason: "No current main analysis is available to aggregate." }) });
  const controller = createAudioAffectController({ ...api, projectFolder: () => "C:/proj", scheduler: fakeScheduler() });
  await controller.refreshState();
  const banner = new FakeElement("div");
  await controller.attachSceneSlots(sceneSlots(), { banner });
  assert.match(textOf(banner), /no scene evidence yet/);
  assert.match(textOf(banner), /No current main analysis/);
  controller.destroy();
});

test("destroy releases listeners and makes later refreshes inert", async () => {
  let stateCalls = 0;
  const api = fakeApi({ state: () => { stateCalls += 1; return statePayload(); } });
  const controller = createAudioAffectController({ ...api, projectFolder: () => "C:/proj", scheduler: fakeScheduler() });
  mount(controller);
  await tick();
  const before = stateCalls;
  controller.destroy();
  assert.equal(await controller.refreshState(), false);
  assert.equal(stateCalls, before, "no request is made after destroy");
});

// ---------------------------------------------------------------------------------------------
// Story Builder integration
// ---------------------------------------------------------------------------------------------

const { createStoryBuilder } = await import("../web/music_video_builder/story_builder.mjs");
const { normalizeBuilderStoryLayer } = await import("../web/music_video_builder/model_settings.mjs");

function builderProject() {
  const segments = Array.from({ length: 2 }, (_, index) => ({
    id: `seg_${index + 1}`, start: index * 5, end: (index + 1) * 5, lyric_text: `line ${index + 1}`,
    timeline_note: "", i2v_notes: "", notes: "",
  }));
  return {
    segments,
    overlaySegments: [],
    timelineMarkers: [],
    builderStoryLayer: {
      story_flow_version: 2,
      story_book: { title: "T", premise: "P", chapters: [{ id: "ch_1", title: "Home", setting_id: "setting_home", paragraphs: [] }] },
      story_book_text: "",
      story_settings: [{ id: "setting_home", name: "Home", look: "" }],
      story_acts: [{ id: "act_1", chapter_id: "ch_1", title: "Pack", summary: "", cast_ids: [], scene_ids: ["seg_1", "seg_2"] }],
      story_scene_plan: [
        { scene_id: "seg_1", act_id: "act_1", story_slice: "", spot: "", mood: "calm", performance_mode: "singing", note_sources: [] },
        { scene_id: "seg_2", act_id: "act_1", story_slice: "", spot: "", mood: "urgent", performance_mode: "singing", note_sources: [] },
      ],
    },
    fluxReferenceBuilder: { subjects: [], locations: [], scene_map: {} },
  };
}

function setupStoryBuilder(projectFolder = "C:/proj", extra = {}) {
  const state = builderProject();
  const calls = { saves: [], hosted: [] };
  const builder = createStoryBuilder({
    autoSaveSessionQuiet: async (label) => { calls.saves.push(label); },
    createProgressWindow: () => ({ set() {}, close() {} }),
    createSceneBeats: async () => {},
    createVideoPrompts: async () => {},
    getLlmPayload: () => ({}),
    normalizeBuilderStoryLayer,
    openFluxReferenceBuilderModal: () => ({ save: async () => {}, close() {} }),
    openLyricMappingWorkflowModal() {},
    openLyricReviewModal() {},
    openSceneDefaults: async () => ({ save: async () => {}, close() {} }),
    openStoryboardClassic: () => {},
    pushHistory() {},
    referenceBuilderPayload: () => state.fluxReferenceBuilder,
    render() {},
    state,
    storyboardScenePayload: () => [],
    projectFolder: () => projectFolder,
    ...extra,
  });
  return { state, calls, builder };
}

test("Story Builder Song tab hosts the Audio Affect section and applies preferences separately", async () => {
  const project = builderProject();
  const posts = [];
  let prefs = { provider_id: "local_signal", include_vocal: false, use_affect_in_story_build: false, preferences_revision: 1 };
  globalThis.fakeComfyApi.fetchApi = async (url, options = {}) => {
    if (String(url).includes(AUDIO_AFFECT_ROUTES.state)) {
      const data = statePayload({ prefs });
      data.project_folder = "C:/proj";
      return { ok: true, status: 200, headers: { get: () => null }, json: async () => data };
    }
    if (String(url).includes(AUDIO_AFFECT_ROUTES.lyricAlignment)) {
      return { ok: true, status: 200, headers: { get: () => null }, json: async () => ({ ok: true, approved: false, available: false, reason: "No approved lyric timing in this fixture.", approval: { code: "NO_APPROVAL" }, cues: [], scenes: [] }) };
    }
    if (String(url).includes(AUDIO_AFFECT_ROUTES.preferences)) {
      const body = JSON.parse(options.body);
      posts.push(body);
      prefs = { ...prefs, ...body, preferences_revision: prefs.preferences_revision + 1 };
      return { ok: true, status: 200, headers: { get: () => null }, json: async () => ({ ok: true, preferences: prefs, providers: PROVIDERS }) };
    }
    throw new Error(`Unexpected fetch ${url}`);
  };
  try {
    const { builder } = setupStoryBuilder();
    builder.openStoryBuilder({ tab: "song" });
    await tick();
    await tick();
    assert.ok(document.body.textContent.includes("Audio Affect (experimental)"), "the Song tab shows the section");
    const boxes = document.body.all().filter((node) => node.tagName === "INPUT" && node.type === "checkbox");
    const optIn = boxes.find((box) => box.parent?.textContent.includes("Use affect evidence"));
    assert.equal(optIn.checked, false, "opt-out by default");
    optIn.checked = true;
    await optIn.onchange();
    assert.deepEqual(posts.map((body) => body.use_affect_in_story_build), [true]);
    assert.equal(posts.every((body) => !("story_layer" in body)), true, "a preference never sends a story layer");
    findButton("Close").onclick();
    await tick();
  } finally {
    delete globalThis.fakeComfyApi.fetchApi;
  }
});

test("Story tab shows the musical brief without adding another approval step", async () => {
  document.body.textContent = "";
  globalThis.fakeComfyApi.fetchApi = async (url) => {
    if (String(url).includes(AUDIO_AFFECT_ROUTES.state)) {
      return { ok: true, status: 200, headers: { get: () => null }, json: async () => statePayload({ prefs: { use_affect_in_story_build: true }, record: recordFixture() }) };
    }
    if (String(url).includes(AUDIO_AFFECT_ROUTES.lyricAlignment)) {
      return { ok: true, status: 200, headers: { get: () => null }, json: async () => ({ ok: true, ...alignmentFixture() }) };
    }
    throw new Error(`Unexpected fetch ${url}`);
  };
  try {
    const { builder } = setupStoryBuilder();
    builder.openStoryBuilder({ tab: "story" });
    await tick();
    await tick();
    const text = document.body.textContent;
    assert.ok(text.includes("Musical brief (optional)"));
    assert.ok(text.includes("Structure: inferred from the song’s lyrics and affect timeline."));
    assert.ok(text.includes("Track overview"));
    assert.ok(text.includes("Notable moments"));
    assert.ok(text.includes("Draft Story automatically includes this uncertain evidence"));
    assert.ok(findButton("Draft Story"), "the existing Draft Story action remains in place");
    findButton("Close").onclick();
    await tick();
  } finally {
    delete globalThis.fakeComfyApi.fetchApi;
  }
});

test("Story Builder Scene plan shows evidence beside mood and never overwrites accepted mood", async () => {
  document.body.textContent = "";
  globalThis.fakeComfyApi.fetchApi = async (url) => {
    if (String(url).includes(AUDIO_AFFECT_ROUTES.state)) {
      return { ok: true, status: 200, headers: { get: () => null }, json: async () => statePayload({ prefs: { use_affect_in_story_build: true }, record: recordFixture() }) };
    }
    if (String(url).includes(AUDIO_AFFECT_ROUTES.scenes)) {
      return {
        ok: true, status: 200, headers: { get: () => null },
        json: async () => ({ ok: true, enabled: true, scenes: [sceneEntry({ sceneId: "seg_1" })], reason: "" }),
      };
    }
    throw new Error(`Unexpected fetch ${url}`);
  };
  try {
    const { state, calls, builder } = setupStoryBuilder();
    builder.openStoryBuilder({ tab: "scenes" });
    await tick();
    await tick();
    const text = document.body.textContent;
    assert.ok(findButton("Replan All Scenes With Affect"), "the existing batch action uses affect without another approval step");
    assert.ok(text.includes("No per-scene suggestion approval is needed"), "batch mode explains the low-friction default");
    assert.ok(text.includes("Observed affect (estimated)"), "evidence appears in the Scene plan");
    assert.ok(text.includes("Suggested mood: none yet"), "a scene with no suggestion says so");
    assert.ok(text.includes("Accepted mood:"), "the accepted mood is shown separately");
    const moods = document.body.all().filter((node) => node.tagName === "INPUT" && node.placeholder === "Mood");
    assert.deepEqual(moods.map((input) => input.value), ["calm", "urgent"], "accepted moods are untouched");
    assert.equal(state.builderStoryLayer.story_scene_plan[0].mood, "calm");
    await findButton("Save Scene Plan And Notes").onclick();
    assert.deepEqual(state.builderStoryLayer.story_scene_plan.map((entry) => entry.mood), ["calm", "urgent"],
      "saving keeps the accepted moods the user wrote");
    assert.equal(calls.saves.includes("story builder scene plan edited"), true);
    findButton("Close").onclick();
    await tick();
  } finally {
    delete globalThis.fakeComfyApi.fetchApi;
  }
});

test("Story Builder Scene plan shows no evidence when the project is opted out", async () => {
  document.body.textContent = "";
  globalThis.fakeComfyApi.fetchApi = async (url) => {
    if (String(url).includes(AUDIO_AFFECT_ROUTES.state)) {
      return { ok: true, status: 200, headers: { get: () => null }, json: async () => statePayload({ record: recordFixture() }) };
    }
    if (String(url).includes(AUDIO_AFFECT_ROUTES.scenes)) {
      return { ok: true, status: 200, headers: { get: () => null }, json: async () => ({ ok: true, enabled: false, scenes: [], reason: "Use affect in Story Build is disabled." }) };
    }
    throw new Error(`Unexpected fetch ${url}`);
  };
  try {
    const { builder } = setupStoryBuilder();
    builder.openStoryBuilder({ tab: "scenes" });
    await tick();
    await tick();
    assert.equal(document.body.textContent.includes("Observed affect (estimated)"), false, "an opt-out shows no evidence");
    assert.equal(document.body.textContent.includes("Use affect in Story Build is disabled"), false, "an opt-out is quiet in the Scene plan");
    findButton("Close").onclick();
    await tick();
  } finally {
    delete globalThis.fakeComfyApi.fetchApi;
  }
});

test("musical brief normalization preserves track sections and arc evidence", () => {
  const brief = normalizeMusicalBrief(musicalBriefFixture());
  assert.equal(brief.available, true);
  assert.equal(brief.analysisId, "main_1234567890abcdef");
  assert.equal(brief.sections.length, 3);
  assert.equal(brief.arcHint, "restraint building toward release");
  assert.match(brief.trackSummary, /valence 5.20/);
  assert.match(brief.arcRationale, /Ending intensity 0.61/);
  assert.equal(brief.notableMoments[0].kind, "arousal_peak");
  assert.equal(brief.creativeImplications.length, 2);
  assert.equal(brief.structure.source, "llm_inferred");
  assert.equal(brief.structure.sections[1].label, "Chorus lift");
  assert.match(brief.sections[0].summary, /intensity 0.28→0.61/);
  assert.match(brief.briefText, /Notable moments/);
  assert.equal(brief.moodTop[0].label, "energetic");
});

test("approved lyric alignment normalization preserves cue times, words and explicit evidence states", () => {
  const alignment = normalizeLyricAlignment(alignmentFixture());
  assert.equal(alignment.approved, true);
  assert.equal(alignment.available, true);
  assert.equal(alignment.cues.length, 2);
  assert.deepEqual(alignment.cues.map((cue) => [cue.start_us, cue.end_us]), [[1_000_000, 3_000_000], [4_000_000, 6_000_000]]);
  assert.deepEqual(alignment.cues[0].words.map((word) => word.text), ["first", "line"]);
  assert.match(lyricCueSummary(alignment.cues[0]), /first line.*high-valence, high-activity/);
  assert.match(lyricCueSummary(alignment.cues[1]), /No affect evidence \(insufficient coverage\)/);
  assert.deepEqual(lyricCuesForScene(alignment.cues, { start_us: 0, end_us: 3_500_000 }).map((cue) => cue.cue_id), ["c0001"]);
  assert.deepEqual(lyricCuesForScene(alignment.cues, { start_us: 3_500_000, end_us: 6_000_000, is_last: true }).map((cue) => cue.cue_id), ["c0002"]);
});

test("Song overlay renders approved lyric bands, word anchors and per-scene summaries without saves", async () => {
  const api = fakeApi({
    state: () => statePayload({ record: recordFixture() }),
    alignment: () => alignmentFixture(),
  });
  const controller = createAudioAffectController({ ...api, projectFolder: () => "C:/proj" });
  const mounted = mount(controller);
  await tick();
  await tick();
  const text = mounted.textContent;
  assert.ok(text.includes("Approved lyric–affect alignment (2 cues)"));
  assert.ok(text.includes("Scene 1: seg_1"));
  assert.ok(text.includes("first line"));
  assert.ok(text.includes("high-valence, high-activity"));
  assert.ok(text.includes("No affect evidence (insufficient coverage)"));
  assert.ok(text.includes("2 approved word anchors; timing unchanged."));
  const nodes = mounted.all();
  assert.ok(nodes.some((node) => node.tagName === "RECT" && node.fill === "#8b5cf6"), "approved cue bands are drawn");
  assert.ok(nodes.some((node) => node.tagName === "LINE" && node.stroke === "#67e8f9"), "approved word anchors are drawn");
  assert.ok(nodes.some((node) => String(node["aria-label"] || "").includes("2 approved lyric cues are shaded")));
  assert.equal(api.calls.filter((call) => call.method === "POST").length, 0, "reading alignment never saves anything");
  controller.destroy();
});

test("approved cues stay explicit when no analysis or approval is available", async () => {
  const noAnalysis = alignmentFixture();
  noAnalysis.available = false;
  noAnalysis.reason = "No current main analysis is available.";
  noAnalysis.cues = noAnalysis.cues.map((cue) => ({
    ...cue,
    evidence: { status: "no_analysis", observation_text: "", context: {}, local_intensity: {}, coverage: {} },
  }));
  const api = fakeApi({ alignment: () => noAnalysis });
  const controller = createAudioAffectController({ ...api, projectFolder: () => "C:/proj" });
  const mounted = mount(controller);
  await tick();
  await tick();
  assert.ok(mounted.textContent.includes("No current main analysis is available."));
  assert.ok(mounted.textContent.includes("first line"));
  assert.ok(mounted.textContent.includes("No affect evidence (no analysis)"));
  assert.equal(mounted.textContent.includes("high-valence, high-activity"), false, "unavailable analysis never reuses old observations");
  controller.destroy();
});

test("a new analysis identity invalidates cached lyric alignment", async () => {
  let currentRecord = recordFixture();
  let refreshed = alignmentFixture();
  const api = fakeApi({
    state: () => statePayload({ record: currentRecord }),
    alignment: () => refreshed,
  });
  const controller = createAudioAffectController({ ...api, projectFolder: () => "C:/proj" });
  await controller.refreshState();
  await controller.loadLyricAlignment({ force: true });
  assert.equal(controller.lyricAlignment.analysisId, "main_1234567890abcdef");
  currentRecord = { ...recordFixture(), analysis_id: "main_replacement" };
  refreshed = {
    ...alignmentFixture(),
    available: false,
    analysis_id: "",
    reason: "The previous analysis is no longer current.",
    cues: alignmentFixture().cues.map((cue) => ({
      ...cue,
      evidence: { status: "no_analysis", observation_text: "", context: {}, local_intensity: {}, coverage: {} },
    })),
  };
  await controller.refreshState();
  await tick();
  assert.equal(controller.lyricAlignment.available, false);
  assert.equal(controller.lyricAlignment.reason, "The previous analysis is no longer current.");
  assert.equal(controller.lyricAlignment.cues[0].evidence.observation_text, "");
  controller.destroy();
});

function findButton(label) {
  return document.body.all().find((node) => node.tagName === "BUTTON" && node.textContent.trim() === label);
}
