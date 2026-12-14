// Audio Affect Story Build UI (Slice 3): observed / suggested / accepted moods, per-act suggest, per-scene
// transitions, and server-side apply with revision adoption. Fake DOM and fake API only; no browser, no LLM,
// no analysis, no real project.
//
// Run: node --test tests/audio_affect_story_ui.mjs
import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { beforeEach, test } from "node:test";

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
    this.focused = false;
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
  focus() { this.focused = true; globalThis.document.activeElement = this; }
  select() {}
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
  clearAffectScene, ignoreAffectSuggestion, manualMoodEdit, setMoodLocked, useAffectSuggestion,
} = await import("../web/music_video_builder/story_mode_data.mjs");
const { createStoryBuilder } = await import("../web/music_video_builder/story_builder.mjs");
const { normalizeBuilderStoryLayer } = await import("../web/music_video_builder/model_settings.mjs");
const { AUDIO_AFFECT_ROUTES } = await import("../web/music_video_builder/audio_affect.mjs");
const { getBuilderSessionSaveRevision, syncBuilderSessionSaveRevision } = await import("../web/music_video_builder/comfy_api.mjs");

// Every test starts from an empty document, so a failure in one test cannot leak its window into the next.
beforeEach(() => {
  document.body.children = [];
  document.activeElement = null;
  globalThis.confirm = undefined;
  if (globalThis.fakeComfyApi) delete globalThis.fakeComfyApi.fetchApi;
});

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));
const settle = async () => { await tick(); await tick(); await tick(); };

const HASH = "a".repeat(64);
const ANALYSIS_A = `main_${"a".repeat(64)}`;
const ANALYSIS_B = `main_${"b".repeat(64)}`;
const ANALYSIS_C = `main_${"c".repeat(64)}`;
const HASH_B = "b".repeat(64);

// ---------------------------------------------------------------------------------------------
// Mood transition helpers (the invariants the UI follows)
// ---------------------------------------------------------------------------------------------

test("mood transitions: use keeps the lock and the analysis id", () => {
  const entry = { mood: "", mood_source: "", mood_locked: true, affect_suggestion: "tender", affect_analysis_id: ANALYSIS_A, mood_locked_reason: "x" };
  const locked = useAffectSuggestion(entry);
  assert.deepEqual([locked.mood, locked.mood_source, locked.affect_analysis_id, locked.mood_locked], ["", "", ANALYSIS_A, true]);
  const unlocked = useAffectSuggestion({ ...entry, mood_locked: false });
  assert.deepEqual([unlocked.mood, unlocked.mood_source, unlocked.affect_analysis_id, unlocked.mood_locked],
    ["tender", "affect", ANALYSIS_A, false]);
});

test("mood transitions: manual edit keeps a lock and the id only while a suggestion or affect mood exists", () => {
  const withSuggestion = manualMoodEdit({ mood: "calm", mood_source: "story", mood_locked: true, affect_suggestion: "tender", affect_analysis_id: ANALYSIS_A }, "bitter");
  assert.deepEqual([withSuggestion.mood, withSuggestion.mood_source, withSuggestion.affect_analysis_id, withSuggestion.mood_locked],
    ["bitter", "manual", ANALYSIS_A, true]);
  const withoutSuggestion = manualMoodEdit({ mood: "calm", mood_source: "story", affect_suggestion: "", affect_analysis_id: ANALYSIS_A }, "bitter");
  assert.deepEqual([withoutSuggestion.mood, withoutSuggestion.mood_source, withoutSuggestion.affect_analysis_id],
    ["bitter", "manual", ""]);
  const cleared = manualMoodEdit({ mood: "calm", mood_source: "affect", affect_suggestion: "tender", affect_analysis_id: ANALYSIS_A }, "");
  assert.deepEqual([cleared.mood, cleared.mood_source, cleared.affect_analysis_id], ["", "", ANALYSIS_A]);
  // Typing the same value is not a change: the accepted source stays.
  const unchanged = manualMoodEdit({ mood: "calm", mood_source: "story", affect_suggestion: "", affect_analysis_id: "" }, "calm");
  assert.deepEqual([unchanged.mood, unchanged.mood_source], ["calm", "story"]);
});

test("mood transitions: ignore and clear follow the source rule and never touch the lock", () => {
  const accepted = ignoreAffectSuggestion({ mood: "tender", mood_source: "affect", mood_locked: true, affect_suggestion: "tender", affect_analysis_id: ANALYSIS_A });
  assert.deepEqual([accepted.mood, accepted.mood_source, accepted.affect_suggestion, accepted.affect_analysis_id, accepted.mood_locked],
    ["tender", "affect", "", ANALYSIS_A, true]);
  const story = ignoreAffectSuggestion({ mood: "calm", mood_source: "story", affect_suggestion: "tender", affect_analysis_id: ANALYSIS_A });
  assert.deepEqual([story.mood, story.mood_source, story.affect_suggestion, story.affect_analysis_id], ["calm", "story", "", ""]);
  const clearedAffect = clearAffectScene({ mood: "tender", mood_source: "affect", mood_locked: true, affect_suggestion: "tender", affect_analysis_id: ANALYSIS_A });
  assert.deepEqual([clearedAffect.mood, clearedAffect.mood_source, clearedAffect.affect_suggestion, clearedAffect.affect_analysis_id, clearedAffect.mood_locked],
    ["", "", "", "", true]);
  const clearedManual = clearAffectScene({ mood: "bitter", mood_source: "manual", mood_locked: true, affect_suggestion: "tender", affect_analysis_id: ANALYSIS_A });
  assert.deepEqual([clearedManual.mood, clearedManual.mood_source, clearedManual.affect_analysis_id, clearedManual.mood_locked],
    ["bitter", "manual", "", true]);
  assert.deepEqual(setMoodLocked({ mood: "calm", mood_source: "story", mood_locked: false }, true).mood_locked, true);
});

// ---------------------------------------------------------------------------------------------
// Story Builder fixture
// ---------------------------------------------------------------------------------------------

function project() {
  const segments = Array.from({ length: 3 }, (_, index) => ({
    id: `seg_${index + 1}`, start: index * 5, end: (index + 1) * 5, lyric_text: `line ${index + 1}`,
    timeline_note: "", i2v_notes: "", notes: "", story_beat: index === 0 ? "existing beat" : "", minimax_h3_prompt: index === 0 ? "existing prompt" : "",
  }));
  return {
    segments,
    overlaySegments: [],
    timelineMarkers: [],
    projectVideoEngine: "minimax_h3",
    builderStoryLayer: {
      story_flow_version: 2,
      story_book: { title: "T", premise: "P", chapters: [{ id: "ch_1", title: "Home", setting_id: "setting_home", paragraphs: [] }] },
      story_book_text: "",
      story_settings: [{ id: "setting_home", name: "Home", look: "" }],
      story_acts: [{ id: "act_1", chapter_id: "ch_1", title: "Pack", summary: "", cast_ids: [], scene_ids: ["seg_1", "seg_2", "seg_3"] }],
      story_scene_plan: [
        { scene_id: "seg_1", act_id: "act_1", story_slice: "a", spot: "", mood: "", mood_source: "", affect_suggestion: "tender", affect_analysis_id: ANALYSIS_A, performance_mode: "singing", note_sources: [] },
        { scene_id: "seg_2", act_id: "act_1", story_slice: "b", spot: "", mood: "calm", mood_source: "story", affect_suggestion: "furious", affect_analysis_id: ANALYSIS_A, performance_mode: "singing", note_sources: [] },
        { scene_id: "seg_3", act_id: "act_1", story_slice: "c", spot: "", mood: "ironic", mood_source: "manual", mood_locked: true, affect_suggestion: "wistful", affect_analysis_id: ANALYSIS_A, performance_mode: "singing", note_sources: [] },
      ],
    },
    fluxReferenceBuilder: { subjects: [], locations: [], scene_map: {} },
  };
}

function record() {
  return {
    analysis_id: ANALYSIS_A,
    status: "complete",
    source: { main_audio_sha256: HASH, main_audio_duration_us: 15_000_000 },
    signal_windows: [{ start_us: 0, end_us: 1_000_000, local: { rms: 0.2, onset_density: 1, attack: 0.3 }, coverage: { valid_signal_frames: 1 } }],
    context_windows: [],
    warnings: [],
    errors: [],
  };
}

function statePayload() {
  return {
    ok: true,
    project_folder: "C:/proj",
    preferences: { provider_id: "local_signal", include_vocal: false, use_affect_in_story_build: true, preferences_revision: 2, signal_version: "s1" },
    current: { main_analysis_id: ANALYSIS_A, vocal_analysis_id: null, preferences_revision: 2 },
    main_record: record(),
    main_error: "",
    vocal_error: "",
    source: { available: true, basename: "song.wav", content_sha256: HASH, duration_us: 15_000_000, sample_rate: 44100 },
    source_fresh: true,
    vocal_joined: false,
    history: [],
    jobs: [],
    providers: [{ id: "local_signal", label: "Local signal analyzer", available: true, reason: "" }],
  };
}

function sceneEntry(sceneId, extra = {}) {
  return {
    scene_id: sceneId,
    start_us: 0,
    end_us: 5_000_000,
    context: { status: "insufficient_coverage" },
    local_intensity: { mean: 0.5, trend: "stable" },
    coverage: { context_ratio: 0, signal_ratio: 0.8, quality: "partial" },
    observation_text: `Observed audio affect (estimated, non-binding) for ${sceneId}.`,
    ...extra,
  };
}

function scenesPayload() {
  return {
    ok: true,
    enabled: true,
    scenes: [sceneEntry("seg_1"), sceneEntry("seg_2"), sceneEntry("seg_3")],
    main_analysis_id: ANALYSIS_A,
    reason: "",
  };
}

function setup({ projectFolder = "C:/proj", fetch } = {}) {
  const state = project();
  const calls = { saves: [], hosted: [], fetch: [] };
  globalThis.fakeComfyApi.fetchApi = async (url, options = {}) => {
    const body = options.body ? JSON.parse(options.body) : null;
    calls.fetch.push({ url: String(url), body });
    const response = await fetch(String(url), body, calls);
    return { ok: response.ok !== false, status: response.status || 200, headers: { get: () => null }, json: async () => response };
  };
  const builder = createStoryBuilder({
    autoSaveSessionQuiet: async (label) => {
      calls.saves.push({ label, revision: getBuilderSessionSaveRevision() });
      return true;
    },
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
  });
  return { state, calls, builder };
}

const findButton = (label) => document.body.all().find((node) => node.tagName === "BUTTON" && node.textContent.trim() === label);
const findButtons = (label) => document.body.all().filter((node) => node.tagName === "BUTTON" && node.textContent.trim() === label);
const moodInputs = () => document.body.all().filter((node) => node.tagName === "INPUT" && node.placeholder === "Mood");
const planOf = (state) => Object.fromEntries(state.builderStoryLayer.story_scene_plan.map((entry) => [entry.scene_id, entry]));

async function openScenes(extra = {}) {
  const setupResult = setup(extra);
  setupResult.builder.openStoryBuilder({ tab: "scenes" });
  await settle();
  return setupResult;
}

function close() {
  findButton("Close")?.onclick();
  delete globalThis.fakeComfyApi.fetchApi;
}

const defaultFetch = async (url) => {
  if (url.includes(AUDIO_AFFECT_ROUTES.state)) return statePayload();
  if (url.includes(AUDIO_AFFECT_ROUTES.scenes)) return scenesPayload();
  throw new Error(`Unexpected fetch ${url}`);
};

// ---------------------------------------------------------------------------------------------
// Rendering: three distinct values and honest provenance
// ---------------------------------------------------------------------------------------------

test("scene rows show observed, suggested and accepted moods separately", async () => {
  const { state } = await openScenes({ fetch: defaultFetch });
  const text = document.body.textContent;
  assert.ok(text.includes("Observed affect (estimated)"), "observed affect evidence is shown");
  assert.ok(text.includes('Suggested mood: "tender"'), "the suggestion is shown on its own");
  assert.ok(text.includes("suggested from the current analysis"), "the suggestion names its analysis");
  assert.ok(text.includes('Accepted mood: "calm" · from the story'), "the accepted mood names its source");
  assert.ok(text.includes('Accepted mood: "ironic" · yours · LOCKED'), "a locked accepted mood says so");
  assert.deepEqual(planOf(state).seg_1.mood, "", "rendering writes no accepted mood");
  close();
});

test("a suggestion from another analysis is visibly stale", async () => {
  const fetch = async (url) => {
    if (url.includes(AUDIO_AFFECT_ROUTES.state)) {
      const data = statePayload();
      data.current.main_analysis_id = ANALYSIS_B; // the current pointer moved on
      return data;
    }
    if (url.includes(AUDIO_AFFECT_ROUTES.scenes)) {
      const data = scenesPayload();
      data.main_analysis_id = ANALYSIS_B;
      return data;
    }
    throw new Error(`Unexpected ${url}`);
  };
  await openScenes({ fetch });
  assert.ok(document.body.textContent.includes("STALE: suggested from an older analysis"));
  close();
});

test("a suggestion without an analysis id is named, not silently trusted", async () => {
  const { state, builder } = await openScenes({ fetch: defaultFetch });
  state.builderStoryLayer.story_scene_plan[0].affect_analysis_id = "";
  builder.openStoryBuilder({ tab: "scenes" });
  await settle();
  assert.ok(document.body.textContent.includes("suggested (analysis id not recorded)"));
  close();
});

// ---------------------------------------------------------------------------------------------
// Suggest: one act, persisted through saveLayer, never touches accepted fields
// ---------------------------------------------------------------------------------------------

test("Suggest Moods From Affect posts act_id and saves only suggestion fields", async () => {
  let suggested = false;
  const fetch = async (url) => {
    if (url.includes(AUDIO_AFFECT_ROUTES.state)) return statePayload();
    if (url.includes(AUDIO_AFFECT_ROUTES.scenes)) return scenesPayload();
    if (url.includes(AUDIO_AFFECT_ROUTES.suggest)) {
      suggested = true;
      return {
        ok: true,
        act_id: "act_1",
        entries: [
          { scene_id: "seg_1", affect_suggestion: "tender", affect_analysis_id: ANALYSIS_C },
          { scene_id: "seg_2", affect_suggestion: "furious", affect_analysis_id: ANALYSIS_C },
          { scene_id: "seg_3", affect_suggestion: "wistful", affect_analysis_id: ANALYSIS_C },
        ],
        suggestions: [], scene_affect: {}, called: true, reason: "", runner: "fake", model: "m",
      };
    }
    throw new Error(`Unexpected ${url}`);
  };
  const { state, calls } = await openScenes({ fetch });
  const before = JSON.parse(JSON.stringify(state.builderStoryLayer.story_scene_plan));
  const stamps = JSON.parse(JSON.stringify(state.builderStoryLayer.story_stamps || null));
  findButton("Suggest Moods From Affect").onclick();
  await settle();
  const post = calls.fetch.find((call) => call.url.includes(AUDIO_AFFECT_ROUTES.suggest));
  assert.equal(post?.body.act_id, "act_1", "suggestions are made one act at a time");
  assert.equal(suggested, true);
  const plan = planOf(state);
  assert.deepEqual([plan.seg_1.affect_suggestion, plan.seg_1.affect_analysis_id], ["tender", ANALYSIS_C]);
  assert.equal(plan.seg_3.affect_suggestion, "wistful", "a locked scene still receives a suggestion; its mood is untouched");
  // Accepted mood, source and lock are exactly what they were.
  assert.deepEqual(state.builderStoryLayer.story_scene_plan.map((entry) => [entry.mood, entry.mood_source, entry.mood_locked === true]),
    before.map((entry) => [entry.mood, entry.mood_source, entry.mood_locked === true]));
  assert.deepEqual(state.builderStoryLayer.story_stamps || null, stamps, "a suggestion changes no stamp");
  assert.ok(calls.saves.some((save) => save.label === "story builder affect mood suggestions"));
  assert.equal(state.segments[0].story_beat, "existing beat", "no beat is rewritten");
  assert.equal(state.segments[0].minimax_h3_prompt, "existing prompt", "no prompt is rewritten");
  assert.equal(document.body.textContent.includes("OUT OF DATE"), false, "a suggestion alone marks nothing out of date");
  close();
});

test("empty suggestions are visible and keep the existing suggestions", async () => {
  const fetch = async (url) => {
    if (url.includes(AUDIO_AFFECT_ROUTES.state)) return statePayload();
    if (url.includes(AUDIO_AFFECT_ROUTES.scenes)) return scenesPayload();
    if (url.includes(AUDIO_AFFECT_ROUTES.suggest)) {
      return {
        ok: true, act_id: "act_1", entries: [
          { scene_id: "seg_1", affect_suggestion: "", affect_analysis_id: "" },
          { scene_id: "seg_2", affect_suggestion: "", affect_analysis_id: "" },
          { scene_id: "seg_3", affect_suggestion: "", affect_analysis_id: "" },
        ], suggestions: [], scene_affect: {}, called: false,
        reason: "No valid observed audio affect evidence exists for this act. Nothing was suggested.",
      };
    }
    throw new Error(`Unexpected ${url}`);
  };
  const { state, calls } = await openScenes({ fetch });
  const before = planOf(state);
  findButton("Suggest Moods From Affect").onclick();
  await settle();
  assert.ok(document.body.textContent.includes("No valid observed audio affect evidence exists for this act."),
    "the empty reason is visible");
  assert.deepEqual(planOf(state).seg_1.affect_suggestion, before.seg_1.affect_suggestion, "old suggestions are kept");
  assert.equal(calls.saves.some((save) => save.label === "story builder affect mood suggestions"), false);
  close();
});

test("a suggest error is visible and writes nothing", async () => {
  const fetch = async (url) => {
    if (url.includes(AUDIO_AFFECT_ROUTES.state)) return statePayload();
    if (url.includes(AUDIO_AFFECT_ROUTES.scenes)) return scenesPayload();
    if (url.includes(AUDIO_AFFECT_ROUTES.suggest)) {
      return { ok: false, status: 400, error: "Use affect in Story Build is disabled.", code: "AFFECT_DISABLED", details: {} };
    }
    throw new Error(`Unexpected ${url}`);
  };
  const { state, calls } = await openScenes({ fetch });
  const before = JSON.parse(JSON.stringify(state.builderStoryLayer.story_scene_plan));
  findButton("Suggest Moods From Affect").onclick();
  await settle();
  assert.ok(document.body.textContent.includes("Use affect in Story Build is disabled"));
  assert.deepEqual(state.builderStoryLayer.story_scene_plan, before);
  assert.equal(calls.saves.some((save) => save.label === "story builder affect mood suggestions"), false);
  close();
});

// ---------------------------------------------------------------------------------------------
// Apply: empty moods first, per-scene confirmation for replacements, revision adoption
// ---------------------------------------------------------------------------------------------

test("Apply Suggestions applies empty moods, asks only for replacements and adopts the saved revision", async () => {
  const applied = [];
  const returnedPlan = project().builderStoryLayer.story_scene_plan.map((entry) => {
    if (entry.scene_id === "seg_1") return { ...entry, mood: "tender", mood_source: "affect" };
    if (entry.scene_id === "seg_2") return { ...entry, mood: "furious", mood_source: "affect" };
    return entry;
  });
  const revision = 900001;
  const fetch = async (url, body) => {
    if (url.includes(AUDIO_AFFECT_ROUTES.state)) return statePayload();
    if (url.includes(AUDIO_AFFECT_ROUTES.scenes)) return scenesPayload();
    if (url.includes(AUDIO_AFFECT_ROUTES.apply)) {
      applied.push(body);
      return {
        ok: true, revision: revision - 1, builder_save_revision: revision,
        applied_scene_ids: body.scene_ids, story_scene_plan: returnedPlan,
      };
    }
    throw new Error(`Unexpected ${url}`);
  };
  const { state, calls } = await openScenes({ fetch });
  const confirmations = [];
  globalThis.confirm = (message) => { confirmations.push(message); return true; };
  const savesBefore = calls.saves.length;
  const expectedRevision = getBuilderSessionSaveRevision();
  findButton("Apply Suggestions").onclick();
  await settle();
  assert.equal(confirmations.length, 1, "only the non-empty mood asks");
  assert.match(confirmations[0], /Scene 2 already has the mood "calm"/);
  assert.equal(applied.length, 1);
  assert.deepEqual(applied[0].scene_ids, ["seg_1", "seg_2"], "an empty mood applies first; the locked scene is skipped");
  assert.equal(applied[0].main_audio_sha256, HASH);
  assert.equal(applied[0].expected_save_revision, expectedRevision);
  assert.ok(getBuilderSessionSaveRevision() >= revision, "the server's save counter is adopted");
  const plan = planOf(state);
  assert.deepEqual([plan.seg_1.mood, plan.seg_1.mood_source], ["tender", "affect"]);
  assert.deepEqual([plan.seg_2.mood, plan.seg_2.mood_source], ["furious", "affect"]);
  assert.deepEqual([plan.seg_3.mood, plan.seg_3.mood_locked], ["ironic", true], "a locked scene is untouched");
  assert.equal(calls.saves.length, savesBefore + 1, "only the pre-apply save happened; apply itself caused no further save");
  // A later save starts from the adopted counter, so it cannot clobber the applied revision.
  await findButton("Save Scene Plan And Notes").onclick();
  assert.ok(calls.saves.at(-1).revision >= revision, "the next save uses the adopted counter");
  close();
});

test("declining a replacement leaves the plan unchanged and applies nothing", async () => {
  const fetch = async (url) => {
    if (url.includes(AUDIO_AFFECT_ROUTES.state)) return statePayload();
    if (url.includes(AUDIO_AFFECT_ROUTES.scenes)) return scenesPayload();
    throw new Error(`Unexpected ${url}`);
  };
  const { state, builder } = await openScenes({ fetch });
  // Make the empty-mood scene also non-empty so every candidate needs confirmation.
  state.builderStoryLayer.story_scene_plan[0].mood = "warm";
  state.builderStoryLayer.story_scene_plan[0].mood_source = "manual";
  builder.openStoryBuilder({ tab: "scenes" });
  await settle();
  globalThis.confirm = () => false;
  findButton("Apply Suggestions").onclick();
  await settle();
  assert.ok(document.body.textContent.includes("Nothing was applied"), "the decline is visible");
  assert.deepEqual(planOf(state).seg_1.mood, "warm");
  assert.deepEqual(planOf(state).seg_2.mood, "calm");
  close();
});

test("an apply error does not mutate the plan or the revision", async () => {
  const revision = 910000;
  syncBuilderSessionSaveRevision(revision);
  const fetch = async (url) => {
    if (url.includes(AUDIO_AFFECT_ROUTES.state)) return statePayload();
    if (url.includes(AUDIO_AFFECT_ROUTES.scenes)) return scenesPayload();
    if (url.includes(AUDIO_AFFECT_ROUTES.apply)) {
      return { ok: false, status: 409, error: "stale", code: "STALE_REVISION", details: { current_revision: revision + 5 } };
    }
    throw new Error(`Unexpected ${url}`);
  };
  const { state } = await openScenes({ fetch });
  const before = JSON.parse(JSON.stringify(state.builderStoryLayer.story_scene_plan));
  globalThis.confirm = () => true;
  const revisionBefore = getBuilderSessionSaveRevision();
  findButton("Apply Suggestions").onclick();
  await settle();
  assert.ok(document.body.textContent.includes("The project changed since the scene plan was read"), "the error is visible");
  assert.deepEqual(state.builderStoryLayer.story_scene_plan, before, "nothing was mutated");
  assert.equal(getBuilderSessionSaveRevision(), revisionBefore, "the revision was not adopted");
  close();
});

// ---------------------------------------------------------------------------------------------
// Per-scene actions through the real rows
// ---------------------------------------------------------------------------------------------

test("typing a mood and reverting it keeps the accepted story source", async () => {
  const { state } = await openScenes({ fetch: defaultFetch });
  const rows = moodInputs();
  assert.equal(rows[1].value, "calm", "scene 2 starts with the story's calm mood");
  rows[1].value = "tense";
  rows[1].oninput();
  rows[1].value = "calm";
  rows[1].oninput();
  await findButton("Save Scene Plan And Notes").onclick();
  const plan = planOf(state);
  assert.deepEqual([plan.seg_2.mood, plan.seg_2.mood_source], ["calm", "story"],
    "a typed value that reverts to the saved one is not a manual change");

  // A real change still makes it the user's own.
  const again = moodInputs();
  again[1].value = "tense";
  again[1].oninput();
  await findButton("Save Scene Plan And Notes").onclick();
  assert.deepEqual([planOf(state).seg_2.mood, planOf(state).seg_2.mood_source], ["tense", "manual"]);
  close();
});

test("Use suggestion, Edit, Ignore, Lock and Clear follow the metadata invariants", async () => {
  const { state } = await openScenes({ fetch: defaultFetch });
  // Scene 1: empty mood, suggestion, unlocked.
  findButtons("Use suggestion")[0].onclick();
  assert.equal(moodInputs()[0].value, "tender");
  assert.ok(document.body.textContent.includes('Accepted mood: "tender" · accepted suggestion'));
  await findButton("Save Scene Plan And Notes").onclick();
  let plan = planOf(state);
  assert.deepEqual([plan.seg_1.mood, plan.seg_1.mood_source, plan.seg_1.affect_analysis_id, plan.seg_1.mood_locked],
    ["tender", "affect", ANALYSIS_A, false]);

  // Manual edit: it becomes the user's own, the lock stays, and the suggestion's id is kept.
  const rows = moodInputs();
  rows[0].value = "bitter";
  rows[0].oninput();
  await findButton("Save Scene Plan And Notes").onclick();
  plan = planOf(state);
  assert.deepEqual([plan.seg_1.mood, plan.seg_1.mood_source, plan.seg_1.affect_analysis_id],
    ["bitter", "manual", ANALYSIS_A]);

  // Ignore drops only the suggestion (the accepted affect mood keeps its id); Lock changes only the lock.
  findButtons("Ignore")[0].onclick();
  findButtons("Lock")[0].onclick();
  await findButton("Save Scene Plan And Notes").onclick();
  plan = planOf(state);
  assert.deepEqual([plan.seg_1.affect_suggestion, plan.seg_1.mood, plan.seg_1.mood_source, plan.seg_1.affect_analysis_id, plan.seg_1.mood_locked],
    ["", "bitter", "manual", "", true]);

  // Clear removes the analysis id and keeps the manual mood and lock; Unlock only unlocks.
  findButtons("Clear")[0].onclick();
  findButtons("Unlock")[0].onclick();
  await findButton("Save Scene Plan And Notes").onclick();
  plan = planOf(state);
  assert.deepEqual([plan.seg_1.mood, plan.seg_1.mood_source, plan.seg_1.affect_analysis_id, plan.seg_1.mood_locked],
    ["bitter", "manual", "", false]);
  close();
});

test("Use suggestion is refused while the scene is locked", async () => {
  const { state } = await openScenes({ fetch: defaultFetch });
  // Scene 3 is locked with a suggestion.
  const useButtons = findButtons("Use suggestion");
  assert.equal(useButtons[2].disabled, true, "a locked scene cannot accept its suggestion");
  useButtons[2].onclick();
  assert.equal(moodInputs()[2].value, "ironic");
  assert.deepEqual([planOf(state).seg_3.mood, planOf(state).seg_3.mood_source], ["ironic", "manual"]);
  close();
});

test("Clear on an accepted affect mood clears it, and a manual mood is kept", async () => {
  const { state, builder } = await openScenes({ fetch: defaultFetch });
  state.builderStoryLayer.story_scene_plan[0] = {
    ...state.builderStoryLayer.story_scene_plan[0], mood: "tender", mood_source: "affect", affect_suggestion: "tender", affect_analysis_id: ANALYSIS_A,
  };
  builder.openStoryBuilder({ tab: "scenes" });
  await settle();
  findButtons("Clear")[0].onclick();
  await findButton("Save Scene Plan And Notes").onclick();
  const plan = planOf(state);
  assert.deepEqual([plan.seg_1.mood, plan.seg_1.mood_source, plan.seg_1.affect_suggestion, plan.seg_1.affect_analysis_id],
    ["", "", "", ""], "an accepted affect mood is cleared with its metadata");
  assert.equal(plan.seg_2.mood, "calm", "a Story mood is never cleared by Clear");
  close();
});
