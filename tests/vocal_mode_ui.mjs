// Measured vocal mode panel: opt-in, explicit status, explicit analyze, per-cue review and explicit apply.
// Fake DOM and fake API only; no browser, no model, no analysis, no real project, no session write.
//
// Run: node --test tests/vocal_mode_ui.mjs
import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";

class FakeElement {
  // Models the real DOM surface the panel is allowed to use: `children`/`childNodes` are READ-ONLY
  // collections (assignment throws in a module), the parent link is `parentNode`, contents are swapped with
  // `replaceChildren`, and attachment is `isConnected`.
  constructor(tagName) {
    this.tagName = String(tagName).toUpperCase();
    this._children = [];
    this.style = { cssText: "" };
    this.dataset = {};
    this.listeners = {};
    this.value = "";
    this.parentNode = null;
    this.ownText = "";
    this.title = "";
    this.disabled = false;
    this.checked = false;
    this.type = "";
    this.attributes = {};
    this.ownerDocument = globalThis.document || null;
  }
  get children() { return this._children; }
  get childNodes() { return this._children; }
  get firstChild() { return this._children[0] || null; }
  get isConnected() {
    let node = this;
    while (node.parentNode) node = node.parentNode;
    return node === (globalThis.document?.body || null);
  }
  append(...nodes) {
    for (const node of nodes) {
      const child = typeof node === "string" ? Object.assign(new FakeElement("#text"), { ownText: node }) : node;
      child.parentNode = this;
      this._children.push(child);
    }
  }
  appendChild(node) { this.append(node); return node; }
  replaceChildren(...nodes) {
    for (const child of this._children) child.parentNode = null;
    this._children = [];
    this.append(...nodes);
  }
  removeChild(node) {
    const index = this._children.indexOf(node);
    if (index < 0) throw new Error("removeChild: not a child");
    this._children.splice(index, 1);
    node.parentNode = null;
    return node;
  }
  remove() { if (this.parentNode) this.parentNode.removeChild(this); }
  set textContent(value) { this.replaceChildren(); this.ownText = String(value); }
  get textContent() { return this.ownText + this._children.map((child) => child.textContent).join(""); }
  set innerHTML(value) { this.replaceChildren(); this.ownText = String(value).replace(/<[^>]+>/g, " "); }
  get innerHTML() { return this.ownText; }
  addEventListener(name, handler) { (this.listeners[name] ||= []).push(handler); }
  removeEventListener() {}
  setAttribute(name, value) { this.attributes[name] = String(value); this[name] = value; }
  getAttribute(name) { return this.attributes[name] ?? null; }
  querySelector() { return null; }
  querySelectorAll() { return []; }
  click() { this.onclick?.(); }
  all() { return [this, ...this._children.flatMap((child) => child.all())]; }
}

globalThis.HTMLElement = FakeElement;
globalThis.document = {
  body: new FakeElement("body"),
  createElement: (tag) => new FakeElement(tag),
  createTextNode: (value) => Object.assign(new FakeElement("#text"), { ownText: String(value) }),
};

const { VOCAL_MODE_ROUTES, createVocalModeController, normalizeVocalModeState, vocalModeStatus } =
  await import("../web/music_video_builder/vocal_mode.mjs");

beforeEach(() => {
  document.body.replaceChildren();
});

const ANALYSIS = `speech_${"a".repeat(64)}`;
const HASH = "b".repeat(64);

function cue(overrides = {}) {
  return {
    cue_id: "c1", text: "hold on", start_us: 0, end_us: 4_000_000,
    mode: "sung", status: "ok", confidence: 0.92, performance_hint: "singing", reason: "", ...overrides,
  };
}

function scene(overrides = {}) {
  return {
    scene_id: "seg_a", basis: "approved_cues", mode: "sung", status: "ok", reason: "",
    confidence: 0.92, coverage: 1, window_count: 4, cue_count: 1, performance_hint: "singing",
    observation_text: "1 of 1 approved cue(s) measured: sung.", cues: [cue()],
    complete: true, partial: false, binding: "verified", bound: true, ...overrides,
  };
}

function statePayload(overrides = {}) {
  return {
    ok: true,
    enabled: true,
    available: true,
    reason: "",
    provider: { id: "smad", label: "SMAD speech/singing", code: "", available: true, reason: "" },
    provider_available: true,
    provider_reason: "",
    analysis_id: ANALYSIS,
    source_fresh: true,
    reanalyze_reason: "",
    window_us: 4_000_000,
    precision_us: 4_000_000,
    lyric_source: "timing_stems_snapshot",
    lyric_binding: "verified",
    lyric_available: true,
    lyric_stale: false,
    lyric_reason: "",
    limitations: ["SMAD classifies whole 4 s windows, so a cue's mode is an estimate."],
    record_summary: { analysis_id: ANALYSIS, status: "complete", window_count: 9, created_at: "2026-12-15T00:00:00Z" },
    scenes: [scene(), scene({ scene_id: "seg_b", mode: "spoken", performance_hint: "speaking",
      cues: [cue({ cue_id: "c2", text: "say it", mode: "spoken", performance_hint: "speaking" })],
      observation_text: "1 of 1 approved cue(s) measured: spoken." })],
    ...overrides,
  };
}

function fakeApi({ state = statePayload(), stateError = null, analyzeResult = { ok: true, created: true }, analyzeError = null } = {}) {
  const calls = [];
  return {
    calls,
    getJson: async (url) => {
      calls.push({ kind: "get", url });
      if (stateError) throw new Error(stateError);
      return state;
    },
    postJson: async (url, body) => {
      calls.push({ kind: "post", url, body });
      if (url === VOCAL_MODE_ROUTES.analyze && analyzeError) throw new Error(analyzeError);
      if (url === VOCAL_MODE_ROUTES.analyze) return analyzeResult;
      return { ok: true, preferences: { use_vocal_mode_in_story_build: body.use_vocal_mode_in_story_build === true } };
    },
  };
}

const find = (node, predicate) => node.all().find(predicate);

test("normalize: defaults are explicit and never imply availability", () => {
  const empty = normalizeVocalModeState(null);
  assert.deepEqual(
    [empty.enabled, empty.providerAvailable, empty.analysisId, empty.scenes.length],
    [false, false, "", 0],
  );
});

test("status: an unavailable model names the backend reason", () => {
  const status = vocalModeStatus(normalizeVocalModeState({
    provider_available: false, provider_reason: "No pinned provider manifest was found at /x.",
  }));
  assert.equal(status.tone, "warn");
  assert.match(status.text, /not available/);
  assert.match(status.text, /No pinned provider manifest/);
});

test("status: a stale analysis says so instead of showing scenes", () => {
  const status = vocalModeStatus(normalizeVocalModeState({
    provider_available: true, analysis_id: ANALYSIS, source_fresh: false, reanalyze_reason: "The main audio has changed.",
  }));
  assert.equal(status.tone, "warn");
  assert.match(status.text, /main audio has changed/);
});

test("panel: unavailable provider shows the reason, disables analyze and offers no workaround", async () => {
  const api = fakeApi({ state: statePayload({ provider_available: false, available: false,
    provider_reason: "SMAD runner module is not importable.", analysis_id: "" }) });
  const controller = createVocalModeController({ ...api, projectFolder: () => "/project" });
  await controller.load();
  const section = controller.buildSection({});
  const text = section.textContent;
  assert.match(text, /SMAD runner module is not importable/);
  assert.match(text, /analysis cannot run until the pinned model is installed/);
  const analyzeButton = find(section, (node) => node.tagName === "BUTTON" && /Analyze vocal mode/.test(node.textContent));
  assert.equal(analyzeButton.disabled, true);
  // Clicking analyze anyway writes nothing and repeats the reason.
  await controller.analyze();
  assert.equal(api.calls.filter((call) => call.kind === "post").length, 0);
  assert.match(controller.view().error, /not available/);
});

test("opt-in: the toggle writes only that preference", async () => {
  const api = fakeApi();
  const controller = createVocalModeController({ ...api, projectFolder: () => "/project" });
  await controller.load();
  await controller.setEnabled(true);
  const posts = api.calls.filter((call) => call.kind === "post");
  assert.equal(posts.length, 1);
  assert.equal(posts[0].url, VOCAL_MODE_ROUTES.preferences);
  assert.deepEqual(posts[0].body, { project_folder: "/project", use_vocal_mode_in_story_build: true });
  assert.equal(controller.view().snapshot.enabled, true);
});

test("analyze: posts the current hash and reports a cache hit honestly", async () => {
  const api = fakeApi({ analyzeResult: { ok: true, created: false } });
  const controller = createVocalModeController({ ...api, projectFolder: () => "/project" });
  await controller.load();
  await controller.analyze({ mainAudioSha256: HASH });
  const post = api.calls.find((call) => call.kind === "post" && call.url === VOCAL_MODE_ROUTES.analyze);
  assert.deepEqual(post.body, { project_folder: "/project", main_audio_sha256: HASH });
  assert.match(controller.view().notice, /already analysed/);
});

test("analyze: a failure is shown and the state is not invented", async () => {
  const api = fakeApi({ analyzeError: "The main audio no longer matches." });
  const controller = createVocalModeController({ ...api, projectFolder: () => "/project" });
  await controller.load();
  await controller.analyze();
  assert.match(controller.view().error, /no longer matches/);
  assert.equal(controller.view().analyzing, false);
});

test("review: each approved cue is shown with its own times and text", async () => {
  const twoCues = scene({
    cue_count: 2,
    cues: [
      cue({ cue_id: "c1", text: "hold on", start_us: 0, end_us: 4_000_000 }),
      cue({ cue_id: "c2", text: "let go", start_us: 4_000_000, end_us: 8_000_000, status: "short_section", mode: "unknown", performance_hint: "" }),
    ],
    observation_text: "1 of 2 approved cue(s) measured: sung.",
  });
  const api = fakeApi({ state: statePayload({ scenes: [twoCues] }) });
  const controller = createVocalModeController({ ...api, projectFolder: () => "/project" });
  await controller.load();
  const section = controller.buildSection({});
  const text = section.textContent;
  assert.match(text, /0:00\.00-0:04\.00/);
  assert.match(text, /0:04\.00-0:08\.00/);
  assert.match(text, /“hold on”/);
  assert.match(text, /“let go”/);
  assert.match(text, /short cue needs padded analysis/);
  assert.match(text, /from 2 approved cue\(s\)/);
});

test("review: a scene with no supported performance suggests nothing", async () => {
  const api = fakeApi({ state: statePayload({ scenes: [scene({
    mode: "mixed", status: "mixed", performance_hint: "", cues: [],
  })] }) });
  const controller = createVocalModeController({ ...api, projectFolder: () => "/project" });
  await controller.load();
  const section = controller.buildSection({});
  assert.match(section.textContent, /No single measured consensus/);
  assert.equal(find(section, (node) => node.tagName === "SELECT").value, "");
});

test("apply: measured selection can be overridden through the host save", async () => {
  const applied = [];
  const api = fakeApi();
  const controller = createVocalModeController({
    ...api,
    projectFolder: () => "/project",
    onUsePerformance: async (sceneId, hint) => { applied.push([sceneId, hint]); },
  });
  await controller.load();
  const section = controller.buildSection({ numberById: { seg_a: 1, seg_b: 2 } });
  const select = find(section, (node) => node.tagName === "SELECT");
  assert.equal(select.value, "singing");
  select.value = "speaking";
  select.onchange();
  const useButton = find(section, (node) => node.tagName === "BUTTON" && node.textContent === "Save choice");
  useButton.onclick();
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.deepEqual(applied, [["seg_a", "speaking"]]);
  assert.equal(api.calls.filter((call) => call.kind === "post").length, 0, "the panel itself never writes the plan");
  assert.match(controller.view().notice, /as your own choice/);
});

test("measurements start collapsed and retain their open state across renders", async () => {
  const controller = createVocalModeController({ ...fakeApi(), projectFolder: () => "/project" });
  await controller.load();
  let list = find(controller.buildSection({}), (node) => node.tagName === "DETAILS" && node.textContent.includes("Scene measurements"));
  assert.equal(list.open, false);
  list.open = true;
  list.ontoggle();
  list = find(controller.buildSection({}), (node) => node.tagName === "DETAILS" && node.textContent.includes("Scene measurements"));
  assert.equal(list.open, true);
});

test("mount: a mounted panel repaints itself through replaceChildren and survives a detached holder", async () => {
  const api = fakeApi({ state: statePayload({ provider_available: false, available: false, analysis_id: "",
    provider_reason: "No pinned provider manifest was found." }) });
  const controller = createVocalModeController({ ...api, projectFolder: () => "/project" });
  const holder = document.createElement("div");
  document.body.append(holder);
  // Mounting must never assign to `children` (read-only in a real DOM) and must not throw.
  assert.doesNotThrow(() => controller.mount(holder, { numberById: { seg_a: 1 } }));
  assert.equal(holder._children.length, 1, "replaceChildren put the section in place");
  assert.match(holder.textContent, /Vocal mode \(measured singing vs\. speaking\)/);
  // The state arrives after the first paint: the panel repaints in place, without a whole-tab render.
  await controller.load();
  assert.match(holder.textContent, /No pinned provider manifest was found\./);
  // A second mount (a tab re-render) leaves the first holder detached; a later notify must not throw and
  // must not keep painting a holder that left the document.
  holder.remove();
  const second = document.createElement("div");
  document.body.append(second);
  controller.mount(second, {});
  await controller.load();
  assert.equal(holder._children.length, 1, "the detached holder is not repainted");
  assert.match(second.textContent, /No pinned provider manifest/);
});

test("mount: an unattached holder still paints once and is dropped after it leaves again", async () => {
  const api = fakeApi();
  const controller = createVocalModeController({ ...api, projectFolder: () => "/project" });
  const holder = document.createElement("div");
  assert.doesNotThrow(() => controller.mount(holder, {}));
  assert.equal(holder._children.length, 1);
  await controller.load();
  assert.equal(holder._children.length, 1, "an unattached holder that was never attached is still painted");
});

test("the panel never writes to a read-only children collection", async () => {
  const api = fakeApi();
  const controller = createVocalModeController({ ...api, projectFolder: () => "/project" });
  const holder = document.createElement("div");
  document.body.append(holder);
  controller.mount(holder, {});
  // `children` has only a getter on this double, exactly like the real DOM: any assignment throws.
  assert.throws(() => { holder.children = []; }, TypeError);
  await assert.doesNotReject(() => controller.load());
});

test("load: a failed state read is reported, not hidden", async () => {
  const api = fakeApi({ stateError: "vocal mode request failed" });
  const controller = createVocalModeController({ ...api, projectFolder: () => "/project" });
  await controller.load();
  assert.match(controller.view().error, /vocal mode request failed/);
});

test("load: an empty project folder reads nothing", async () => {
  const api = fakeApi();
  const controller = createVocalModeController({ ...api, projectFolder: () => "" });
  await controller.load();
  assert.equal(api.calls.length, 0);
  assert.equal(controller.view().snapshot.analysisId, "");
});

test("the section shows scene numbers and the measured basis", async () => {
  const api = fakeApi({ state: statePayload({ scenes: [scene(), scene({ scene_id: "seg_b", basis: "scene_windows",
    cue_count: 0, cues: [], mode: "spoken", performance_hint: "speaking" })] }) });
  const controller = createVocalModeController({ ...api, projectFolder: () => "/project" });
  await controller.load();
  const section = controller.buildSection({ numberById: { seg_a: 1, seg_b: 2 } });
  assert.match(section.textContent, /Scene 1/);
  assert.match(section.textContent, /Scene 2/);
  assert.match(section.textContent, /from 1 approved cue\(s\)/);
  assert.match(section.textContent, /whole scene \(no timed lyrics\)/);
});

test("the panel states the 4 s precision and the lyric source, and never implies cue accuracy", async () => {
  const api = fakeApi();
  const controller = createVocalModeController({ ...api, projectFolder: () => "/project" });
  await controller.load();
  const section = controller.buildSection({});
  const text = section.textContent;
  assert.match(text, /Cue timings from the approved Timing Stems snapshot/);
  assert.match(text, /measured on 4 s windows/);
  assert.match(text, /How precise is this\?/);
  assert.match(text, /whole 4 s windows/);
});

test("a project without approved cues says so instead of implying per-cue evidence", async () => {
  const api = fakeApi({ state: statePayload({
    lyric_source: "", lyric_available: false, lyric_stale: true,
    lyric_reason: "The approved timing was made for different main audio.",
    scenes: [scene({ basis: "scene_windows", cue_count: 0, cues: [] })],
  }) });
  const controller = createVocalModeController({ ...api, projectFolder: () => "/project" });
  await controller.load();
  const section = controller.buildSection({});
  const text = section.textContent;
  assert.match(text, /No approved timed lyric cues are in use/);
  assert.match(text, /Whole-scene measurement only: The approved timing was made for different main audio\./);
  assert.match(text, /whole scene \(no timed lyrics\)/);
});

test("short padded cue is labelled as padded", async () => {
  const api = fakeApi({ state: statePayload({ scenes: [scene({ cues: [cue({
    method: "cue_silence_padding", padding_us: 3000000,
  })] })] }) });
  const controller = createVocalModeController({ ...api, projectFolder: () => "/project" });
  await controller.load();
  assert.match(controller.buildSection({}).textContent, /silence-padded/);
});

test("a partial scene can offer its measured consensus", async () => {
  const api = fakeApi({ state: statePayload({ scenes: [scene({
    complete: false, partial: true, reason: "1 of 2 vocal cue(s) in this scene hold no usable measurement.",
    cues: [cue(), cue({ cue_id: "c2", text: "untimed", start_us: null, end_us: null, status: "incomplete",
      mode: "unknown", performance_hint: "" })],
  })] }) });
  const controller = createVocalModeController({ ...api, projectFolder: () => "/project" });
  await controller.load();
  const section = controller.buildSection({});
  assert.match(section.textContent, /INCOMPLETE/);
  assert.equal(find(section, (node) => node.tagName === "SELECT").value, "singing");
  assert.match(section.textContent, /cue has no usable vocal window/);
});

test("an unverified cue map retains the Use action for a complete result", async () => {
  const api = fakeApi({ state: statePayload({
    lyric_source: "builder_lyric_cue_map", lyric_binding: "unverified", lyric_available: true,
    scenes: [scene({ complete: true, partial: false, binding: "unverified", bound: false,
      reason: "The cue timings are not bound to the current audio." })],
  }) });
  const controller = createVocalModeController({ ...api, projectFolder: () => "/project" });
  await controller.load();
  const section = controller.buildSection({});
  assert.match(section.textContent, /Cue timings are provisional/);
  assert.match(section.textContent, /cannot be proven to belong to the current audio/);
  assert.equal(find(section, (node) => node.tagName === "SELECT").value, "singing");
});

test("a superseding analysis says the partial record was kept", async () => {
  const api = fakeApi({ analyzeResult: { ok: true, created: true, recovered_from: `speech_${"b".repeat(64)}` } });
  const controller = createVocalModeController({ ...api, projectFolder: () => "/project" });
  await controller.load();
  await controller.analyze();
  assert.match(controller.view().notice, /measured more of this audio than the previous partial analysis/);
  assert.match(controller.view().notice, /kept for inspection/);
});

test("a declined supersede shows the backend reason instead of pretending success", async () => {
  const api = fakeApi({ analyzeResult: { ok: true, created: false,
    reason: "The stored analysis already measured 20 of 21 windows; this attempt measured 1." } });
  const controller = createVocalModeController({ ...api, projectFolder: () => "/project" });
  await controller.load();
  await controller.analyze();
  assert.match(controller.view().notice, /already measured 20 of 21 windows/);
});

test("a stale approval withholds cue evidence and says so", async () => {
  const api = fakeApi({ state: statePayload({
    lyric_source: "timing_stems_snapshot", lyric_available: false, lyric_stale: true,
    lyric_binding: "stale",
    lyric_reason: "The approved timing was made for different audio, so no cue evidence is used.",
    scenes: [scene({ basis: "scene_windows", cue_count: 0, cues: [], complete: true, partial: false })],
  }) });
  const controller = createVocalModeController({ ...api, projectFolder: () => "/project" });
  await controller.load();
  const section = controller.buildSection({});
  assert.match(section.textContent, /The approved timing was made for different audio/);
  assert.match(section.textContent, /not the saved lyric cue map/);
  assert.doesNotMatch(section.textContent, /Cue timings are provisional/,
    "a stale approval is not merely provisional, it is withheld");
});
