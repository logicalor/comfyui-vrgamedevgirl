const assert = require("node:assert/strict");
const vm = require("node:vm");
const { test } = require("node:test");
const { readBuilderModule } = require("./builder_source.cjs");

const context = vm.createContext({ console, structuredClone, setTimeout, clearTimeout });
vm.runInContext(readBuilderModule("scene_planner.mjs"), context);
const run = (code) => vm.runInContext(code, context);
const plain = (value) => JSON.parse(JSON.stringify(value));

class FakeElement {
  constructor(tagName, document) {
    this.tagName = String(tagName).toUpperCase();
    this.ownerDocument = document;
    this.children = [];
    this.parent = null;
    this.style = { cssText: "", display: "" };
    this.dataset = {};
    this.listeners = {};
    this.ownText = "";
    this.value = "";
    this.placeholder = "";
    this.title = "";
    this.disabled = false;
    this.checked = false;
    this.rows = 0;
    this.open = false;
    this.tabIndex = 0;
    this.className = "";
  }
  append(...nodes) {
    for (const node of nodes) {
      const child = typeof node === "string" ? new FakeElement("#text", this.ownerDocument) : node;
      if (typeof node === "string") child.ownText = node;
      child.parent = this;
      this.children.push(child);
    }
  }
  replaceChildren(...nodes) {
    this.children = [];
    this.append(...nodes);
  }
  remove() {
    if (this.parent) this.parent.children = this.parent.children.filter((child) => child !== this);
    this.parent = null;
  }
  setAttribute(name, value) { this[name] = value; }
  getAttribute(name) { return this[name]; }
  addEventListener(name, handler) { (this.listeners[name] ||= []).push(handler); }
  fire(name, event = {}) { for (const handler of this.listeners[name] || []) handler({ target: this, preventDefault() {}, ...event }); }
  get options() { return this.children.filter((child) => child.tagName === "OPTION"); }
  get parentElement() { return this.parent; }
  get parentNode() { return this.parent; }
  get textContent() { return this.ownText + this.children.map((child) => child.textContent).join(""); }
  set textContent(value) { this.children = []; this.ownText = String(value); }
  click() { return this.onclick?.(); }
  focus() { this.focused = true; }
  all() { return [this, ...this.children.flatMap((child) => child.all())]; }
}

function fakeDocument() {
  const document = {
    activeElement: null,
    createElement: (tag) => new FakeElement(tag, document),
    createTextNode: (text) => { const node = new FakeElement("#text", document); node.ownText = String(text); return node; },
  };
  document.activeElement = new FakeElement("body", document);
  return document;
}

function controlsFor(document) {
  return {
    makeButton: (label) => { const button = new FakeElement("button", document); button.textContent = String(label); return button; },
    makeInput: (value = "", type = "text") => { const input = new FakeElement("input", document); input.value = String(value); input.type = type; return input; },
    makeCheckbox: (label, checked = false) => {
      const wrapper = new FakeElement("label", document);
      const input = new FakeElement("input", document);
      input.type = "checkbox";
      input.checked = Boolean(checked);
      wrapper.append(input, document.createTextNode(label));
      return { wrapper, input };
    },
    makeField: (label, control) => { const field = new FakeElement("label", document); field.append(document.createTextNode(label), control); return field; },
    makeSelect: (options = [], value = "") => {
      const select = new FakeElement("select", document);
      for (const option of options) {
        const node = new FakeElement("option", document);
        node.value = String(option?.value ?? option?.label ?? option ?? "");
        node.textContent = String(option?.label ?? option?.value ?? option ?? "");
        if (option?.disabled) node.disabled = true;
        if (option?.description) node.title = option.description;
        select.append(node);
      }
      select.value = String(value);
      return select;
    },
    toast: () => {},
  };
}

const plan = {
  plan_id: "plan_1760000000000_abcd1234",
  revision: 1,
  status: "fresh",
  hashes: { plan_hash: "p".repeat(64), source_snapshot_hash: "s".repeat(64), planning_input_hash: "i".repeat(64) },
  planning_input: { use_beats: true, settings: { min_us: 1000000, target_us: 8000000, variance_us: 2000000, hard_max_us: 10000000 } },
  source_snapshot: {
    cues: [
      { source_cue_id: "c0001", index: 1, start_us: 0, end_us: 1000000, text: "one", words_status: "complete", words: [{ source_word_id: "c0001:w0001", start_us: 0, end_us: 900000, text: "one" }] },
      { source_cue_id: "c0002", index: 2, start_us: 1500000, end_us: 2500000, text: "two", words_status: "none", words: [] },
    ],
  },
  compiled: {
    duration_us: 3000000,
    boundaries: [{ cut_id: "cut_000001500000", time_us: 1500000, kinds: ["beat", "cue_edge"] }],
    scenes: [
      {
        ordinal: 1, scene_id: "seg_p_abcd1234_001", start_us: 0, end_us: 1500000, duration_us: 1500000,
        start_cut_id: "cut_start", end_cut_id: "cut_000001500000", label: "Scene 1",
        lyric_text: "one", notices: [{ code: "below_min", message: "short scene" }],
        beat_alignment: { start: false, end: true, beat_ids: [3] },
        source_fragments: [{ fragment_id: "f_c0001_whole", source_cue_id: "c0001", kind: "whole", start_us: 0, end_us: 1000000, text: "one", source_word_ids: ["c0001:w0001"], original_cue_start_us: 0, original_cue_end_us: 1000000 }],
        lyric_cue_map: [{ type: "vocal", text: "one", start: 0, end: 1, vocal_start: 0, vocal_end: 0.9, source_cue_id: "c0001", source_fragment_id: "f_c0001_whole", source_word_ids: ["c0001:w0001"], words: [{ source_word_id: "c0001:w0001", text: "one", start: 0, end: 0.9 }] }],
      },
      {
        ordinal: 2, scene_id: "seg_p_abcd1234_002", start_us: 1500000, end_us: 3000000, duration_us: 1500000,
        start_cut_id: "cut_000001500000", end_cut_id: "cut_end", label: "Scene 2",
        lyric_text: "two", notices: [], beat_alignment: { start: true, end: false, beat_ids: [3] },
        source_fragments: [{ fragment_id: "f_c0002_whole", source_cue_id: "c0002", kind: "whole", start_us: 1500000, end_us: 2500000, text: "two", source_word_ids: [], original_cue_start_us: 1500000, original_cue_end_us: 2500000 }],
        lyric_cue_map: [{ type: "vocal", text: "two", start: 0, end: 1, vocal_start: null, vocal_end: null, source_cue_id: "c0002", source_fragment_id: "f_c0002_whole", source_word_ids: [], words: [] }],
      },
    ],
    warnings: [],
  },
};

const statePayload = {
  project_folder: "/project",
  approval: { exists: true, stale: false, has_word_snapshot: true, cue_count: 2 },
  snapshot_ready: true,
  settings: { min_us: 1000000, target_us: 8000000, variance_us: 2000000, hard_max_us: 10000000 },
  beats: { use_beats: true, beat_status: "cached", beat_count: 1, warning: "" },
  current_plan: null,
  plan_index: { revision: 0, plan_count: 0, current_plan_id: null },
};

function previewPayload(planId) {
  return {
    plan_id: planId,
    replacement: { existing_scene_count: 0, requires_confirmation: false, requires_acknowledge_replace: false, summary: "No existing base scenes will be removed." },
    confirmation: { required: false, acknowledge_replace: false },
    warnings: [],
  };
}

async function ticks(count = 4) {
  for (let index = 0; index < count; index += 1) await new Promise((resolve) => setTimeout(resolve, 0));
}

function findText(root, needle) {
  return root.all().some((element) => element.textContent.includes(needle));
}

function buttonWithText(root, text) {
  return root.all().find((element) => element.tagName === "BUTTON" && element.textContent === text) || null;
}

test("scene length helpers default, clamp and derive the read-only hard max", () => {
  assert.deepEqual(plain(run("normalizeSceneLengthSettings(null)")), { minSeconds: 1, targetSeconds: 8, varianceSeconds: 2 });
  assert.deepEqual(plain(run("normalizeSceneLengthSettings({ sceneLengthSettings: { minSeconds: 2, targetSeconds: 6.5, varianceSeconds: 1.5 } })")), { minSeconds: 2, targetSeconds: 6.5, varianceSeconds: 1.5 });
  assert.deepEqual(plain(run("normalizeSceneLengthSettings({ min_us: 2500000, target_us: 7000000, variance_us: 500000 })")), { minSeconds: 2.5, targetSeconds: 7, varianceSeconds: 0.5 });
  assert.deepEqual(plain(run("normalizeSceneLengthSettings({ minSeconds: 12, targetSeconds: 8, varianceSeconds: -1 })")), { minSeconds: 12, targetSeconds: 12, varianceSeconds: 0 });
  const contextValue = plain(run("plannerDurationContext({ minSeconds: 1, targetSeconds: 8, varianceSeconds: 2 })"));
  assert.equal(contextValue.hardMaxSeconds, 10);
  assert.match(contextValue.text, /Hard max 10\.000s/);
  assert.equal(run("formatPlannerSeconds(1.23456)"), "1.235s");
});

test("state machine covers blocked, planning, ready, stale, error, applied and alternative states", () => {
  const name = (input) => run(`plannerStateName(${JSON.stringify(input)})`);
  assert.equal(name({ snapshotReady: false }), "blocked");
  assert.equal(name({ snapshotReady: true }), "ready");
  assert.equal(name({ snapshotReady: true, planning: true }), "planning");
  assert.equal(name({ snapshotReady: true, alternativeCompiling: true }), "alternative_compiling");
  assert.equal(name({ snapshotReady: true, plan: { status: "fresh", freshness: { status: "fresh" } } }), "plan_ready");
  assert.equal(name({ snapshotReady: true, plan: { status: "stale" } }), "plan_stale");
  assert.equal(name({ snapshotReady: true, plan: { status: "applied" } }), "applied");
  assert.equal(name({ snapshotReady: true, plan: { status: "fresh" }, error: "bad" }), "error_keep_previous");
  assert.equal(name({ applying: true, snapshotReady: true }), "applying");
});

test("blocking reasons explain no approval, stale and legacy word snapshots", () => {
  const reason = (value) => run(`plannerBlockingReason(${JSON.stringify(value)})`);
  assert.match(reason({ approval: { exists: false } }), /Approve a stem/);
  assert.match(reason({ approval: { exists: true, stale: true, stale_reason: "stem changed" } }), /stale.*stem changed/);
  assert.match(reason({ approval: { exists: true, has_word_snapshot: false } }), /re-approve/i);
  assert.match(reason({ approval: { exists: true, has_word_snapshot: true }, snapshot_ready: false }), /not ready/);
  assert.equal(reason(statePayload), "");
  assert.equal(run("plannerCanPlan(" + JSON.stringify(statePayload) + ")"), true);
  assert.equal(run("plannerPlanFresh({ status: 'stale' })"), false);
  assert.equal(run("plannerPlanFresh({ status: 'fresh', freshness: { status: 'fresh' } })"), true);
});

test("payload helpers include no browser timestamps and use the exact route fields", () => {
  const planPayload = plain(run(`scenePlannerPlanPayload({ projectFolder: "/p", expectedSaveRevision: 7, guidance: "g", useBeats: true })`));
  assert.deepEqual(planPayload, { project_folder: "/p", expected_save_revision: 7, guidance: "g", use_beats: true });
  const alternative = plain(run(`scenePlannerAlternativePayload({ projectFolder: "/p", planId: "plan", boundaryIndex: 2, cutId: "cut_x" })`));
  assert.deepEqual(alternative, { project_folder: "/p", plan_id: "plan", boundary_index: 2, cut_id: "cut_x" });
  const preview = plain(run(`scenePlannerApplyPreviewPayload({ projectFolder: "/p", planId: "plan", expectedSaveRevision: 4, guidance: "g", useBeats: false })`));
  assert.deepEqual(preview, { project_folder: "/p", plan_id: "plan", expected_save_revision: 4, guidance: "g", use_beats: false });
  const apply = plain(run(`scenePlannerApplyPayload({ projectFolder: "/p", plan: ${JSON.stringify(plan)}, expectedSaveRevision: 4, confirm: true, acknowledgeReplace: true, acknowledgeOverlays: true, guidance: "g", useBeats: false })`));
  assert.equal(apply.confirm, true);
  assert.equal(apply.acknowledge_replace, true);
  assert.equal(apply.acknowledge_overlays, true);
  assert.equal(apply.guidance, "g");
  assert.equal(apply.use_beats, false);
  assert.equal(Object.prototype.hasOwnProperty.call(apply, "start"), false);
});

test("cue, scene, detail and boundary rows expose the immutable lane and contiguous scene lane", () => {
  const cues = plain(run(`plannerCueRows(${JSON.stringify(plan)})`));
  assert.equal(cues.length, 2);
  assert.equal(cues[0].sourceCueId, "c0001");
  assert.equal(cues[1].gapBeforeSeconds, 0.5);
  assert.equal(cues[1].beatStart, true);
  assert.deepEqual(cues[0].sceneOrdinals, [1]);
  assert.deepEqual(cues[0].fragmentIds, ["f_c0001_whole"]);
  const scenes = plain(run(`plannerSceneRows(${JSON.stringify(plan)})`));
  assert.equal(scenes.length, 2);
  assert.equal(scenes[0].durationSeconds, 1.5);
  assert.equal(scenes[0].noticeText, "short scene");
  assert.equal(scenes[1].beatStart, true);
  assert.deepEqual(scenes[0].sourceCueIds, ["c0001"]);
  const detail = plain(run(`plannerSceneDetailRows(${JSON.stringify(plan)}, 1)`));
  assert.equal(detail.fragments[0].fragmentId, "f_c0001_whole");
  assert.equal(detail.cueMap[0].cueId, "c0001");
  assert.equal(detail.cueMap[0].words[0].id, "c0001:w0001");
  const boundaries = plain(run(`plannerBoundaryRows(${JSON.stringify(plan)})`));
  assert.equal(boundaries.length, 1);
  assert.equal(boundaries[0].boundaryIndex, 0);
  assert.deepEqual(boundaries[0].kinds, ["beat", "cue_edge"]);
});

test("alternative options carry validity and visible reasons", () => {
  const options = plain(run(`plannerAlternativeOptions({ alternatives: [
    { cut_id: "cut_a", time_us: 1500000, kinds: ["gap"], valid: true, reason: "" },
    { cut_id: "cut_b", time_us: 1600000, kinds: ["gap"], valid: false, reason: "would create a scene below the 1000 \u00b5s minimum" }
  ] })`));
  assert.equal(options[0].disabled, false);
  assert.equal(options[1].disabled, true);
  assert.match(options[1].label, /below the 1000/);
  assert.equal(options[1].reason, "would create a scene below the 1000 \u00b5s minimum");
});

test("renderer setup, two lanes, text tables, boundary alternatives and no fake apply", async () => {
  const document = fakeDocument();
  const calls = [];
  let state = { ...statePayload };
  const request = async (url, body) => {
    calls.push({ url, body });
    if (url.endsWith("/state")) return state;
    if (url.endsWith("/apply_preview")) return previewPayload(body?.plan_id || plan.plan_id);
    if (url.endsWith("/plan")) return { plan, plan_id: plan.plan_id, revision: 1, plan_hash: plan.hashes.plan_hash, source_snapshot_hash: plan.hashes.source_snapshot_hash, planning_input_hash: plan.hashes.planning_input_hash, scene_count: 2, beat: { use_beats: true, status: "cached", count: 1, warning: "" } };
    if (url.endsWith("/alternatives")) return { alternatives: [{ cut_id: "cut_alt", time_us: 1200000, kinds: ["gap"], valid: true, reason: "" }, { cut_id: "cut_bad", time_us: 1300000, kinds: ["gap"], valid: false, reason: "below minimum" }] };
    if (url.endsWith("/alternative")) return { plan: { ...plan, plan_id: "plan_new", revision: 2 }, plan_id: "plan_new", revision: 2, plan_hash: "n".repeat(64), scene_count: 2 };
    throw new Error(`unexpected ${url}`);
  };
  let applied = 0;
  const panel = run("createScenePlannerPanel")({
    projectFolder: "/project",
    getExpectedSaveRevision: () => 3,
    postJson: request,
    document,
    controls: controlsFor(document),
    onApply: () => { applied += 1; },
  });
  await ticks();
  assert.equal(findText(panel.element, "Planning guidance (optional)"), true);
  assert.equal(findText(panel.element, "Use musical beat markers"), true);
  assert.equal(findText(panel.element, "Min 1.000s · Target 8.000s · Hard max 10.000s"), true);
  assert.equal(findText(panel.element, "Plan scenes with LLM"), true);
  assert.equal(panel.element.all().some((element) => element.getAttribute?.("role") === "status"), true);
  assert.equal(panel.element.all().some((element) => element.getAttribute?.("role") === "alert"), true);
  const heading = panel.element.all().find((element) => element.getAttribute?.("data-scene-planner-heading") === "true");
  assert.equal(heading.tabIndex, -1);

  const planButton = buttonWithText(panel.element, "Plan scenes with LLM");
  assert.equal(Boolean(planButton), true);
  planButton.click();
  await ticks();
  assert.equal(calls.filter((call) => call.url.endsWith("/plan")).length, 1);
  assert.equal(findText(panel.element, "Scene table"), true);
  assert.equal(findText(panel.element, "Cue table"), true);
  assert.equal(findText(panel.element, "Derived scene-relative cue map"), true);
  assert.equal(findText(panel.element, "short scene"), true);
  assert.equal(applied, 0);

  const applyButton = buttonWithText(panel.element, "Apply current plan");
  assert.equal(applyButton.disabled, true);

  const boundarySelect = panel.element.all().find((element) => element.tagName === "SELECT" && element["aria-label"] === "Alternative cut for boundary 1");
  assert.equal(Boolean(boundarySelect), true);
  boundarySelect.value = "__load__";
  boundarySelect.fire("change");
  await ticks();
  assert.equal(calls.filter((call) => call.url.endsWith("/alternatives")).length, 1);
  const reloadedBoundary = panel.element.all().find((element) => element.tagName === "SELECT" && element["aria-label"] === "Alternative cut for boundary 1");
  assert.equal(reloadedBoundary.options.some((option) => option.disabled && option.textContent.includes("below minimum")), true);
  reloadedBoundary.value = "cut_alt";
  reloadedBoundary.fire("change");
  await ticks();
  assert.equal(calls.filter((call) => call.url.endsWith("/alternative")).length, 1);
  assert.equal(findText(panel.element, "Plan revision 2"), true);
  const focusedHeading = panel.element.all().find((element) => element.getAttribute?.("data-scene-planner-heading") === "true");
  assert.equal(focusedHeading.focused, true);
});

test("duplicate planning submissions are prevented and confirmation resets after a new revision", async () => {
  const document = fakeDocument();
  let releasePlan;
  const planGate = new Promise((resolve) => { releasePlan = resolve; });
  let planCalls = 0;
  const request = async (url) => {
    if (url.endsWith("/state")) return statePayload;
    if (url.endsWith("/apply_preview")) return previewPayload(plan.plan_id);
    if (url.endsWith("/plan")) {
      planCalls += 1;
      await planGate;
      return { plan, plan_id: plan.plan_id, revision: 1, plan_hash: plan.hashes.plan_hash, scene_count: 2, beat: { use_beats: true, status: "cached", count: 1, warning: "" } };
    }
    if (url.endsWith("/alternatives")) return { alternatives: [{ cut_id: "cut_alt", time_us: 1200000, kinds: ["gap"], valid: true, reason: "" }] };
    if (url.endsWith("/alternative")) return { plan: { ...plan, plan_id: "plan_new", revision: 2 }, plan_id: "plan_new", revision: 2, plan_hash: "n".repeat(64), scene_count: 2 };
    throw new Error("unexpected");
  };
  let applied = 0;
  const panel = run("createScenePlannerPanel")({
    projectFolder: "/project", getExpectedSaveRevision: () => 1, postJson: request, document,
    controls: controlsFor(document), onApply: () => { applied += 1; },
  });
  await ticks();
  buttonWithText(panel.element, "Plan scenes with LLM").click();
  await ticks(1);
  buttonWithText(panel.element, "Plan scenes with LLM").click();
  releasePlan();
  await ticks();
  assert.equal(planCalls, 1);
  assert.equal(applied, 0);

  const confirmInput = panel.element.all().find((element) => element.tagName === "INPUT" && element.parentElement?.textContent.includes("I reviewed this plan"));
  assert.equal(Boolean(confirmInput), true);
  confirmInput.checked = true;
  confirmInput.fire("change");
  await ticks(1);
  assert.equal(buttonWithText(panel.element, "Apply current plan").disabled, false);
  const boundarySelect = panel.element.all().find((element) => element.tagName === "SELECT" && element["aria-label"] === "Alternative cut for boundary 1");
  boundarySelect.value = "__load__";
  boundarySelect.fire("change");
  await ticks();
  const reloaded = panel.element.all().find((element) => element.tagName === "SELECT" && element["aria-label"] === "Alternative cut for boundary 1");
  reloaded.value = "cut_alt";
  reloaded.fire("change");
  await ticks();
  const confirmAfter = panel.element.all().find((element) => element.tagName === "INPUT" && element.parentElement?.textContent.includes("I reviewed this plan"));
  assert.equal(confirmAfter.checked, false);
  assert.equal(buttonWithText(panel.element, "Apply current plan").disabled, true);
});

test("a successful apply keeps the reviewed plan visible with an applied status", async () => {
  const document = fakeDocument();
  const request = async (url) => {
    if (url.endsWith("/state")) return statePayload;
    if (url.endsWith("/apply_preview")) return previewPayload(plan.plan_id);
    if (url.endsWith("/plan")) return { plan, plan_id: plan.plan_id, revision: 1, plan_hash: plan.hashes.plan_hash, scene_count: 2, beat: { use_beats: true, status: "cached", count: 1, warning: "" } };
    throw new Error("unexpected");
  };
  let applied = 0;
  const panel = run("createScenePlannerPanel")({
    projectFolder: "/project", getExpectedSaveRevision: () => 1, postJson: request, document,
    controls: controlsFor(document), onApply: async () => { applied += 1; },
  });
  await ticks();
  buttonWithText(panel.element, "Plan scenes with LLM").click();
  await ticks();
  const confirmInput = panel.element.all().find((element) => element.tagName === "INPUT" && element.parentElement?.textContent.includes("I reviewed this plan"));
  confirmInput.checked = true;
  confirmInput.fire("change");
  await ticks(1);
  assert.equal(buttonWithText(panel.element, "Apply current plan").disabled, false);
  buttonWithText(panel.element, "Apply current plan").click();
  await ticks();
  assert.equal(applied, 1);
  assert.equal(findText(panel.element, "This plan has been applied."), true);
  assert.equal(buttonWithText(panel.element, "Apply current plan").disabled, true);
  // The full review does not disappear when the plan becomes applied.
  assert.equal(findText(panel.element, "Scene table"), true);
});

test("applying disables plan-changing controls and blocks review mutations", async () => {
  const document = fakeDocument();
  const calls = { plan: 0, alternatives: 0, preview: 0 };
  let releaseApply;
  const applyGate = new Promise((resolve) => { releaseApply = resolve; });
  const request = async (url) => {
    if (url.endsWith("/state")) return statePayload;
    if (url.endsWith("/apply_preview")) {
      calls.preview += 1;
      return previewPayload(plan.plan_id);
    }
    if (url.endsWith("/plan")) {
      calls.plan += 1;
      return { plan, plan_id: plan.plan_id, revision: 1, plan_hash: plan.hashes.plan_hash, scene_count: 2, beat: { use_beats: true, status: "cached", count: 1, warning: "" } };
    }
    if (url.endsWith("/alternatives")) {
      calls.alternatives += 1;
      return { alternatives: [{ cut_id: "cut_alt", time_us: 1200000, kinds: ["gap"], valid: true, reason: "" }] };
    }
    throw new Error("unexpected");
  };
  const panel = run("createScenePlannerPanel")({
    projectFolder: "/project", getExpectedSaveRevision: () => 1, postJson: request, document,
    controls: controlsFor(document), onApply: () => applyGate,
  });
  await ticks();
  buttonWithText(panel.element, "Plan scenes with LLM").click();
  await ticks();
  const confirmInput = panel.element.all().find((element) => element.tagName === "INPUT" && element.parentElement?.textContent.includes("I reviewed this plan"));
  confirmInput.checked = true;
  confirmInput.fire("change");
  await ticks();
  buttonWithText(panel.element, "Apply current plan").click();
  await ticks(1);

  assert.equal(buttonWithText(panel.element, "Regenerate plan").disabled, true);
  const guidance = panel.element.all().find((element) => element.tagName === "TEXTAREA");
  assert.equal(guidance.disabled, true);
  const beatInput = panel.element.all().find((element) => element.tagName === "INPUT" && element.parentElement?.textContent.includes("Use musical beat markers"));
  assert.equal(beatInput.disabled, true);
  const confirmDuringApply = panel.element.all().find((element) => element.tagName === "INPUT" && element.parentElement?.textContent.includes("I reviewed this plan"));
  assert.equal(confirmDuringApply.disabled, true);
  const boundarySelect = panel.element.all().find((element) => element.tagName === "SELECT" && element["aria-label"] === "Alternative cut for boundary 1");
  assert.equal(boundarySelect.disabled, true);

  const planCalls = calls.plan;
  const alternativeCalls = calls.alternatives;
  buttonWithText(panel.element, "Regenerate plan").click();
  boundarySelect.value = "__load__";
  boundarySelect.fire("change");
  await ticks(1);
  assert.equal(calls.plan, planCalls);
  assert.equal(calls.alternatives, alternativeCalls);

  releaseApply();
  await ticks();
  assert.equal(findText(panel.element, "This plan has been applied."), true);
});

test("apply only marks the plan captured when it started", async () => {
  const document = fakeDocument();
  let releaseApply;
  const applyGate = new Promise((resolve) => { releaseApply = resolve; });
  const request = async (url) => {
    if (url.endsWith("/state")) return statePayload;
    if (url.endsWith("/apply_preview")) return previewPayload(plan.plan_id);
    if (url.endsWith("/plan")) return { plan, plan_id: plan.plan_id, revision: 1, plan_hash: plan.hashes.plan_hash, scene_count: 2, beat: { use_beats: true, status: "cached", count: 1, warning: "" } };
    throw new Error("unexpected");
  };
  const panel = run("createScenePlannerPanel")({
    projectFolder: "/project", getExpectedSaveRevision: () => 1, postJson: request, document,
    controls: controlsFor(document), onApply: () => applyGate,
  });
  await ticks();
  buttonWithText(panel.element, "Plan scenes with LLM").click();
  await ticks();
  const confirmInput = panel.element.all().find((element) => element.tagName === "INPUT" && element.parentElement?.textContent.includes("I reviewed this plan"));
  confirmInput.checked = true;
  confirmInput.fire("change");
  await ticks();
  buttonWithText(panel.element, "Apply current plan").click();
  await ticks(1);
  panel.state().plan.plan_id = "plan_different";
  releaseApply();
  await ticks();
  assert.equal(findText(panel.element, "This plan has been applied."), false);
});

test("a late alternatives response for an older plan is ignored", async () => {
  const document = fakeDocument();
  let releaseAlternatives;
  const alternativesGate = new Promise((resolve) => { releaseAlternatives = resolve; });
  const request = async (url) => {
    if (url.endsWith("/state")) return statePayload;
    if (url.endsWith("/plan")) return { plan, plan_id: plan.plan_id, revision: 1, plan_hash: plan.hashes.plan_hash, scene_count: 2, beat: { use_beats: true, status: "cached", count: 1, warning: "" } };
    if (url.endsWith("/alternatives")) {
      await alternativesGate;
      return { alternatives: [{ cut_id: "cut_alt", time_us: 1200000, kinds: ["gap"], valid: true, reason: "" }] };
    }
    throw new Error("unexpected");
  };
  const panel = run("createScenePlannerPanel")({
    projectFolder: "/project", getExpectedSaveRevision: () => 1, postJson: request, document,
    controls: controlsFor(document), onApply: async () => {},
  });
  await ticks();
  buttonWithText(panel.element, "Plan scenes with LLM").click();
  await ticks();
  const select = panel.element.all().find((element) => element.tagName === "SELECT" && element["aria-label"] === "Alternative cut for boundary 1");
  select.value = "__load__";
  select.fire("change");
  await ticks(1);
  panel.state().plan.plan_id = "plan_other";
  releaseAlternatives();
  await ticks();
  const after = panel.element.all().find((element) => element.tagName === "SELECT" && element["aria-label"] === "Alternative cut for boundary 1");
  assert.equal(after.options.some((option) => option.value === "cut_alt"), false);
});

test("state refresh sends the current guidance and beat toggle", async () => {
  const document = fakeDocument();
  const stateRequests = [];
  const request = async (url, body) => {
    if (url.endsWith("/state")) {
      stateRequests.push(body);
      return { ...statePayload, current_plan: null };
    }
    throw new Error("unexpected");
  };
  const panel = run("createScenePlannerPanel")({
    projectFolder: "/project", getExpectedSaveRevision: () => 1, postJson: request, document,
    controls: controlsFor(document),
  });
  await ticks();
  assert.equal(stateRequests[0].guidance, "");
  assert.equal(stateRequests[0].use_beats, true);

  const guidance = panel.element.all().find((element) => element.tagName === "TEXTAREA");
  guidance.value = "steady camera";
  guidance.fire("input");
  guidance.fire("change");
  await ticks();
  assert.equal(stateRequests.at(-1).guidance, "steady camera");

  const beatInput = panel.element.all().find((element) => element.tagName === "INPUT" && element.parentElement?.textContent.includes("Use musical beat markers"));
  beatInput.checked = false;
  beatInput.fire("change");
  await ticks();
  assert.equal(stateRequests.at(-1).use_beats, false);
});

test("toggling beats immediately resets apply confirmation", async () => {
  const document = fakeDocument();
  const request = async (url) => {
    if (url.endsWith("/state")) return statePayload;
    if (url.endsWith("/plan")) return { plan, plan_id: plan.plan_id, revision: 1, plan_hash: plan.hashes.plan_hash, scene_count: 2, beat: { use_beats: true, status: "cached", count: 1, warning: "" } };
    if (url.endsWith("/apply_preview")) return previewPayload(plan.plan_id);
    throw new Error("unexpected");
  };
  const panel = run("createScenePlannerPanel")({
    projectFolder: "/project", getExpectedSaveRevision: () => 1, postJson: request, document,
    controls: controlsFor(document), onApply: async () => {},
  });
  await ticks();
  buttonWithText(panel.element, "Plan scenes with LLM").click();
  await ticks();
  const confirmInput = panel.element.all().find((element) => element.tagName === "INPUT" && element.parentElement?.textContent.includes("I reviewed this plan"));
  confirmInput.checked = true;
  confirmInput.fire("change");
  await ticks();
  assert.equal(buttonWithText(panel.element, "Apply current plan").disabled, false);
  const beatInput = panel.element.all().find((element) => element.tagName === "INPUT" && element.parentElement?.textContent.includes("Use musical beat markers"));
  beatInput.checked = false;
  beatInput.fire("change");
  const confirmAfter = panel.element.all().find((element) => element.tagName === "INPUT" && element.parentElement?.textContent.includes("I reviewed this plan"));
  assert.equal(confirmAfter.checked, false);
  assert.equal(buttonWithText(panel.element, "Apply current plan").disabled, true);
});

test("a source change resets the replacement confirmation and keeps the stale plan visible", async () => {
  const document = fakeDocument();
  let state = { ...statePayload };
  const request = async (url) => {
    if (url.endsWith("/state")) return state;
    if (url.endsWith("/apply_preview")) return previewPayload(plan.plan_id);
    if (url.endsWith("/plan")) return { plan, plan_id: plan.plan_id, revision: 1, plan_hash: plan.hashes.plan_hash, scene_count: 2, beat: { use_beats: true, status: "cached", count: 1, warning: "" } };
    if (url.endsWith("/alternatives")) return { alternatives: [] };
    throw new Error("unexpected");
  };
  const panel = run("createScenePlannerPanel")({
    projectFolder: "/project", getExpectedSaveRevision: () => 1, postJson: request, document,
    controls: controlsFor(document), onApply: async () => {},
  });
  await ticks();
  buttonWithText(panel.element, "Plan scenes with LLM").click();
  await ticks();
  const confirmInput = panel.element.all().find((element) => element.tagName === "INPUT" && element.parentElement?.textContent.includes("I reviewed this plan"));
  confirmInput.checked = true;
  confirmInput.fire("change");
  await ticks(1);
  assert.equal(confirmInput.checked, true);

  const summary = panel.state().state.current_plan;
  state = {
    ...state,
    current_plan: {
      ...summary,
      freshness: { status: "stale", hard_changes: [{ field: "settings", message: "The saved duration settings changed." }], soft_changes: [] },
    },
  };
  await panel.refresh();
  await ticks();
  const after = panel.element.all().find((element) => element.tagName === "INPUT" && element.parentElement?.textContent.includes("I reviewed this plan"));
  assert.equal(after.checked, false);
  assert.equal(buttonWithText(panel.element, "Apply current plan").disabled, true);
  assert.equal(findText(panel.element, "This plan cannot be applied until it is regenerated."), true);
  assert.equal(findText(panel.element, "Scene table"), true);
});

test("without an apply hook the panel never fakes a successful apply", async () => {
  const document = fakeDocument();
  const request = async (url) => {
    if (url.endsWith("/state")) return statePayload;
    if (url.endsWith("/apply_preview")) return previewPayload(plan.plan_id);
    if (url.endsWith("/plan")) return { plan, plan_id: plan.plan_id, revision: 1, plan_hash: plan.hashes.plan_hash, scene_count: 2, beat: { use_beats: true, status: "cached", count: 1, warning: "" } };
    throw new Error("unexpected");
  };
  const panel = run("createScenePlannerPanel")({ projectFolder: "/project", getExpectedSaveRevision: () => 1, postJson: request, document, controls: controlsFor(document) });
  await ticks();
  buttonWithText(panel.element, "Plan scenes with LLM").click();
  await ticks();
  const confirmInput = panel.element.all().find((element) => element.tagName === "INPUT" && element.parentElement?.textContent.includes("I reviewed this plan"));
  confirmInput.checked = true;
  confirmInput.fire("change");
  await ticks(1);
  const applyButton = buttonWithText(panel.element, "Apply current plan");
  assert.equal(applyButton.disabled, true);
  assert.match(applyButton.title, /Builder timeline/);
  assert.equal(findText(panel.element, "This plan has been applied."), false);
});

test("failed plan and failed alternative keep the previous valid preview visible", async () => {
  const document = fakeDocument();
  let failPlan = false;
  const request = async (url, body) => {
    if (url.endsWith("/state")) return statePayload;
    if (url.endsWith("/apply_preview")) return previewPayload(plan.plan_id);
    if (url.endsWith("/plan")) {
      if (failPlan) throw new Error("runner failed");
      return { plan, plan_id: plan.plan_id, revision: 1, plan_hash: plan.hashes.plan_hash, scene_count: 2, beat: { use_beats: true, status: "cached", count: 1, warning: "" } };
    }
    if (url.endsWith("/alternatives")) return { alternatives: [{ cut_id: "cut_bad", time_us: 1300000, kinds: ["gap"], valid: true, reason: "" }] };
    if (url.endsWith("/alternative")) throw new Error("alternative rejected");
    throw new Error("unexpected");
  };
  const panel = run("createScenePlannerPanel")({ projectFolder: "/project", getExpectedSaveRevision: () => 1, postJson: request, document, controls: controlsFor(document) });
  await ticks();
  buttonWithText(panel.element, "Plan scenes with LLM").click();
  await ticks();
  assert.equal(findText(panel.element, "Scene table"), true);
  failPlan = true;
  buttonWithText(panel.element, "Regenerate plan").click();
  await ticks();
  assert.equal(findText(panel.element, "runner failed"), true);
  const alert = panel.element.all().find((element) => element.getAttribute?.("role") === "alert");
  const status = panel.element.all().find((element) => element.getAttribute?.("role") === "status");
  assert.equal(alert.textContent, "runner failed");
  assert.equal(status.textContent.includes("runner failed"), false);
  assert.equal(findText(panel.element, "Scene table"), true);
  const boundarySelect = panel.element.all().find((element) => element.tagName === "SELECT" && element["aria-label"] === "Alternative cut for boundary 1");
  boundarySelect.value = "__load__";
  boundarySelect.fire("change");
  await ticks();
  const reloaded = panel.element.all().find((element) => element.tagName === "SELECT" && element["aria-label"] === "Alternative cut for boundary 1");
  reloaded.value = "cut_bad";
  reloaded.fire("change");
  await ticks();
  assert.equal(findText(panel.element, "alternative rejected"), true);
  assert.equal(findText(panel.element, "Scene table"), true);
});

test("blocked and legacy states explain why planning is unavailable", async () => {
  const legacy = fakeDocument();
  const legacyPanel = run("createScenePlannerPanel")({
    projectFolder: "/project",
    getExpectedSaveRevision: () => 1,
    postJson: async (url) => url.endsWith("/state") ? {
      ...statePayload,
      snapshot_ready: false,
      approval: { exists: true, stale: false, has_word_snapshot: false },
      current_plan: null,
    } : {},
    document: legacy,
    controls: controlsFor(legacy),
  });
  await ticks();
  assert.equal(findText(legacyPanel.element, "Re-approve"), true);
  const planButton = buttonWithText(legacyPanel.element, "Plan scenes with LLM");
  assert.equal(planButton.disabled, true);
});

test("applied and soft-context summaries are visible without a loaded full plan", async () => {
  const document = fakeDocument();
  const panel = run("createScenePlannerPanel")({
    projectFolder: "/project",
    getExpectedSaveRevision: () => 1,
    postJson: async (url) => url.endsWith("/state") ? {
      ...statePayload,
      current_plan: { plan_id: "plan_done", revision: 3, plan_hash: "p", status: "applied", scene_count: 2, freshness: { status: "fresh", hard_changes: [], soft_changes: [{ field: "guidance", message: "Guidance changed." }] } },
    } : {},
    document,
    controls: controlsFor(document),
  });
  await ticks();
  assert.equal(findText(panel.element, "Guidance changed."), true);
  assert.equal(findText(panel.element, "Regenerate to use the new context"), true);
  assert.equal(findText(panel.element, "This plan has been applied."), true);
});
