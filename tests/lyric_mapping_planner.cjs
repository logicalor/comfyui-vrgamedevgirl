const assert = require("node:assert/strict");
const vm = require("node:vm");
const { test } = require("node:test");
const { readBuilderModule } = require("./builder_source.cjs");

class FakeElement {
  constructor(tagName, document) {
    this.tagName = String(tagName).toUpperCase();
    this.ownerDocument = document;
    this.children = [];
    this.parent = null;
    this.style = { cssText: "" };
    this.dataset = {};
    this.listeners = {};
    this.ownText = "";
    this.innerHTML = "";
    this.value = "";
    this.placeholder = "";
    this.tabIndex = 0;
    this.className = "";
    this.checked = false;
    this.type = "";
    this.rows = 0;
  }
  append(...nodes) {
    for (const node of nodes) {
      const child = typeof node === "string" ? this.ownerDocument.createTextNode(node) : node;
      if (child.parent) child.parent.children = child.parent.children.filter((item) => item !== child);
      child.parent = this;
      this.children.push(child);
    }
  }
  appendChild(node) { this.append(node); return node; }
  replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
  remove() {
    if (this.parent) this.parent.children = this.parent.children.filter((child) => child !== this);
    this.parent = null;
  }
  setAttribute(name, value) { this[name] = value; }
  getAttribute(name) { return this[name]; }
  addEventListener(name, handler) { (this.listeners[name] ||= []).push(handler); }
  fire(name, event = {}) {
    for (const handler of this.listeners[name] || []) handler({ target: this, preventDefault() {}, ...event });
  }
  click() { return this.onclick?.(); }
  focus() { this.focused = true; }
  contains(node) {
    if (node === this) return true;
    return this.children.some((child) => child.contains?.(node));
  }
  get textContent() { return this.ownText + this.children.map((child) => child.textContent).join(""); }
  set textContent(value) { this.children = []; this.ownText = String(value); }
  all() { return [this, ...this.children.flatMap((child) => child.all())]; }
}

function fakeDocument() {
  const document = {
    activeElement: null,
    createElement: (tag) => new FakeElement(tag, document),
    createTextNode: (text) => {
      const node = new FakeElement("#text", document);
      node.ownText = String(text);
      return node;
    },
  };
  document.body = new FakeElement("body", document);
  document.documentElement = document.body;
  return document;
}

function buttonWithText(root, text) {
  return root.all().find((element) => element.tagName === "BUTTON" && element.textContent === text) || null;
}

function findText(root, needle) {
  return root.all().some((element) => element.textContent.includes(needle));
}

function makeContext({ manualOnly = false } = {}) {
  const document = fakeDocument();
  const createdPlanners = [];
  const destroyed = [];
  const imports = [];
  const plannerElement = document.createElement("div");
  plannerElement.textContent = "planner-stub";
  const context = vm.createContext({
    console,
    document,
    window: { addEventListener() {}, removeEventListener() {} },
    structuredClone,
    llmText: (text) => String(text),
    bindLlmText: (element, property, text) => { element[property] = text; },
    escapeHtml: (text) => String(text),
    makeButton: (label) => {
      const button = document.createElement("button");
      button.textContent = String(label);
      return button;
    },
    makeCheckbox: (label, checked = false) => {
      const wrapper = document.createElement("label");
      const input = document.createElement("input");
      input.type = "checkbox";
      input.checked = Boolean(checked);
      wrapper.append(input, document.createTextNode(label));
      return { wrapper, input };
    },
    makeField: (label, control) => {
      const wrapper = document.createElement("label");
      wrapper.append(document.createTextNode(label), control);
      return wrapper;
    },
    makeInput: () => document.createElement("input"),
    toast: () => {},
    audioUrl: (value) => `audio:${value}`,
    formatDurationSeconds: (value) => String(value),
    formatTime: (value) => String(value),
    applyLyricSectionsFromReferenceText: () => [],
    showTimestampedLyricsHintModal: async () => {},
    isNoLipSyncSingerChoice: () => false,
    normalizeFluxReferenceBuilder: (value) => value || { subjects: [], locations: [] },
    normalizeLyricMapper: (value) => value || { source_text: "", lines: [] },
    splitLyricsToMapperLines: () => [],
    newSegment: (start, end) => ({ start, end }),
    createScenePlannerPanel: (options) => {
      createdPlanners.push(options);
      return { element: plannerElement, destroy: () => destroyed.push(true), refresh: async () => {} };
    },
  });
  vm.runInContext(readBuilderModule("lyric_mapping.mjs"), context);
  const create = vm.runInContext("createLyricMapping", context);
  const api = create({
    activeProjectFolderForSave: () => "/project",
    activeSegment: () => null,
    allEditableSegments: () => [],
    applyIngredientsReferenceMappings: () => {},
    applyLyricMapperToSegments: () => {},
    applyScenePlan: async () => {},
    audioInput: { value: "song.wav" },
    autoSaveSessionQuiet: async () => {},
    createScenesFromTimestampedLyrics: async () => false,
    currentVideoMode: () => "i2v",
    getBuilderSaveRevision: () => 4,
    openLyricReviewModal: () => {},
    projectSrtFileInput: { click: () => imports.push("srt") },
    pushHistory: () => {},
    referenceBuilderSubjectChoices: () => ({ hasReferenceSubjects: true }),
    render: () => {},
    saveSession: async () => ({}),
    sceneDisplayName: () => "Scene",
    state: { projectFolder: "/project", showTimelineLyricNotes: false },
    syncIngredientsSceneMapFromSubjectMappings: () => {},
    syncInspector: () => {},
    syncLyricMapperFromSegments: () => {},
    syncLyricNoteControls: () => {},
    timelineDuration: () => 20,
    transcribeLyricsForTimeline: async () => {},
    waitForSaveIdle: async () => {},
  });
  api.openLyricMappingWorkflowModal({ manualOnly });
  return { document, createdPlanners, destroyed, imports, plannerElement };
}

test("Line Mapping Step 1 hosts one full-width planner below the option cards and destroys it on close", () => {
  const { document, createdPlanners, destroyed, imports, plannerElement } = makeContext();
  assert.equal(createdPlanners.length, 1);
  assert.equal(findText(document.body, "Option 3: Approved SRT (Timing Stems)"), true);
  assert.equal(findText(document.body, "Option 4: Import SRT file"), true);
  assert.equal(findText(document.body, "Open Planner Below"), true);
  assert.equal(findText(document.body, "planner-stub"), true);
  const approvedCard = document.body.all().find((element) => element.dataset?.scenePlannerSource === "approved-srt");
  assert.equal(Boolean(approvedCard), true);
  assert.equal(approvedCard.contains(plannerElement), false);
  assert.equal(plannerElement.parent.dataset.scenePlannerHost, "full-width");
  assert.match(plannerElement.parent.style.cssText, /width:100%/);

  buttonWithText(document.body, "Import SRT File").click();
  assert.equal(imports.length, 1);
  assert.equal(findText(document.body, "planner-stub"), true);

  buttonWithText(document.body, "Step 1: Transcribe").click();
  assert.equal(createdPlanners.length, 1); // one controller reused across Step 1 renders
  assert.equal(plannerElement.parent.dataset.scenePlannerHost, "full-width");

  const backdrop = document.body.children[0];
  backdrop.fire("pointerdown");
  assert.equal(destroyed.length, 1);
  assert.equal(document.body.contains(plannerElement), false);
});

test("manualOnly opens no planner and import remains a separate action", () => {
  const { document, createdPlanners, imports } = makeContext({ manualOnly: true });
  assert.equal(createdPlanners.length, 0);
  assert.equal(findText(document.body, "Option 3: Approved SRT (Timing Stems)"), false);
  assert.equal(findText(document.body, "Import SRT File"), false);
  assert.equal(imports.length, 0);
});

test("a reopened Line Mapping modal gets a fresh planner controller", () => {
  const document = fakeDocument();
  const created = [];
  let destroyed = 0;
  const plannerElement = document.createElement("div");
  plannerElement.textContent = "planner-stub";
  const context = vm.createContext({
    console, document, structuredClone,
    window: { addEventListener() {}, removeEventListener() {} },
    llmText: (text) => String(text), bindLlmText: () => {}, escapeHtml: (text) => String(text),
    makeButton: (label) => { const button = document.createElement("button"); button.textContent = label; return button; },
    makeCheckbox: () => ({ wrapper: document.createElement("label"), input: document.createElement("input") }),
    makeField: (label, control) => { const wrapper = document.createElement("label"); wrapper.append(document.createTextNode(label), control); return wrapper; },
    makeInput: () => document.createElement("input"), toast: () => {}, audioUrl: () => "",
    formatDurationSeconds: (value) => String(value), formatTime: (value) => String(value),
    applyLyricSectionsFromReferenceText: () => [], showTimestampedLyricsHintModal: async () => {},
    isNoLipSyncSingerChoice: () => false,
    normalizeFluxReferenceBuilder: (value) => value || { subjects: [], locations: [] },
    normalizeLyricMapper: (value) => value || { source_text: "", lines: [] },
    splitLyricsToMapperLines: () => [], newSegment: (start, end) => ({ start, end }),
    createScenePlannerPanel: () => {
      created.push(true);
      return { element: plannerElement, destroy: () => { destroyed += 1; }, refresh: async () => {} };
    },
  });
  vm.runInContext(readBuilderModule("lyric_mapping.mjs"), context);
  const create = vm.runInContext("createLyricMapping", context);
  const api = create({
    activeProjectFolderForSave: () => "/project", activeSegment: () => null,
    allEditableSegments: () => [], applyIngredientsReferenceMappings: () => {},
    applyLyricMapperToSegments: () => {}, applyScenePlan: async () => {},
    audioInput: { value: "song.wav" }, autoSaveSessionQuiet: async () => {},
    createScenesFromTimestampedLyrics: async () => false, currentVideoMode: () => "i2v",
    getBuilderSaveRevision: () => 1, openLyricReviewModal: () => {},
    projectSrtFileInput: { click: () => {} }, pushHistory: () => {},
    referenceBuilderSubjectChoices: () => ({ hasReferenceSubjects: true }), render: () => {},
    saveSession: async () => ({}), sceneDisplayName: () => "Scene",
    state: { projectFolder: "/project", showTimelineLyricNotes: false },
    syncIngredientsSceneMapFromSubjectMappings: () => {}, syncInspector: () => {},
    syncLyricMapperFromSegments: () => {}, syncLyricNoteControls: () => {},
    timelineDuration: () => 20, transcribeLyricsForTimeline: async () => {},
    waitForSaveIdle: async () => {},
  });
  api.openLyricMappingWorkflowModal({});
  assert.equal(created.length, 1);
  buttonWithText(document.body, "Close").click();
  assert.equal(destroyed, 1);
  api.openLyricMappingWorkflowModal({});
  assert.equal(created.length, 2);
  buttonWithText(document.body, "Close").click();
  assert.equal(destroyed, 2);
});
