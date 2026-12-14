const assert = require("node:assert/strict");
const vm = require("node:vm");
const { test } = require("node:test");
const { readBuilderModule } = require("./builder_source.cjs");

// Load the module as plain script text (imports and exports stripped) and evaluate it with only the
// globals its pure helpers use. Everything DOM- or audio-related lives inside functions.
const context = vm.createContext({ console, structuredClone });
vm.runInContext(readBuilderModule("timing_audio_review.mjs"), context);
const run = (code) => vm.runInContext(code, context);
const plain = (value) => JSON.parse(JSON.stringify(value));

function candidateFixture() {
  return {
    ok: true,
    stem_id: "lead",
    line: 3,
    crop_start: 10,
    crop_end: 16,
    crop_duration_seconds: 6,
    crop_path: "C:/project/stems/refine/line-0003-abcdef.wav",
    crop_token: "abcdef",
    crop_sha256: "f".repeat(64),
    expected_source_hash: "source-hash",
    expected_srt_hash: "srt-hash",
    expected_cue: { index: 3, start: 11, end: 15, text: "hello world again" },
    old: { start: 11, end: 15 },
    candidate: { start: 11.2, end: 14.8 },
    start_delta: 0.2,
    end_delta: -0.2,
    words: [
      { text: "hello", local_start: 1.2, local_end: 1.6, start: 11.2, end: 11.6, score: 0.91 },
      { text: "world", local_start: 2.4, local_end: 3.1, start: 12.4, end: 13.1, score: 0.44 },
      { text: "again", local_start: 3.1, local_end: 4.8, start: 13.1, end: 14.8, score: 0.28 },
    ],
    word_scores: [0.91, 0.44, 0.28],
    mean_word_score: 0.543,
    min_word_score: 0.28,
    payload: {
      engine: "whisperx",
      alignment_model: "WAV2VEC2_ASR_BASE_960H",
      reference_text: "hello world again",
      duration: 6,
      segments: [{
        type: "vocal",
        start: 1.2,
        end: 4.8,
        text: "hello world again",
        words: [
          { text: "hello", start: 1.2, end: 1.6, score: 0.91 },
          { text: "world", start: 2.4, end: 3.1, score: 0.44 },
          { text: "again", start: 3.1, end: 4.8, score: 0.28 },
        ],
      }],
    },
    crop_selection: {
      enabled: true,
      method: "silero",
      confident: true,
      changed: true,
      local: { start: 1.0, end: 5.2 },
      full_song: { start: 11.0, end: 15.2 },
      alignment: { start: 0.0, end: 6.0 },
      detected_sections: [],
      warnings: [],
    },
    auto_acceptable: false,
    // Current auto-accept policy: mean >= 0.60 and no word below 0.30. This candidate fails both, so
    // the fixture stays a genuinely held candidate instead of relying on an obsolete 0.70 threshold.
    quality_reasons: [
      "The mean word score 0.543 is below 0.60, so the aligner may have locked onto a nearby phrase.",
      "The lowest word score 0.280 is below 0.30; those word times are unreliable.",
    ],
    warnings: ["1 word(s) scored below 0.30; those word times are unreliable."],
  };
}

const fixture = candidateFixture();
const fixtureJson = JSON.stringify(fixture);

test("review URL and peaks request carry every crop binding, versioned by the crop hash", () => {
  const url = run(`timingReviewAudioUrl({
    projectFolder: "C:/my project",
    stemId: "lead",
    line: 3,
    cropToken: "abcdef",
    cropSha256: "${"f".repeat(64)}",
  })`);
  assert.match(url, /^\/vrgdg\/music_builder\/timing_stems\/review_audio\?/);
  assert.match(url, /project_folder=C%3A%2Fmy%20project/);
  assert.match(url, /stem_id=lead/);
  assert.match(url, /line=3/);
  assert.match(url, /crop_token=abcdef/);
  assert.ok(url.includes(`crop_sha256=${"f".repeat(64)}`), "the crop hash is the URL version");
  assert.ok(!url.includes("v="), "no changing cache-buster that would restart the download");

  assert.throws(() => run(`timingReviewAudioUrl({ projectFolder: "p", stemId: "lead", line: 0, cropToken: "a", cropSha256: "b" })`), /1-based line/);
  assert.throws(() => run(`timingReviewAudioUrl({ projectFolder: "p", stemId: "lead", line: 1, cropToken: "", cropSha256: "b" })`), /crop token/);

  const request = plain(run(`timingReviewPeaksRequest({
    projectFolder: "p", stemId: "lead", line: 3, cropToken: "abcdef", cropSha256: "hash",
  })`));
  assert.deepEqual(request, {
    project_folder: "p",
    stem_id: "lead",
    line: 3,
    crop_token: "abcdef",
    crop_sha256: "hash",
    max_points: 2400,
  });
  const bounded = run(`timingReviewPeaksRequest({ projectFolder: "p", stemId: "lead", line: 1, cropToken: "a", cropSha256: "b", cropStart: 10, cropEnd: 16, maxPoints: 1 })`);
  assert.equal(bounded.max_points, 100);
  assert.equal(bounded.crop_start, 10);
  assert.equal(bounded.crop_end, 16);
});

test("full-song and crop-local time map both ways", () => {
  assert.equal(run("timingReviewToLocal(12.5, 10)"), 2.5);
  assert.equal(run("timingReviewToFull(2.5, 10)"), 12.5);
  assert.equal(run("timingReviewToLocal(10.0004, 10)"), 0);
  assert.ok(Number.isNaN(run("timingReviewToLocal('x', 10)")));
  assert.equal(run("timingReviewFormatTime(0)"), "0:00.000");
  assert.equal(run("timingReviewFormatTime(75.5)"), "1:15.500");
  assert.equal(run("timingReviewFormatTime(3661.2)"), "1:01:01.200");
});

test("range edits clamp inside the crop and keep a small positive duration", () => {
  const outside = plain(run("clampTimingReviewRange(9, 17, 10, 16)"));
  assert.deepEqual(outside, { start: 10, end: 16 });

  const tooShort = plain(run("clampTimingReviewRange(15.99, 16, 10, 16)"));
  assert.equal(tooShort.end, 16);
  assert.ok(Math.abs((tooShort.end - tooShort.start) - 0.05) < 1e-9, "minimum duration is enforced");

  const collapsed = plain(run("clampTimingReviewRange(10, 10, 10, 16)"));
  assert.deepEqual(collapsed, { start: 10, end: 10.05 });

  const reversed = plain(run("clampTimingReviewRange(15, 11, 10, 16)"));
  assert.deepEqual(reversed, { start: 15, end: 15.05 });

  const nonNumeric = plain(run("clampTimingReviewRange('x', 'y', 10, 16)"));
  assert.deepEqual(nonNumeric, { start: 10, end: 16 });

  const tinyCrop = plain(run("clampTimingReviewRange(10, 10, 10, 10.02)"));
  assert.deepEqual(tinyCrop, { start: 10, end: 10.02 });

  assert.throws(() => run("clampTimingReviewRange(0, 1, 5, 5)"), /no usable range/);
});

test("editing the real candidate updates full-song and crop-local bounds but preserves words and bindings", () => {
  const result = plain(run(`(() => {
    const candidate = ${fixtureJson};
    const same = applyTimingReviewRange(candidate, 10.8, 15.4);
    return { same: same === candidate, candidate };
  })()`));
  assert.equal(result.same, true, "the parent holds this same object, so Accept sees the edit");
  const candidate = result.candidate;
  assert.deepEqual(candidate.candidate, { start: 10.8, end: 15.4 });
  assert.equal(candidate.payload.segments[0].start, 0.8, "payload segment start is crop-local");
  assert.equal(candidate.payload.segments[0].end, 5.4, "payload segment end is crop-local");
  assert.deepEqual(candidate.words, fixture.words, "word times and scores are never rewritten");
  assert.deepEqual(candidate.payload.segments[0].words, fixture.payload.segments[0].words);
  assert.deepEqual(candidate.word_scores, fixture.word_scores);
  ["crop_start", "crop_end", "crop_token", "crop_sha256", "crop_path", "expected_source_hash",
    "expected_srt_hash", "expected_cue", "crop_selection", "alignment_model",
  ].forEach((key) => assert.deepEqual(candidate[key], fixture[key], `${key} binding is preserved`));
  assert.equal(candidate.start_delta, -0.2);
  assert.equal(candidate.end_delta, 0.4);

  const clamped = plain(run(`(() => {
    const candidate = ${fixtureJson};
    applyTimingReviewRange(candidate, 9, 20);
    return candidate;
  })()`));
  assert.deepEqual(clamped.candidate, { start: 10, end: 16 });
  assert.deepEqual(clamped.payload.segments[0].start, 0);
  assert.deepEqual(clamped.payload.segments[0].end, 6);

  // A snapshot is a deep copy, so editing the copy through the same helper leaves the input alone.
  const untouched = run(`(() => {
    const candidate = ${fixtureJson};
    applyTimingReviewRange(timingReviewCandidateSnapshot(candidate), 10.5, 15.5);
    return candidate.candidate.start === 11.2 && candidate.payload.segments[0].start === 1.2;
  })()`);
  assert.equal(untouched, true, "editing a snapshot never mutates the caller's candidate");
});

test("Cancel edits restores the original range and payload bounds without touching words", () => {
  const result = plain(run(`(() => {
    const candidate = ${fixtureJson};
    const snapshot = timingReviewCandidateSnapshot(candidate);
    applyTimingReviewRange(candidate, 10.2, 15.9);
    restoreTimingReviewCandidate(candidate, snapshot);
    return candidate;
  })()`));
  assert.deepEqual(result, fixture, "the whole candidate is back to the prepared state");
});

test("ranges expose old cue, candidate, VAD selection and read-only word markers", () => {
  const ranges = plain(run(`timingReviewRanges(${fixtureJson})`));
  assert.deepEqual(ranges.oldRange, { start: 11, end: 15 });
  assert.deepEqual(ranges.candidateRange, { start: 11.2, end: 14.8 });
  assert.deepEqual(ranges.vadRange, { start: 11, end: 15.2, confident: true });
  assert.equal(ranges.cropStart, 10);
  assert.equal(ranges.cropEnd, 16);
  assert.equal(ranges.cropDuration, 6);
  assert.deepEqual(ranges.words.map((word) => [word.text, word.start, word.end, word.score]), [
    ["hello", 11.2, 11.6, 0.91],
    ["world", 12.4, 13.1, 0.44],
    ["again", 13.1, 14.8, 0.28],
  ]);

  const uncertain = plain(run(`timingReviewRanges({ crop_start: 10, crop_end: 16, crop_selection: { enabled: true, confident: false, local: { start: 0, end: 6 } } })`));
  assert.deepEqual(uncertain.vadRange, { start: 10, end: 16, confident: false });
  const disabled = plain(run(`timingReviewRanges({ crop_start: 10, crop_end: 16, crop_selection: { enabled: false, local: { start: 1, end: 2 } } })`));
  assert.equal(disabled.vadRange, null);
});

test("zoom window stays inside the crop and peaks become one value per column", () => {
  assert.deepEqual(plain(run("timingReviewVisibleWindow({ zoom: 1, cropDuration: 6, focusStart: 1, focusEnd: 5 })")), {
    start: 0, end: 6, duration: 6, zoom: 1,
  });
  assert.deepEqual(plain(run("timingReviewVisibleWindow({ zoom: 4, cropDuration: 6, focusStart: 1, focusEnd: 5 })")), {
    start: 2.25, end: 3.75, duration: 1.5, zoom: 4,
  });
  assert.equal(run("timingReviewVisibleWindow({ zoom: 100, cropDuration: 6 }).zoom"), 32);
  assert.equal(run("timingReviewVisibleWindow({ zoom: 0, cropDuration: 6 }).zoom"), 1);
  assert.deepEqual(plain(run("timingReviewVisibleWindow({ zoom: 4, cropDuration: 6, focusStart: 1, focusEnd: 5, minSpan: 4.32 })")), {
    start: 0.84, end: 5.16, duration: 4.32, zoom: 4,
  });
  assert.deepEqual(plain(run("timingReviewVisibleWindow({ zoom: 1, cropDuration: 0 })")), {
    start: 0, end: 0, duration: 0, zoom: 1,
  });

  const columns = Array.from(run("timingReviewPeakColumns([0, 0.25, 0.5, 1], 4)"));
  assert.deepEqual(columns, [0, 0.25, 0.5, 1]);
  const stereo = Array.from(run("timingReviewPeakColumns([[0.1, -0.9], [0.2, 0.3]], 2)")).map((value) => Number(value.toFixed(3)));
  assert.deepEqual(stereo, [0.9, 0.3]);
  assert.equal(run("timingReviewPeakColumns([], 3).length"), 3);
  assert.equal(run("timingReviewPeakColumns(undefined, 3)[0]"), 0);
});

// Minimal fake DOM so the panel's constructor, detach and destroy paths run under node --test. This is a
// lifecycle smoke test, not a replacement for the real-browser E2E that the parent still owns.
function panelFixture() {
  const audioInstances = [];
  class Element {
    constructor(tag = "div") {
      this.tagName = tag;
      this.style = { cssText: "" };
      this.children = [];
      this.attributes = {};
      this.listeners = new Map();
      this.parentNode = null;
      this.textContent = "";
      this.disabled = false;
      this.clientWidth = 480;
    }
    append(...items) {
      items.forEach((item) => {
        if (item && typeof item === "object") item.parentNode = this;
        this.children.push(item);
      });
    }
    appendChild(item) { this.append(item); return item; }
    replaceChildren(...items) { this.children.splice(0).forEach((child) => { if (child) child.parentNode = null; }); this.append(...items); }
    removeChild(child) { this.children = this.children.filter((item) => item !== child); if (child) child.parentNode = null; }
    remove() { if (this.parentNode) this.parentNode.removeChild(this); }
    setAttribute(name, value) { this.attributes[name] = String(value); }
    getAttribute(name) { return this.attributes[name]; }
    addEventListener(type, handler) {
      const list = this.listeners.get(type) || [];
      list.push(handler);
      this.listeners.set(type, list);
    }
    removeEventListener(type, handler) {
      const list = (this.listeners.get(type) || []).filter((item) => item !== handler);
      this.listeners.set(type, list);
    }
    setPointerCapture() {}
    releasePointerCapture() {}
    focus() { context.document.activeElement = this; }
    blur() {
      if (context.document.activeElement === this) context.document.activeElement = null;
      this.dispatch("change");
    }
    dispatch(type, event = {}) {
      (this.listeners.get(type) || []).slice().forEach((handler) => handler(event));
    }
    getBoundingClientRect() { return { left: 0, top: 0, width: this.clientWidth, height: 196 }; }
    getContext() {
      return {
        setTransform() {}, clearRect() {}, fillRect() {}, fillText() {}, beginPath() {},
        moveTo() {}, lineTo() {}, stroke() {}, measureText: () => ({ width: 24 }),
        font: "", fillStyle: "", strokeStyle: "", lineWidth: 1, globalAlpha: 1,
      };
    }
  }
  class FakeAudio extends Element {
    constructor() {
      super("audio");
      this.readyState = 0;
      this.currentTime = 0;
      this.duration = Number.NaN;
      this.paused = true;
      this.playCalls = 0;
      this.pauseCalls = 0;
      this.srcRemoved = false;
      audioInstances.push(this);
    }
    play() { this.playCalls += 1; this.paused = false; return Promise.resolve(); }
    pause() { this.pauseCalls += 1; this.paused = true; }
    load() {}
    removeAttribute(name) { if (name === "src") this.srcRemoved = true; }
  }
  const context = vm.createContext({
    console,
    structuredClone,
    setTimeout,
    clearTimeout,
    document: { createElement: (tag) => new Element(tag), body: new Element("body"), activeElement: null },
    window: {
      devicePixelRatio: 1,
      requestAnimationFrame: () => 1,
      cancelAnimationFrame: () => {},
      setTimeout,
      clearTimeout,
    },
    Audio: FakeAudio,
    makeButton: (label) => {
      const button = new Element("button");
      button.textContent = String(label);
      return button;
    },
    makeInput: (value = "", type = "text") => {
      const input = new Element("input");
      input.type = type;
      input.value = String(value);
      return input;
    },
    makeField: (label, control) => {
      const field = new Element("label");
      field.append(control);
      field.labelText = label;
      return field;
    },
    postJson: async () => ({ ok: true, peaks: [0, 0.5, 1], duration: 6, sample_rate: 44100, channels: 2, crop_start: 10, crop_end: 16 }),
  });
  vm.runInContext(readBuilderModule("timing_audio_review.mjs"), context);
  return { context, audioInstances, Element };
}

function findByText(element, text) {
  if (!element || typeof element !== "object") return null;
  if (String(element.textContent || "") === text) return element;
  for (const child of element.children || []) {
    const found = findByText(child, text);
    if (found) return found;
  }
  return null;
}

function findByAttribute(element, name, includes) {
  if (!element || typeof element !== "object") return null;
  const value = element.attributes && element.attributes[name];
  if (value !== undefined && String(value).includes(includes)) return element;
  for (const child of element.children || []) {
    const found = findByAttribute(child, name, includes);
    if (found) return found;
  }
  return null;
}

test("the panel loads peaks, never autoplays, and detach/destroy release audio and the DOM", async () => {
  const { context, audioInstances, Element } = panelFixture();
  const accepted = [];
  const panel = context.createTimingAudioReviewPanel({
    ...{ projectFolder: "p", stemId: "lead", line: 3 },
    candidate: JSON.parse(fixtureJson),
    onAccept: (candidate) => accepted.push(candidate),
  });
  assert.ok(panel.element, "the panel has an inline element");
  assert.equal(panel.element.getAttribute("data-slot"), "timing-audio-review");
  await new Promise((resolve) => setImmediate(resolve));
  const audio = audioInstances[0];
  assert.ok(audio, "an audio element was created");
  assert.equal(audio.playCalls, 0, "no autoplay");
  assert.match(String(audio.src), /review_audio\?/);

  const host = new Element("div");
  host.append(panel.element);
  panel.detach();
  assert.equal(panel.element.parentNode, null, "detach removes the panel without destroying it");
  host.append(panel.element);
  assert.equal(panel.element.parentNode, host);

  const minusButtons = [];
  (function collect(element) {
    if (!element || typeof element !== "object") return;
    if (String(element.textContent || "").startsWith("−0.05s")) minusButtons.push(element);
    (element.children || []).forEach(collect);
  })(panel.element);
  assert.ok(minusButtons.length >= 2, "start and end have nudge buttons");
  minusButtons[0].onclick();
  const acceptButton = findByText(panel.element, "Accept reviewed candidate");
  assert.ok(acceptButton, "the panel exposes the manual Accept action");
  acceptButton.onclick();
  assert.equal(accepted.length, 1);
  const start = accepted[0].candidate.start;
  assert.ok(Math.abs(start - 11.15) < 0.001, "the nudge reached the real candidate before Accept");

  panel.destroy();
  assert.equal(panel.isDestroyed(), true);
  assert.ok(audio.pauseCalls >= 1, "destroy pauses playback");
  assert.equal(audio.srcRemoved, true, "destroy releases the audio source");
  assert.equal(panel.element.parentNode, null);
  panel.destroy();
  assert.equal(panel.isDestroyed(), true, "destroy is idempotent");
});

test("the drawn peaks follow the zoomed window, not the whole crop", () => {
  const peaks = Array.from({ length: 12 }, (_, index) => (index + 1) / 12);
  const window = plain(run("timingReviewVisibleWindow({ zoom: 4, cropDuration: 6, focusStart: 1, focusEnd: 5 })"));
  assert.deepEqual(window, { start: 2.25, end: 3.75, duration: 1.5, zoom: 4 });

  const slice = Array.from(run(`timingReviewPeakSlice(${JSON.stringify(peaks)}, {
    windowStart: ${window.start}, windowEnd: ${window.end}, cropDuration: 6,
  })`)).map((value) => Number(value.toFixed(6)));
  // 2.25s-3.75s of a 6s crop is the middle half: peaks 4..7 of 12.
  assert.deepEqual(slice, peaks.slice(4, 8).map((value) => Number(value.toFixed(6))));

  const columns = Array.from(run(`timingReviewPeakColumns(timingReviewPeakSlice(${JSON.stringify(peaks)}, {
    windowStart: ${window.start}, windowEnd: ${window.end}, cropDuration: 6,
  }), 4)`)).map((value) => Number(value.toFixed(6)));
  assert.deepEqual(columns, slice, "columns use the windowed peaks, so they agree with the ruler");

  const whole = Array.from(run(`timingReviewPeakSlice(${JSON.stringify(peaks)}, {
    windowStart: 0, windowEnd: 6, cropDuration: 6,
  })`));
  assert.deepEqual(whole, peaks, "zoom 1 still draws the whole crop");
  assert.deepEqual(Array.from(run(`timingReviewPeakSlice([], { windowStart: 1, windowEnd: 2, cropDuration: 6 })`)), []);
});

test("the first Cancel after typing restores the original range despite a deferred change", async () => {
  const { context } = panelFixture();
  const panel = context.createTimingAudioReviewPanel({
    projectFolder: "p",
    stemId: "lead",
    line: 3,
    candidate: JSON.parse(fixtureJson),
  });
  await new Promise((resolve) => setImmediate(resolve));
  const startInput = findByAttribute(panel.element, "aria-label", "start in full-song");
  assert.ok(startInput, "the start field exists");
  context.document.activeElement = startInput;
  startInput.value = "12.500";

  const cancel = findByText(panel.element, "Cancel edits");
  assert.ok(cancel, "the Cancel edits button exists");
  cancel.onclick();
  // A real browser may dispatch the focused input's change after the click handler has returned.
  startInput.dispatch("change");

  const candidate = panel.getCandidate();
  assert.deepEqual([candidate.candidate.start, candidate.candidate.end], [11.2, 14.8]);
  assert.equal(startInput.value, "11.200");
  const status = findByAttribute(panel.element, "role", "status");
  assert.match(String(status.textContent), /original line range is restored/);
  panel.destroy();
});

test("Accept uses the focused field's latest value before the deferred change fires", async () => {
  const { context } = panelFixture();
  const accepted = [];
  const panel = context.createTimingAudioReviewPanel({
    projectFolder: "p",
    stemId: "lead",
    line: 3,
    candidate: JSON.parse(fixtureJson),
    onAccept: (candidate) => accepted.push(candidate),
  });
  await new Promise((resolve) => setImmediate(resolve));
  const endInput = findByAttribute(panel.element, "aria-label", "end in full-song");
  assert.ok(endInput, "the end field exists");
  context.document.activeElement = endInput;
  endInput.value = "15.500";

  findByText(panel.element, "Accept reviewed candidate").onclick();
  // The deferred change must not undo or reapply anything after Accept read the value.
  endInput.dispatch("change");

  assert.equal(accepted.length, 1);
  assert.equal(accepted[0].candidate.end, 15.5);
  assert.equal(accepted[0].candidate.start, 11.2);
  panel.destroy();
});

function findByTag(element, tag) {
  if (!element || typeof element !== "object") return null;
  if (String(element.tagName || "").toLowerCase() === tag) return element;
  for (const child of element.children || []) {
    const found = findByTag(child, tag);
    if (found) return found;
  }
  return null;
}

test("accepted-history review is editable and Apply edited timing uses onApplyEdited, not Accept/Reject", async () => {
  const { context, audioInstances } = panelFixture();
  const edited = [];
  const accepted = [];
  const rejected = [];
  const candidate = JSON.parse(fixtureJson);
  const panel = context.createTimingAudioReviewPanel({
    projectFolder: "p",
    stemId: "lead",
    line: 3,
    candidate,
    acceptedHistory: true,
    onApplyEdited: (value) => edited.push(value),
    onAccept: (value) => accepted.push(value),
    onReject: (value) => rejected.push(value),
  });
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(panel.isAcceptedHistory(), true);
  assert.equal(panel.isReadOnly(), false, "accepted history is no longer read-only");

  // The same numeric editing, nudges, Cancel edits and drag handles as a pending candidate exist.
  assert.ok(findByAttribute(panel.element, "aria-label", "start in full-song"), "start field exists");
  assert.ok(findByAttribute(panel.element, "aria-label", "end in full-song"), "end field exists");
  assert.ok(findByText(panel.element, "Apply edited timing"), "Apply edited timing exists");
  assert.ok(findByText(panel.element, "Cancel edits"), "Cancel edits exists");
  assert.ok(findByText(panel.element, "−0.05s"), "start nudge exists");
  assert.equal(findByText(panel.element, "Accept reviewed candidate"), null, "no duplicate refinement Accept");
  assert.equal(findByText(panel.element, "Reject candidate"), null, "accepted history has no Reject-as-undo");

  // Playback, seek, zoom, loop and Close remain.
  assert.ok(findByText(panel.element, "Play"), "Play remains");
  assert.ok(findByText(panel.element, "Play whole crop"), "whole-crop playback remains");
  assert.ok(findByText(panel.element, "Loop: off"), "loop remains");
  assert.ok(findByText(panel.element, "Zoom +"), "zoom remains");
  assert.ok(findByText(panel.element, "Close review"), "Close remains");

  // Playback and seeking still work and do not write to the saved timing by themselves.
  findByText(panel.element, "Play").onclick();
  await new Promise((resolve) => setImmediate(resolve));
  const audio = audioInstances[0];
  audio.currentTime = 12.5;
  audio.dispatch("timeupdate");

  // A numeric edit is saved through the accepted-history apply callback, not the refinement Accept.
  const endInput = findByAttribute(panel.element, "aria-label", "end in full-song");
  context.document.activeElement = endInput;
  endInput.value = "15.500";
  findByText(panel.element, "Apply edited timing").onclick();
  // The deferred change must not reapply anything after Apply read the value.
  endInput.dispatch("change");

  assert.equal(edited.length, 1, "Apply edited timing calls onApplyEdited once");
  assert.equal(edited[0].candidate.end, 15.5);
  assert.equal(edited[0].candidate.start, 11.2);
  assert.equal(accepted.length, 0, "Apply edited timing never calls the refinement Accept");
  assert.equal(rejected.length, 0, "accepted history has no Reject path");
  panel.destroy();
});
