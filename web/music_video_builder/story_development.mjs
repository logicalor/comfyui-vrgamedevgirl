import { H3_MAX_FRAMES, shotLimit, cueBudgetIssues, FPS } from "./shot_plan.mjs";
import { storyTools } from "./story_tools.mjs";
import { makeButton, makeSelect } from "./controls.mjs";

const fields = {
  premise: "Premise & narrative arc", tone: "Tone & world", telling: "Story performance",
  cast: "Cast · Name: description per line, lead first", places: "Places · Name: description per line",
  visual: "Visual continuity", camera: "Camera direction", performance: "Acting & movement",
  editing: "Editing rhythm", music: "Emotional arc & musical cues",
};

function node(tag, text = "", cls = "") {
  const element = document.createElement(tag);
  element.className = cls;
  element.textContent = text;
  return element;
}

function check(label, checked) {
  const element = node("label");
  const input = node("input");
  input.type = "checkbox";
  input.checked = checked;
  element.append(input, document.createTextNode(" " + label));
  return { element, input };
}

export function developmentDialog({ tools, timeline, saved, initial, context, save, request, approve, onClose, mini, warning }) {
  const d = structuredClone(saved || { brief: initial, messages: [], locks: [], versions: [], story: context.story });
  const overlay = node("div"), modal = node("div", "", "vr-story-dev");
  overlay.style.cssText = "position:fixed;inset:0;z-index:100010;display:grid;place-items:center;background:#020617cf";
  modal.setAttribute("role", "dialog");
  modal.setAttribute("aria-modal", "true");
  modal.setAttribute("aria-label", "Story Development");
  const css = node("style", `
    .vr-story-dev {position:relative;width:min(1240px,94vw); height:90vh; padding:0; color:#dbeafe; background:#101723;
      border:1px solid #25677b; border-radius:14px; font:14px/1.5 system-ui; color-scheme:dark}
    .vr-story-dev form {margin:0;height:100%;display:grid;grid-template-rows:auto minmax(0,1fr) auto}
    .vr-story-dev header,.vr-story-dev footer,.vr-story-dev nav {display:flex;flex-wrap:wrap;align-items:center;gap:9px}
    .vr-story-dev header,.vr-story-dev footer {padding:14px 20px;background:#172637}
    .vr-story-dev h2 {margin:0 auto 0 0;color:#cffafe;font-size:21px}
    .vr-story-dev main {display:grid;grid-template-columns:46% 54%;min-height:0}
    .vr-story-dev section {padding:16px;min-width:0;min-height:0;display:flex;flex-direction:column;gap:12px}
    .vr-story-dev section+section {border-left:1px solid #334155;background:#141e2d}
    .vr-story-dev article {overflow:auto;flex:1;overflow-wrap:anywhere;scrollbar-color:#475569 transparent}
    .vr-story-dev textarea {display:block;box-sizing:border-box;width:100%;padding:10px;background:#090f1a;
      border:1px solid #40526a;border-radius:6px;resize:vertical;color:#f1f5f9;font:inherit}
    .vr-story-dev p {white-space:pre-wrap;padding:12px;margin:0 10% 12px 0;border-radius:10px;background:#202e42}
    .vr-story-dev p.mine {margin:0 0 12px 10%;background:#164e63}
    .vr-story-dev section:first-child nav:first-of-type {max-height:23vh;overflow:auto}
    .vr-story-dev nav button {white-space:normal;overflow-wrap:anywhere}
    .vr-story-dev small {color:#b1c6de;font-size:12px}
    .vr-story-dev summary {cursor:pointer;color:#a5f3fc}
    .vr-story-dev nav {margin:6px 0}
    .vr-story-dev strong {margin-right:auto}
    .vr-story-dev [aria-pressed=true] {outline:2px solid #22d3ee}
    .vr-story-dev output {flex:1;color:#fde68a;max-height:88px;overflow:auto}
    @media(max-width:740px){.vr-story-dev main{display:block;overflow:auto}.vr-story-dev section{height:65vh}}
  `);
  const form = node("form"), head = node("header"), body = node("main"), foot = node("footer");
  form.onsubmit = e => e.preventDefault();
  const left = node("section"), right = node("section"), chat = node("article"), panel = node("article");
  const answer = node("textarea"), choices = node("nav"), tabs = node("nav"), actions = node("nav");
  const status = node("output");
  const report = text => { status.textContent = text; };
  let busy = false, applied = false, page = "Brief";
  function button(text, action, primary = false) {
    const b = makeButton(text, primary ? "primary" : "neutral");
    b.onclick = action;
    return b;
  }
  async function run(action) {
    if (busy) return;
    busy = true;
    form.inert = true;
    report("Saving…");
    try { await action(); }
    catch (error) { report(error.message || String(error)); }
    finally { busy = false; form.inert = false; }
  }
  const persist = async () => {
    try { await save(structuredClone(d)); }
    catch (error) {
      if (!head.querySelector(".leave")) {
        const leave = button("Close without saving", () => { overlay.remove(); onClose?.(applied, replaced); });
        leave.className = "leave";
        head.append(leave);
      }
      throw error;
    }
  };
  function close() {
    return run(async () => {
      await persist();
      overlay.remove();
      onClose?.(applied, replaced);
    });
  }
  modal.onkeydown = e => {
    e.stopPropagation();
    if (e.key === "Escape") { e.preventDefault(); close(); }
  };
  head.append(node("h2", "Story Development"), button("Use current project", () => {
    remember();
    d.story = context.story;
    d.brief = { ...initial };
    d.locks = [];
    page = "Brief";
    draw();
    report("Loaded the project as it was on opening. Previous drafts are under Draft.");
  }), button("Save & close", close));
  answer.placeholder = "Describe your idea, answer a question or direct a revision…";
  answer.rows = 3;
  answer.value = d.input || "";
  answer.oninput = () => { d.input = answer.value; };
  answer.onkeydown = e => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); turn(false); }
  };
  function transcript() {
    chat.replaceChildren();
    const details = node("details");
    details.append(node("summary", "Song & project context"), node("p", [
      context.lyrics, context.timeline, context.context, d.affect || "No musical brief loaded. Checked on each turn.",
    ].filter(Boolean).join("\n\n")));
    chat.append(details);
    if (!d.messages.length) chat.append(node("p", "Start with the song, bring your own idea or ask me to interview you. Lock any decisions you want to keep in the brief."));
    for (const m of d.messages) {
      chat.append(node("p", m.text, m.role === "user" ? "mine" : ""));
      if (m.evidence) {
        const evidence = node("details");
        evidence.append(node("summary", "Builder results · " + storyTools[m.evidence.tool]));
        const { scenes, cast, places } = m.evidence;
        if (cast) evidence.append(node("p", [...cast, ...places].map(c => c.name + " · " + c.id + "\n" + c.description).join("\n")));
        for (const row of scenes) {
          const { number, start, end, frames, absolute_words, ...facts } = row;
          const lines = Object.entries(facts).filter(([, v]) => v != null && (!Array.isArray(v) || v.length))
            .map(([k, v]) => k.replaceAll("_", " ") + " · " + (Array.isArray(v) ? v.map(x => typeof x === "string" ? x : JSON.stringify(x)).join(", ") : v));
          if (absolute_words) lines.push(...absolute_words.map(([word, a, b]) => a + "–" + b + "s · " + word));
          evidence.append(node("p", "Scene " + number + " · " + start + "–" + end + "s · " + frames + "f\n" + lines.join("\n")));
        }
        chat.append(evidence);
      }
    }
    choices.replaceChildren();
    const options = d.messages.length ? d.options || [] : ["Interview me", "Suggest three premises", "Explore the emotional arc"];
    for (const option of options.filter(Boolean)) {
      choices.append(button(option, () => { answer.value = d.input = option; answer.focus(); }));
    }
    chat.scrollTop = chat.scrollHeight;
  }
  function remember() {
    if (!d.story?.trim()) return;
    const last = d.versions.at(-1);
    if (last?.story === d.story && JSON.stringify(last.brief) === JSON.stringify(d.brief)) return;
    d.versions.push({ story: d.story, brief: { ...d.brief }, date: new Date().toLocaleString() });
    d.versions = d.versions.slice(-12);
  }
  // Tool responses carry the underlying evidence separately from the model's interpretation.
  const pending = () => d.proposals || [];
  let first = 1, last = 1, tool = "get_scene_timing", stop = false;
  function finishTurn(messages, result) {
    d.messages = [...messages, { role: "assistant", text: result.reply, evidence: result.evidence }];
    d.options = result.options || [];
    if (result.affect !== undefined) d.affect = result.affect;
    answer.value = d.input = "";
    transcript();
    draw();
  }
  function command(messages) {
    const evidence = messages.slice(-4).findLast(m => m.evidence)?.evidence;
    return { ...context, prior_evidence: evidence, messages: messages.slice(-16).map(({ role, text }) => ({ role, text })),
      brief: d.brief, locks: d.locks, story: d.story };
  }
  async function useTool(messages, selected, begin, end, interpret) {
    if (selected === "create_scene_plan" && timeline) {
      d.sceneDirection = messages.at(-1).text;
      page = "Timeline";
      finishTurn(messages, { reply: "Review the SRT and pacing in Timeline. Propose new timeline will group the approved cues using this direction and the current story." });
      await persist();
      await readTiming();
      return;
    }
    const unsent = !interpret && selected !== "create_shot_plan" ? answer.value : "";
    if (selected === "create_shot_plan" && d.timelineProposal) {
      page = "Timeline";
      draw();
      throw Error("Apply or discard the proposed timeline before generating shots.");
    }
    const rows = tools.scope(begin, end);
    first = rows[0].number;
    last = rows.at(-1).number;
    tool = selected;
    const label = storyTools[selected] + " · timeline " + first + "–" + last + " of " + tools.count();
    report(label);
    if (selected === "create_shot_plan") {
      if (!mini) throw Error("Shot generation requires MiniMax H3.");
      page = "Proposed changes";
      if (interpret && rows.length > 1) {
        d.shotRequest = { first, last, text: messages.at(-1).text };
        finishTurn(messages, { reply: label + ". Verify the timeline range in Proposed changes, then choose Propose shots. This runs one LLM call per scene." });
        await persist();
        report("Check scene numbers against the timeline before generating.");
        return;
      }
      stop = false;
      const cancel = button("Stop after this scene", () => { stop = true; cancel.disabled = true; });
      cancel.style.cssText += ";position:absolute;right:20px;bottom:14px";
      modal.append(cancel);
      try {
        const data = await tools.snapshot();
        const discussion = messages.slice(0, -1).filter(m => !m.evidence).slice(-4).map(({ role, text }) => ({ role, text }));
        let previous = "", count = 0;
        for (const row of rows) {
          if (stop) break;
          report("Planning scene " + row.number + " of " + tools.count() + " · " + (count + 1) + "/" + rows.length);
          const direction = messages.at(-1).text;
          let proposal;
          try {
            proposal = await tools.propose(row, data, payload => request({ ...payload, brief: d.brief, story: d.story, discussion }),
              direction, previous, pending().find(p => p.id === row.scene.id));
            previous = proposal.plan.shots.at(-1).body;
          } catch (error) {
            proposal = { id: row.scene.id, number: row.number, start: row.scene.start, end: row.scene.end,
              errors: [error.message], warnings: [] };
            previous = "";
            stop = true;
          }
          d.proposals = [...pending().filter(p => p.id !== proposal.id), proposal].sort((a, b) => a.number - b.number);
          count++;
          draw();
          await persist();
        }
        delete d.shotRequest;
        finishTurn(messages, { reply: label + " · " + count + " processed. " +
          (stop ? "Stopped. " : "") + "Review each proposal and validation result before applying. No timeline changes yet." });
      } finally { cancel.remove(); }
    } else {
      const evidence = await tools.query(selected, first, last, pending());
      const issues = evidence.scenes.filter(s => s.errors?.length || s.unavailable || s.warnings?.length).length;
      const result = { evidence, reply: label + " · " + issues + " scenes with issues or unavailable evidence. Expand the Builder results below." };
      if (interpret) {
        report("Interpreting Builder results…");
        try {
          const summary = await request({ ...command(messages), mode: "interview", tool_result: evidence });
          result.reply = label + "\n" + summary.reply;
          result.options = summary.options;
          result.affect = summary.affect;
        } catch (error) { result.reply += "\nInterpretation failed. " + error.message; }
      }
      finishTurn(messages, result);
      if (unsent) d.input = answer.value = unsent;
    }
    await persist();
    report("Saved · " + label);
  }

  let timing = null, replaced = false;
  async function readTiming() {
    report("Reading approved SRT…");
    timing = await timeline.prepare();
    draw();
    report("Approved timing ready.");
  }
  function timelinePanel() {
    const oldCount = tools.count();
    panel.append(node("strong", "Plan scenes from the approved SRT"),
      node("p", "The " + oldCount + " saved scenes are replaceable. Each cue keeps its words and times. A scene can contain several cues or cover an instrumental gap."));
    const controls = node("nav");
    controls.append(button(timing ? "Reload SRT" : "Read approved SRT", () => run(readTiming)));
    panel.append(controls);
    const limits = node("nav");
    const maximum = makeSelect(Array.from({ length: 22 }, (_, i) => {
      const frames = H3_MAX_FRAMES - i * 17;
      return { value: String(frames), label: (frames / FPS).toFixed(2) + " s · " + frames + " frames" };
    }), String(shotLimit(d)));
    maximum.style.width = "auto";
    maximum.setAttribute("aria-label", "Maximum per H3 shot");
    maximum.onchange = () => run(async () => {
      const before = d.shotMaxFrames;
      d.shotMaxFrames = Number(maximum.value);
      try { await persist(); }
      catch (error) { d.shotMaxFrames = before; maximum.value = String(shotLimit(d)); throw error; }
      draw();
      report("Shot limit saved. Recheck any pending shot proposals.");
    });
    limits.append(node("span", "Maximum per H3 shot"), maximum);
    panel.append(limits, node("small", "Includes masked continuation and H3 frame padding. Applies to shot renders and Seed Hunter. Whole-scene planning still uses Timing Stems."));
    if (timing) {
      panel.append(node("small", timing.cues.length + " cues · " + timing.duration + "s track · No scene length cap"));
      for (const issue of cueBudgetIssues(timing.cues, shotLimit(d))) panel.append(node("p", issue));
      const preferred = node("input");
      preferred.type = "number";
      preferred.min = "0.1";
      preferred.step = "any";
      preferred.placeholder = "Auto";
      preferred.value = d.preferredSceneSeconds || "";
      preferred.setAttribute("aria-label", "Preferred scene length in seconds");
      preferred.oninput = () => { d.preferredSceneSeconds = Number(preferred.value) || null; };
      preferred.style.cssText = "width:85px;padding:7px";
      const pacing = node("nav");
      pacing.append(node("span", "Preferred scene length (s, optional)"), preferred);
      const guidance = node("textarea");
      guidance.rows = 3;
      guidance.placeholder = "Optional pacing, scene count or arc guidance";
      guidance.value = d.sceneDirection ?? d.timelineProposal?.direction ?? "";
      guidance.oninput = () => { d.sceneDirection = guidance.value; };
      const beats = check("Prefer musical beats in gaps", d.timelineProposal?.useBeats ?? true);
      const propose = timingOnly => run(async () => {
        const target = Number(preferred.value);
        if ((timingOnly || preferred.value) && !(target >= 0.1 && target <= timing.duration)) {
          throw Error("Enter a preferred duration between 0.1 seconds and the song length for this preview.");
        }
        d.preferredSceneSeconds = target || null;
        await persist();
        report("Grouping whole SRT cues…");
        d.timelineProposal = await timeline.plan(d, guidance.value, !timingOnly && beats.input.checked, timingOnly);
        delete d.sceneDirection;
        await persist();
        draw();
        report("Review the proposed scenes. The timeline is unchanged.");
      });
      const methods = node("nav");
      methods.append(button("Propose new timeline", () => propose(false), true),
        button("Preview by preferred length", () => propose(true)));
      panel.append(pacing, guidance, beats.element, methods, node("small",
        "Propose follows your story and brief. Preview uses only the preferred length and legal SRT cuts, without an LLM call."));
    }
    const preview = d.timelineProposal;
    if (!preview) return;
    panel.append(node("h3", "Proposed timeline · " + preview.rows.length + " scenes"),
      node("p", preview.replacement.summary + " Existing act assignments, scene mappings and shot proposals will be cleared. Your book, cast, places and approved SRT stay available."));
    const confirm = check("Replace the timeline and clear any overlays", false);
    const ready = timeline.storyMatches(d.story);
    const rebuild = check("Rebuild acts and scene directions from the approved book after replacement", ready);
    rebuild.input.disabled = !ready;
    for (const row of preview.rows) {
      const details = node("details");
      details.append(node("summary", "Scene " + row.ordinal + " · " + row.startSeconds + "–" + row.endSeconds + "s · " +
        (row.lyricText || "Instrumental").slice(0, 65)), node("p", [row.lyricText, row.sourceCueIds.join(", "), row.noticeText].filter(Boolean).join("\n")));
      panel.append(details);
    }
    if (!ready) panel.append(node("small", "Approve the current draft in Finalise to rebuild the acts automatically, or build them later in step 5."));
    const review = node("nav");
    const replace = button("Replace timeline", () => run(async () => {
      if (!confirm.input.checked) return;
      await persist();
      report("Validating the approval and replacing the timeline…");
      const next = structuredClone(d);
      delete next.timelineProposal;
      delete next.shotRequest;
      next.proposals = [];
      next.messages.push({ role: "assistant", text: "Applied " + preview.rows.length + " new timeline scenes from the approved SRT. Use the new scene numbers for shots." });
      await timeline.apply(d, next);
      context = { ...context, timeline: preview.rows.map(row =>
        "Scene " + row.ordinal + " · " + row.startSeconds + "–" + row.endSeconds + "s · " + (row.lyricText || "Instrumental")
      ).join("\n") };
      delete d.timelineProposal;
      delete d.shotRequest;
      Object.assign(d, next);
      applied = replaced = true;
      first = last = 1;
      tool = mini ? "create_shot_plan" : "get_scene_timing";
      page = "Proposed changes";
      transcript();
      draw();
      if (rebuild.input.checked) {
        report("Timeline saved. Rebuilding acts and planning scenes…");
        try { await timeline.rebuild(); }
        catch (error) { report("Timeline saved. " + error.message); return; }
      }
      report("Timeline saved · " + tools.count() + " scenes. Review the new scenes before proposing shots.");
    }), true);
    replace.disabled = true;
    confirm.input.onchange = () => { replace.disabled = !confirm.input.checked; };
    review.append(rebuild.element, confirm.element, replace, button("Discard proposal", () => run(async () => {
      delete d.timelineProposal;
      await persist();
      draw();
      report("Discarded the timeline proposal.");
    })));
    panel.append(review);
  }

  function toolPanel() {
    const total = tools.count();
    if (timeline) panel.append(node("small", "Shot tools use the applied scenes. To regroup the song or change scene boundaries, open Timeline."));
    if (!total) {
      panel.append(node("p", "Create timeline scenes to inspect timings and propose shots."));
      return;
    }
    const pick = makeSelect(Object.entries(storyTools).filter(([k]) => mini || k !== "create_shot_plan")
      .map(([value, label]) => ({ value, label })), tool);
    pick.onchange = () => { tool = pick.value; draw(); };
    const range = node("nav");
    function number(value, change) {
      const entry = node("input");
      entry.type = "number"; entry.min = 1; entry.max = total; entry.value = value;
      entry.style.cssText = "width:70px;padding:7px;color:white;background:#0c1624;border:1px solid #475569;border-radius:5px";
      entry.oninput = () => change(Number(entry.value));
      return entry;
    }
    const start = number(first, n => { first = n; });
    const end = number(last, n => { last = n; });
    range.append(node("span", "Scenes"), start, node("span", "through"), end, button("All " + total, () => {
      start.value = first = 1; end.value = last = total;
    }));
    const generating = tool === "create_shot_plan";
    const runTool = button(generating ? "Propose shots" : "Run check", () => run(async () => {
      const text = (generating && (answer.value.trim() || d.shotRequest?.text)) ||
        storyTools[tool] + " for timeline scenes " + first + "–" + last;
      if (!Number.isInteger(first) || first < 1 || last < first || last > total) throw Error("Choose a valid timeline range.");
      await persist();
      await useTool([...d.messages, { role: "user", text }], tool, first, last, false);
    }), true);
    range.append(runTool);
    panel.append(node("strong", "Builder tools · " + total + " timeline scenes"), pick, range);
    panel.append(node("small", generating
      ? "Optional direction goes in the chat box. One LLM call per scene. New proposals replace pending drafts for that range."
      : "Reads the current timeline, including pending shot plans. No rendering or project edits."));
    if (generating && d.shotRequest) panel.append(node("p", d.shotRequest.text));
    if (!pending().length) return;
    panel.append(node("h3", "Proposed changes · " + pending().length), node("small",
      "Review the actual 24 fps cuts below. Applying replaces the selected shot breakdowns. Existing take files stay on disk but are detached. Whole-scene prompts and timeline videos stay unchanged."));
    const selected = new Set();
    const boxes = [];
    const apply = button("Apply selected plans", () => run(async () => {
      const chosen = pending().filter(p => selected.has(p.id));
      if (!chosen.length) throw Error("Select at least one valid plan.");
      const next = structuredClone(d);
      next.proposals = next.proposals.filter(p => !selected.has(p.id));
      next.messages.push({ role: "assistant", text: "Applied shot plans to timeline scenes " + chosen.map(p => p.number).join(", ") + ". Review in Beats & Prompts." });
      await tools.apply(chosen, next);
      Object.assign(d, next);
      applied = true;
      transcript();
      draw();
      report("Saved " + chosen.length + " shot plans. No rendering started.");
    }), true);
    apply.disabled = true;
    foot.append(button("Select new plans", () => {
      for (const [box, proposal] of boxes) {
        box.checked = !box.disabled && !proposal.existing;
        box.onchange();
      }
    }), apply);
    for (const p of pending()) {
      const line = node("nav");
      const select = check("Scene " + p.number + " · " + p.start + "–" + p.end + "s", false);
      boxes.push([select.input, p]);
      select.input.disabled = !!p.errors.length || !p.plan;
      select.input.onchange = () => {
        if (select.input.checked) selected.add(p.id); else selected.delete(p.id);
        apply.disabled = !selected.size;
      };
      line.append(select.element, button("Discard", () => run(async () => {
        d.proposals = pending().filter(item => item.id !== p.id);
        draw(); await persist(); report("Proposal discarded.");
      })));
      panel.append(line);
      if (p.existing) panel.append(node("small", "Replaces " + p.existing + " shots · " + p.takes + " saved takes"));
      if (p.errors.length) panel.append(node("p", "Blocked · " + p.errors.join("\n")));
      if (p.warnings.length) panel.append(node("p", p.warnings.join("\n")));
      if (p.plan) {
        const details = node("details");
        details.append(node("summary", p.plan.shots.length + " shots · starts at frames " + p.plan.shots.map(s => s.start).join(", ")));
        for (const [i, shot] of p.plan.shots.entries()) {
          details.append(node("p", "Shot " + (i + 1) + " · frame " + shot.start + (shot.contextFrames ? " · masked " + shot.contextFrames + "f" : " · cut") +
            "\n" + shot.body + (shot.match ? "\n" + shot.match : "")));
        }
        panel.append(details);
      }
    }
  }

  if (d.shotRequest) {
    first = d.shotRequest.first;
    last = d.shotRequest.last;
    tool = "create_shot_plan";
  }
  function turn(draft) {
    return run(async () => {
      const text = answer.value.trim() || (draft ? "Write the story from the brief." : "Ask me the next question.");
      const messages = [...d.messages, { role: "user", text }];
      await persist();
      report(draft ? "Writing the draft…" : "Reading the song and brief…");
      const result = await request({ ...command(messages), tools_enabled: !draft && (!!timeline || !!tools?.count()),
        mode: draft ? "draft" : "interview" });
      if (result.tool && !draft) return useTool(messages, result.tool, result.first, result.last, true);
      if (draft) remember();
      for (const key of Object.keys(fields)) {
        if (result.changes?.[key] && !d.locks.includes(key)) d.brief[key] = result.changes[key];
      }
      if (draft) { d.story = result.story; remember(); page = "Draft"; }
      finishTurn(messages, result);
      await persist();
      report("Saved to project · " + (d.affect ? "Musical brief included" : "No musical brief available"));
    });
  }
  function draw() {
    foot.replaceChildren(status);
    panel.replaceChildren();
    tabs.replaceChildren();
    for (const name of ["Brief", "Draft", ...(timeline ? ["Timeline"] : []), ...(tools ? ["Proposed changes"] : []), "Finalise"]) {
      const tab = button(name === "Proposed changes" && pending().length ? name + " (" + pending().length + ")" : name, () => {
        page = name;
        draw();
        if (name === "Timeline" && !timing) return run(readTiming);
      });
      tab.setAttribute("aria-pressed", String(page === name));
      tabs.append(tab);
    }
    if (page === "Timeline") timelinePanel();
    else if (page === "Proposed changes") toolPanel();
    else if (page === "Brief") {
      panel.append(node("small", "Locks keep the assistant from changing a field. You can always edit it yourself."));
      for (const [key, label] of Object.entries(fields)) {
        const bar = node("nav"), lock = check("Lock", d.locks.includes(key));
        lock.input.onchange = () => { d.locks = lock.input.checked ? [...d.locks, key] : d.locks.filter(k => k !== key); };
        bar.append(node("strong", label), lock.element);
        const input = key === "telling" ? makeSelect(["music_video", "spoken", "story_only"], d.brief[key]) : node("textarea");
        input.value = d.brief[key] || "";
        input.setAttribute("aria-label", label);
        if (key !== "telling") input.maxLength = key === "places" ? 3000 : 4000;
        if (key !== "telling") input.rows = ["premise", "cast", "places"].includes(key) ? 4 : 2;
        input.oninput = () => { d.brief[key] = input.value; };
        panel.append(bar, input);
      }
    } else if (page === "Draft") {
      const editor = node("textarea");
      editor.style.minHeight = "82%";
      editor.placeholder = "Draft or paste a story with Chapter N: title and Setting: name lines.";
      editor.value = d.story;
      editor.oninput = () => { d.story = editor.value; };
      panel.append(node("small", "Edit directly or describe changes in the conversation and click Draft / revise."), editor);
      if (d.versions.length) {
        const select = makeSelect(d.versions.map((v, i) => ({ value: String(i), label: (i + 1) + " · " + v.date })), String(d.versions.length - 1));
        panel.append(select, button("Restore draft & brief", () => {
          const v = d.versions[Number(select.value)];
          remember();
          d.story = v.story;
          d.brief = { ...v.brief };
          draw();
        }));
      }
    } else {
      panel.append(node("strong", "Apply this draft to the project"), node("p", warning));
      if (answer.value.trim()) panel.append(node("p", "Your unsent message is not part of this draft. Use Draft / revise to include it."));
      const defaults = check("Apply visual, camera and performance defaults", true);
      const cast = check("Create missing cast cards and set story cast", true);
      const places = check("Build locations from the approved story", true);
      const views = check("Plan descriptions & views for new cards", mini);
      for (const c of [defaults, cast, places, ...(mini ? [views] : [])]) {
        const line = node("nav"); line.append(c.element); panel.append(line);
      }
      panel.append(node("small", "Locations and view plans use additional LLM calls. Images, RefPacks and videos remain manual."),
        node("p", d.brief.cast || "Keep current cast"), node("p", d.brief.places || "Use chapter settings"),
        node("p", d.story || "No story yet"));
      const apply = button("Approve & apply story", () => run(async () => {
        remember();
        await persist();
        const result = await approve(d, { defaults: defaults.input.checked, cast: cast.input.checked,
          places: places.input.checked, views: mini && views.input.checked }, report);
        applied = true;
        apply.disabled = true;
        report(result);
      }), true);
      apply.disabled = !d.story.trim();
      foot.append(apply);
    }
    panel.scrollTop = 0;
  }
  actions.append(button("Send", () => turn(false), true), button("Draft / revise", () => turn(true)));
  if (tools) actions.append(button("Builder tools", () => { page = "Proposed changes"; draw(); }));
  left.append(chat, choices, answer, actions);
  right.append(tabs, panel);
  body.append(left, right);
  foot.append(status);
  form.append(head, body, foot);
  modal.append(css, form);
  overlay.append(modal);
  document.body.append(overlay);
  transcript();
  draw();
  report("Working copy · the live story changes only on approval.");
  answer.focus();
}
