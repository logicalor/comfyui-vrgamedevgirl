import { resolveShotReferences, tokenReport } from "./refmod_labels.mjs";
import { createSeedHuntTool } from "./seed_hunt.mjs";
import { shotHuntSignature } from "./shot_render.mjs";
import { makeEditorThumbnailUrl, makeEditorVideoUrl } from "./comfy_api.mjs";
import { makeButton, makeField, makeInput, makeSelect } from "./controls.mjs";
import { generationFrames, shotBudgetIssue, shotLimit, createShotPlan, currentTake, localCues, shotId, shotRanges, shotStates, SHOT_CONTEXT_FRAMES } from "./shot_plan.mjs";

function preview(path, previous = false) {
  const video = document.createElement("video");
  video.controls = true;
  video.preload = "metadata";
  video.style.cssText = "display:block;width:100%;max-height:260px;background:#020617;border-radius:6px;";
  if (previous) video.onloadedmetadata = () => { video.currentTime = Math.max(0, video.duration - 1 / 48); };
  video.src = makeEditorVideoUrl(path);
  return video;
}

export function shotEditor({ getDevelopment, getReferences, sceneNumber, previewSeed, removeSeedDraft, scene, prompt, promptBlock, el, row, textarea, getContext, getCues, save, run }) {
  const root = el("div", "border-top:1px solid #334155;padding-top:6px;");
  const panel = el("div", "display:grid;gap:9px;padding:10px;background:#0b1526;border-radius:6px;margin-top:6px;");
  const toggle = makeButton("");
  const message = el("div", "font-size:12px;color:#fde68a;overflow-wrap:anywhere;");
  message.setAttribute("role", "status");
  const note = text => el("div", "font-size:12px;color:#b6c8df;line-height:1.5;", text);
  root.append(row(toggle, message), panel);
  let active = 0, open = false, busy = false, dirty = false, edited = false;
  const original = () => scene.shot_plan ? structuredClone(scene.shot_plan) : null;
  let plan = original();
  const changed = () => { dirty = edited = true; message.textContent = "Unsaved shot edits"; };
  const commit = () => {
    if (dirty) {
      scene.shot_plan = plan;
      dirty = edited = false;
    }
    plan = original();
  };
  function action(label, fn, primary = false) {
    const button = makeButton(label, primary ? "primary" : "neutral");
    button.onclick = async () => {
      if (busy) return;
      busy = true;
      panel.inert = toggle.disabled = true;
      try { await fn(); }
      catch (error) { message.textContent = String(error.message || error); }
      finally { busy = false; panel.inert = toggle.disabled = false; }
    };
    return button;
  }

  async function perform(kind) {
    message.textContent = "Saving…";
    try {
      await save(commit);
      if (kind !== "save") await run(scene.shot_plan, kind, active);
      message.textContent = kind === "use" ? "Assembly selected on timeline" : "Saved";
    } finally {
      plan = original() || plan;
      draw();
    }
  }

  function draw() {
    toggle.textContent = (open ? "▾ " : "▸ ") + (plan ? "Shots (" + plan.shots.length + ")" : "Generate by shot");
    promptBlock.hidden = open && Boolean(plan);
    panel.textContent = "";
    panel.style.display = open ? "grid" : "none";
    if (!open || !plan) return;
    const shots = plan.shots;
    const shot = shots[active];
    const cues = getCues();
    const context = getContext();
    const limit = shotLimit(getDevelopment?.());
    const rebuild = action("Rebuild from scene prompt", () => {
      if (!window.confirm("Replace this breakdown and its take selections? Existing video files stay on disk.")) return;
      plan = createShotPlan(scene, prompt.value);
      active = 0;
      changed();
      draw();
    });
    const showSource = action("Show scene prompt", () => {
      promptBlock.hidden = !promptBlock.hidden;
      showSource.textContent = promptBlock.hidden ? "Show scene prompt" : "Hide scene prompt";
    });
    const saveButton = action("Save shots", () => perform("save"));
    panel.append(row(saveButton, showSource, rebuild),
      note("24 fps · " + limit + " frames per shot including context and padding (Story Development → Timeline) · Choose a cut or continue the previous take from Shot 2 onward. Scene render buttons elsewhere use the whole prompt."));
    if (prompt.value.trim() !== plan.source) panel.append(note("Scene prompt has changed. This breakdown keeps its own directions until rebuilt."));
    let ranges;
    try { ranges = shotRanges(scene, plan); }
    catch (e) { panel.append(note(e.message)); return; }
    const strip = el("div", "display:grid;grid-template-columns:repeat(auto-fit,minmax(106px,1fr));gap:6px;");
    const badges = [];
    const showStills = shots.some(s => currentTake(s)?.thumbnail);
    shots.forEach((s, i) => {
      const button = action("", () => { active = i; draw(); });
      button.style.cssText += ";display:grid;gap:4px;text-align:left;white-space:normal;padding:6px;min-width:0;";
      if (active === i) button.style.borderColor = "#67e8f9";
      button.setAttribute("aria-pressed", String(active === i));
      const take = currentTake(s);
      if (take?.thumbnail) {
        const image = el("img", "width:100%;aspect-ratio:16/9;object-fit:cover;");
        image.src = makeEditorThumbnailUrl(take.thumbnail);
        image.alt = "";
        button.append(image);
      } else if (showStills) {
        const placeholder = el("div", "aspect-ratio:16/9;display:grid;place-items:center;border-radius:4px;background:#111827;color:#64748b;font-size:21px;",
          String(i + 1).padStart(2, "0"));
        button.append(placeholder);
      }
      const range = ranges[i];
      const vocal = localCues(cues, range).length;
      const badge = note("");
      badges.push(badge);
      button.append(el("b", "color:#cffafe;", "Shot " + (i + 1) + (vocal ? "  ♪" : "")),
        note(range.offset.toFixed(3) + " s · " + (range.to - range.from) + "f"), badge);
      if (s.contextFrames) button.append(el("span", "color:#a3e635;font-size:11px;", "↳ From Shot " + i + " · " + s.contextFrames + "f"));
      strip.append(button);
    });
    panel.append(strip);
    const range = ranges[active];
    const required = generationFrames(range.end - range.start, shot.contextFrames);
    panel.append(note("Shot " + (active + 1) + " · " + required + " / " + limit +
      " H3 frames including " + (shot.contextFrames || 0) + " context frames and padding"));
    const controls = row();
    for (const [i, label] of [[active, "Start frame"], [active + 1, "End frame"]]) {
      const cut = makeInput(String(shots[i]?.start ?? range.to), "number");
      cut.disabled = !i || !shots[i];
      cut.style.width = "92px";
      cut.onchange = () => {
        const before = shots[i].start;
        shots[i].start = cut.valueAsNumber;
        try { shotRanges(scene, plan); changed(); draw(); }
        catch (error) { shots[i].start = before; cut.value = before; message.textContent = error.message; }
      };
      controls.append(makeField(label, cut));
    }
    const split = action("Split in half", () => {
      const start = Math.floor((range.from + range.to) / 2);
      shots.splice(active + 1, 0, { id: shotId(), start, body: "", match: "", takes: [], selected: -1 });
      active++;
      changed();
      draw();
    });
    split.disabled = range.to - range.from < 4;
    const merge = action("Merge with next", () => {
      if ((shots[active + 1].takes.length || shots[active + 1].seed_hunt_candidates?.length) && !window.confirm("Merge directions and remove the next shot’s takes and seed previews? Its files stay on disk.")) return;
      const [other] = shots.splice(active + 1, 1);
      shot.body = [shot.body, other.body, other.match].filter(Boolean).join(" ");
      changed();
      draw();
    });
    merge.disabled = active + 1 === shots.length;
    const seed = makeInput(shot.seed ?? "", "number");
    seed.placeholder = "Inherit";
    seed.min = "0";
    seed.style.width = "120px";
    seed.oninput = () => { shot.seed = seed.value; changed(); refresh(); };
    controls.append(makeField("Seed · both passes", seed), split, merge);
    panel.append(controls);
    const transitionInfo = note("");
    if (active) {
      const transition = makeSelect([
        { value: "cut", label: "Independent cut" },
        { value: "masked", label: "Masked continuation" },
      ], shot.contextFrames ? "masked" : "cut");
      transition.setAttribute("aria-label", "Transition from Shot " + active);
      transition.onchange = () => {
        shot.contextFrames = transition.value === "masked" ? SHOT_CONTEXT_FRAMES[0] : 0;
        changed();
        draw();
      };
      const transitionRow = row(makeField("Transition from Shot " + active, transition));
      transitionRow.style.cssText += "padding:9px 12px;border-radius:6px;background:#111e32;";
      if (shot.contextFrames) {
        const length = makeSelect(SHOT_CONTEXT_FRAMES.map(n => ({ value: String(n), label: n + " frames" })), String(shot.contextFrames));
        length.setAttribute("aria-label", "Context frames");
        length.onchange = () => { shot.contextFrames = Number(length.value); changed(); draw(); };
        transitionRow.append(makeField("Context", length));
      }
      transitionInfo.style.cssText += "flex:1 1 220px;";
      transitionRow.append(transitionInfo);
      panel.append(transitionRow);
    }
    for (const c of localCues(cues, range)) panel.append(el("div", "color:#99f6e4;font-size:12px;",
      "♪ “" + c.text + "” · " + (range.offset + c.start).toFixed(3) + " s in scene · " + c.start.toFixed(3) + " s in shot"));
    const main = el("div", "display:flex;flex-wrap:wrap;gap:10px;");
    const fields = el("div", "flex:2 1 300px;display:grid;gap:6px;");
    const full = el("details");
    const compiled = el("div", "white-space:pre-wrap;overflow-wrap:anywhere;padding:8px;font-size:12px;");
    full.append(el("summary", "cursor:pointer;font-size:12px;color:#67e8f9;", "Exact H3 prompt"), compiled);
    function edit(obj, key, label, height) {
      const input = textarea(obj[key], "", height);
      input.oninput = () => { obj[key] = input.value; changed(); refresh(); };
      return makeField(label, input);
    }
    fields.append(edit(shot, "body", "Shot " + (active + 1) + " direction · enter timecodes in scene time", 135));
    if (active) fields.append(edit(shot, "match", "Optional match notes · carry over lighting, position or eyeline", 48));
    const shared = el("details");
    shared.append(el("summary", "cursor:pointer;font-size:12px;color:#67e8f9;", "Shared prompt sections"),
      edit(plan, "prefix", "Before every shot", 75), edit(plan, "suffix", "After every shot", 48));
    const references = getReferences?.();
    const referenceInfo = note("");
    if (references) {
      const filter = el("input");
      filter.type = "checkbox";
      filter.checked = Boolean(shot.filterReferences);
      filter.onchange = () => { shot.filterReferences = filter.checked; changed(); refresh(); };
      const control = el("label", "display:flex;align-items:center;gap:6px;font-size:12px;cursor:pointer;");
      control.append(filter, "Use only references mentioned in this shot");
      const available = references.map((item, i) => {
        const names = (item.aliases || []).map(alias => "<" + alias + ">");
        return (names.join(" / ") || "<Subject " + (i + 1) + ">") + " · " + item.name;
      });
      const box = el("div", "display:grid;gap:6px;padding:10px;background:#112336;border-radius:6px;");
      box.append(control, note("Scene references · " + available.join("  /  ")), referenceInfo);
      fields.append(box);
    }
    fields.append(shared, full);
    main.append(fields);
    const take = currentTake(shot);
    const prev = active ? currentTake(shots[active - 1]) : null;
    if (take || prev) {
      const media = el("div", "flex:1 1 220px;display:grid;align-content:start;gap:6px;");
      if (take) {
        const select = makeSelect(shot.takes.map((t, i) => ({ value: String(i), label: "Take " + (i + 1) })), String(shot.selected));
        select.onchange = () => { shot.selected = Number(select.value); changed(); draw(); };
        media.append(select, preview(take.path));
        if (take.body != null) {
          const restore = action("Restore this take’s settings", () => {
            shot.filterReferences = Boolean(take.filterReferences);
            shot.body = take.body;
            shot.match = take.match || "";
            shot.seed = take.seed ?? "";
            if (active) shot.contextFrames = take.contextFrames || 0;
            changed();
            draw();
          });
          const takeDetails = el("details");
          takeDetails.append(el("summary", "cursor:pointer;color:#67e8f9;font-size:12px;", "Saved take prompt"),
            el("div", "white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;padding:6px;", take.prompt), restore);
          media.append(takeDetails);
        }
      }
      if (prev) media.append(note("Previous shot · final frame"), preview(prev.path, true));
      main.append(media);
    }
    const one = action("Render shot " + (active + 1), () => perform("one"), true);
    // The modal blocks editing underneath. Read from the live plan after each save,
    // since committing the editor replaces its working copy.
    const huntContext = () => {
      const current = plan.shots[active];
      const ctx = getContext();
      const state = shotStates(scene, plan, getCues(), ctx)[active];
      const signature = state.error || state.waiting || shotBudgetIssue(scene, state.input, limit) ? null : shotHuntSignature(ctx, state.input);
      return { label: `Scene ${sceneNumber} · Shot ${active + 1}`, id: current.id, seed: current.seed,
        signature, candidates: current.seed_hunt_candidates || [] };
    };
    const hunt = createSeedHuntTool({
      shot: true, context: huntContext, onClose: draw,
      runOne: async (target, seed, set) => {
        const current = huntContext();
        if (!current.signature || current.id !== target.id || current.signature !== target.signature) {
          throw Error("Check the shot direction, timing and settings before rendering previews.");
        }
        if (dirty || !scene.shot_plan) {
          await save(commit);
          message.textContent = "Shot plan saved";
        }
        try { await previewSeed(scene.shot_plan, active, seed, set); }
        finally { plan = original(); }
      },
      choose: async item => {
        const current = huntContext();
        if (!current.candidates.includes(item) || current.signature !== item.signature) throw Error("Shot settings changed.");
        plan.shots[active].seed = String(item.seed);
        changed();
        await save(commit);
        message.textContent = "Seed saved";
      },
      remove: async item => {
        const i = huntContext().candidates.indexOf(item);
        if (i < 0) throw Error("Draft no longer available.");
        if (dirty) await save(commit);
        const saved = scene.shot_plan;
        const owner = saved.shots[active];
        if (owner.id !== shot.id || owner.seed_hunt_candidates?.[i]?.videoPath !== item.videoPath) throw Error("Shot changed.");
        try { return await removeSeedDraft(owner, owner.seed_hunt_candidates[i], saved.id); }
        finally { plan = original(); }
      },
    });
    const missing = action("Render missing", () => perform("missing"));
    const assemble = action("Assemble preview", () => perform("assemble"));
    const use = action("Use on timeline", () => perform("use"), true);
    const warning = el("div", "font-size:12px;color:#fde68a;");
    panel.append(main, warning, row(one, hunt.button, missing, assemble));
    if (plan.assembly) {
      const source = plan.assembly.latentReady
        ? "Last assembly · Final shot saved for masked continuation"
        : "Last assembly · Playback only. For masked continuation, render the final shot again and reassemble.";
      panel.append(row(note(source), use), preview(plan.assembly.path));
    }
    function refresh() {
      let count = 0, error = "", same = plan.assembly?.paths.length === shots.length;
      const states = shotStates(scene, plan, cues, context);
      let activeWarning = "";
      states.forEach(({ take, input, waiting, needsLatent, ready, error: issue }, i) => {
        const budget = !issue && shotBudgetIssue(scene, input, limit);
        if (budget && ready && i === active) activeWarning = budget;
        if (!ready) count++;
        if (!ready || take.path !== plan.assembly?.paths[i]) same = false;
        badges[i].textContent = issue || (budget && !ready) ? "Review" : needsLatent ? "Needs latent" : waiting ? "Waiting for Shot " + i
          : !take ? "Missing" : ready ? "Take " + (shots[i].selected + 1) : "Changed";
        if (issue) error ||= "Shot " + (i + 1) + " · " + issue.message;
        if (budget && !ready) error ||= "Shot " + (i + 1) + " · " + budget;
        if (i === active) {
          compiled.textContent = issue?.message || input.prompt;
          if (references) {
            referenceInfo.textContent = "";
            if (!issue) try {
              const resolved = resolveShotReferences(input.prompt, references, input.filterReferences);
              compiled.textContent = resolved.prompt;
              const report = tokenReport(resolved.items);
              const names = resolved.items.map(item => (item.labels || [item.label]).join(" ") + " " + item.name);
              const images = resolved.items.filter(item => item.image_path).length;
              referenceInfo.textContent = names.join(" · ") + " — " + resolved.items.length + "/8 references · "
                + report.total.toLocaleString() + " / " + report.limit.toLocaleString() + " tokens"
                + (images ? " + " + images + " image(s) counted at render" : "");
              referenceInfo.style.color = report.over_limit ? "#fde68a" : "#67e8f9";
              if (resolved.items.length > 8) throw Error("Select at most eight references.");
            } catch (e) {
              compiled.textContent = referenceInfo.textContent = e.message;
              referenceInfo.style.color = "#fde68a";
              error ||= e.message;
              one.disabled = hunt.button.disabled = true;
              return;
            }
          }
          one.disabled = Boolean(issue || waiting || budget);
          hunt.button.disabled = Boolean((issue || waiting || budget) && !shot.seed_hunt_candidates?.length);
        }
      });
      if (active) {
        const prior = states[active - 1];
        transitionInfo.textContent = !shot.contextFrames
          ? "Start a new camera setup. Match notes are optional."
          : states[active].error ? "Review this shot’s timing and context below."
          : prior.needsLatent
          ? "Shot " + active + " predates latent saving. Render missing or changed will give it a new take first."
          : !prior.ready
          ? "Render Shot " + active + " first, or use Render missing or changed to render in order."
          : "Continues Shot " + active + " · Take " + (shots[active - 1].selected + 1) + ". Describe the next movement in the same camera setup.";
      }
      warning.textContent = error || activeWarning || (plan.assembly && !same ? "The previous assembly differs from these takes. Assemble again before using it." : "");
      missing.textContent = "Render missing or changed (" + count + ")";
      missing.disabled = Boolean(error) || !count;
      assemble.disabled = Boolean(error) || count > 0;
      use.disabled = !same;
    }
    refresh();
  }
  toggle.onclick = () => {
    try {
      if (!plan) {
        plan = createShotPlan(scene, prompt.value);
        dirty = true;
        message.textContent = "New breakdown · save to keep";
      }
      open = !open;
      draw();
    } catch (e) { message.textContent = e.message; }
  };
  draw();
  return { root, commit, hasEdits: () => edited, expand: () => { if (!open) toggle.click(); } };
}
