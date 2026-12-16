import { makeEditorVideoUrl } from "./comfy_api.mjs";
import { makeButton } from "./controls.mjs";
import { seedHuntSeeds } from "./seed_hunt_graph.mjs";

export function createSeedHuntTool({ context, runOne, choose, remove, toast, onClose, shot = false }) {
  const button = makeButton("Seed Hunt");
  const el = (tag, css, text) => {
    const node = document.createElement(tag);
    node.style.cssText = css || "";
    if (text) node.textContent = text;
    return node;
  };
  const row = "display:flex;align-items:center;flex-wrap:wrap;gap:10px;";
  const panel = el("dialog", "margin:auto;padding:0;width:min(1120px,94vw);max-height:90vh;overflow:hidden;border:1px solid #155e75;border-radius:12px;background:#0f172a;color:#e2e8f0;font:13px/1.5 system-ui;box-shadow:0 20px 75px #0009;");
  panel.className = "vrgdg-seed-hunt";
  panel.setAttribute("aria-label", "Seed Hunt");
  const body = el("div", "display:flex;flex-direction:column;max-height:89vh;");
  const header = el("header", row + "padding:14px 20px;background:linear-gradient(110deg,#083344,#111827);");
  const title = el("strong", "color:#cffafe;font-size:19px;flex:1;");
  const close = makeButton("Close");
  header.append(title, close);
  const controls = el("div", "display:grid;gap:12px;padding:16px 20px;border-bottom:1px solid #334155;");
  const description = el("div", "color:#cbd5e1;", shot
    ? "Compare Pass 1 previews for this shot. Choose “Use seed” to save the number for both passes. Render the shot to create a full take."
    : "Compare MiniMax H3 Pass 1 previews. Choose “Use this draft” to select it on the timeline. Standard drafts support Pass 2 finalization. REF2VA MoE requires both passes again.");
  const fields = el("div", row + "align-items:end;");
  function field(label, value, min, max) {
    const wrap = el("label", "display:grid;gap:4px;font-size:12px;color:#bae6fd;", label);
    const input = el("input", "width:160px;box-sizing:border-box;padding:8px;background:#090e1a;color:white;border:1px solid #475569;border-radius:6px;");
    Object.assign(input, { type:"number", value, min, max, step:"1" });
    wrap.append(input);
    fields.append(wrap);
    return input;
  }
  const start = field("Starting seed", "1", "0", String(Number.MAX_SAFE_INTEGER));
  const count = field("Number of drafts", "3", "1", "16");
  const run = makeButton("Render seed previews", "primary");
  const stop = makeButton("Stop after current draft");
  stop.disabled = true;
  fields.append(run, stop);
  const status = el("div", "white-space:pre-wrap;overflow:auto;max-height:12vh;overflow-wrap:anywhere;color:#a5f3fc;");
  status.setAttribute("role", "status");
  controls.append(description, fields, status);
  const results = el("div", "display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:14px;overflow:auto;padding:18px 20px;");
  body.append(header, controls, results);
  panel.append(el("style", "", ".vrgdg-seed-hunt::backdrop{background:#020617c9}.vrgdg-seed-hunt button:disabled{opacity:.48;cursor:default!important}"), body);
  let busy = false, stopRequested = false;
  function pause() {
    for (const video of results.querySelectorAll("video")) video.pause();
  }
  function showResults() {
    pause();
    results.replaceChildren();
    const target = context();
    const items = target?.candidates || [];
    if (!items.length) {
      results.append(el("div", "padding:26px;text-align:center;border:1px dashed #334155;border-radius:8px;color:#94a3b8;",
        target ? "No drafts yet. Choose a starting seed and render previews." : "Select a scene first."));
      return;
    }
    for (const item of [...items].reverse()) {
      const section = el("section", "display:grid;align-content:start;gap:10px;border:1px solid #334155;border-radius:9px;background:#111c30;padding:12px;min-width:0;");
      const stale = item.signature !== target.signature;
      const label = el("strong", "color:" + (stale ? "#fcd34d" : "#cffafe"), "Seed " + item.seed + (stale ? " · Settings changed" : " · Pass 1"));
      const video = el("video", "width:100%;max-height:32vh;aspect-ratio:16/9;background:#020617;border-radius:5px;");
      Object.assign(video, { controls:true, preload:"metadata", playsInline:true, src:makeEditorVideoUrl(item.videoPath) });
      video.onplay = () => { for (const v of results.querySelectorAll("video")) if (v !== video) v.pause(); };
      const select = makeButton(shot ? "Use seed" : "Use this draft", "primary");
      select.disabled = busy || stale;
      select.onclick = () => perform(async () => {
        await choose(item);
        status.textContent = shot ? `Seed ${item.seed} saved. Close Seed Hunt and render the shot to create a take.`
          : item.experimentalProfile === "ref2va_moe" ? `Seed ${item.seed} selected. Render both passes again for REF2VA MoE.`
          : `Seed ${item.seed} selected. Finalize with Pass 2 when ready.`;
      });
      const actions = el("div", row);
      const discard = makeButton("Delete draft");
      discard.style.color = "#fda4af";
      discard.disabled = busy;
      discard.onclick = () => {
        if (!window.confirm(`Delete the draft for seed ${item.seed}? Unused preview files and its checkpoint will be permanently deleted. Files used by the timeline or history will be kept.`)) return;
        return perform(async () => { status.textContent = await remove(item); });
      };
      actions.append(select, discard);
      section.append(label, video, actions);
      results.append(section);
    }
  }
  async function perform(fn, rendering = false) {
    if (busy) return;
    busy = close.disabled = run.disabled = start.disabled = count.disabled = true;
    stop.disabled = !rendering;
    stopRequested = false;
    results.inert = true;
    pause();
    try { await fn(); }
    catch (error) {
      status.textContent = String(error?.message || error);
      toast?.(status.textContent, true);
    } finally {
      busy = close.disabled = run.disabled = start.disabled = count.disabled = results.inert = false;
      stop.disabled = true;
      showResults();
    }
  }
  stop.onclick = () => {
    stopRequested = stop.disabled = true;
    status.textContent = "Stopping after the current draft finishes…";
  };
  run.onclick = () => perform(async () => {
    if (!start.value.trim() || !count.value.trim()) throw Error("Enter a starting seed and number of drafts.");
    const seeds = seedHuntSeeds(Number(start.value), Number(count.value));
    const target = context();
    if (!target?.id) throw Error("Select a scene first.");
    let completed = 0;
    for (const [i, seed] of seeds.entries()) {
      if (stopRequested) break;
      const prefix = `Draft ${i + 1} of ${seeds.length} · Seed ${seed}`;
      status.textContent = prefix + "…";
      await runOne(target, seed, message => {
        if (!stopRequested) status.textContent = prefix + " · " + message;
      });
      completed++;
      showResults();
    }
    status.textContent = `${completed} draft${completed === 1 ? "" : "s"} ready for review${stopRequested ? " (stopped)" : ""}. The selected take was not changed.`;
  }, true);
  panel.oncancel = event => { if (busy) event.preventDefault(); };
  panel.onclose = () => {
    pause();
    results.replaceChildren();
    panel.remove();
    onClose?.();
  };
  close.onclick = () => panel.close();
  button.onclick = () => {
    const target = context();
    title.textContent = "Seed Hunt" + (target?.label ? " · " + target.label : "");
    if (shot) start.value = String(target?.seed ?? "") || "1";
    status.textContent = "";
    showResults();
    document.body.append(panel);
    panel.showModal();
  };
  return { button };
}
