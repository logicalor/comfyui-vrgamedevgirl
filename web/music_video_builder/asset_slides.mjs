import { makeButton, makeField, makeInput, makeSelect, toast } from "./controls.mjs";
import { postJson, queueWorkflowPrompt, waitForImages, makeEditorImageUrl, makeImageViewUrl, unloadIdleSheetModels } from "./comfy_api.mjs";
import { cloneFluxKleinSettings } from "./model_settings.mjs";
import { fluxKleinLoraPayload } from "./image_generation.mjs";
import { refmodLibraryChanged } from "./refmod_card.mjs";
import { packCardRefmod, packLibraryEntry } from "./refpack_data.mjs";
import { planFields, planKind, applyAssetPlan, sheetViews, sheetSpec, sheetPrompt, sheetImageProblem, sheetGeneration } from "./asset_sheet.mjs";

function block(css, text = "") {
  const div = document.createElement("div");
  div.style.cssText = css;
  div.textContent = text;
  return div;
}
const line = "display:flex;align-items:center;flex-wrap:wrap;gap:8px;";
const note = "font-size:12px;line-height:1.45;color:#b6c8df;";
const present = view => Boolean(view.path || view.data);

// A completed ComfyUI job can still produce a solid frame after a VAE failure.
async function generatedViewProblem(image) {
  const preview = new Image();
  preview.src = makeImageViewUrl(image);
  await preview.decode();
  const canvas = document.createElement("canvas");
  canvas.width = preview.naturalWidth;
  canvas.height = preview.naturalHeight;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(preview, 0, 0);
  const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  return sheetImageProblem(pixels, canvas.width);
}

// Limit the spatial information in secondary place references. A full master
// tends to reproduce its vanishing point even when a new shot is requested.
async function placeGuides(image, { region, regions }) {
  const source = new Image();
  source.src = image.data || makeEditorImageUrl(image.path);
  await source.decode();
  const w = source.naturalWidth, h = source.naturalHeight;
  return (regions || [region]).map(([x, y, width, height], index) => {
    const canvas = document.createElement("canvas");
    const scale = Math.min(1, 1024 / Math.max(width * w, height * h));
    canvas.width = Math.max(1, Math.round(width * w * scale));
    canvas.height = Math.max(1, Math.round(height * h * scale));
    const context = canvas.getContext("2d");
    context.drawImage(source, x * w, y * h, width * w, height * h, 0, 0, canvas.width, canvas.height);
    return { name: "place-guide-" + index + ".png", data: canvas.toDataURL() };
  });
}

export function assetSlides({ section, memory, refs, state, project, save, redraw, persist, progressWindow,
  container, tools, list, add, sheets, requestAssetPlan, preview, cleanup, refmodPipeline }) {
  const place = section === "locations";
  const kind = place ? "location" : "subject";
  const title = place ? "Place" : "Character";
  const nav = block("display:grid;grid-template-columns:auto minmax(100px,1fr) auto auto auto;gap:8px;align-items:center;");
  const previous = makeButton("← Previous"), next = makeButton("Next →");
  const picker = makeSelect([]);
  picker.setAttribute("aria-label", title + " selector");
  picker.style.cssText += "min-width:0;color:#cffafe;font-weight:700;";
  add.textContent = place ? "+ Place" : "+ Character";
  nav.append(previous, picker, next, add, save);
  const group = document.createElement("details");
  const summary = document.createElement("summary");
  summary.textContent = place ? "Manage places and batch tools" : "Manage cast and batch tools";
  summary.style.cssText = "cursor:pointer;font-weight:700;color:#bae6fd;font-size:13px;padding:6px;";
  group.append(summary, ...tools);
  container.prepend(nav, group);
  list.style.cssText = "display:flex;flex-direction:column;gap:8px;flex:none;overflow:visible;";
  let index = 0, known = null, busy = false;
  function pick(i) {
    memory[section] = refs[section][i]?.id;
    redraw();
  }
  previous.onclick = () => pick(index - 1);
  next.onclick = () => pick(index + 1);
  picker.onchange = () => pick(picker.selectedIndex);
  function refresh() {
    const cards = refs[section];
    const added = known && cards.find(c => !known.has(c.id));
    known = new Set(cards.map(c => c.id));
    const found = cards.findIndex(c => c.id === (added?.id || memory[section]));
    index = found < 0 ? Math.max(0, Math.min(index, cards.length - 1)) : found;
    memory[section] = cards[index]?.id;
    picker.replaceChildren(...cards.map((card, i) => new Option(
      title + " " + (i + 1) + " of " + cards.length + " · " + card.name, card.id)));
    if (!cards.length) picker.append(new Option("No " + (place ? "places" : "cast") + " yet"));
    picker.selectedIndex = index;
    picker.disabled = !cards.length;
    previous.disabled = index === 0;
    next.disabled = index >= cards.length - 1;
  }
  function decorate(card, row, main, buttons, name, imageWrap) {
    if (sheets && imageWrap) {
      const primary = document.createElement("details");
      const title = document.createElement("summary");
      title.style.cssText = note + "cursor:pointer;padding:4px 0;";
      title.textContent = "Primary image tools and card actions";
      primary.append(title, imageWrap, buttons);
      row.append(primary);
    }
    main.style.cssText = "display:flex;align-items:end;flex-wrap:wrap;gap:10px;";
    for (const field of main.children) field.style.flex = field.querySelector("textarea") ? "3 1 300px" : "1 1 150px";
    buttons.style.cssText = line;
    name.addEventListener("input", () => {
      picker.options[index].textContent = title + " " + (index + 1) + " of " + refs[section].length + " · " + name.value;
    });
    if (!sheets) return;
    const views = sheetViews(card, kind);
    const record = i => {
      card.sheet_views ||= [];
      const item = card.sheet_views[i] ||= {};
      item.key = views[i].key;
      return item;
    };
    const type = planKind(card, kind);
    const plan = card.asset_plan;
    const planPanel = document.createElement("details");
    const designTools = block(line);
    const auto = makeInput("", "checkbox");
    auto.style.width = "auto";
    const canPlan = type && requestAssetPlan;
    if (canPlan) {
      const heading = document.createElement("summary");
      heading.style.cssText = "cursor:pointer;color:#bae6fd;font-size:13px;font-weight:bold;padding:6px 0;";
      heading.textContent = (type === "location" ? "Spatial layout" : "Physical characteristics") +
        (plan ? " · edit shared design" : " · no design yet");
      planPanel.append(heading);
      const generatePlan = makeButton("Generate asset description & views");
      const prompts = makeButton("Regenerate view prompts");
      prompts.disabled = !plan;
      designTools.append(generatePlan, prompts);
      if (plan) {
        const fields = block("display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,280px),1fr));gap:10px;margin:8px 0;");
        const editor = (label, value, change) => {
          const input = document.createElement("textarea");
          input.style.cssText = "width:100%;box-sizing:border-box;resize:vertical;min-height:78px;padding:8px;border:1px solid #334155;border-radius:5px;background:#0b1220;color:#e2e8f0;";
          input.value = value || "";
          input.oninput = () => { change(input.value); changed(); };
          return makeField(label, input);
        };
        planPanel.append(editor("Shared description", plan.overview, value => { plan.overview = value; }));
        for (const [key, label] of Object.entries(planFields[type])) {
          fields.append(editor(label, plan.details[key], value => { plan.details[key] = value; }));
        }
        planPanel.append(fields, block(note, "Use Regenerate view prompts after editing the design. Existing images stay in place until you regenerate them."));
      } else {
        planPanel.append(block(note, "Generate a shared description and all view prompts from the card above. Your original description stays intact."));
        if (!views.some(v => present(v)) && !card.sheet_views?.some(v => v?.direction)) {
          const label = document.createElement("label");
          label.style.cssText = line + note;
          auto.checked = memory.autoPlan !== false;
          auto.onchange = () => { memory.autoPlan = auto.checked; };
          label.append(auto, "Plan all views with the LLM before the first image");
          designTools.append(label);
        }
      }
      const write = viewsOnly => {
        if ((plan || card.sheet_views?.some(v => v?.direction)) &&
            !window.confirm("Replace " + (viewsOnly ? "the view prompts" : "the shared design and view prompts") +
              " for " + card.name + "? Saved images and packs will stay in place.")) return;
        return run("Planning " + card.name, ctx => author(ctx, viewsOnly));
      };
      generatePlan.onclick = () => write(false);
      prompts.onclick = () => write(true);
      row.append(designTools, planPanel);
    }
    async function author({ check, progress }, viewsOnly) {
      progress.set("Writing " + views.length + " consistent views for " + card.name + "…", 5);
      const result = await requestAssetPlan(card, kind, viewsOnly, place ? refs.location_style_theme : "");
      check();
      applyAssetPlan(card, kind, result, viewsOnly);
      await persist();
    }
    const grid = block("display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,200px),1fr));gap:10px;");
    const toolbar = block(line + "align-items:end;");
    const isolate = makeInput("", "checkbox");
    isolate.style.width = "auto";
    isolate.checked = memory.isolate !== false;
    isolate.onchange = () => { memory.isolate = isolate.checked; };
    const isolateLabel = document.createElement("label");
    isolateLabel.style.cssText = line + note;
    isolateLabel.title = "Unload cached ComfyUI models before each view when the queue is idle. Slower, but helps avoid corrupted previews on repeated Flux/Klein runs.";
    isolateLabel.append(isolate, "Reload models before each view when idle");
    const status = block(note + "flex:1 1 160px;overflow-wrap:anywhere;");
    const alias = makeInput(card.sheet_alias ?? card.refmod?.pack?.parts?.[0]?.alias ?? "");
    alias.placeholder = "Optional prompt alias";
    alias.style.width = "175px";
    alias.oninput = () => { card.sheet_alias = alias.value; changed(); };
    const generate = makeButton("Generate missing images");
    const build = makeButton("Build & link RefPack", "primary");
    toolbar.append(generate);
    const redo = makeButton("Regenerate selected angles");
    if (place) {
      redo.title = "Replace ticked secondary views only. Keep the establishing image and any linked pack.";
      toolbar.append(redo);
    }
    toolbar.append(makeField("Prompt alias", alias), build, status);
    const heading = block("font-size:14px;font-weight:800;color:#cffafe;", place ? "Location sheet" : "Character sheet");
    const guidance = type === "character"
      ? "The portrait guides identity. The rear view also uses the full-length image when available."
      : "The establishing image guides the other views.";
    row.append(heading, block(note, guidance + " Edit each prompt or upload images. Tick views to include in the pack."), toolbar, isolateLabel, grid);
    function update() {
      const now = sheetViews(card, kind);
      const selected = now.filter(v => v.selected && present(v)).length;
      generate.disabled = now.every(present);
      redo.disabled = !present(now[0]) || !now.slice(1).some(v => v.selected && present(v));
      build.disabled = selected < 2;
      const linked = card.source === "refmod" && card.refmod?.pack;
      status.textContent = [
        selected + " of " + views.length + " selected",
        selected < 2 && "Choose at least two views.",
        linked && "Linked: " + card.refmod.name,
        linked && card.sheet_changed && "Rebuild to include edits.",
        !refmodPipeline && "Switch to the RefMod pipeline to render packs.",
      ].filter(Boolean).join(" · ");
    }
    function changed() { card.sheet_changed = true; update(); }
    function setImage(i, path) {
      if (i) record(i).path = path;
      else {
        card.image = { path, name: path.split("/").pop(), data: "" };
        if (!place && card === refs.subjects[0]) refs.subject.image = { ...card.image };
      }
      record(i).selected ??= true;
      changed();
    }
    async function run(title, task) {
      if (busy) return;
      const folder = project();
      if (!folder) return toast("Save the project before creating a reference sheet.", true);
      busy = container.inert = true;
      const progress = progressWindow(title, { zIndex: 100010, runnerAware: false });
      try {
        const check = () => {
          if (project() !== folder || !refs[section].includes(card) || !container.isConnected) throw Error("Asset or project changed. Sheet creation stopped.");
        };
        const store = async (i, source) => {
          check();
          const result = await postJson("/vrgdg/music_builder/save_flux_reference_image", {
            project_folder: folder, reference_type: kind, name: card.name + " " + views[i].label, ...source,
          });
          check();
          if (!result.saved_path) throw Error("The image could not be archived.");
          setImage(i, result.saved_path);
          await persist();
        };
        await task({ progress, check, store });
        progress.close();
      } catch (error) {
        progress.close();
        toast(error.message, true);
      } finally {
        busy = container.inert = false;
        redraw();
      }
    }
    function generateViews(indices) {
      return run("Generating " + title.toLowerCase() + " views", async ({ progress, check, store }) => {
        if (auto.checked) await author({ progress, check }, false);
        const settings = cloneFluxKleinSettings(state.fluxKleinSettings);
        let stop = false;
        const seed = crypto.getRandomValues(new Uint32Array(1))[0];
        progress.setActions([{ label: "Stop after current view", onClick: () => { stop = true; } }]);
        try {
          for (const [n, i] of indices.entries()) {
            if (stop) break;
            check();
            if (i && !present(card.image || {})) throw Error("Generate or upload the first view to guide the others.");
            const label = card.name + " · " + views[i].label + " (" + (n + 1) + "/" + indices.length + ")";
            progress.set(label, 100 * n / indices.length);
            // Reusing the cached Flux/VAE on some dynamic VRAM setups produces
            // corrupted previews after the first view, even for a valid seed.
            const shot = sheetGeneration(card, kind, i, seed);
            const ingredients = shot.guide ? await placeGuides(card.image, shot.guide) : i ? [card.image] : [];
            if (views[i].key === "rear") {
              const front = sheetViews(card, kind).find(view => view.key === "full");
              if (front?.path) ingredients.push({ path: front.path, name: "Full length front" });
            }
            if (isolate.checked) await unloadIdleSheetModels();
            for (let attempt = 0; attempt < 2; attempt++) {
              check();
              const built = await postJson("/vrgdg/workflow_runner/build_flux_klein_prompt", {
                prompt: sheetPrompt(card, kind, i), image_ingredients: ingredients,
                unet_name: settings.unet_name, clip_name: settings.clip_name, vae_name: settings.vae_name,
                width: place ? 1024 : 768, height: place ? 640 : 960,
                seed: (shot.seed + attempt) >>> 0, ...fluxKleinLoraPayload(settings),
              });
              check();
              if (shot.guide) {
                for (const node of Object.values(built.prompt)) {
                  if (node.class_type === "VRGDG_MultiReferenceConditioningFromPaths") node.inputs.megapixels = shot.guide.megapixels;
                }
              }
              const queued = await queueWorkflowPrompt(built.prompt);
              if (!queued?.prompt_id) throw Error("ComfyUI did not return an image job ID.");
              const images = await waitForImages(queued.prompt_id, msg => progress.set(label + "\n" + msg));
              if (!images?.length) throw Error("No image returned for " + views[i].label);
              const problem = await generatedViewProblem(images.at(-1));
              if (!problem) {
                await store(i, { image: images.at(-1) });
                break;
              }
              if (attempt || stop || !await unloadIdleSheetModels()) {
                throw Error(views[i].label + " came back " + problem + ". The result was discarded. Retry this view or upload an image.");
              }
              progress.set(label + " · Suspect result discarded. Reloading models and retrying once…");
            }
          }
        } finally { await cleanup(progress, "Reference sheet", 98); }
      });
    }
    generate.onclick = () => generateViews(views.flatMap((v, i) => present(v) ? [] : [i]));
    redo.onclick = () => {
      const indices = sheetViews(card, kind).flatMap((v, i) => i && v.selected && present(v) ? [i] : []);
      const labels = indices.map(i => views[i].label).join(", ");
      if (indices.length && window.confirm("Replace " + labels + "? The establishing image, original files and any linked pack will stay intact.")) {
        return generateViews(indices);
      }
    };
    build.onclick = () => run("Building RefPack", async ({ progress, check, store }) => {
      if (card.refmod?.pack?.parts?.length > 1 &&
          !window.confirm("Link a new image-only pack to this card? The current pack will stay in the library. Its other parts and their scene selections will no longer apply.")) return;
      progress.set("Encoding selected views…", 15);
      if (card.image?.data && !card.image.path) await store(0, { image_data: card.image.data });
      const stamp = new Date().toISOString().replace(/[:.]/g, "-");
      const name = String(card.name || title).slice(0, 54).trim() + " " + stamp;
      const spec = sheetSpec(card, kind, name, alias.value.trim());
      const result = await postJson("/vrgdg/refpack/create", spec, 1200000);
      check();
      const entry = packLibraryEntry(result.refpack);
      card.source = "refmod";
      card.refmod = packCardRefmod(entry, card.refmod);
      card.sheet_alias = alias.value.trim();
      card.sheet_changed = false;
      for (const scene of state.segments) {
        const chosen = scene.scene_pack_parts?.[card.id];
        if (chosen?.length) {
          if (chosen.includes(spec.parts[0].id)) scene.scene_pack_parts[card.id] = [spec.parts[0].id];
          else delete scene.scene_pack_parts[card.id];
        }
      }
      refmodLibraryChanged();
      await persist();
      toast("Linked " + entry.name + " to " + card.name + ".");
    });
    for (const [i, view] of views.entries()) {
      const tile = block("box-sizing:border-box;display:grid;align-content:start;gap:7px;padding:9px;border:1px solid #334155;border-radius:6px;background:#0a1321;min-width:0;");
      const tick = makeInput("", "checkbox");
      tick.style.width = "auto";
      tick.checked = view.selected;
      tick.onchange = () => { record(i).selected = tick.checked; changed(); };
      const label = document.createElement("label");
      label.style.cssText = line + "font-size:12px;font-weight:700;";
      label.append(tick, view.label);
      const stage = block("display:grid;place-items:center;height:clamp(135px,19vh,245px);border-radius:5px;background:#121f31;color:#8499b3;font-size:12px;", "Drop image here");
      const upload = makeButton("Upload");
      const file = makeInput("", "file");
      file.accept = "image/*";
      file.multiple = true;
      upload.title = "Choose one or more images to fill consecutive views from here.";
      const load = files => {
        const images = Array.from(files);
        if (!images.length) return;
        if (images.length > views.length - i) return toast("Too many images for the remaining views.", true);
        if (images.length > 1 && views.slice(i, i + images.length).some(present)
            && !window.confirm("Replace the images in these " + images.length + " views?")) return;
        return run("Saving views", async ({ store }) => {
          for (const [offset, source] of images.entries()) {
            const data = await new Promise((resolve, reject) => {
              const reader = new FileReader();
              reader.onload = () => resolve(reader.result);
              reader.onerror = () => reject(reader.error);
              reader.readAsDataURL(source);
            });
            await store(i + offset, { image_data: data });
          }
        });
      };
      file.onchange = () => load(file.files);
      upload.onclick = () => file.click();
      stage.dataset.vrgdgFileDropZone = "true";
      stage.ondragover = e => e.preventDefault();
      stage.ondrop = e => {
        e.preventDefault(); e.stopPropagation();
        load(e.dataTransfer.files);
      };
      if (present(view)) {
        const img = document.createElement("img");
        img.src = view.data || makeEditorImageUrl(view.path);
        img.alt = view.label;
        img.style.cssText = "height:100%;width:100%;min-height:0;object-fit:contain;cursor:zoom-in;";
        stage.replaceChildren(img);
        stage.onclick = () => preview({ ...view, data: img.src }, view.label);
      } else stage.onclick = upload.onclick;
      const direction = document.createElement("textarea");
      direction.value = view.direction;
      direction.setAttribute("aria-label", view.label + " direction");
      direction.style.cssText = "width:100%;box-sizing:border-box;min-height:132px;resize:vertical;font-size:12px;background:#0b1220;color:#cbd5e1;border:1px solid #334155;border-radius:4px;padding:6px;";
      direction.oninput = () => {
        record(i).direction = direction.value;
        auto.checked = false;
      };
      const actions = block(line);
      const draw = makeButton(present(view) ? "Regenerate" : "Generate");
      draw.disabled = i > 0 && !present(views[0]);
      draw.onclick = () => generateViews([i]);
      actions.append(draw, upload);
      if (i && present(view)) {
        const clear = makeButton("Clear");
        clear.title = "Remove this view from the sheet. Keep its file and any existing pack.";
        clear.onclick = () => {
          record(i).path = "";
          changed();
          redraw();
        };
        actions.append(clear);
      }
      tile.append(label, stage, direction, actions);
      if (place && i === 1 && !plan) {
        tile.append(block(note, "Describe what was behind the original camera. Only the outer edges of the first image guide this view."));
      }
      grid.append(tile);
    }
    update();
  }
  return { refresh, selected: i => i === index, decorate, busy: () => busy };
}
