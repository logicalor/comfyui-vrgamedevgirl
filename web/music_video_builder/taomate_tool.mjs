import { getJson, postJson } from "./comfy_api.mjs";

export function createTaoMateTool({ getContext, setSceneOverride, applyExisting, toast }) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = "TaoMate Face & Lip Sync";
  button.style.cssText = "width:100%;border:1px solid #3f3f46;border-radius:6px;background:#27272a;color:#f4f4f5;padding:7px 10px;font-size:12px;font-weight:700;cursor:pointer";
  let panel, status, globalSetting, sceneSetting, apply;

  async function refreshSettings() {
    const context = getContext();
    sceneSetting.value = context?.sceneOverride === true ? "on" : context?.sceneOverride === false ? "off" : "default";
    sceneSetting.disabled = !context?.segmentId;
    globalSetting.disabled = true;
    if (!context?.projectFolder) return;
    try {
      const data = await getJson(`/vrgdg/taomate/auto_config?project_folder=${encodeURIComponent(context.projectFolder)}`);
      globalSetting.checked = Boolean(data.enabled);
      globalSetting.disabled = false;
    } catch (error) { status.textContent = String(error?.message || error); }
  }

  function open() {
    if (panel?.isConnected) { panel.style.display = "flex"; refreshSettings(); return; }
    panel = document.createElement("section");
    panel.setAttribute("role", "region");
    panel.setAttribute("aria-label", "TaoMate face and lip sync");
    panel.style.cssText = "display:flex;flex-direction:column;gap:9px;margin-top:8px;padding:12px;border:1px solid #3f3f46;border-radius:6px;background:#18181b;color:#f4f4f5";
    const heading = document.createElement("strong");
    heading.textContent = "TaoMate face & lip sync";
    const description = document.createElement("p");
    description.textContent = "When enabled, TaoMate post-processes scene renders and selects the result. The original remains in scene history. Shots that cannot be processed safely are reported.";
    description.style.cssText = "margin:0;font-size:12px;line-height:1.45;color:#d4d4d8";
    const globalLabel = document.createElement("label");
    globalSetting = document.createElement("input");
    globalSetting.type = "checkbox";
    globalSetting.disabled = true;
    globalSetting.onchange = async () => {
      const project = getContext()?.projectFolder;
      globalSetting.disabled = true;
      try {
        const result = await postJson("/vrgdg/taomate/auto_config", {project_folder: project, enabled: globalSetting.checked});
        globalSetting.checked = Boolean(result.enabled);
        status.textContent = `TaoMate project default ${result.enabled ? "on" : "off"}.`;
      } catch (error) {
        status.textContent = String(error?.message || error);
        await refreshSettings();
      } finally { globalSetting.disabled = false; }
    };
    globalLabel.append(globalSetting, document.createTextNode(" Enable for this project"));
    const sceneLabel = document.createElement("label");
    sceneLabel.textContent = "Selected scene: ";
    sceneSetting = document.createElement("select");
    sceneSetting.onfocus = () => { refreshSettings(); };
    for (const [value, text] of [["default", "Use project setting"], ["on", "On"], ["off", "Off"]]) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = text;
      sceneSetting.append(option);
    }
    sceneSetting.onchange = async () => {
      sceneSetting.disabled = true;
      try {
        await setSceneOverride(sceneSetting.value === "default" ? null : sceneSetting.value === "on");
        status.textContent = "Scene setting saved.";
      } catch (error) { status.textContent = String(error?.message || error); await refreshSettings(); }
      finally { sceneSetting.disabled = false; }
    };
    sceneLabel.append(sceneSetting);
    apply = document.createElement("button");
    apply.type = "button";
    apply.textContent = "Apply to selected scene";
    apply.onclick = async () => {
      apply.disabled = true;
      status.textContent = "Starting TaoMate…";
      try {
        const result = await applyExisting((message) => { status.textContent = message; });
        status.textContent = ["TaoMate applied. The scene preview now shows the finalized result.", ...(result.warnings || [])].join("\n");
      } catch (error) { status.textContent = String(error?.message || error); }
      finally { apply.disabled = false; }
    };
    status = document.createElement("p");
    status.setAttribute("role", "status");
    status.style.cssText = "margin:0;white-space:pre-wrap;font-size:12px;line-height:1.45;color:#d4d4d8";
    status.textContent = "Uses the isolated TaoMate service. Processing may take several minutes.";
    const close = document.createElement("button");
    close.type = "button";
    close.textContent = "Hide";
    close.onclick = () => { panel.style.display = "none"; };
    for (const item of [apply, close]) {
      item.style.cssText = "border:1px solid #52525b;border-radius:6px;background:#27272a;color:#f4f4f5;padding:7px 10px;font-size:12px;font-weight:700;cursor:pointer";
    }
    panel.append(heading, description, globalLabel, sceneLabel, apply, status, close);
    button.parentElement?.insertAdjacentElement("afterend", panel);
    refreshSettings();
  }

  button.onclick = () => { try { open(); } catch (error) { toast?.(String(error?.message || error), true); } };
  return { button };
}
