import { getJson, postJson } from "./comfy_api.mjs";

export async function runMotionRecovery(project, segment, source, onStatus = () => {}) {
  const config = await getJson(`/vrgdg/motion_recovery/config?project_folder=${encodeURIComponent(project)}`);
  const enabled = typeof segment?.motion_recovery_enabled === "boolean" ? segment.motion_recovery_enabled : Boolean(config.enabled);
  if (!enabled) return null;
  const job = await postJson("/vrgdg/motion_recovery/start", { project_folder: project, video_path: source, scene_id: String(segment.id) });
  if (!job?.job_id) throw new Error("Motion Recovery did not return a job ID.");
  let status = job;
  while (!["complete", "failed"].includes(status.state)) {
    await new Promise((resolve) => setTimeout(resolve, 3000));
    status = await getJson(`/vrgdg/motion_recovery/status/${encodeURIComponent(job.job_id)}`);
    onStatus(status.message || "Running Motion Recovery…");
  }
  if (status.state !== "complete") throw new Error(`Motion Recovery failed: ${status.message || "unknown error"}`);
  const verified = await postJson(`/vrgdg/motion_recovery/verify/${encodeURIComponent(job.job_id)}`, {}, 120000);
  if (!verified.output_video_path || typeof status.did_repair !== "boolean") throw new Error("Motion Recovery output could not be verified.");
  return { videoPath: verified.output_video_path, sourcePath: status.source_video_path || source, didRepair: status.did_repair, warnings: status.warnings || [] };
}

export function createMotionRecoveryTool({ getContext, setSceneOverride, setRanges, applyExisting, toast }) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = "Motion Recovery / De-rope";
  button.style.cssText = "width:100%;border:1px solid #3f3f46;border-radius:6px;background:#27272a;color:#f4f4f5;padding:7px 10px;font-size:12px;font-weight:700;cursor:pointer";
  let panel, status, globalSetting, sceneSetting, ranges;
  async function refresh() {
    const ctx = getContext();
    sceneSetting.value = ctx?.sceneOverride === true ? "on" : ctx?.sceneOverride === false ? "off" : "default";
    ranges.value = ctx?.ranges || "";
    ranges.disabled = !ctx?.segmentId;
    sceneSetting.disabled = !ctx?.segmentId;
    globalSetting.disabled = true;
    if (!ctx?.projectFolder) return;
    try {
      const config = await getJson(`/vrgdg/motion_recovery/config?project_folder=${encodeURIComponent(ctx.projectFolder)}`);
      globalSetting.checked = Boolean(config.enabled);
      globalSetting.disabled = false;
    } catch (error) { status.textContent = String(error?.message || error); }
  }
  button.onclick = () => {
    try {
      if (panel?.isConnected) { panel.style.display = "flex"; refresh(); return; }
      panel = document.createElement("section");
      panel.setAttribute("role", "region");
      panel.setAttribute("aria-label", "Motion Recovery and De-rope");
      panel.style.cssText = "display:flex;flex-direction:column;gap:9px;margin-top:8px;padding:12px;border:1px solid #3f3f46;border-radius:6px;background:#18181b;color:#f4f4f5";
      const heading = document.createElement("strong"); heading.textContent = "T8 Motion Recovery / De-rope";
      const description = document.createElement("p");
      description.textContent = "Experimental H3 motion refinement runs before TaoMate. Calm scenes are left unchanged. The original take and soundtrack are retained. It uses the source video and full mix, but does not replay original image references or render-time model patches. GPU memory use can be substantial.";
      description.style.cssText = "margin:0;font-size:12px;line-height:1.45;color:#d4d4d8";
      const globalLabel = document.createElement("label"); globalSetting = document.createElement("input"); globalSetting.type = "checkbox";
      globalSetting.onchange = async () => {
        globalSetting.disabled = true; apply.disabled = true;
        try { const result = await postJson("/vrgdg/motion_recovery/config", { project_folder: getContext().projectFolder, enabled: globalSetting.checked }); globalSetting.checked = Boolean(result.enabled); status.textContent = `Project default ${result.enabled ? "on" : "off"}.`; }
        catch (error) { status.textContent = String(error?.message || error); await refresh(); }
        finally { globalSetting.disabled = false; apply.disabled = false; }
      };
      globalLabel.append(globalSetting, document.createTextNode(" Enable for this project"));
      const sceneLabel = document.createElement("label"); sceneLabel.textContent = "Selected scene: ";
      sceneSetting = document.createElement("select");
      for (const [value, text] of [["default", "Use project setting"], ["on", "On"], ["off", "Off"]]) { const option = document.createElement("option"); option.value = value; option.textContent = text; sceneSetting.append(option); }
      sceneSetting.onfocus = refresh;
      sceneSetting.onchange = async () => { sceneSetting.disabled = true; apply.disabled = true; try { await setSceneOverride(sceneSetting.value === "default" ? null : sceneSetting.value === "on"); status.textContent = "Scene setting saved."; } catch (error) { status.textContent = String(error?.message || error); await refresh(); } finally { sceneSetting.disabled = false; apply.disabled = false; } };
      sceneLabel.append(sceneSetting);
      const rangesLabel = document.createElement("label"); rangesLabel.textContent = "Manual frame ranges at 24 fps, inclusive (optional; blank uses automatic detection): ";
      ranges = document.createElement("input"); ranges.type = "text"; ranges.placeholder = "e.g. 36-60:2";
      ranges.onchange = async () => { apply.disabled = true; ranges.disabled = true; try { await setRanges(ranges.value.trim()); status.textContent = "Motion ranges saved."; } catch (error) { status.textContent = String(error?.message || error); await refresh(); } finally { ranges.disabled = false; apply.disabled = false; } };
      rangesLabel.append(ranges);
      const apply = document.createElement("button"); apply.type = "button"; apply.textContent = "Apply to selected scene";
      apply.onclick = async () => { apply.disabled = true; status.textContent = "Starting Motion Recovery…"; try { const result = await applyExisting((message) => { status.textContent = message; }); status.textContent = [result.didRepair ? "Motion Recovery applied to the selected scene." : "No motion recovery needed; the selected take remains unchanged.", ...(result.warnings || [])].join("\n"); } catch (error) { status.textContent = String(error?.message || error); } finally { apply.disabled = false; } };
      status = document.createElement("p"); status.setAttribute("role", "status"); status.style.cssText = "margin:0;white-space:pre-wrap;font-size:12px;line-height:1.45;color:#d4d4d8";
      const close = document.createElement("button"); close.type = "button"; close.textContent = "Hide"; close.onclick = () => { panel.style.display = "none"; };
      for (const item of [apply, close]) item.style.cssText = "border:1px solid #52525b;border-radius:6px;background:#27272a;color:#f4f4f5;padding:7px 10px;font-size:12px;font-weight:700;cursor:pointer";
      panel.append(heading, description, globalLabel, sceneLabel, rangesLabel, apply, status, close);
      button.parentElement?.insertAdjacentElement("afterend", panel);
      panel.scrollIntoView({ block: "nearest" });
      refresh();
    } catch (error) { toast?.(String(error?.message || error), true); }
  };
  return { button };
}
