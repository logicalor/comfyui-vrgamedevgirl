import { shotBudgetIssue, H3_MAX_FRAMES, shotId, shotInput, shotSegment, shotStates, stitchShots } from "./shot_plan.mjs";

export function shotHuntSignature(context, input) {
  const signature = [context, input.start, input.end, input.prompt, input.cues];
  if (input.filterReferences) signature.push("referenced-only");
  if (input.contextFrames) signature.push(input.contextFrames, input.previousPath);
  return JSON.stringify(signature);
}

// A shot run never collects into a numbered scene slot. Even the source audio,
// workflow and intermediate video live under the plan's own project directory.
export async function runShotJob({ maxFrames = H3_MAX_FRAMES, huntSeed, scene, plan, action, index, context, cues, source, project, post,
  renderOne, save, progress, check, validate }) {
  const hunt = action === "hunt";
  if (hunt && (!Number.isSafeInteger(huntSeed) || huntSeed < 0)) throw Error("Invalid preview seed.");
  if (!["one", "hunt", "missing", "assemble"].includes(action)) throw Error("Unknown shot action.");
  if (!/^\d+(-\d+){3}$/.test(plan.id)) throw Error("Invalid shot plan ID.");
  const folder = project.replace(/[\\/]+$/, "") + "/shot_takes/" + plan.id;
  const states = shotStates(scene, plan, cues, context);
  const jobs = [];
  for (const [i, shot] of plan.shots.entries()) {
    if ((hunt || action === "one") && i !== index) continue;
    const { input, take, ready, waiting, error } = states[i];
    if (error) throw error;
    if (waiting && (hunt || action === "one")) throw Error("Render shot " + i + " first or use Render missing or changed.");
    if (action === "assemble" && !ready) throw Error("Render shot " + (i + 1) + " before assembling.");
    if (action === "missing" && ready) continue;
    const segment = shotSegment(scene, input);
    if (action !== "assemble") {
      const issue = shotBudgetIssue(scene, input, maxFrames);
      if (issue) throw Error("Shot " + (i + 1) + " · " + issue);
      try { validate(segment, input.prompt); }
      catch (error) { throw Error("Shot " + (i + 1) + " · " + error.message); }
    }
    jobs.push({ i, shot, input, segment, take });
  }
  if (!jobs.length) throw Error("All shots are current. Choose Assemble preview.");
  check();
  if (action === "assemble") {
    const paths = jobs.map(j => j.take.path);
    progress.set("Assembling selected takes with the scene soundtrack…", 65);
    const result = await post("/vrgdg/workflow_runner/stitch_scene_videos",
      stitchShots(jobs.map(j => j.input), paths, folder, source.playback, source.start), 1200000);
    if (!result.final_video_path) throw Error("Assembly returned no video.");
    check();
    plan.assembly = { path: result.final_video_path, paths, latentReady: result.shot_latent_ready === true };
    await save();
    return;
  }
  for (const [n, { i, shot, segment }] of jobs.entries()) {
    check();
    // A previous job may just have selected a new take. Bind to that exact video.
    const input = shotInput(scene, plan, i, cues);
    if (input.contextFrames && !input.previousPath) throw Error("Render shot " + i + " first.");
    const label = "Shot " + (i + 1) + " of " + plan.shots.length;
    const log = { id: shotId(), mode_label: label, status: "planned", scene_id: scene.id,
      shot_id: shot.id, start: input.start, end: input.end, prompt: input.prompt };
    // A unique workspace keeps both pass latents immutable, even after cuts are moved.
    const workspace = hunt ? folder : folder + "/takes/" + log.id;
    // Recording the request also creates the isolated folder before H3 reads it.
    await post("/vrgdg/music_builder/save_render_log", { project_folder: workspace, log });
    check();
    const take = await renderOne(segment, {
      shotFolder: workspace, shotNumber: i + 1, seed: hunt ? huntSeed : input.seed ?? undefined,
      seedHunt: hunt, renderPhase: hunt ? "draft" : "full",
      continuityInput: input.contextFrames ? {
        continuityMode: "latent_continuation_masked", shotPredecessorPath: input.previousPath,
        contextFrames: input.contextFrames,
      } : null,
      audioPath: source.generation, sourceStartSeconds: source.start + input.offset,
      sourceDurationSeconds: source.duration, warmupFrames: 0, cooldownFrames: 0,
      batchLabel: label, progressBase: 100 * n / jobs.length, progressSpan: 100 / jobs.length,
    });
    if (!take?.path) throw Error(label + " returned no video.");
    check();
    if (hunt) {
      (shot.seed_hunt_candidates ||= []).push({
        seed: huntSeed, videoPath: take.path, thumbnailPath: take.thumbnail, draftId: take.draftId,
        signature: shotHuntSignature(context, input),
      });
    } else {
      shot.selected = shot.takes.push({ ...input, ...take, latentReady: true, context, body: shot.body, match: shot.match }) - 1;
    }
    await save();
    await post("/vrgdg/music_builder/save_render_log", { project_folder: workspace,
      log: { ...log, status: "complete", final_video_path: take.path } })
      .catch(error => console.warn("Could not update the shot log", error));
  }
}
