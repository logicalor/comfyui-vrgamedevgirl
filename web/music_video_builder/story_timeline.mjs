// Story development can replace the entire base track. The approved cue file,
// not the old segments, determines which times the scene planner may choose.
import { SCENE_PLANNER_PREFIX, plannerSceneRows, scenePlannerPlanPayload, scenePlannerApplyPreviewPayload } from "./scene_planner.mjs";
import { storyPrint } from "./story_staleness.mjs";

export function srtContext(snapshot) {
  if (!snapshot?.snapshot_ready || !snapshot.source) return "";
  const { audio, cues } = snapshot.source;
  return ["Approved SRT · seconds · track ends at " + audio.duration_us / 1e6,
    ...cues.map(c => (c.start_us / 1e6) + "–" + (c.end_us / 1e6) + " " + c.text)].join("\n");
}

function baseKey(state) {
  return storyPrint([state.segments.map(s => [s.id, s.start, s.end, s.lyric_text, s.minimax_h3_prompt,
    s.story_beat, s.shot_plan, s.video_path, s.video_source_path, s.image_path, s.notes]),
    state.overlaySegments, state.timelineMarkers]);
}

export function createStoryTimeline({ state, guard, folder, post, snapshot, revision,
  applyScenePlan, rebuild, storyMatches }) {
  async function load() {
    guard();
    const source = await snapshot();
    guard();
    if (!source.snapshot_ready) throw Error(source.blocking_reason?.message || "Approve timing in Timing Stems before planning scenes.");
    return source;
  }
  async function prepare() {
    const data = await load();
    return { cues: data.source.cues, duration: data.source.audio.duration_us / 1e6 };
  }
  async function plan(d, direction, useBeats, timingOnly) {
    const source = await load();
    const guidance = [
      "Create a new scene grouping from the full approved SRT. Keep cues whole. Treat requested counts as preferences.",
      d.preferredSceneSeconds ? "Preferred scene duration around " + d.preferredSceneSeconds + " seconds when dramatically appropriate." : "",
      direction, JSON.stringify(d.brief), d.story,
    ].filter(Boolean).join("\n\n");
    const options = { projectFolder: folder, expectedSaveRevision: revision(), guidance, useBeats };
    const key = baseKey(state);
    const result = await post(SCENE_PLANNER_PREFIX + "/plan", {
      ...scenePlannerPlanPayload(options), whole_cues: true, narrative_scenes: true,
      ...(timingOnly ? { pacing_target_us: Math.round(d.preferredSceneSeconds * 1e6) } : {}),
    }, 20 * 60 * 1000);
    guard();
    const { plan_id, hashes } = result.plan;
    const rows = plannerSceneRows(result.plan);
    if (!rows.length || hashes.source_snapshot_hash !== source.source_snapshot_hash ||
        result.plan.compiled.scenes.some(s => s.source_fragments.some(f => f.kind !== "whole"))) {
      throw Error("The result does not match the approved whole cues. Reload the SRT and plan again.");
    }
    const preview = await post(SCENE_PLANNER_PREFIX + "/apply_preview",
      scenePlannerApplyPreviewPayload({ ...options, planId: plan_id }), 120000);
    guard();
    if (preview.plan_hash !== hashes.plan_hash || key !== baseKey(state)) throw Error("Timeline changed. Generate a fresh preview.");
    return { plan: { plan_id, hashes }, key, guidance, useBeats, direction, rows, timingOnly,
      replacement: preview.replacement, draftKey: storyPrint([d.brief, d.story]) };
  }
  async function apply(d, next) {
    guard();
    const proposal = d.timelineProposal;
    if (!proposal || proposal.key !== baseKey(state) || proposal.draftKey !== storyPrint([d.brief, d.story])) {
      throw Error("Timeline, story or brief changed. Replan before replacing the timeline.");
    }
    if (state.segments.some(s => s.video_status === "running")) throw Error("Wait for rendering to finish.");
    await applyScenePlan({ plan: proposal.plan, guidance: proposal.guidance, useBeats: proposal.useBeats,
      storyReplacement: { development: next, reviewed: proposal.replacement, guard } });
  }
  return { prepare, plan, apply, rebuild, storyMatches };
}
