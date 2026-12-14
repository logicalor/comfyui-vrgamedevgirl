import { getJson, postJson } from "./comfy_api.mjs";

// Automatic use is explicitly enabled per project; failures leave the source
// take selected and propagate to the batch instead of silently stitching it.
export async function autoTaoMateCandidate(projectFolder, segment, sourcePath, onStatus = () => {}) {
  const config = await getJson(`/vrgdg/taomate/auto_config?project_folder=${encodeURIComponent(projectFolder)}`);
  const enabled = typeof segment?.taomate_enabled === "boolean" ? segment.taomate_enabled : Boolean(config?.enabled);
  if (!enabled) return null;
  const cues = Array.isArray(segment?.lyric_cue_map) ? segment.lyric_cue_map : [];
  const hasLyrics = !segment?.lyric_instrumental && !segment?.lyric_no_lip_sync && Boolean(String(segment?.lyric_text || "").trim());
  const job = await postJson("/vrgdg/taomate/start", {
    project_folder: projectFolder, video_path: sourcePath, vocal_cues: cues, has_lyrics: hasLyrics,
    automatic: true, scene_id: String(segment?.id || ""), scene_start: segment?.start, scene_end: segment?.end,
  }, 30000);
  if (!job?.job_id) throw new Error("TaoMate did not return a job ID; check the service before retrying.");
  let status = job;
  while (!["complete", "failed"].includes(status?.state)) {
    await new Promise((resolve) => setTimeout(resolve, 3000));
    status = await getJson(`/vrgdg/taomate/status/${encodeURIComponent(job.job_id)}`);
    onStatus(status?.message || "Processing with TaoMate…");
  }
  if (status.state !== "complete") throw new Error(`TaoMate could not process the scene: ${status.message || "unknown error"}`);
  if (!Array.isArray(status.uncovered_vocals)) throw new Error("TaoMate vocal coverage was not verified; candidate was not selected.");
  const verified = await postJson(`/vrgdg/taomate/verify/${encodeURIComponent(job.job_id)}`, {}, 120000);
  if (verified?.source_video_path !== sourcePath || !verified?.output_video_path) {
    throw new Error("TaoMate source verification failed; candidate was not selected.");
  }
  const warnings = [...(status.warnings || [])];
  for (const cue of status.uncovered_vocals) {
    warnings.push(`Vocal cue "${cue.text || "untitled"}" (${cue.start}–${cue.end}s) has ${cue.missing_frames?.length || 0} untreated frame(s).`);
  }
  return { videoPath: verified.output_video_path, warnings, uncoveredVocals: status.uncovered_vocals };
}
