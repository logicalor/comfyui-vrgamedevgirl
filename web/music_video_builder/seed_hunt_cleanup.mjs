// Only remove files produced by the seed preview pipeline in this project.
// Save the removal first so a save conflict never strands a referenced video.
export async function discardSeedDraft({ owner, item, project, planId, segments, save, deleteFile }) {
  const list = owner?.seed_hunt_candidates;
  const index = list?.indexOf(item) ?? -1;
  if (index < 0 || !project) throw Error("Reopen the project before deleting this draft.");
  const clean = value => String(value || "").replaceAll("\\", "/").replace(/\/+$/, "");
  const base = clean(project) + (planId ? "/shot_takes/" + planId : "");
  const video = clean(item.videoPath);
  const name = video.split("/").pop();
  const local = (!planId || /^\d+(-\d+){3}$/.test(planId)) &&
    /^video_\d+-seed_hunt_\d+_\d{8}_\d{6}(_\d+)?-audio\.mp4$/.test(name) &&
    video === base + "/rendered_scene_videos/" + name;
  const files = [video];
  const thumb = base + "/scene_video_thumbnails/" + name.replace(/\.mp4$/, ".jpg");
  if (clean(item.thumbnailPath) === thumb) files.push(thumb);
  const draft = item.draftId;
  if (/^[a-f0-9]{32}$/.test(draft)) {
    for (const file of ["pass1.pt", "workflow.json"]) files.push(base + "/minimax_drafts/" + draft + "/" + file);
  }
  list.splice(index, 1);
  try {
    if (await save() === false) throw Error("Could not save the project. Draft retained.");
  } catch (error) {
    list.splice(index, 0, item);
    throw error;
  }
  if (!local) return "Removed from Seed Hunt. Files outside this preview folder were kept.";
  const used = new Set(files.map(path => path.toLowerCase()));
  const referenced = value => {
    if (typeof value === "string") return (draft && value === draft) || used.has(clean(value).toLowerCase());
    return value && typeof value === "object" && Object.values(value).some(referenced);
  };
  if (referenced(segments)) return "Removed from Seed Hunt. Files still in use were kept.";
  const deleted = await Promise.allSettled(files.map(path => deleteFile(path)));
  if (deleted.some(result => result.status === "rejected")) throw Error("Removed from Seed Hunt, but some preview files could not be deleted.");
  return "Draft deleted.";
}
