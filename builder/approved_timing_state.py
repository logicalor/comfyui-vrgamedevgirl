"""Read-only, approval-bound timing snapshot for singer cue refresh."""

from . import scene_plan_snapshot, scene_plan_store, timing_stems


def get_approved_timing_state(payload):
    project = timing_stems._project_folder(payload.get("project_folder"))
    try:
        source = scene_plan_store.load_planned_source(project)
    except scene_plan_snapshot.ScenePlanError as exc:
        return {
            "ok": True,
            "snapshot_ready": False,
            "approval": {"exists": exc.code != "NO_APPROVAL"},
            "blocking_reason": {"code": exc.code, "error": str(exc)},
        }
    result = {
        "ok": True,
        "snapshot_ready": True,
        "source_snapshot_hash": scene_plan_snapshot.source_snapshot_hash(source),
    }
    if payload.get("include_source"):
        result["source"] = source
    return result
