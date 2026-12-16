"""Verify H3 shot takes for masked continuation within shots and across assembled scenes."""

import json
import re
from pathlib import Path

from ..core.atomic_write import atomic_write_json
from .latent_manager import SceneLatentManager
from .latent_takes import video_fingerprint

_ID = re.compile(r"\d+(?:-\d+){3}")
_MISSING = "This assembly has no matching final-shot latent. Render the last shot again, reassemble and use it on the timeline."


def _plan(folder):
    return folder.parent.name == "shot_takes" and _ID.fullmatch(folder.name)


def _files(folder, slot, two_pass):
    info = SceneLatentManager.get_latent_info(str(folder), slot)
    if not info["exists"] or not info["token_count"] or info.get("tail_padding_frames") is None:
        raise ValueError("The shot did not save a complete final latent.")
    paths = [info["path"]]
    if two_pass:
        if not SceneLatentManager.pass1_latent_matches(str(folder), slot):
            raise ValueError("The shot did not save a matching first-pass latent.")
        paths.append(SceneLatentManager.get_pass1_path(str(folder), slot))
    return [video_fingerprint(p) for path in paths for p in (path, path + ".json")]


def record_take(video, slot, two_pass):
    path = Path(video).resolve()
    folder = path.parent.parent
    if (not _plan(folder.parent.parent) or folder.parent.name != "takes" or not _ID.fullmatch(folder.name)
            or path.parent.name != "rendered_scene_videos"):
        raise ValueError("Expected a separate folder for this shot take.")
    data = {"slot": slot, "two_pass": two_pass, "video": video_fingerprint(str(path)),
            "files": _files(folder, slot, two_pass)}
    if not data["video"] or not all(data["files"]):
        raise ValueError("Could not verify the rendered shot and its latents.")
    atomic_write_json(str(folder / "continuation.json"), data)


def _verified_take(plan, video):
    path = Path(video).resolve()
    folder = path.parent.parent
    if (not _plan(plan) or folder.parent != plan / "takes" or not _ID.fullmatch(folder.name)
            or path.parent.name != "rendered_scene_videos" or (folder / "latents").resolve() != folder / "latents"):
        raise ValueError("Expected a full shot take from the current plan.")
    data = json.loads((folder / "continuation.json").read_text(encoding="utf-8"))
    if (not data["video"] or data["video"] != video_fingerprint(str(path))
            or not all(data["files"]) or data["files"] != _files(folder, data["slot"], data["two_pass"])):
        raise ValueError("Shot video or latents changed.")
    return folder, data


def resolve_shot_source(workspace, payload):
    """A full render lives under takes/<id>, while Seed Hunt runs in the plan directory."""
    if not payload.get("shot_predecessor_path"):
        return resolve_assembly(workspace, payload["shot_assembly_path"])
    target = Path(workspace).resolve()
    plan = target.parent.parent if target.parent.name == "takes" and _ID.fullmatch(target.name) else target
    try:
        if payload.get("shot_assembly_path") or int(payload["scene_number"]) <= 1:
            raise ValueError("Invalid shot transition.")
        folder, data = _verified_take(plan, payload["shot_predecessor_path"])
        if folder == target:
            raise ValueError("Cannot continue from the current render.")
        # The source may have moved in the shot order since it was rendered.
        return str(folder), int(data["slot"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError("Missing or mismatched shot latent. Render the previous shot again before continuing.") from exc


def bind_assembly(video, last_video):
    """Old shots without latents can still be stitched and used for playback."""
    path = Path(video).resolve()
    try:
        folder, data = _verified_take(path.parent, last_video)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    data.update(take=folder.name, assembly=video_fingerprint(str(path)))
    atomic_write_json(str(path) + ".continuation.json", data)
    return True


def resolve_assembly(project, video):
    """Use relative take IDs so moving the project preserves all assembly versions."""
    path = Path(video).resolve()
    root = Path(project).resolve()
    if (path.parent.parent != root / "shot_takes" or not _plan(path.parent)
            or not re.fullmatch(r"shot_assembly(?:_\d+)?\.mp4", path.name)):
        raise ValueError(_MISSING)
    try:
        data = json.loads(Path(str(path) + ".continuation.json").read_text(encoding="utf-8"))
        slot = int(data["slot"])
        if not _ID.fullmatch(data["take"]) or not 1 <= slot <= 999999:
            raise ValueError(_MISSING)
        folder = path.parent / "takes" / data["take"]
        if not folder.is_dir() or (folder / "latents").resolve() != folder / "latents":
            raise ValueError(_MISSING)
        if not data["assembly"] or video_fingerprint(str(path)) != data["assembly"]:
            raise ValueError(_MISSING)
        if not all(data["files"]) or data["files"] != _files(folder, slot, data["two_pass"]):
            raise ValueError(_MISSING)
        return str(folder), slot
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(_MISSING) from exc
