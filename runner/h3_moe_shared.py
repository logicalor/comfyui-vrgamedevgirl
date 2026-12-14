"""Dependency-free helpers shared by the isolated H3 MoE render profiles.

The isolated ``h3-moe-experiment`` container (port 8190) writes renders into its
own output directory. The production Builder mounts that directory under its
output tree (``VRGDG_H3_MOE_OUTPUT_SUBDIR``) read-only, so two things are needed
for every isolated profile:

* map an isolated ``SaveVideo`` name back to a real production path, and
* annotate the isolated ``/history`` payload with that path.

The safetensors helpers below are used to prove a MoE expert file is the exact
artifact a profile expects before anything is queued.

The original FL2V profile (``runner/minimax_int8_moe.py``) still carries private
copies of the output helpers. They are deliberately left untouched so this
module cannot change FL2V behavior; new profiles import here.

Nothing in this module imports ComfyUI, torch or the proxy, so it can be tested
on its own.
"""

import hashlib
import json
import os
import struct
import tempfile
import time

_ALLOWED_OUTPUT_EXTENSIONS = (".mp4", ".webm", ".mov", ".mkv", ".m4v")


class SharedHelperError(ValueError):
    """A helper was called with an unsafe or unusable value."""


def _default_host_subdir():
    # Imported lazily so this module stays importable without the proxy module.
    from . import h3_moe_proxy

    return h3_moe_proxy.output_subdir()


def _relative_parts(subfolder):
    relative = str(subfolder or "").strip().replace("\\", "/").strip("/")
    parts = [part for part in relative.split("/") if part]
    if any(part in {".", ".."} for part in parts):
        raise SharedHelperError(f"Refusing an output subfolder with traversal: {subfolder!r}")
    return parts


def _checked_root(output_root):
    root = os.path.abspath(str(output_root or ""))
    if not root:
        raise SharedHelperError("The production output directory is unknown.")
    return root


def _checked_filename(filename):
    name = str(filename or "").strip().replace("\\", "/")
    if not name or "/" in name or name in {".", ".."}:
        raise SharedHelperError(f"Refusing an output filename: {filename!r}")
    return name


def production_output_path(subfolder, filename, output_root, host_subdir=None):
    """Map an isolated-server output item to the production container's path.

    Only plain relative names are accepted, so a served path can never escape
    the mounted output directory.
    """
    root = _checked_root(output_root)
    parts = _relative_parts(subfolder)
    name = _checked_filename(filename)
    host = str(host_subdir if host_subdir is not None else _default_host_subdir()).strip().strip("/")
    return os.path.join(root, *host.split("/"), *parts, name)


def production_output_folder(subfolder, output_root, host_subdir=None):
    """The production path of an isolated output subfolder (no filename)."""
    root = _checked_root(output_root)
    parts = _relative_parts(subfolder)
    host = str(host_subdir if host_subdir is not None else _default_host_subdir()).strip().strip("/")
    return os.path.join(root, *host.split("/"), *parts)


def view_subfolder(subfolder, host_subdir=None):
    """The subfolder value the production ``/view`` route needs for an isolated output."""
    relative = str(subfolder or "").strip().replace("\\", "/").strip("/")
    host = str(host_subdir if host_subdir is not None else _default_host_subdir()).strip().strip("/")
    return f"{host}/{relative}" if relative else host


def annotate_history(history_payload, prompt_id, output_root, host_subdir=None):
    """Add production ``fullpath``/``subfolder`` to isolated output items.

    The isolated ``SaveVideo`` node returns only ``filename``/``subfolder``.
    The Builder needs a real path to trim and collect the clip, so the mounted
    production path is derived here for each video output item, keyed by prompt
    ID. Other prompt IDs in the payload are left untouched.
    """
    if not isinstance(history_payload, dict):
        return history_payload
    root = history_payload.get(str(prompt_id))
    if not isinstance(root, dict):
        return history_payload
    outputs = root.get("outputs")
    if not isinstance(outputs, dict):
        return history_payload
    for output in outputs.values():
        if not isinstance(output, dict):
            continue
        for key in ("images", "gifs", "videos", "animated"):
            items = output.get(key)
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                if not str(item.get("filename") or "").endswith(_ALLOWED_OUTPUT_EXTENSIONS):
                    continue
                try:
                    item["fullpath"] = production_output_path(
                        item.get("subfolder", ""), item.get("filename", ""), output_root, host_subdir
                    )
                except SharedHelperError:
                    continue
                item["subfolder"] = view_subfolder(item.get("subfolder", ""), host_subdir)
    return history_payload


# ---------------------------------------------------------------------------
# Safetensors identity (size + header + cached sha256)
# ---------------------------------------------------------------------------

def safetensors_header(path):
    """Return ``(metadata, tensor_count)`` from a safetensors header.

    Metadata values are returned as strings, matching how the H3 MoE builder
    writes them. Raises :class:`SharedHelperError` when the file is not a
    readable safetensors file.
    """
    path = os.path.abspath(str(path or ""))
    with open(path, "rb") as handle:
        raw_length = handle.read(8)
        if len(raw_length) != 8:
            raise SharedHelperError(f"The file {path} is not a safetensors file.")
        header_length = struct.unpack("<Q", raw_length)[0]
        if header_length <= 0 or header_length > 64 * 1024 * 1024:
            raise SharedHelperError(f"The file {path} has an invalid safetensors header.")
        try:
            header = json.loads(handle.read(header_length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SharedHelperError(f"The file header could not be read: {exc}") from exc
    metadata = header.pop("__metadata__", {}) if isinstance(header, dict) else {}
    return {str(key): str(value) for key, value in (metadata or {}).items()}, len(header)


def cached_sha256(path, size=None):
    """sha256 of a large file, cached by path/size/mtime so it is read once.

    A multi-gigabyte expert is not re-hashed on every render; the cache key
    changes if the file is replaced or rewritten.
    """
    path = os.path.abspath(str(path or ""))
    size = os.path.getsize(path) if size is None else int(size)
    cache_path = os.path.join(
        tempfile.gettempdir(), f"vrgdg_h3_moe_sha_{hashlib.sha1(path.encode('utf-8')).hexdigest()[:12]}.json"
    )
    stamp = f"{size}:{int(os.path.getmtime(path))}"
    try:
        with open(cache_path, "r", encoding="utf-8") as handle:
            cached = json.load(handle)
        if cached.get("stamp") == stamp and cached.get("sha256"):
            return str(cached["sha256"])
    except (OSError, ValueError):
        pass
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    try:
        with open(cache_path, "w", encoding="utf-8") as handle:
            json.dump({"stamp": stamp, "sha256": value, "written": time.time()}, handle)
    except OSError:
        pass
    return value
