"""Client for the isolated MiniMax H3 INT8 MoE experiment server.

The experiment container (`docker-compose.h3-experiment.yml`) runs a separate
ComfyUI on port 8190 with the INT8 fast loader and the H3 MoE nodes installed.
The production Builder server (port 8189) does not have those nodes and must not
get them. This module is the only way the production server talks to 8190:
queue, history, queue status, interrupt and image upload.

Safety: the target host is never taken from a request. ``base_url()`` reads one
environment variable and accepts only the two documented addresses, so a caller
cannot point the proxy at an arbitrary host or port.
"""

import json
import os
import urllib.error
import urllib.request
import uuid

# Fixed addresses. The compose service name is used inside the shared docker
# network; loopback is used when the Builder runs outside the container.
DEFAULT_BASE_URL = "http://h3-moe-experiment:8188"
ALLOWED_BASE_URLS = frozenset({
    "http://h3-moe-experiment:8188",
    "http://127.0.0.1:8190",
    "http://localhost:8190",
})

BASE_URL_ENV = "VRGDG_H3_MOE_BASE_URL"
OUTPUT_SUBDIR_ENV = "VRGDG_H3_MOE_OUTPUT_SUBDIR"
EXPERTS_DIR_ENV = "VRGDG_H3_MOE_EXPERTS_DIR"

DEFAULT_OUTPUT_SUBDIR = "h3_int8_moe_experimental"

REQUEST_TIMEOUT_SECONDS = 30
UPLOAD_TIMEOUT_SECONDS = 120
MAX_UPLOAD_BYTES = 64 * 1024 * 1024
UPLOAD_SUBFOLDER = "h3_int8_moe_staging"
UPLOAD_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})

# Source-audio staging for the Audio Drive graphs. VHS_LoadAudio reads a path on
# the isolated server's own filesystem, so the Builder cannot point it at a
# project path. ComfyUI's /upload/image endpoint writes whatever bytes it
# receives into the server's input directory and does not validate the
# extension, so this module validates the file instead: the PCM WAV the Builder
# prepared for the scene, within a size and duration bound, stored under a unique
# name in its own subfolder. The path handed to the graph is always inside that
# subfolder, never a caller-supplied host path.
AUDIO_UPLOAD_SUBFOLDER = "h3_moe_audio_staging"
# The experiment image's ComfyUI working directory (docker-compose.h3-experiment.yml:
# working_dir /workspace/ComfyUI). Fixed here, not taken from a request.
ISOLATED_INPUT_ROOT = "/workspace/ComfyUI/input"
MAX_AUDIO_UPLOAD_BYTES = 24 * 1024 * 1024
MAX_AUDIO_SECONDS = 180.0
AUDIO_EXTENSIONS = frozenset({".wav"})


class H3MoEUnavailable(RuntimeError):
    """The isolated experiment server or one of its nodes is not usable."""


def base_url():
    """The isolated server address, validated against the fixed allowlist."""
    raw = str(os.environ.get(BASE_URL_ENV, DEFAULT_BASE_URL) or "").strip().rstrip("/")
    if raw not in ALLOWED_BASE_URLS:
        raise H3MoEUnavailable(
            f"{BASE_URL_ENV} points at {raw!r}, which is not the isolated H3 INT8 MoE server. "
            f"Allowed values: {', '.join(sorted(ALLOWED_BASE_URLS))}. "
            f"This profile never renders anywhere else."
        )
    return raw


def output_subdir():
    """Production output subfolder the isolated output directory is mounted at."""
    return str(os.environ.get(OUTPUT_SUBDIR_ENV, DEFAULT_OUTPUT_SUBDIR) or "").strip().strip("/") or DEFAULT_OUTPUT_SUBDIR


def experts_dir():
    """Optional read-only host path of the expert directory, when it is mounted."""
    return str(os.environ.get(EXPERTS_DIR_ENV, "") or "").strip().strip('"')


def _checked_path(path):
    text = str(path or "").strip()
    if not text.startswith("/"):
        raise H3MoEUnavailable(f"Refusing a relative proxy path: {text!r}")
    if ".." in text.split("/") or "//" in text:
        raise H3MoEUnavailable(f"Refusing a proxy path with traversal: {text!r}")
    return text


def _decode(response):
    body = response.read()
    if not body:
        return {}
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise H3MoEUnavailable(f"The isolated H3 server returned non-JSON data: {exc}") from exc


def request_json(method, path, body=None, timeout=REQUEST_TIMEOUT_SECONDS, opener=urllib.request.urlopen):
    """Call the isolated server and return ``(status_code, parsed_json)``.

    A connection failure raises :class:`H3MoEUnavailable` with the commands that
    start the experiment server, because every failure here is an environment
    problem the user has to fix before anything can be queued.
    """
    url = base_url() + _checked_path(path)
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with opener(request, timeout=timeout) as response:
            return int(getattr(response, "status", 200)), _decode(response)
    except urllib.error.HTTPError as exc:
        payload = {}
        try:
            payload = json.loads(exc.read().decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            payload = {}
        return int(exc.code), payload
    except urllib.error.URLError as exc:
        raise H3MoEUnavailable(_unreachable_message(exc.reason)) from exc
    except OSError as exc:
        raise H3MoEUnavailable(_unreachable_message(exc)) from exc


def _unreachable_message(reason):
    return (
        f"The isolated H3 INT8 MoE server is not reachable at {base_url()} ({reason}).\n"
        "Start it from the project root with:\n"
        "  docker compose -f docker-compose.h3-experiment.yml up -d\n"
        "Then check it with:\n"
        "  docker compose -f docker-compose.h3-experiment.yml ps\n"
        "  curl -s http://127.0.0.1:8190/system_stats\n"
        "Nothing was queued; the production w6a8 server was not used as a fallback."
    )


def object_info(opener=urllib.request.urlopen):
    """All node definitions on the isolated server (one call, ~6 MB)."""
    status, data = request_json("GET", "/object_info", opener=opener)
    if status != 200 or not isinstance(data, dict) or not data:
        raise H3MoEUnavailable(f"The isolated H3 server did not return its node list (HTTP {status}).")
    return data


def queue_prompt(prompt, client_id="", opener=urllib.request.urlopen):
    """POST a workflow to the isolated server's queue."""
    if not isinstance(prompt, dict) or not prompt:
        raise H3MoEUnavailable("There is no workflow to queue on the isolated H3 server.")
    status, data = request_json(
        "POST",
        "/prompt",
        {"prompt": prompt, "client_id": str(client_id or "")},
        opener=opener,
    )
    if status != 200:
        detail = data.get("error") if isinstance(data, dict) else None
        raise H3MoEUnavailable(
            f"The isolated H3 server refused the workflow (HTTP {status})"
            + (f": {detail}" if detail else ".")
            + _node_error_text(data)
        )
    return data


def _node_error_text(data):
    if not isinstance(data, dict):
        return ""
    node_errors = data.get("node_errors")
    if not isinstance(node_errors, dict) or not node_errors:
        return ""
    lines = []
    for node_id, error in node_errors.items():
        if not isinstance(error, dict):
            lines.append(f"Node {node_id}: {error}")
            continue
        parts = [str(error.get("class_type") or ""), str(error.get("exception_message") or error.get("message") or "")]
        lines.append(f"Node {node_id}: {' | '.join(part for part in parts if part)}".strip())
    return "\n" + "\n".join(lines)


def history(prompt_id, opener=urllib.request.urlopen):
    """One prompt's history entry from the isolated server."""
    text = str(prompt_id or "").strip()
    if not text or "/" in text or ".." in text:
        raise H3MoEUnavailable("A prompt ID is required to read the isolated H3 history.")
    status, data = request_json("GET", f"/history/{urllib.request.quote(text)}", opener=opener)
    if status != 200:
        raise H3MoEUnavailable(f"The isolated H3 history request failed (HTTP {status}).")
    return data


def queue_state(opener=urllib.request.urlopen):
    status, data = request_json("GET", "/queue", opener=opener)
    if status != 200 or not isinstance(data, dict):
        raise H3MoEUnavailable(f"The isolated H3 queue request failed (HTTP {status}).")
    return data


def interrupt(opener=urllib.request.urlopen):
    status, _data = request_json("POST", "/interrupt", {}, opener=opener)
    if status != 200:
        raise H3MoEUnavailable(f"The isolated H3 interrupt failed (HTTP {status}).")
    return True


def upload_image(local_path, *, subfolder=UPLOAD_SUBFOLDER, opener=urllib.request.urlopen):
    """Upload the scene still to the isolated server and return the LoadImage name.

    LoadImage reads from the isolated ComfyUI input directory, so the Builder
    cannot point it at a project path. The file is validated here and posted as
    a normal ComfyUI upload; no host path is ever sent to the isolated server.
    """
    path = os.path.abspath(str(local_path or "").strip().strip('"'))
    if not path or not os.path.isfile(path):
        raise H3MoEUnavailable(f"The scene image for the INT8 MoE profile was not found: {path or '(empty)'}")
    extension = os.path.splitext(path)[1].lower()
    if extension not in UPLOAD_EXTENSIONS:
        raise H3MoEUnavailable(
            f"The INT8 MoE profile needs a PNG, JPEG or WebP scene image; got {os.path.basename(path)}."
        )
    size = os.path.getsize(path)
    if size <= 0 or size > MAX_UPLOAD_BYTES:
        raise H3MoEUnavailable(
            f"The scene image is {size} bytes; the INT8 MoE upload limit is {MAX_UPLOAD_BYTES} bytes."
        )

    boundary = f"----vrgdg{h3_moe_token()}"
    filename = f"h3_moe_{h3_moe_token()}{extension}"
    with open(path, "rb") as handle:
        payload = handle.read()
    chunks = []
    for name, value in (("type", "input"), ("subfolder", subfolder), ("overwrite", "true")):
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode("utf-8")
        )
    chunks.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{filename}\"\r\n"
        f"Content-Type: application/octet-stream\r\n\r\n".encode("utf-8")
    )
    chunks.append(payload)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(chunks)

    url = base_url() + "/upload/image"
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "Accept": "application/json"},
        method="POST",
    )
    try:
        with opener(request, timeout=UPLOAD_TIMEOUT_SECONDS) as response:
            data = _decode(response)
    except urllib.error.HTTPError as exc:
        raise H3MoEUnavailable(f"The isolated H3 image upload failed (HTTP {exc.code}).") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise H3MoEUnavailable(_unreachable_message(exc)) from exc

    name = str((data or {}).get("name") or "").strip()
    if not name:
        raise H3MoEUnavailable("The isolated H3 server accepted the upload but returned no image name.")
    returned_subfolder = str((data or {}).get("subfolder") or "").strip().strip("/")
    return f"{returned_subfolder}/{name}" if returned_subfolder else name


def h3_moe_token():
    """A short random token for upload names and boundaries."""
    return uuid.uuid4().hex[:12]


# ---------------------------------------------------------------------------
# Source-audio staging for the Audio Drive graphs.
# ---------------------------------------------------------------------------

def _plain_name(value, label):
    name = str(value or "").strip().replace("\\", "/")
    if not name or name.startswith("/") or name in {".", ".."} or "/" in name:
        raise H3MoEUnavailable(f"The isolated H3 server returned an unusable {label} name: {value!r}.")
    return name


def _plain_subfolder(value):
    text = str(value or "").strip().replace("\\", "/").strip("/")
    if not text:
        raise H3MoEUnavailable("The isolated H3 audio staging subfolder is empty.")
    parts = [part for part in text.split("/") if part]
    if any(part in {".", ".."} for part in parts):
        raise H3MoEUnavailable(f"Refusing an audio staging subfolder with traversal: {value!r}")
    return "/".join(parts)


def isolated_input_path(subfolder, name):
    """The isolated server path VHS_LoadAudio must read for a staged input file."""
    return f"{ISOLATED_INPUT_ROOT}/{_plain_subfolder(subfolder)}/{_plain_name(name, 'file')}"


def _wav_info(path, size):
    """Validate a RIFF/WAVE file and return its format and duration.

    Only the layout the Builder writes is accepted (``ffmpeg -ac 2 -ar 44100
    -c:a pcm_s16le``); a truncated header, a non-WAV payload renamed to ``.wav``,
    a multi-channel/surround file or an absurd duration is refused instead of
    being handed to the isolated server.
    """
    with open(path, "rb") as handle:
        header = handle.read(12)
        if len(header) != 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            raise H3MoEUnavailable(
                f"The staged source audio {os.path.basename(path)} is not a RIFF/WAVE file."
            )
        fmt = None
        data_bytes = None
        while True:
            chunk = handle.read(8)
            if len(chunk) < 8:
                break
            chunk_id = chunk[:4]
            length = int.from_bytes(chunk[4:8], "little")
            if chunk_id == b"fmt ":
                if length < 16:
                    raise H3MoEUnavailable("The staged source audio has a truncated WAV format chunk.")
                body = handle.read(length)
                if len(body) < 16:
                    raise H3MoEUnavailable("The staged source audio has a truncated WAV format chunk.")
                fmt = {
                    "audio_format": int.from_bytes(body[0:2], "little"),
                    "channels": int.from_bytes(body[2:4], "little"),
                    "sample_rate": int.from_bytes(body[4:8], "little"),
                    "bits": int.from_bytes(body[14:16], "little"),
                }
                if length % 2:
                    handle.seek(1, os.SEEK_CUR)
            elif chunk_id == b"data":
                data_bytes = length
                break
            else:
                handle.seek(length + (length % 2), os.SEEK_CUR)

    if fmt is None or data_bytes is None:
        raise H3MoEUnavailable("The staged source audio has no WAV format or data chunk.")
    if fmt["audio_format"] not in {1, 3}:
        raise H3MoEUnavailable(
            "The staged source audio is not uncompressed PCM/float WAV "
            f"(format tag {fmt['audio_format']}); prepare it as PCM WAV."
        )
    if not 1 <= fmt["channels"] <= 2:
        raise H3MoEUnavailable(
            f"The staged source audio has {fmt['channels']} channels; only mono or stereo WAV is accepted."
        )
    if not 8000 <= fmt["sample_rate"] <= 192000:
        raise H3MoEUnavailable(
            f"The staged source audio sample rate {fmt['sample_rate']} Hz is outside 8000-192000 Hz."
        )
    if fmt["bits"] not in {8, 16, 24, 32}:
        raise H3MoEUnavailable(f"The staged source audio bit depth {fmt['bits']} is not supported.")
    if data_bytes <= 0:
        raise H3MoEUnavailable("The staged source audio has an empty WAV data chunk.")
    if data_bytes > size:
        raise H3MoEUnavailable(
            "The staged source audio is truncated: its WAV data chunk is larger than the file."
        )
    frame_bytes = max(1, fmt["channels"] * fmt["bits"] // 8)
    seconds = data_bytes / float(frame_bytes * fmt["sample_rate"])
    if seconds <= 0:
        raise H3MoEUnavailable("The staged source audio has no usable samples.")
    if seconds > MAX_AUDIO_SECONDS:
        raise H3MoEUnavailable(
            f"The staged source audio is {seconds:.1f}s; the Audio Drive staging limit is "
            f"{MAX_AUDIO_SECONDS:.0f}s. The Builder trims the scene context before staging, so this "
            "file is not a scene excerpt."
        )
    return {**fmt, "seconds": seconds, "data_bytes": data_bytes}


def upload_audio(local_path, *, subfolder=AUDIO_UPLOAD_SUBFOLDER, opener=urllib.request.urlopen):
    """Stage the prepared scene audio on the isolated server and return its path.

    ``VHS_LoadAudio`` reads from the isolated ComfyUI filesystem. The Builder
    therefore cannot pass a project path: the trimmed PCM WAV is validated here
    and posted to the isolated server's input directory under a unique name, and
    the absolute path inside that directory is what the graph receives.
    """
    path = os.path.abspath(str(local_path or "").strip().strip('"'))
    if not path or not os.path.isfile(path):
        raise H3MoEUnavailable(f"The prepared scene audio for the INT8 MoE profile was not found: {path or '(empty)'}")
    extension = os.path.splitext(path)[1].lower()
    if extension not in AUDIO_EXTENSIONS:
        raise H3MoEUnavailable(
            f"The Audio Drive graph stages uncompressed WAV only; got {os.path.basename(path)}. "
            "Prepare the scene audio with the MiniMax H3 audio trimming step first."
        )
    size = os.path.getsize(path)
    if size <= 0 or size > MAX_AUDIO_UPLOAD_BYTES:
        raise H3MoEUnavailable(
            f"The prepared scene audio is {size} bytes; the Audio Drive staging limit is "
            f"{MAX_AUDIO_UPLOAD_BYTES} bytes."
        )
    info = _wav_info(path, size)
    target_subfolder = _plain_subfolder(subfolder)

    boundary = f"----vrgdg{h3_moe_token()}"
    filename = f"h3_moe_audio_{h3_moe_token()}{extension}"
    with open(path, "rb") as handle:
        payload = handle.read()
    chunks = []
    for name, value in (("type", "input"), ("subfolder", target_subfolder), ("overwrite", "true")):
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode("utf-8")
        )
    chunks.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{filename}\"\r\n"
        f"Content-Type: audio/wav\r\n\r\n".encode("utf-8")
    )
    chunks.append(payload)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(chunks)

    request = urllib.request.Request(
        base_url() + "/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "Accept": "application/json"},
        method="POST",
    )
    try:
        with opener(request, timeout=UPLOAD_TIMEOUT_SECONDS) as response:
            status = int(getattr(response, "status", 200))
            data = _decode(response)
    except urllib.error.HTTPError as exc:
        raise H3MoEUnavailable(
            f"The isolated H3 source-audio upload failed (HTTP {exc.code}). "
            "Confirm the experiment server is the expected build and its input directory is writable."
        ) from exc
    except (urllib.error.URLError, OSError) as exc:
        raise H3MoEUnavailable(_unreachable_message(exc)) from exc
    if status != 200:
        raise H3MoEUnavailable(f"The isolated H3 source-audio upload failed (HTTP {status}).")

    name = _plain_name((data or {}).get("name"), "staged audio file")
    returned_subfolder = str((data or {}).get("subfolder") or "").strip().replace("\\", "/").strip("/")
    if returned_subfolder != target_subfolder:
        raise H3MoEUnavailable(
            f"The isolated H3 server stored the staged audio in {returned_subfolder!r}, not "
            f"{target_subfolder!r}; refusing to point the graph at an unexpected file."
        )
    staged = isolated_input_path(returned_subfolder, name)
    return staged
