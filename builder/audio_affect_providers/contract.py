"""Provider-neutral artifact, configuration, decode and windowing contract.

This module is the single source of truth for how a model-based Audio Affect provider is pinned and
validated. It is deliberately dependency-light: importing it must never import Torch, ComfyUI, a model
runtime or the network, and it must never download anything.

A provider is usable only when an explicit manifest exists and:

* the pinned code revision is recorded;
* every required artifact and the label taxonomy exist and match their SHA-256 values;
* the whole code/weights/config/taxonomy license chain is audited;
* the declared input sample rate and window/hop match the adapter;
* the isolated runtime interpreter and runner module are present.

When any of those fail the adapter returns an actionable ``PROVIDER_UNAVAILABLE``,
``ARTIFACT_INVALID`` or ``LICENSE_INVALID`` error. There is no silent fallback to another provider and
no arbitrary runtime download.

The module also builds the deterministic FFmpeg decode command and the fixed window plan shared by the
adapters. Both are pure functions so they can be tested without a model, a network or a subprocess.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

MANIFEST_SCHEMA_VERSION = 1
CONTRACT_VERSION = "provider-contract-1"
DIMENSIONAL_LABEL_SCOPE = "static-model-estimate"

PROVIDER_UNAVAILABLE = "PROVIDER_UNAVAILABLE"
ARTIFACT_INVALID = "ARTIFACT_INVALID"
LICENSE_INVALID = "LICENSE_INVALID"
PROVIDER_OUTPUT_INVALID = "PROVIDER_OUTPUT_INVALID"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CODE_REVISION_RE = re.compile(r"^[0-9a-f]{7,64}$")
_MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")
_ALLOWED_ROLES = ("code", "weights", "config")
_ALLOWED_LICENSE_KINDS = ("code", "weights", "config", "taxonomy")
_FORBIDDEN_SPDX = {"", "unknown", "noassertion", "none", "n/a", "proprietary-unknown"}
_MAX_SAMPLE_RATE = 384_000
_AVAILABILITY_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
_RUNTIME_PROBE_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}


class ProviderContractError(RuntimeError):
    """A stable, user-facing provider error with a machine-readable code.

    ``code`` is one of ``PROVIDER_UNAVAILABLE``, ``ARTIFACT_INVALID``, ``LICENSE_INVALID`` or
    ``PROVIDER_OUTPUT_INVALID``. ``details`` carries structured context for the route error body.
    """

    def __init__(self, code: str, message: str, **details: Any) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.details = details


# ----------------------------------------------------------------------------------------------------------------------
# Canonical hashing helpers
# ----------------------------------------------------------------------------------------------------------------------

def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_bundle_sha256(sources: Sequence[Tuple[str, str]]) -> str:
    """Hash the executing adapter/runner sources into the provider identity.

    Upstream wheels and checkpoints are pinned by the manifest, but Builder-side window/head wiring can
    change independently. Including these files prevents a source edit from reusing an old analysis id.
    """
    items: List[Tuple[str, str]] = []
    labels = set()
    for label, path in sources:
        name = str(label or "").strip()
        _require(bool(name), ARTIFACT_INVALID, "An integration source has no label.")
        _require(name not in labels, ARTIFACT_INVALID, f"Duplicate integration source label {name!r}.")
        labels.add(name)
        try:
            digest = sha256_file(str(path))
        except OSError as exc:
            raise ProviderContractError(
                ARTIFACT_INVALID,
                f"Integration source {name!r} is missing or unreadable at {path!r}: {exc}",
            ) from exc
        items.append((name, digest))
    _require(bool(items), ARTIFACT_INVALID, "No integration sources were supplied for provider identity.")
    return sha256_text(canonical_json(items))


def with_source_identity(descriptor: Dict[str, Any], sources: Sequence[Tuple[str, str]]) -> Dict[str, Any]:
    result = dict(descriptor)
    result["integration_sha256"] = source_bundle_sha256(sources)
    return result


def manifest_sha256(manifest: Dict[str, Any]) -> str:
    """SHA-256 over the canonical manifest without its own hash field."""
    body = dict(manifest or {})
    body.pop("manifest_sha256", None)
    return sha256_text(canonical_json(body))


def seal_manifest(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of ``manifest`` with a correct ``manifest_sha256``. Never mutates the input."""
    sealed = copy.deepcopy(dict(manifest or {}))
    sealed.pop("manifest_sha256", None)
    sealed["manifest_sha256"] = manifest_sha256(sealed)
    return sealed


def clear_availability_cache() -> None:
    """Clear memoized availability/probe results. Tests and long-lived servers may call this."""
    _AVAILABILITY_CACHE.clear()
    _RUNTIME_PROBE_CACHE.clear()


# ----------------------------------------------------------------------------------------------------------------------
# Path and primitive validation
# ----------------------------------------------------------------------------------------------------------------------

def _require(condition: bool, code: str, message: str, **details: Any) -> None:
    if not condition:
        raise ProviderContractError(code, message, **details)


def _positive_int(value: Any, label: str, *, maximum: Optional[int] = None) -> int:
    if isinstance(value, bool):
        raise ProviderContractError(ARTIFACT_INVALID, f"{label} must be a positive integer, not a boolean.")
    if isinstance(value, float) and not value.is_integer():
        raise ProviderContractError(ARTIFACT_INVALID, f"{label} must be a whole number.")
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ProviderContractError(ARTIFACT_INVALID, f"{label} must be a positive integer.")
    if number <= 0 or (maximum is not None and number > maximum):
        raise ProviderContractError(ARTIFACT_INVALID, f"{label} must be between 1 and {maximum or 'infinity'}.")
    return number


def _relative_path(value: Any, label: str) -> str:
    """Validate a manifest-relative path and reject absolute paths, URLs and parent escapes."""
    text = str(value or "").strip()
    _require(bool(text), ARTIFACT_INVALID, f"{label} is missing from the manifest.")
    _require("\x00" not in text, ARTIFACT_INVALID, f"{label} contains a NUL byte.")
    _require("://" not in text and not text.startswith(("http:", "https:")), ARTIFACT_INVALID,
             f"{label} must be a local relative path, not a URL ({text!r}). Runtime downloads are forbidden.")
    _require(not os.path.isabs(text), ARTIFACT_INVALID, f"{label} must be relative to its configured root, not absolute ({text!r}).")
    normalized = os.path.normpath(text)
    _require(normalized != ".." and not normalized.startswith(".." + os.sep), ARTIFACT_INVALID,
             f"{label} escapes its configured root ({text!r}).")
    return normalized


def _safe_join(root: str, relative: str, label: str) -> str:
    root_real = os.path.realpath(str(root))
    candidate = os.path.realpath(os.path.join(root_real, _relative_path(relative, label)))
    try:
        common = os.path.commonpath([root_real, candidate])
    except ValueError:
        common = ""
    _require(common == root_real, ARTIFACT_INVALID, f"{label} escapes its configured root ({relative!r}).")
    return candidate


def _safe_source_path(source_path: Any) -> str:
    text = str(source_path or "")
    _require(bool(text), PROVIDER_UNAVAILABLE, "No source audio path was supplied to the provider.")
    _require("\x00" not in text, PROVIDER_UNAVAILABLE, "The source audio path contains a NUL byte.")
    _require(not text.startswith("-"), PROVIDER_UNAVAILABLE,
             "The source audio path starts with '-', which FFmpeg could misread as an option.")
    return text


# ----------------------------------------------------------------------------------------------------------------------
# Manifest loading and validation
# ----------------------------------------------------------------------------------------------------------------------

def load_manifest(path: str) -> Dict[str, Any]:
    """Load a manifest JSON object. A missing manifest is an actionable unavailable error."""
    if not path or not os.path.isfile(path):
        raise ProviderContractError(
            PROVIDER_UNAVAILABLE,
            f"No pinned provider manifest was found at {path!r}. Set the provider manifest environment "
            "variable to the manifest created by the isolated environment setup.",
            manifest_path=str(path or ""),
        )
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        raise ProviderContractError(
            ARTIFACT_INVALID,
            f"The provider manifest at {path!r} is not readable JSON ({exc}).",
            manifest_path=str(path),
        ) from exc
    _require(isinstance(data, dict), ARTIFACT_INVALID, "The provider manifest must be a JSON object.")
    return data


def _validate_license_audit(manifest: Dict[str, Any], artifact_ids: Sequence[str]) -> Dict[str, Any]:
    audit = manifest.get("license_audit")
    _require(isinstance(audit, dict), LICENSE_INVALID,
             "The manifest has no license_audit block; the whole code/weights/config/taxonomy chain must be audited.")
    _require(audit.get("audited") is True, LICENSE_INVALID, "The license audit is not marked audited=true.")
    _require(audit.get("whole_chain") is True, LICENSE_INVALID,
             "The license audit must set whole_chain=true to cover every dependency, weights and taxonomy.")
    _require(bool(str(audit.get("auditor") or "").strip()), LICENSE_INVALID, "The license audit has no auditor.")
    _require(bool(str(audit.get("date") or "").strip()), LICENSE_INVALID, "The license audit has no date.")
    entries = audit.get("entries")
    _require(isinstance(entries, list) and bool(entries), LICENSE_INVALID, "The license audit has no entries.")

    normalized: List[Dict[str, Any]] = []
    seen: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        _require(isinstance(entry, dict), LICENSE_INVALID, "Every license entry must be a JSON object.")
        component_id = str(entry.get("component_id") or "").strip()
        kind = str(entry.get("kind") or "").strip().lower()
        spdx = str(entry.get("spdx") or "").strip()
        source = str(entry.get("source") or "").strip()
        _require(bool(component_id), LICENSE_INVALID, "A license entry has no component_id.")
        _require(kind in _ALLOWED_LICENSE_KINDS, LICENSE_INVALID,
                 f"License entry {component_id!r} has unsupported kind {kind!r}; use {', '.join(_ALLOWED_LICENSE_KINDS)}.")
        _require(spdx.lower() not in _FORBIDDEN_SPDX, LICENSE_INVALID,
                 f"License entry {component_id!r} has no usable SPDX identifier ({spdx!r}).")
        _require(bool(source), LICENSE_INVALID, f"License entry {component_id!r} has no source.")
        _require(isinstance(entry.get("commercial_use"), bool), LICENSE_INVALID,
                 f"License entry {component_id!r} must set commercial_use=true/false.")
        _require(isinstance(entry.get("redistribution"), bool), LICENSE_INVALID,
                 f"License entry {component_id!r} must set redistribution=true/false.")
        _require(component_id not in seen, LICENSE_INVALID, f"Duplicate license entry for {component_id!r}.")
        item = {
            "component_id": component_id,
            "component": str(entry.get("component") or component_id),
            "kind": kind,
            "spdx": spdx,
            "source": source,
            "commercial_use": bool(entry["commercial_use"]),
            "redistribution": bool(entry["redistribution"]),
        }
        seen[component_id] = item
        normalized.append(item)

    for artifact_id in artifact_ids:
        _require(artifact_id in seen, LICENSE_INVALID,
                 f"Artifact {artifact_id!r} has no license entry; the whole weight chain must be audited.")
    _require("taxonomy" in seen, LICENSE_INVALID, "The label taxonomy has no license entry.")
    _require(any(item["kind"] == "weights" for item in normalized), LICENSE_INVALID,
             "The license audit lists no weights component; the weight chain is not audited.")
    _require(any(item["kind"] == "code" for item in normalized), LICENSE_INVALID,
             "The license audit lists no provider code component.")

    all_commercial = all(item["commercial_use"] for item in normalized)
    all_redistributable = all(item["redistribution"] for item in normalized)
    declared_commercial = audit.get("commercial_use")
    declared_redistribution = audit.get("redistribution")
    _require(isinstance(declared_commercial, bool), LICENSE_INVALID, "license_audit.commercial_use must be true/false.")
    _require(isinstance(declared_redistribution, bool), LICENSE_INVALID, "license_audit.redistribution must be true/false.")
    _require(declared_commercial == all_commercial, LICENSE_INVALID,
             "license_audit.commercial_use contradicts the per-component licenses.")
    _require(declared_redistribution == all_redistributable, LICENSE_INVALID,
             "license_audit.redistribution contradicts the per-component licenses.")
    return {
        "auditor": str(audit.get("auditor")),
        "date": str(audit.get("date")),
        "commercial_use": declared_commercial,
        "redistribution": declared_redistribution,
        "entries": normalized,
    }


def validate_manifest(
    manifest: Dict[str, Any],
    *,
    manifest_path: str,
    artifacts_root: str,
    provider_id: str,
    provider_version: str,
    expected_sample_rate: int,
    expected_window_us: Optional[int] = None,
    expected_hop_us: Optional[int] = None,
    expected_min_support_us: Optional[int] = None,
    allow_empty_labels: bool = False,
    verify_hashes: bool = True,
) -> Dict[str, Any]:
    """Validate a manifest and every artifact/taxonomy hash.

    Raises :class:`ProviderContractError` with ``ARTIFACT_INVALID`` or ``LICENSE_INVALID``. Returns a
    normalized validation result used by descriptors and the subprocess entrypoint. No network access
    and no model import happen here.
    """
    _require(isinstance(manifest, dict), ARTIFACT_INVALID, "The provider manifest must be a JSON object.")
    try:
        schema_version = int(manifest.get("schema_version") or 0)
    except (TypeError, ValueError):
        raise ProviderContractError(ARTIFACT_INVALID, "manifest.schema_version must be an integer.")
    _require(schema_version == MANIFEST_SCHEMA_VERSION, ARTIFACT_INVALID,
             f"Unsupported manifest schema_version {schema_version}; expected {MANIFEST_SCHEMA_VERSION}.")

    provider = manifest.get("provider")
    _require(isinstance(provider, dict), ARTIFACT_INVALID, "The manifest has no provider block.")
    _require(str(provider.get("id") or "") == provider_id, ARTIFACT_INVALID,
             f"The manifest is for provider {provider.get('id')!r}, not {provider_id!r}.")
    _require(str(provider.get("version") or "") == provider_version, ARTIFACT_INVALID,
             f"The manifest provider version {provider.get('version')!r} does not match the adapter version "
             f"{provider_version!r}.")
    code_revision = str(provider.get("code_revision") or "").strip()
    _require(bool(_CODE_REVISION_RE.match(code_revision)), ARTIFACT_INVALID,
             "provider.code_revision must be the pinned commit hash (7-64 lowercase hex characters).")
    _require(bool(str(provider.get("code_source") or "").strip()), ARTIFACT_INVALID,
             "provider.code_source must record where the pinned code came from.")

    execution = manifest.get("execution")
    _require(isinstance(execution, dict), ARTIFACT_INVALID, "The manifest has no execution block.")
    device = str(execution.get("device") or "").strip().lower()
    _require(device in ("cpu", "cuda", "rocm", "mps"), ARTIFACT_INVALID,
             f"Unsupported execution device {device!r}.")
    python_path = str(execution.get("python") or "").strip()
    _require(bool(python_path), ARTIFACT_INVALID,
             "execution.python must record the pinned interpreter path; the Builder's own environment is never used.")
    _require("\x00" not in python_path, ARTIFACT_INVALID, "execution.python contains a NUL byte.")
    same_binary = os.path.realpath(python_path) == os.path.realpath(sys.executable)
    absolute_python = os.path.abspath(python_path)
    venv_config = os.path.join(os.path.dirname(os.path.dirname(absolute_python)), "pyvenv.cfg")
    # A venv's bin/python commonly symlinks to the same binary as the parent interpreter. The distinct
    # executable path plus its pyvenv.cfg identifies the isolated/overlay environment; a bare path to
    # the Builder interpreter itself is still rejected. Dependencies are never installed by validation.
    is_separate_venv = absolute_python != os.path.abspath(sys.executable) and os.path.isfile(venv_config)
    _require(
        not same_binary or is_separate_venv,
        ARTIFACT_INVALID,
        "execution.python must be a separate pinned environment, not the Builder/ComfyUI interpreter. "
        "Never install model dependencies into the ComfyUI Torch/ROCm environment.",
    )
    runner_module = str(execution.get("runner_module") or "").strip()
    _require(bool(_MODULE_RE.match(runner_module)), ARTIFACT_INVALID,
             "execution.runner_module must be a dotted Python module name.")
    timeout_seconds = _positive_int(execution.get("timeout_seconds", 600), "execution.timeout_seconds", maximum=86_400)

    audio = manifest.get("audio")
    _require(isinstance(audio, dict), ARTIFACT_INVALID, "The manifest has no audio block.")
    sample_rate = _positive_int(audio.get("input_sample_rate"), "audio.input_sample_rate", maximum=_MAX_SAMPLE_RATE)
    _require(sample_rate == expected_sample_rate, ARTIFACT_INVALID,
             f"audio.input_sample_rate is {sample_rate}, but the adapter requires {expected_sample_rate}. "
             "Do not resample to a guessed rate; fix the manifest or the adapter.")
    channels = _positive_int(audio.get("channels", 1), "audio.channels", maximum=8)
    _require(channels == 1, ARTIFACT_INVALID, "audio.channels must be 1; the adapter decodes to mono.")
    window_us = _positive_int(audio.get("window_us"), "audio.window_us")
    hop_us = _positive_int(audio.get("hop_us"), "audio.hop_us")
    min_support_us = _positive_int(audio.get("min_support_us", hop_us), "audio.min_support_us")
    if expected_window_us is not None:
        _require(window_us == int(expected_window_us), ARTIFACT_INVALID,
                 f"audio.window_us is {window_us}, but the adapter pins {int(expected_window_us)}.")
    if expected_hop_us is not None:
        _require(hop_us == int(expected_hop_us), ARTIFACT_INVALID,
                 f"audio.hop_us is {hop_us}, but the adapter pins {int(expected_hop_us)}.")
    if expected_min_support_us is not None:
        _require(min_support_us == int(expected_min_support_us), ARTIFACT_INVALID,
                 f"audio.min_support_us is {min_support_us}, but the adapter pins {int(expected_min_support_us)}.")
    _require(hop_us <= window_us, ARTIFACT_INVALID, "audio.hop_us must not exceed audio.window_us.")
    _require(min_support_us <= window_us, ARTIFACT_INVALID, "audio.min_support_us must not exceed audio.window_us.")

    artifacts = manifest.get("artifacts")
    _require(isinstance(artifacts, list) and bool(artifacts), ARTIFACT_INVALID,
             "The manifest lists no required artifacts.")
    normalized_artifacts: List[Dict[str, Any]] = []
    artifact_ids: List[str] = []
    for entry in artifacts:
        _require(isinstance(entry, dict), ARTIFACT_INVALID, "Every artifact entry must be a JSON object.")
        artifact_id = str(entry.get("id") or "").strip()
        _require(bool(artifact_id), ARTIFACT_INVALID, "An artifact entry has no id.")
        _require(artifact_id not in artifact_ids, ARTIFACT_INVALID, f"Duplicate artifact id {artifact_id!r}.")
        role = str(entry.get("role") or "").strip().lower()
        _require(role in _ALLOWED_ROLES, ARTIFACT_INVALID,
                 f"Artifact {artifact_id!r} has unsupported role {role!r}; use {', '.join(_ALLOWED_ROLES)}.")
        expected_hash = str(entry.get("sha256") or "").strip().lower()
        _require(bool(_SHA256_RE.match(expected_hash)), ARTIFACT_INVALID,
                 f"Artifact {artifact_id!r} has no pinned SHA-256.")
        path = _safe_join(artifacts_root, str(entry.get("path") or ""), f"artifact {artifact_id!r} path")
        _require(entry.get("required", True) is True, ARTIFACT_INVALID,
                 f"Artifact {artifact_id!r} must be marked required=true; optional weights are not allowed.")
        if verify_hashes:
            _require(os.path.isfile(path), ARTIFACT_INVALID,
                     f"Required artifact {artifact_id!r} is missing at {path!r}. Run the pinned environment "
                     "setup; the Builder never downloads model weights at runtime.")
            actual_hash = sha256_file(path)
            _require(actual_hash == expected_hash, ARTIFACT_INVALID,
                     f"Artifact {artifact_id!r} hash mismatch at {path!r}: expected {expected_hash}, got {actual_hash}.")
        artifact_ids.append(artifact_id)
        normalized_artifacts.append(
            {
                "id": artifact_id,
                "role": role,
                "path": path,
                "sha256": expected_hash,
                "size_bytes": int(entry.get("size_bytes") or 0),
            }
        )
    _require(any(item["role"] == "weights" for item in normalized_artifacts), ARTIFACT_INVALID,
             "The manifest lists no weights artifact.")

    taxonomy = manifest.get("taxonomy")
    _require(isinstance(taxonomy, dict), ARTIFACT_INVALID, "The manifest has no taxonomy block.")
    taxonomy_hash = str(taxonomy.get("sha256") or "").strip().lower()
    _require(bool(_SHA256_RE.match(taxonomy_hash)), ARTIFACT_INVALID, "taxonomy.sha256 is missing or malformed.")
    taxonomy_path = _safe_join(os.path.dirname(os.path.abspath(manifest_path)), str(taxonomy.get("path") or ""),
                               "taxonomy.path")
    taxonomy_data: Dict[str, Any] = {}
    if verify_hashes:
        _require(os.path.isfile(taxonomy_path), ARTIFACT_INVALID,
                 f"The pinned label taxonomy is missing at {taxonomy_path!r}.")
        actual_taxonomy_hash = sha256_file(taxonomy_path)
        _require(actual_taxonomy_hash == taxonomy_hash, ARTIFACT_INVALID,
                 f"Label taxonomy hash mismatch at {taxonomy_path!r}: expected {taxonomy_hash}, "
                 f"got {actual_taxonomy_hash}.")
        try:
            with open(taxonomy_path, "r", encoding="utf-8") as handle:
                taxonomy_data = json.load(handle)
        except (OSError, ValueError) as exc:
            raise ProviderContractError(ARTIFACT_INVALID,
                                        f"The label taxonomy at {taxonomy_path!r} is not readable JSON ({exc}).") from exc
    else:
        taxonomy_data = {"provider_id": provider_id, "provider_version": provider_version, "labels": []}

    _require(isinstance(taxonomy_data, dict), ARTIFACT_INVALID, "The label taxonomy must be a JSON object.")
    _require(str(taxonomy_data.get("provider_id") or "") == provider_id, ARTIFACT_INVALID,
             f"The label taxonomy belongs to provider {taxonomy_data.get('provider_id')!r}.")
    _require(str(taxonomy_data.get("provider_version") or "") == provider_version, ARTIFACT_INVALID,
             "The label taxonomy provider_version does not match the manifest.")
    _require(str(taxonomy_data.get("dimensional_scope") or "") == DIMENSIONAL_LABEL_SCOPE, ARTIFACT_INVALID,
             f"taxonomy.dimensional_scope must be {DIMENSIONAL_LABEL_SCOPE!r}; a window estimate is not "
             "dynamic ground truth.")
    labels = taxonomy_data.get("labels")
    _require(isinstance(labels, list), ARTIFACT_INVALID, "The label taxonomy must contain a labels list.")
    if not allow_empty_labels:
        _require(bool(labels), ARTIFACT_INVALID,
                 "The label taxonomy has no labels. Populate it from the pinned model card before use.")
    normalized_labels: List[str] = []
    for label in labels:
        _require(isinstance(label, str) and bool(label.strip()), ARTIFACT_INVALID,
                 "Every taxonomy label must be a non-empty string.")
        value = label.strip()
        _require(value not in normalized_labels, ARTIFACT_INVALID, f"Duplicate taxonomy label {value!r}.")
        normalized_labels.append(value)

    license_audit = _validate_license_audit(manifest, artifact_ids)

    declared_manifest_hash = str(manifest.get("manifest_sha256") or "").strip().lower()
    actual_manifest_hash = manifest_sha256(manifest)
    _require(bool(_SHA256_RE.match(declared_manifest_hash)), ARTIFACT_INVALID,
             "manifest.manifest_sha256 is missing; seal the manifest before use.")
    _require(declared_manifest_hash == actual_manifest_hash, ARTIFACT_INVALID,
             "manifest.manifest_sha256 does not match the manifest content; reseal it after any edit.")

    return {
        "contract_version": CONTRACT_VERSION,
        "manifest_path": os.path.abspath(manifest_path),
        "manifest_sha256": actual_manifest_hash,
        "artifacts_root": os.path.realpath(str(artifacts_root)),
        "provider": {
            "id": provider_id,
            "version": provider_version,
            "code_revision": code_revision,
            "code_source": str(provider.get("code_source")),
        },
        "execution": {
            "device": device,
            "python": python_path,
            "runner_module": runner_module,
            "timeout_seconds": timeout_seconds,
        },
        "audio": {
            "input_sample_rate": sample_rate,
            "channels": channels,
            "window_us": window_us,
            "hop_us": hop_us,
            "min_support_us": min_support_us,
        },
        "artifacts": normalized_artifacts,
        "taxonomy": {
            "path": taxonomy_path,
            "sha256": taxonomy_hash,
            "labels": normalized_labels,
            "dimensional_scope": DIMENSIONAL_LABEL_SCOPE,
            "raw": taxonomy_data,
        },
        "license_audit": license_audit,
    }


# ----------------------------------------------------------------------------------------------------------------------
# Runtime probing and availability
# ----------------------------------------------------------------------------------------------------------------------

def probe_runtime(execution: Dict[str, Any], *, cache: bool = True) -> Dict[str, Any]:
    """Check that the pinned interpreter can import the isolated runner module.

    This deliberately does not import Torch or the model. It only answers "is the pinned environment
    present". Results are memoized by interpreter path/mtime and module name.
    """
    python_path = str((execution or {}).get("python") or "")
    runner_module = str((execution or {}).get("runner_module") or "")
    if not python_path or not runner_module:
        return {"ready": False, "reason": "The manifest does not record a pinned interpreter and runner module."}
    try:
        stat = os.stat(python_path)
        key = (os.path.realpath(python_path), stat.st_mtime_ns, stat.st_size, runner_module)
    except OSError:
        return {
            "ready": False,
            "reason": f"The pinned provider interpreter {python_path!r} is missing. Run the isolated "
                      "environment setup; the Builder's ComfyUI/Torch environment is never used.",
        }
    if not os.access(python_path, os.X_OK):
        return {"ready": False, "reason": f"The pinned provider interpreter {python_path!r} is not executable."}
    if cache and key in _RUNTIME_PROBE_CACHE:
        return dict(_RUNTIME_PROBE_CACHE[key])
    probe_code = (
        "import importlib.util, sys\n"
        "sys.exit(0 if importlib.util.find_spec(sys.argv[1]) is not None else 3)\n"
    )
    try:
        result = subprocess.run(
            [python_path, "-c", probe_code, runner_module],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            check=False,
            shell=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        outcome = {"ready": False, "reason": f"The pinned provider interpreter could not be probed ({exc})."}
    else:
        if result.returncode == 0:
            outcome = {"ready": True, "reason": ""}
        else:
            stderr = (result.stderr or b"").decode("utf-8", "replace").strip().splitlines()
            detail = stderr[-1] if stderr else f"exit {result.returncode}"
            outcome = {
                "ready": False,
                "reason": f"The pinned runner module {runner_module!r} is not importable in "
                          f"{python_path!r} ({detail}). Install the pinned provider environment.",
            }
    if cache:
        _RUNTIME_PROBE_CACHE[key] = dict(outcome)
    return outcome


def availability(
    *,
    provider_id: str,
    default_manifest_path: str,
    manifest_env: str,
    default_artifacts_root: str,
    artifacts_root_env: str,
    expected_sample_rate: int,
    provider_version: str,
    expected_window_us: Optional[int] = None,
    expected_hop_us: Optional[int] = None,
    expected_min_support_us: Optional[int] = None,
    allow_empty_labels: bool = False,
    execution_enabled: bool = False,
) -> Dict[str, Any]:
    """Return a never-raising availability record for a model provider.

    ``available`` is true only when the manifest/artifacts/licenses validate, the pinned runtime is
    ready, and model execution is enabled in this build. ``reason`` is always actionable when false.
    Artifact validation is cached by manifest mtime, but the runtime probe is repeated so installing
    the pinned environment is visible without restarting the server.
    """
    manifest_path = str(os.environ.get(manifest_env) or default_manifest_path)
    artifacts_root = str(os.environ.get(artifacts_root_env) or default_artifacts_root)
    try:
        stat = os.stat(manifest_path)
        key = (
            provider_id, os.path.realpath(manifest_path), stat.st_mtime_ns, stat.st_size,
            os.path.realpath(artifacts_root), provider_version, expected_sample_rate,
            expected_window_us, expected_hop_us, expected_min_support_us,
            bool(allow_empty_labels), bool(execution_enabled),
        )
    except OSError:
        key = (provider_id, manifest_path, None, None, artifacts_root, provider_version)
    cached = _AVAILABILITY_CACHE.get(key)
    if cached is None:
        try:
            manifest = load_manifest(manifest_path)
            validated = validate_manifest(
                manifest,
                manifest_path=manifest_path,
                artifacts_root=artifacts_root,
                provider_id=provider_id,
                provider_version=provider_version,
                expected_sample_rate=expected_sample_rate,
                expected_window_us=expected_window_us,
                expected_hop_us=expected_hop_us,
                expected_min_support_us=expected_min_support_us,
                allow_empty_labels=allow_empty_labels,
            )
        except ProviderContractError as exc:
            cached = {"error": {"code": exc.code, "reason": exc.message, "details": dict(exc.details)}}
        else:
            cached = {"validated": validated}
        _AVAILABILITY_CACHE[key] = cached

    base: Dict[str, Any] = {
        "id": provider_id,
        "version": provider_version,
        "available": False,
        "artifacts_valid": False,
        "runtime_ready": False,
        "execution_enabled": bool(execution_enabled),
        "code": "",
        "reason": "",
        "manifest_path": os.path.abspath(manifest_path) if manifest_path else "",
        "manifest_sha256": "",
        "label_taxonomy_sha256": "",
        "code_revision": "",
        "window_us": int(expected_window_us or 0),
        "hop_us": int(expected_hop_us or 0),
        "input_sample_rate": int(expected_sample_rate),
        "dimensional_label_scope": DIMENSIONAL_LABEL_SCOPE,
    }
    if "error" in cached:
        base["code"] = str(cached["error"]["code"])
        base["reason"] = str(cached["error"]["reason"])
        base["details"] = dict(cached["error"].get("details") or {})
        return base

    validated = cached["validated"]
    base["artifacts_valid"] = True
    base["manifest_sha256"] = validated["manifest_sha256"]
    base["label_taxonomy_sha256"] = validated["taxonomy"]["sha256"]
    base["code_revision"] = validated["provider"]["code_revision"]
    base["window_us"] = int(validated["audio"]["window_us"])
    base["hop_us"] = int(validated["audio"]["hop_us"])
    base["input_sample_rate"] = int(validated["audio"]["input_sample_rate"])
    base["labels"] = list(validated["taxonomy"]["labels"])
    probe = probe_runtime(validated["execution"], cache=False)
    base["runtime_ready"] = bool(probe.get("ready"))
    if not base["runtime_ready"]:
        base["code"] = PROVIDER_UNAVAILABLE
        base["reason"] = str(probe.get("reason") or "The pinned provider runtime is not ready.")
    elif not execution_enabled:
        base["code"] = PROVIDER_UNAVAILABLE
        base["reason"] = (
            f"Provider {provider_id!r} artifacts and runtime are valid, but model execution is not "
            "enabled in this build. Complete the Slice 0 benchmark and enable the provider runner first."
        )
    else:
        base["available"] = True
    return copy.deepcopy(base)


# ----------------------------------------------------------------------------------------------------------------------
# Provider descriptor
# ----------------------------------------------------------------------------------------------------------------------

def build_provider_descriptor(validated: Dict[str, Any]) -> Dict[str, Any]:
    """Build the identity block stored on an analysis record.

    The keys are stable so the analysis id changes whenever the code revision, artifacts, taxonomy,
    window/hop or input sample rate change.
    """
    audio = validated["audio"]
    return {
        "id": validated["provider"]["id"],
        "version": validated["provider"]["version"],
        "code_revision": validated["provider"]["code_revision"],
        "artifact_sha256": validated["manifest_sha256"],
        "label_taxonomy_sha256": validated["taxonomy"]["sha256"],
        "execution": validated["execution"]["device"],
        "dimensional_label_scope": DIMENSIONAL_LABEL_SCOPE,
        "window_us": int(audio["window_us"]),
        "hop_us": int(audio["hop_us"]),
        "min_support_us": int(audio["min_support_us"]),
        "input_sample_rate": int(audio["input_sample_rate"]),
    }


# ----------------------------------------------------------------------------------------------------------------------
# Deterministic decode
# ----------------------------------------------------------------------------------------------------------------------

#: Fixed argument order. ``-nostdin`` prevents FFmpeg from consuming the parent stdin, the explicit
#: stream map drops video/subtitle/data streams, ``pcm_f32le`` is lossless float PCM and ``pipe:1``
#: streams to stdout with no temporary file. ``shell=False`` is the only invocation path.
DECODE_FLAGS: Tuple[str, ...] = (
    "-nostdin",
    "-hide_banner",
    "-loglevel",
    "error",
    "-i",
)


def _validate_ffmpeg_bin(ffmpeg_bin: Any) -> str:
    binary = str(ffmpeg_bin or "").strip()
    _require(bool(binary), PROVIDER_UNAVAILABLE, "No FFmpeg binary was configured for provider decoding.")
    _require("\x00" not in binary, PROVIDER_UNAVAILABLE, "The FFmpeg binary path contains a NUL byte.")
    _require(not any(char in binary for char in ";&|`$<>(){}[]*?!"),
             PROVIDER_UNAVAILABLE,
             f"The FFmpeg binary path contains shell metacharacters ({binary!r}); pass an executable name or "
             "a plain absolute path.")
    return binary


def decode_command(source_path: str, *, sample_rate: int, ffmpeg_bin: str = "ffmpeg") -> List[str]:
    """Build the deterministic, shell-free FFmpeg argv that decodes to mono float PCM.

    The model's declared input rate is used directly. Nothing is written to disk, so there is no lossy
    intermediate and no dependence on a temporary file name. ``shell=True`` is never used.
    """
    binary = _validate_ffmpeg_bin(ffmpeg_bin)
    path = _safe_source_path(source_path)
    rate = _positive_int(sample_rate, "sample_rate", maximum=_MAX_SAMPLE_RATE)
    return [
        binary,
        *DECODE_FLAGS,
        path,
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        str(rate),
        "-c:a",
        "pcm_f32le",
        "-f",
        "f32le",
        "pipe:1",
    ]


def run_decode(command: Sequence[str]) -> bytes:
    """Run a previously built decode command and return raw PCM bytes.

    Kept separate from :func:`decode_command` so argument construction is testable without FFmpeg.
    The command is always a list and is executed with ``shell=False``.
    """
    argv = [str(item) for item in command]
    _require(bool(argv), PROVIDER_UNAVAILABLE, "The decode command is empty.")
    _require(all(item and "\x00" not in item for item in argv), PROVIDER_UNAVAILABLE,
             "The decode command contains an empty argument or a NUL byte.")
    try:
        result = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            shell=False,
            timeout=300,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ProviderContractError(
            PROVIDER_UNAVAILABLE,
            f"FFmpeg could not decode the source audio ({exc}). Install FFmpeg for the isolated provider.",
        ) from exc
    if result.returncode != 0:
        detail = (result.stderr or b"").decode("utf-8", "replace").strip()[:500]
        raise ProviderContractError(
            ARTIFACT_INVALID,
            f"FFmpeg could not decode the source audio (exit {result.returncode}): {detail}",
        )
    return result.stdout or b""


# ----------------------------------------------------------------------------------------------------------------------
# Windowing
# ----------------------------------------------------------------------------------------------------------------------

def plan_windows(
    duration_us: int,
    *,
    window_us: int,
    hop_us: int,
    min_support_us: int,
) -> List[Dict[str, Any]]:
    """Plan fixed windows with real-audio support bounds and zero-padding metadata.

    Rules (matching the concrete specification):

    * windows start at ``0`` and advance by ``hop_us``; the head is never shifted;
    * a window's ``end_us`` is its nominal model span; ``support_end_us`` is ``min(end_us, duration)``;
    * a final partial window is kept when at least ``min_support_us`` of real audio remains;
    * a shorter tail is merged into the previous window by extending that window's support (and nominal
      end when necessary), so no coverage is silently dropped;
    * a source shorter than one window still yields one window (the only way to analyse it).

    Values are integer microseconds. No audio is read here.
    """
    if isinstance(duration_us, bool) or not isinstance(duration_us, int):
        raise ProviderContractError(ARTIFACT_INVALID, "duration_us must be an integer number of microseconds.")
    if duration_us <= 0:
        raise ProviderContractError(ARTIFACT_INVALID, "The source audio has no measurable duration.")
    window = _positive_int(window_us, "window_us")
    hop = _positive_int(hop_us, "hop_us")
    min_support = _positive_int(min_support_us, "min_support_us")
    if hop > window:
        raise ProviderContractError(ARTIFACT_INVALID, "hop_us must not exceed window_us.")
    if min_support > window:
        raise ProviderContractError(ARTIFACT_INVALID, "min_support_us must not exceed window_us.")

    windows: List[Dict[str, Any]] = []
    starts = list(range(0, duration_us, hop))
    for position, start in enumerate(starts):
        support_end = min(start + window, duration_us)
        if support_end <= start:
            break
        remaining = duration_us - start
        is_last = position == len(starts) - 1
        if is_last and windows and remaining < min_support:
            previous = windows[-1]
            previous["support_end_us"] = max(int(previous["support_end_us"]), duration_us)
            previous["end_us"] = max(int(previous["end_us"]), int(previous["support_end_us"]))
            previous["pad_us"] = int(previous["end_us"]) - int(previous["support_end_us"])
            break
        windows.append(
            {
                "index": len(windows),
                "start_us": int(start),
                "end_us": int(start + window),
                "support_start_us": int(start),
                "support_end_us": int(support_end),
                "pad_us": int(start + window - support_end),
            }
        )
    _require(bool(windows), ARTIFACT_INVALID, "The window plan produced no windows for a positive duration.")
    return windows


# ----------------------------------------------------------------------------------------------------------------------
# Prediction mapping
# ----------------------------------------------------------------------------------------------------------------------

def _native_value(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProviderContractError(PROVIDER_OUTPUT_INVALID, f"{label} must be a number on the native 1-9 scale.")
    number = float(value)
    if not math.isfinite(number):
        raise ProviderContractError(PROVIDER_OUTPUT_INVALID, f"{label} is not finite.")
    if number < 1.0 or number > 9.0:
        raise ProviderContractError(
            PROVIDER_OUTPUT_INVALID,
            f"{label} is {number}, outside the provider-native 1-9 scale. Do not rescale provider output.",
        )
    return round(number, 6)


def context_windows_from_predictions(
    predictions: Sequence[Any],
    windows: Sequence[Dict[str, Any]],
    *,
    taxonomy_labels: Sequence[str],
) -> List[Dict[str, Any]]:
    """Map a provider's per-window predictions onto record-compatible ``context_windows``.

    This never invents values. A ``None`` prediction or ``{"valid": false}`` marks the window as
    uncovered (``valid_model_frames=0``) instead of filling in a neutral result. Native 1-9 valence and
    arousal are preserved (rounded only for deterministic JSON). Mood labels are checked against the
    pinned taxonomy.
    """
    labels = [str(label) for label in taxonomy_labels]
    _require(len(predictions) == len(windows), PROVIDER_OUTPUT_INVALID,
             f"The provider returned {len(predictions)} predictions for {len(windows)} planned windows.")
    result: List[Dict[str, Any]] = []
    for prediction, window in zip(predictions, windows):
        record_window = {
            "start_us": int(window["start_us"]),
            "end_us": int(window["end_us"]),
            "support_start_us": int(window["support_start_us"]),
            "support_end_us": int(window["support_end_us"]),
            "pad_us": int(window.get("pad_us") or 0),
        }
        if prediction is None or (isinstance(prediction, dict) and prediction.get("valid") is False):
            record_window["context"] = {}
            record_window["coverage"] = {"valid_model_frames": 0}
            result.append(record_window)
            continue
        _require(isinstance(prediction, dict), PROVIDER_OUTPUT_INVALID,
                 "Every provider prediction must be an object, null, or {'valid': false}.")
        context: Dict[str, Any] = {
            "valence_native": _native_value(prediction.get("valence_native"), "valence_native"),
            "arousal_native": _native_value(prediction.get("arousal_native"), "arousal_native"),
        }
        mood_scores = prediction.get("mood_scores")
        if mood_scores is not None:
            _require(isinstance(mood_scores, dict), PROVIDER_OUTPUT_INVALID, "mood_scores must be an object.")
            unknown = sorted(set(str(key) for key in mood_scores) - set(labels))
            _require(not unknown, PROVIDER_OUTPUT_INVALID,
                     f"Unknown mood labels {unknown}; pinned taxonomy labels are {labels}.")
            normalized_moods: Dict[str, float] = {}
            for label, score in mood_scores.items():
                if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                    raise ProviderContractError(PROVIDER_OUTPUT_INVALID,
                                                f"Mood score for {label!r} must be a finite number.")
                normalized_moods[str(label)] = round(float(score), 6)
            context["mood_scores"] = {label: normalized_moods[label] for label in sorted(normalized_moods)}
        else:
            context["mood_scores"] = {}
        record_window["context"] = context
        record_window["coverage"] = {"valid_model_frames": 1}
        result.append(record_window)
    return result


# ----------------------------------------------------------------------------------------------------------------------
# Isolated subprocess invocation
# ----------------------------------------------------------------------------------------------------------------------

def run_pinned_provider(
    validated: Dict[str, Any],
    *,
    source_path: str,
    duration_us: int,
    output_path: str,
    extra_args: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run the isolated provider runner, then read its prediction JSON.

    The pinned interpreter and runner module come from the validated manifest. The Builder's own
    environment is never used and the subprocess gets no network-specific arguments. If the runtime is
    not ready the caller receives ``PROVIDER_UNAVAILABLE`` before any model work starts.
    """
    execution = validated["execution"]
    probe = probe_runtime(execution, cache=False)
    if not probe.get("ready"):
        raise ProviderContractError(PROVIDER_UNAVAILABLE, str(probe.get("reason") or "The provider runtime is not ready."))
    audio = validated["audio"]
    command = [
        execution["python"],
        "-m",
        execution["runner_module"],
        "--manifest",
        validated["manifest_path"],
        "--manifest-sha256",
        validated["manifest_sha256"],
        "--artifacts-root",
        validated["artifacts_root"],
        "--source",
        _safe_source_path(source_path),
        "--duration-us",
        str(int(duration_us)),
        "--output",
        os.path.abspath(output_path),
        "--window-us",
        str(int(audio["window_us"])),
        "--hop-us",
        str(int(audio["hop_us"])),
        "--min-support-us",
        str(int(audio["min_support_us"])),
        "--input-sample-rate",
        str(int(audio["input_sample_rate"])),
    ]
    command.extend(str(item) for item in (extra_args or []))
    try:
        result = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            shell=False,
            timeout=int(execution["timeout_seconds"]),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ProviderContractError(
            PROVIDER_UNAVAILABLE,
            f"The isolated provider runner could not start ({exc}).",
        ) from exc
    if result.returncode != 0:
        detail = (result.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        tail = detail[-1] if detail else f"exit {result.returncode}"
        raise ProviderContractError(
            PROVIDER_UNAVAILABLE,
            f"The isolated provider runner failed: {tail}",
            returncode=result.returncode,
        )
    try:
        with open(output_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError) as exc:
        raise ProviderContractError(
            PROVIDER_OUTPUT_INVALID,
            f"The isolated provider runner did not write valid prediction JSON ({exc}).",
        ) from exc
    _require(isinstance(payload, dict) and isinstance(payload.get("predictions"), list), PROVIDER_OUTPUT_INVALID,
             "The provider output must be an object with a predictions list.")
    return payload
