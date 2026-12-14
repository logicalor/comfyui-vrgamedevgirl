"""Small CLI worker for an Audio Affect analysis job.

The HTTP layer starts this module in its own process group so cancellation can verify the recorded
PID and process start time before signalling the group. The worker writes the same job record the
parent created, then exits. It never imports Torch/ComfyUI or downloads anything. Model providers run
only in their separate pinned interpreter; records stay under ``project_audio/affect/**``.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional

from . import audio_affect as aa


def _bool(value: Any) -> bool:
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


def _preferences(args: argparse.Namespace) -> Dict[str, Any]:
    return aa._normalize_preferences(
        {
            "preferences_revision": int(args.preferences_revision or 0),
            "provider_id": str(args.provider_id or aa.DEFAULT_PROVIDER_ID),
            "include_vocal": _bool(args.include_vocal),
            "use_affect_in_story_build": _bool(args.use_affect_in_story_build),
            "signal_version": str(args.signal_version or aa.SIGNAL_PROVIDER_VERSION),
        }
    )


def _existing(project: str, analysis_id: str) -> Dict[str, Any]:
    try:
        return aa.read_job_record(project, analysis_id) or {}
    except aa.AudioAffectError:
        return {}


def _provider(record: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    provider = (record or {}).get("provider") if isinstance((record or {}).get("provider"), dict) else {}
    return dict(provider)


def _source_hashes(record: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    source = (record or {}).get("source") if isinstance((record or {}).get("source"), dict) else {}
    hashes: Dict[str, Any] = {}
    main_hash = str((record or {}).get("main_audio_sha256") or source.get("main_audio_sha256") or "")
    if main_hash:
        hashes["main_audio_sha256"] = main_hash
    vocal_hash = str(source.get("vocal_stem_sha256") or "")
    if vocal_hash:
        hashes["vocal_stem_sha256"] = vocal_hash
    return hashes


def _write_finished(
    project: str,
    analysis_id: str,
    *,
    run_id: str,
    status: str,
    error: str,
    result: Optional[Dict[str, Any]],
    provider: Optional[Dict[str, Any]] = None,
    source_hashes: Optional[Dict[str, Any]] = None,
) -> None:
    existing = _existing(project, analysis_id)
    # Keep the parent's per-run identity through the terminal write. A CLI invocation without one still
    # inherits the running record's run id (legacy behaviour).
    effective_run = aa.normalize_run_id(run_id) or str(existing.get("run_id") or "")
    aa.write_job_record(
        project,
        analysis_id=analysis_id,
        run_id=effective_run,
        status=status,
        provider=provider or _provider(existing),
        source_hashes=source_hashes or (existing.get("source_hashes") if isinstance(existing.get("source_hashes"), dict) else {}),
        pid=os.getpid(),
        process_group_id=os.getpgid(0),
        process_start_time=aa._process_start_time(os.getpid()),
        started_at=str(existing.get("started_at") or "") or None,
        finished_at=aa._utc_now(),
        error=error,
        result=result,
    )


def run(
    project: str,
    analysis_id: str,
    preferences: Dict[str, Any],
    *,
    include_vocal: bool,
    run_id: str = "",
) -> int:
    try:
        aa.require_session(project)
        output = aa.analyze_project_audio(
            project,
            include_vocal=include_vocal,
            preferences=preferences,
            write=True,
            expected_analysis_id=analysis_id,
        )
        main_record = (output.get("main") or {}).get("record") or {}
        vocal_record = (output.get("vocal") or {}).get("record")
        if str(main_record.get("analysis_id") or "") != analysis_id:
            raise aa.AudioAffectError(
                "ANALYSIS_ID_CHANGED",
                "The analysis identity changed while the job was starting. Run analyze again.",
            )
        result = {
            "main_analysis_id": main_record.get("analysis_id"),
            "vocal_analysis_id": (vocal_record or {}).get("analysis_id"),
            "main_created": bool((output.get("main") or {}).get("created")),
            "vocal_created": bool((output.get("vocal") or {}).get("created")),
            "vocal_reason": str((output.get("vocal") or {}).get("reason") or ""),
            "main_status": str(main_record.get("status") or ""),
            "vocal_status": str((vocal_record or {}).get("status") or ""),
        }
        _write_finished(
            project,
            analysis_id,
            run_id=run_id,
            status="complete",
            error="",
            result=result,
            provider=_provider(main_record),
            source_hashes=_source_hashes(main_record) | _source_hashes(vocal_record),
        )
        return 0
    except Exception as exc:  # noqa: BLE001 - worker reports a user-facing message, not a traceback
        message = str(exc).strip() or type(exc).__name__
        try:
            _write_finished(project, analysis_id, run_id=run_id, status="error", error=message[:2000], result=None)
        except Exception:
            pass
        print(f"Audio Affect analysis failed: {message}", file=sys.stderr)
        return 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the selected Audio Affect analysis provider.")
    parser.add_argument("--project", required=True)
    parser.add_argument("--analysis-id", required=True)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--include-vocal", default="0")
    parser.add_argument("--provider-id", default=aa.DEFAULT_PROVIDER_ID)
    parser.add_argument("--preferences-revision", default="0")
    parser.add_argument("--use-affect-in-story-build", default="0")
    parser.add_argument("--signal-version", default=aa.SIGNAL_PROVIDER_VERSION)
    args = parser.parse_args(argv)
    preferences = _preferences(args)
    return run(
        str(args.project),
        str(args.analysis_id),
        preferences,
        include_vocal=_bool(args.include_vocal),
        run_id=str(args.run_id or ""),
    )


if __name__ == "__main__":  # pragma: no cover - exercised as a subprocess in tests
    raise SystemExit(main())
