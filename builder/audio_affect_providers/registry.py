"""Dynamic provider catalog for the optional Audio Affect Map.

The catalog is computed from the pinned manifests on every state read (memoized by manifest mtime), so a
provider appears only when its artifacts, licenses and runtime are actually valid. There is no static
"available" claim and no silent substitution: an unavailable provider reports the exact reason.

``local_signal`` is always available because it is pure Python. Music2Emotion and Essentia can execute
only through their validated isolated runners. No model is available from a static claim.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from . import contract, essentia, music2emo, signal

UNSUPPORTED_PROVIDER = "UNSUPPORTED_PROVIDER"

LOCAL_SIGNAL_ID = "local_signal"
MODEL_PROVIDERS = {
    music2emo.PROVIDER_ID: music2emo,
    essentia.PROVIDER_ID: essentia,
}

_LOCAL_SIGNAL_ENTRY: Dict[str, Any] = {
    "id": LOCAL_SIGNAL_ID,
    "label": "Local signal analyzer",
    "kind": "signal",
    "available": True,
    "reason": "",
    "version": signal.SIGNAL_VERSION,
    "artifacts_valid": True,
    "runtime_ready": True,
    "execution_enabled": True,
    "code": "",
    "window_us": signal.WINDOW_US,
    "hop_us": signal.HOP_US,
    "input_sample_rate": 0,
}


def known_provider_ids() -> tuple:
    return (LOCAL_SIGNAL_ID, *sorted(MODEL_PROVIDERS))


def model_module(provider_id: str) -> Optional[Any]:
    return MODEL_PROVIDERS.get(str(provider_id or ""))


def catalog_entry(provider_id: str) -> Dict[str, Any]:
    """One dynamic catalog row. Unknown ids raise ``UNSUPPORTED_PROVIDER``."""
    identifier = str(provider_id or "")
    if identifier == LOCAL_SIGNAL_ID:
        return dict(_LOCAL_SIGNAL_ENTRY)
    module = MODEL_PROVIDERS.get(identifier)
    if module is None:
        raise contract.ProviderContractError(
            UNSUPPORTED_PROVIDER,
            f"Unknown Audio Affect provider {identifier!r}. Use one of: {', '.join(known_provider_ids())}.",
        )
    return module.catalog_entry()


def provider_catalog() -> List[Dict[str, Any]]:
    """All catalog rows, model providers last. Never raises for a broken provider."""
    rows: List[Dict[str, Any]] = [dict(_LOCAL_SIGNAL_ENTRY)]
    for provider_id in sorted(MODEL_PROVIDERS):
        rows.append(MODEL_PROVIDERS[provider_id].catalog_entry())
    return rows


def descriptor(provider_id: str) -> Dict[str, Any]:
    """Identity block for a model provider. Raises an actionable error when unavailable."""
    module = MODEL_PROVIDERS.get(str(provider_id or ""))
    if module is None:
        raise contract.ProviderContractError(
            UNSUPPORTED_PROVIDER,
            f"Provider {provider_id!r} has no model adapter; only local signal measurement can run directly.",
        )
    return module.descriptor()
