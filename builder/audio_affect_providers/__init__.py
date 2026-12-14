"""Provider adapters for the optional Audio Affect Map.

``signal`` is the deterministic local analyzer. ``music2emo`` and ``essentia`` are pinned model-provider
adapters that validate a sealed manifest, artifacts, taxonomy and licenses before any work; they never
download weights, never fall back to another provider and never claim inference in this build.

Importing this package does not import Torch, ComfyUI, a model runtime or the network.
"""

__all__ = ["contract", "essentia", "music2emo", "registry", "signal"]
