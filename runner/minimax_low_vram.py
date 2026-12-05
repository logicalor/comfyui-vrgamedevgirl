"""Optional whole-frame learned H3 two-pass refinement graph."""


def apply_low_vram_h3(prompt, model_name, scale, shift_video=12.0, shift_audio=3.0):
    """Rewrite a fully configured, latent-save-patched reference-to-video graph.

    The legacy replacement node identifies the first-pass save source; use its
    already-patched input so Builder's continuation artifacts remain ordered.
    """
    required = {"125", "128", "136", "185", "189", "192", "193", "194", "211", "122"}
    missing = sorted(required.difference(prompt))
    if missing:
        raise ValueError("Low-VRAM H3 graph is missing Builder nodes: " + ", ".join(missing))
    source = list(prompt["189"]["inputs"]["original_av_latent"])
    model = list(prompt["193"]["inputs"]["model"])
    shared_te_speed = None
    pass2_te = prompt.get(model[0], {})
    if pass2_te.get("class_type") == "TESpeedMiniMaxH3":
        lora_ref = list(pass2_te["inputs"]["model"])
        lora = prompt.get(lora_ref[0], {})
        base_ref = list(lora.get("inputs", {}).get("model", []))
        if lora.get("class_type") == "LoraLoaderModelOnly" and len(base_ref) == 2:
            shared = next((
                node_id for node_id, node in prompt.items()
                if node_id != model[0] and node.get("class_type") == "TESpeedMiniMaxH3"
                and node.get("inputs", {}).get("model") == base_ref
            ), None)
            if shared is not None:
                shared_te_speed = shared
                lora["inputs"]["model"] = [shared, 0]
                for node in prompt.values():
                    for key, value in node.get("inputs", {}).items():
                        if value == model:
                            node["inputs"][key] = list(lora_ref)
                prompt.pop(model[0])
                model = lora_ref
    conditioning = list(prompt["193"]["inputs"]["conditioning"])
    sampler = prompt["194"]["inputs"]
    original_latent = list(sampler["latent_image"])
    masked_continuation = None
    if len(original_latent) == 2:
        candidate = prompt.get(str(original_latent[0]), {})
        if candidate.get("class_type") == "VRGDG_MiniMaxH3ApplyMaskedContinuation":
            if candidate.get("inputs", {}).get("latent") != ["189", 0]:
                raise ValueError("Low-VRAM H3 found an unexpected second-pass continuation input")
            if candidate.get("inputs", {}).get("include_audio"):
                raise ValueError("Low-VRAM H3 source-audio continuation cannot replace Audio Drive audio")
            masked_continuation = str(original_latent[0])
    sigmas = list(sampler["sigmas"])
    noise = list(sampler["noise"])
    conditioning_consumers = [
        (node, key)
        for node in prompt.values()
        for key, value in node.get("inputs", {}).items()
        if value == conditioning
    ]

    def add(kind, inputs, title):
        node_id = 9600
        while str(node_id) in prompt:
            node_id += 1
        key = str(node_id)
        prompt[key] = {"class_type": kind, "inputs": inputs, "_meta": {"title": title}}
        return [key, 0]

    conditioning_cleanup = add("VRAMCleanup", {
        "anything": conditioning, "offload_model": True, "offload_cache": True,
    }, "Low-VRAM H3 - Release conditioning models before diffusion")
    for node, key in conditioning_consumers:
        node["inputs"][key] = list(conditioning_cleanup)

    up = add("MiniMaxH3LearnedLatentUpscaleT8Advanced", {
        "av_latent": source, "model_name": model_name, "size_mode": "scale_by",
        "scale_by": scale, "target_megapixels": 0.589824, "target_width": 1024,
        "target_height": 576, "aspect_policy": "preserve_source", "max_anisotropy": 1.05,
        "precision": "bf16", "release_policy": "offload_after",
    }, "Low-VRAM H3 - Learned 3D upscale")
    split = add("MiniMaxH3AVLatentSeparateT8", {"av_latent": up}, "Low-VRAM H3 - Separate AV")
    cond = add("MiniMaxH3ConditioningUpscale", {
        "conditioning": list(conditioning_cleanup), "scale_by": scale, "upscale_method": "bilinear",
    }, "Low-VRAM H3 - Upscale conditioning")
    video = add("MiniMaxH3AddNoise", {
        "model": model, "noise": noise, "sigmas": sigmas, "latent_image": split,
    }, "Low-VRAM H3 - Video noise")
    audio_sigmas = add("MiniMaxH3ShiftSigmas", {
        "sigmas": sigmas, "shift_video": shift_video, "shift_audio": shift_audio,
    }, "Low-VRAM H3 - Audio sigmas")
    audio = add("MiniMaxH3AddNoise", {
        "model": model, "noise": noise, "sigmas": audio_sigmas, "latent_image": [split[0], 1],
    }, "Low-VRAM H3 - Audio noise")
    joined = add("LTXVConcatAVLatent", {"video_latent": video, "audio_latent": audio}, "Low-VRAM H3 - Join AV")
    disable = add("DisableNoise", {}, "Low-VRAM H3 - Noise already applied")
    prompt["193"]["inputs"]["conditioning"] = cond
    sampler["noise"] = disable
    if masked_continuation is not None:
        # AddNoise does not honor the protected-head mask. Restore the
        # predecessor after noise injection, not before it.
        prompt[masked_continuation]["inputs"]["latent"] = joined
        sampler["latent_image"] = [masked_continuation, 0]
    else:
        sampler["latent_image"] = joined
    # Use the normal GPU execution path, then release the large encoder and
    # reference VAEs before the diffusion model is loaded.
    prompt["128"]["inputs"].pop("device", None)

    # The final save's source, if present, must remain the refined latent.
    for node in prompt.values():
        if node.get("class_type") == "VRGDG_MiniMaxH3SaveLatent" and node.get("inputs", {}).get("latent") == ["194", 0]:
            cleanup = add("VRAMCleanup", {"offload_model": True, "offload_cache": True, "anything": ["194", 0]}, "Low-VRAM H3 - Before final decode")
            node["inputs"]["latent"] = cleanup
            break
    else:
        if prompt["122"]["inputs"].get("samples") != ["194", 0]:
            raise ValueError("Low-VRAM H3 could not locate the refined latent before final decode")
        cleanup = add("VRAMCleanup", {"offload_model": True, "offload_cache": True, "anything": ["194", 0]}, "Low-VRAM H3 - Before final decode")
        prompt["122"]["inputs"]["samples"] = cleanup
    for node_id in ("181", "182", "188", "189"):
        prompt.pop(node_id, None)
    return {
        "upscaler": up[0], "cleanup": cleanup[0],
        "conditioning_cleanup": conditioning_cleanup[0], "text_encoder_device": "default",
        "shared_te_speed": shared_te_speed,
        "masked_continuation_node_id": masked_continuation,
    }
