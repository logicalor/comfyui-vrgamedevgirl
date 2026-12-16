"""Story Mode acts and scene plan with the selected LLM runner.

``build_story_acts`` gives each chapter a run of timeline scenes (proportional to its paragraphs) and asks the LLM to
split that run into acts. ``build_story_scene_plan`` asks, act by act, for each scene's story slice, spot, mood and
performance. Code checks and repairs every reply (``storyboard/story_acts.py``), so a weak reply never leaves a scene
without an act or a plan entry. Both return the story layer fields to save; saving is the caller's job.
"""

from ..llm.output_checks import _extract_json_object_from_text
from ..llm.prompts.story_mode import (
    AFFECT_SUGGESTION_SCHEMA,
    STORY_ACT_SUMMARY_SCHEMA,
    STORY_ACTS_SCHEMA,
    STORY_AFFECT_EVIDENCE_INSTRUCTION,
    STORY_SCENE_PLAN_SCHEMA,
    STORY_VOCAL_MODE_EVIDENCE_INSTRUCTION,
    affect_suggestion_instruction,
    story_act_summary_instruction,
    story_acts_instruction,
    story_mode_lyric_guidance,
    story_scene_plan_instruction,
)
from .scene_helpers import _clean_scene_text, _normalize_story_layer, _storyboard_dialogue_reference_catalog
from .story_acts import (
    DEFAULT_SPOT_MIN_SCENES,
    allocate_chapter_scenes,
    chapter_ranges,
    enforce_spot_runs,
    fallback_act_ranges,
    keep_notes_inside_acts,
    repair_act_ranges,
    validate_story_acts,
)
from .story_book import (
    _run,
    cast_lines,
    made_place_cards,
    made_places_text,
    main_cast,
    match_user_place,
    story_cast,
    story_template,
    user_places_text,
)
from .story_mode import (
    act_user_text,
    normalize_mood_source,
    normalize_plan_performance,
    normalize_story_book,
    normalize_story_video_style,
    preserved_mood_fields,
    preserved_performance_fields,
    resolve_story_continuations,
)
from .timeline_notes import story_arc_timeline_notes

PLAN_NOTE_FIELDS = (("director", "timeline_note"), ("video", "motion_summary"), ("planning", "notes"))


def _scenes(payload):
    scenes = payload.get("scenes")
    return [scene for scene in scenes if isinstance(scene, dict)] if isinstance(scenes, list) else []


def _scene_id(scene, index):
    return str(scene.get("id") or f"scene_{index + 1}")


def _seconds(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _clock(seconds):
    seconds = max(0.0, seconds)
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def _scene_notes(scene):
    notes = {}
    for source, key in PLAN_NOTE_FIELDS:
        text = _clean_scene_text(scene.get(key) or (scene.get("i2v_notes") if source == "video" else "") or "", 800)
        if text:
            notes[source] = text
    return notes


_CREATIVE_DEFAULT_KEYS = ("video_style", "video_style_custom", "performance_style", "temporal_world_effect",
                          "temporal_world_effect_custom", "global_consistency_phrase")
_PLAN_DEFAULT_KEYS = _CREATIVE_DEFAULT_KEYS + (
    "camera_flow", "custom_camera_flow_sequence", "camera_motion_speed", "camera_guidance",
    "character_motion_speed", "character_guidance", "minimax_h3_cut_frequency", "minimax_h3_cut_style",
    "facial_performance", "facial_performance_custom", "temporal_allow_background_extras",
    "temporal_background_intensity", "temporal_environment_time_passage", "temporal_protected_characters",
    "temporal_protected_custom", "fx_preset", "fx_custom_json")


def _creative_defaults(defaults, keys):
    if not isinstance(defaults, dict):
        return ""
    # Keep false and zero: both can be meaningful explicit choices.
    return "; ".join(f"{key}: {str(defaults[key])[:500]}" for key in keys
                     if key in defaults and defaults[key] not in (None, "", []))


def _scene_line(number, scene, timed_notes, *, with_notes, affect_line="", vocal_mode_line=""):
    start = _seconds(scene.get("timeline_start", scene.get("start")))
    end = _seconds(scene.get("timeline_end", scene.get("end")))
    lyric = _clean_scene_text(scene.get("lyrics") or scene.get("lyric_text") or "", 300).replace("\n", " / ")
    instrumental = bool(scene.get("lyric_instrumental")) or not lyric
    parts = [f"Scene {number} ({_clock(start)}-{_clock(end)}, {max(0.0, end - start):.1f} s"]
    if scene.get("lyric_section"):
        parts[0] += f", {_clean_scene_text(scene['lyric_section'], 60)}"
    parts[0] += ", instrumental)" if instrumental else ")"
    if lyric and not instrumental:
        parts.append(f"lyric mood: \"{lyric}\"")
    if with_notes:
        vocal_override = str(scene.get("vocal_mode_override") or "").strip()
        if vocal_override in ("singing", "speaking", "no_lip_sync", "instrumental"):
            parts.append(f"USER PERFORMANCE OVERRIDE: {vocal_override}; write the scene action and notes to match this choice, not a conflicting measured mode")
        override = _clean_scene_text(scene.get("scene_override") or "", 800)
        if override:
            parts.append(f"OVERRIDE, always true for this scene: {override} (plan the scene to match it, changing any "
                         "detail of the story, spot or mood that disagrees)")
        for source, text in _scene_notes(scene).items():
            parts.append(f"{source} note: {text}")
        for note in timed_notes:
            if number in note.get("scene_numbers") or []:
                parts.append(f"timed note: {note['note']}")
    if str(affect_line or "").strip():
        parts.append(str(affect_line).strip())
    if str(vocal_mode_line or "").strip():
        parts.append(str(vocal_mode_line).strip())
    return " | ".join(parts)


def _names(value):
    """Lowercased names from an LLM list of names."""
    return [str(name).strip().lower() for name in (value if isinstance(value, list) else []) if str(name).strip()]


def _user_direction(entry, names_by_id):
    """The user's own direction for a scene (its note and a cast they set), added to its scene line."""
    parts = []
    if entry.get("cast_source") == "manual" and entry.get("cast_ids"):
        names = [names_by_id.get(cid, cid) for cid in entry["cast_ids"]]
        parts.append(f"user direction, characters in this scene: {', '.join(names)}")
    if entry.get("user_note"):
        parts.append(f"user direction: {entry['user_note']}")
    return "".join(f" | {part}" for part in parts)


def _note_ranges(timed_notes):
    ranges = []
    for note in timed_notes:
        numbers = sorted(int(n) for n in note.get("scene_numbers") or [] if str(n).isdigit() or isinstance(n, int))
        if numbers:
            ranges.append((numbers[0], numbers[-1]))
    return ranges


def _settings_by_id(layer):
    return {item["id"]: item for item in layer.get("story_settings") or [] if isinstance(item, dict)}


def _cast_ids_by_name(payload):
    subjects, _locations = _storyboard_dialogue_reference_catalog(payload)
    return {subject["name"].lower(): subject["id"] or subject["name"] for subject in subjects if subject.get("name")}


def _parse(raw, key):
    try:
        data = _extract_json_object_from_text(raw) or {}
    except Exception:
        return []
    items = data.get(key) if isinstance(data, dict) else None
    return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []


def _chapter_scene_ranges(layer, chapters, scene_ids):
    """Each chapter's scene range: from its saved acts when every chapter has some, else by paragraph count."""
    number_by_id = {sid: index + 1 for index, sid in enumerate(scene_ids)}
    by_chapter = {}
    for act in layer.get("story_acts") or []:
        numbers = [number_by_id[sid] for sid in act.get("scene_ids") or [] if sid in number_by_id]
        if numbers:
            low, high = by_chapter.get(act.get("chapter_id"), (min(numbers), max(numbers)))
            by_chapter[act.get("chapter_id")] = (min(low, min(numbers)), max(high, max(numbers)))
    if chapters and all(chapter["id"] in by_chapter for chapter in chapters) and not validate_story_acts(
        layer.get("story_acts") or [], chapters, scene_ids
    ):
        return [by_chapter[chapter["id"]] for chapter in chapters]
    counts = allocate_chapter_scenes([len(chapter["paragraphs"]) for chapter in chapters], len(scene_ids))
    return chapter_ranges(counts)


def build_story_acts(payload, progress=None):
    """Acts for every chapter (or only ``chapter_id``).

    The saved plan entry of every scene that is still on the timeline is carried through the rebuild (with its
    new act id), so a locked, manual or accepted-affect mood and the user's spot/cast/notes survive. The next
    scene-plan generation replaces the story fields and keeps those moods; entries for deleted scenes are dropped.
    """
    layer = _normalize_story_layer(payload.get("story_layer") or payload.get("storyLayer") or {})
    chapters = normalize_story_book(layer.get("story_book"))["chapters"]
    if not chapters:
        raise ValueError("Write the story first; acts are made from its chapters.")
    scenes = _scenes(payload)
    if not scenes:
        raise ValueError("Create the timeline scenes first.")
    scene_ids = [_scene_id(scene, index) for index, scene in enumerate(scenes)]
    ranges = _chapter_scene_ranges(layer, chapters, scene_ids)
    only = str(payload.get("chapter_id") or "").strip()
    if only and only not in {chapter["id"] for chapter in chapters}:
        raise ValueError(f"Chapter '{only}' is not in the story book.")
    timed_notes = story_arc_timeline_notes({"scenes": [
        {**scene, "scene_number": index + 1} for index, scene in enumerate(scenes)
    ], "timeline_markers": payload.get("timeline_markers") or []})
    settings = _settings_by_id(layer)
    cast_text = cast_lines(payload)
    cast_ids = _cast_ids_by_name(payload)
    kept = {}
    for act in (layer.get("story_acts") or []) if only else []:  # a full rebuild replaces every chapter's acts
        kept.setdefault(act["chapter_id"], []).append(act)
    built = {}
    run_info = {}
    todo = [i for i, chapter in enumerate(chapters) if ranges[i] and (not only or chapter["id"] == only)]
    for step, index in enumerate(todo):
        chapter = chapters[index]
        first, last = ranges[index]
        if progress:
            progress(step, len(todo), chapter["title"])
        chapter_notes = [
            {**note, "scene_numbers": [n for n in note["scene_numbers"] if first <= n <= last]}
            for note in timed_notes if any(first <= n <= last for n in note["scene_numbers"])
        ]
        proposals = []
        if last > first:
            instruction = story_acts_instruction(
                chapter_number=index + 1,
                chapter_title=chapter["title"],
                setting_name=(settings.get(chapter["setting_id"]) or {}).get("name", ""),
                chapter_text="\n\n".join(chapter["paragraphs"]),
                scenes_text="\n".join(
                    _scene_line(n, scenes[n - 1], chapter_notes, with_notes=False) for n in range(first, last + 1)
                ),
                cast_text=cast_text,
                notes_text="\n".join(
                    f"- scenes {note['scene_numbers'][0]}-{note['scene_numbers'][-1]}: {note['note']}"
                    for note in chapter_notes if note["scene_numbers"]
                ),
                target_acts=max(1, round((last - first + 1) / 4)),
                places_text=user_places_text(payload),
                made_places_text=made_places_text(payload, chapter["setting_id"]),
                template=story_template(payload, "story_mode_acts"),
            )
            brief = _creative_defaults(payload.get("scene_defaults"), _CREATIVE_DEFAULT_KEYS)
            if brief:
                instruction += ("\n\nPRODUCTION CREATIVE BRIEF (defaults, not a substitute for the story): "
                                + brief + "\nUse this to shape the act's visual and dramatic opportunities; "
                                "do not prescribe individual camera shots or repeat the brief verbatim.")
            try:
                raw, run_info = _run(payload, instruction, label="Story Mode Acts", max_new_tokens=2400,
                                     temperature=0.4, json_schema=STORY_ACTS_SCHEMA)
                proposals = _parse(raw, "acts")
            except Exception as error:  # a failed chapter falls back to one act per paragraph
                print(f"[VRGDG Story Mode] Acts for chapter {index + 1} fell back to paragraphs: {error}")
        by_start = {}
        for item in proposals:
            try:
                by_start.setdefault(int(item.get("first_scene")), item)
            except (TypeError, ValueError):
                continue
        if by_start:
            act_ranges = repair_act_ranges([(start, None) for start in by_start], first, last)
        else:
            act_ranges = fallback_act_ranges(len(chapter["paragraphs"]), first, last)
        act_ranges = keep_notes_inside_acts(act_ranges, _note_ranges(chapter_notes))
        acts = []
        for part, (a, b) in enumerate(act_ranges):
            item = by_start.get(a) or {}
            fallback_text = chapter["paragraphs"][min(part, len(chapter["paragraphs"]) - 1)] if chapter["paragraphs"] else ""
            names = [str(name).strip().lower() for name in item.get("cast") or [] if str(name).strip()]
            acts.append({
                "chapter_id": chapter["id"],
                "title": _clean_scene_text(item.get("title") or f"{chapter['title']} - part {part + 1}", 200),
                "summary": _clean_scene_text(item.get("summary") or fallback_text, 2000),
                "cast_ids": [cast_ids[name] for name in names if name in cast_ids],
                "scene_ids": scene_ids[a - 1:b],
            })
        built[chapter["id"]] = acts
    ordered = []
    for chapter in chapters:
        ordered.extend(built.get(chapter["id"], kept.get(chapter["id"], [])))
    story_acts = [{**act, "id": f"act_{index + 1}"} for index, act in enumerate(ordered)]
    # Keep the saved plan entry for every scene that is still on the timeline. Dropping entries for rebuilt
    # scenes would erase a locked, manual or accepted-affect mood (and the user's spot/cast/notes) before the
    # scene plan is generated again; the next plan step replaces the story fields and keeps those moods.
    existing_scene_ids = set(scene_ids)
    act_by_scene = {sid: act["id"] for act in story_acts for sid in act["scene_ids"]}
    plan = [
        {**entry, "act_id": act_by_scene.get(entry["scene_id"], "")}
        for entry in layer.get("story_scene_plan") or []
        if isinstance(entry, dict) and str(entry.get("scene_id") or "") in existing_scene_ids
    ]
    if progress:
        progress(len(todo), len(todo), "done")
    return {
        "story_layer": {"story_acts": story_acts, "story_scene_plan": plan},
        "runner": run_info.get("runner", ""),
        "used_model": run_info.get("used_model", ""),
    }


def _default_performance(scene):
    lyric = _clean_scene_text(scene.get("lyrics") or scene.get("lyric_text") or "", 300)
    return "instrumental" if scene.get("lyric_instrumental") or not lyric else "singing"


def style_performance(performance, style):
    """A scene performance that fits the video style: spoken never sings, story only never sings or speaks."""
    if style == "spoken" and performance == "singing":
        return "speaking"
    if style == "story_only" and performance in ("singing", "speaking"):
        return "no_lip_sync"
    return performance


def _snap_to_made_place(made_cards, spot):
    """The made place card a spot names (``Kitchen`` for ``The kitchen``). When place cards exist and none fits, the
    spot is left blank, so the scene takes the spot before it: the plan never adds a place of its own."""
    place = match_user_place(made_cards, spot) if spot and made_cards else None
    if place:
        return place[0]
    return "" if made_cards else spot


def affect_evidence_for_scenes(payload, scenes, scene_ids):
    """Story Build evidence per scene id, or ``{}`` when the project did not opt in or has no valid evidence.

    The loader validates the project folder again with the non-creating helper and aggregates in memory over the
    request payload's exact scene ranges, so an unsaved realignment cannot reuse an observation from different
    boundaries. A missing/invalid folder, a disabled preference, no current analysis or corrupt records yield no
    evidence rather than an error or an arbitrary read.
    """
    folder = str(payload.get("project_folder") or payload.get("projectFolder") or "").strip()
    if not folder:
        return {}
    ranges = [
        {
            "scene_id": scene_id,
            "start": _seconds(scene.get("timeline_start", scene.get("start"))),
            "end": _seconds(scene.get("timeline_end", scene.get("end"))),
        }
        for scene_id, scene in zip(scene_ids, scenes)
    ]
    from ..builder import audio_affect as affect_store  # lazy: Story Mode imports stay light
    evidence = affect_store.scene_affect_evidence(folder, ranges)
    if not evidence:
        return {}
    try:
        from ..builder import audio_affect_lyrics
        alignment = audio_affect_lyrics.build_lyric_alignment(folder)
    except Exception:  # approved timing is optional; ordinary scene evidence must still work
        return evidence
    if not alignment.get("available"):
        return evidence
    for shell in alignment.get("scenes") or []:
        entry = evidence.get(str(shell.get("scene_id") or ""))
        if entry is None:
            continue
        cues = []
        for cue in alignment.get("cues") or []:
            if cue.get("cue_id") not in set(shell.get("cue_ids") or []):
                continue
            observation = str((cue.get("evidence") or {}).get("observation_text") or "").strip()
            if not observation:
                continue
            cues.append({
                "text": str(cue.get("text") or ""),
                "start_us": int(cue.get("start_us") or 0),
                "end_us": int(cue.get("end_us") or 0),
                "observation_text": observation,
            })
            if len(cues) >= 2:
                break
        if cues:
            entry["lyric_cues"] = cues
    return evidence


def _affect_line(evidence):
    lines = [str((evidence or {}).get("observation_text") or "").strip()]
    for cue in (evidence or {}).get("lyric_cues") or []:
        observation = str(cue.get("observation_text") or "").strip()
        if observation:
            lines.append(f"Approved lyric “{str(cue.get('text') or '')}”: {observation}")
    return "\n".join(line for line in lines if line)


def vocal_mode_evidence_for_scenes(payload, scenes, scene_ids):
    """Measured singing-vs-speaking evidence per scene id, or ``{}`` when unavailable.

    The project must have opted in to this evidence, the saved main audio must still match the analysis, and
    the request payload's own scene ranges are used, so an unsaved realignment cannot reuse an observation
    from different boundaries. A missing folder, opt-out, absent or stale analysis, unavailable provider or
    corrupt record yields no evidence instead of an error or an arbitrary read.
    """
    folder = str(payload.get("project_folder") or payload.get("projectFolder") or "").strip()
    if not folder:
        return {}
    ranges = [
        {
            "scene_id": scene_id,
            "start": _seconds(scene.get("timeline_start", scene.get("start"))),
            "end": _seconds(scene.get("timeline_end", scene.get("end"))),
        }
        for scene_id, scene in zip(scene_ids, scenes)
    ]
    from ..builder import audio_affect_speech as vocal_mode  # lazy: Story Mode imports stay light

    return vocal_mode.evidence_for_ranges(folder, ranges)


def _vocal_mode_line(evidence):
    """The scene-line fragment for one scene's measured vocal mode, or ``""`` when nothing is measured."""
    if not evidence:
        return ""
    from ..builder import audio_affect_speech as vocal_mode

    return vocal_mode.plan_line(evidence)


def _preserve_mood(old):
    """Whether a replan must keep the accepted mood: the user locked it, or set it by hand/accepted affect."""
    return normalize_mood_source(old.get("mood_source")) in ("manual", "affect") or old.get("mood_locked") is True


def _replanned_mood_fields(old, item):
    """The mood and its metadata for one replanned scene (see ``preserved_mood_fields``)."""
    return preserved_mood_fields(old, item.get("mood"))


def build_story_scene_plan(payload, progress=None):
    """A plan entry for every scene of every act (or only ``act_id``), with spots kept for at least
    ``spot_min_scenes`` scenes in a row."""
    layer = _normalize_story_layer(payload.get("story_layer") or payload.get("storyLayer") or {})
    chapters = normalize_story_book(layer.get("story_book"))["chapters"]
    scenes = _scenes(payload)
    scene_ids = [_scene_id(scene, index) for index, scene in enumerate(scenes)]
    acts = layer.get("story_acts") or []
    if not acts:
        raise ValueError("Create the acts first; the scene plan is written act by act.")
    problems = validate_story_acts(acts, chapters, scene_ids)
    if problems:
        raise ValueError("The acts do not match the timeline. Rebuild or fix the acts first: " + " ".join(problems))
    only = str(payload.get("act_id") or "").strip()
    if only and only not in {act["id"] for act in acts}:
        raise ValueError(f"Act '{only}' does not exist.")
    # Replan only these scenes (Scenes tab, scene by scene). The LLM still sees the whole act; other scenes keep their plan.
    only_scenes = {str(item) for item in payload.get("scene_ids") or [] if str(item).strip()}
    try:
        spot_min = max(1, int(payload.get("spot_min_scenes") or layer.get("story_spot_min_scenes")
                              or DEFAULT_SPOT_MIN_SCENES))
    except (TypeError, ValueError):
        spot_min = DEFAULT_SPOT_MIN_SCENES
    number_by_id = {sid: index + 1 for index, sid in enumerate(scene_ids)}
    timed_notes = story_arc_timeline_notes({"scenes": [
        {**scene, "scene_number": index + 1} for index, scene in enumerate(scenes)
    ], "timeline_markers": payload.get("timeline_markers") or []})
    settings = _settings_by_id(layer)
    chapter_by_id = {chapter["id"]: chapter for chapter in chapters}
    guidance = story_mode_lyric_guidance(layer.get("lyric_story_strength", 5))
    cast_text = cast_lines(payload)
    # The scene cast comes only from the story cast; names are matched without case.
    names_by_id = {subject["id"]: subject["name"] for subject in story_cast(payload) if subject.get("id")}
    ids_by_name = {name.lower(): cid for cid, name in names_by_id.items()}
    main = main_cast(payload)
    main_id, main_name = (main.get("id", ""), main.get("name", "")) if main else ("", "")
    style = normalize_story_video_style(layer.get("story_video_style"))
    plan = {entry["scene_id"]: dict(entry) for entry in layer.get("story_scene_plan") or []}
    scene_note_updates = {}
    scene_note_warnings = []
    # Only when the project opted in and valid evidence exists for a scene. The loader never reads another
    # project's folder and returns nothing for a missing/invalid one.
    affect_evidence = affect_evidence_for_scenes(payload, scenes, scene_ids)
    # Measured singing-vs-speaking evidence, loaded only when the project opted in and the analysis still
    # describes the saved main audio. Independent of the affect opt-in.
    vocal_mode_evidence = vocal_mode_evidence_for_scenes(payload, scenes, scene_ids)
    run_info = {}
    todo = [act for act in acts if not only or act["id"] == only]
    for step, act in enumerate(todo):
        if progress:
            progress(step, len(todo), act["title"] or act["id"])
        chapter = chapter_by_id[act["chapter_id"]]
        setting_name = (settings.get(chapter["setting_id"]) or {}).get("name", "")
        made_cards = made_place_cards(payload, chapter["setting_id"])
        numbers = sorted(number_by_id[sid] for sid in act["scene_ids"])
        act_names = [names_by_id[cid] for cid in act.get("cast_ids") or [] if cid in names_by_id]
        previous_spot = ""
        if numbers[0] > 1:
            previous_spot = (plan.get(scene_ids[numbers[0] - 2]) or {}).get("spot", "")
        chapter_scene_ids = {sid for other in acts if other["chapter_id"] == act["chapter_id"] for sid in other["scene_ids"]}
        known_spots = sorted({entry["spot"] for sid, entry in plan.items() if sid in chapter_scene_ids and entry.get("spot")})
        # Evidence for this act only decides whether its instruction text is added, and fills each scene's line.
        act_evidence = {number: affect_evidence.get(scene_ids[number - 1]) for number in numbers}
        has_affect_evidence = any(act_evidence.values())
        act_vocal_mode = {number: vocal_mode_evidence.get(scene_ids[number - 1]) for number in numbers}
        # Only the scenes with a usable measurement add a line, and the instruction is added only when at
        # least one line exists, so an act of short or unmeasured scenes keeps the prior prompt text.
        act_vocal_lines = {number: _vocal_mode_line(act_vocal_mode.get(number)) for number in numbers}
        has_vocal_mode_evidence = any(act_vocal_lines.values())
        instruction = story_scene_plan_instruction(
            act_title=act["title"],
            act_summary="\n".join(filter(None, [act["summary"], act_user_text(act)])),
            setting_name=setting_name,
            chapter_text="\n\n".join(chapter["paragraphs"]),
            scenes_text="\n".join(
                _scene_line(n, scenes[n - 1], timed_notes, with_notes=True,
                            affect_line=_affect_line(act_evidence.get(n)),
                            vocal_mode_line=act_vocal_lines.get(n) or "")
                + _user_direction(plan.get(scene_ids[n - 1]) or {}, names_by_id)
                for n in numbers
            ),
            cast_text=cast_text,
            spot_min_scenes=spot_min,
            previous_spot=previous_spot,
            lyric_guidance=guidance,
            known_spots=", ".join(known_spots),
            video_style=style,
            act_cast=", ".join(act_names),
            main_name=main_name,
            places_text=user_places_text(payload),
            made_places_text=made_places_text(payload, chapter["setting_id"]),
            template=story_template(payload, "story_mode_scene_plan"),
            affect_instruction=STORY_AFFECT_EVIDENCE_INSTRUCTION if has_affect_evidence else "",
            vocal_mode_instruction=STORY_VOCAL_MODE_EVIDENCE_INSTRUCTION if has_vocal_mode_evidence else "",
        )
        default_brief = _creative_defaults(payload.get("scene_defaults"), _PLAN_DEFAULT_KEYS)
        scene_briefs = []
        for number in numbers:
            scoped = _creative_defaults(scenes[number - 1].get("scene_defaults"), _PLAN_DEFAULT_KEYS)
            if scoped:
                scene_briefs.append(f"Scene {number}: {scoped}")
        if default_brief or scene_briefs:
            instruction += ("\n\nSCENE DEFAULTS: " + (default_brief or "(not supplied)")
                            + "\nPer-scene saved values (where supplied, use instead of project defaults):\n"
                            + "\n".join(scene_briefs)
                            + "\nInterpret these as a creative brief, not boilerplate. In each scene's director, "
                            "video and planning notes, give concrete, scene-specific direction as relevant. "
                            "Preserve explicit scene direction and project rules; do not let a camera-flow default "
                            "force a wide shot during a vocal cue requiring close framing. Adapt effects and cuts "
                            "to the scene's duration and action; do not obscure a visible singer's mouth.")
        replies = {}
        try:
            raw, run_info = _run(payload, instruction, label="Story Mode Scene Plan", max_new_tokens=5000,
                                 temperature=0.5, json_schema=STORY_SCENE_PLAN_SCHEMA)
            for item in _parse(raw, "scenes"):
                try:
                    replies.setdefault(int(item.get("scene")), item)
                except (TypeError, ValueError):
                    continue
        except Exception as error:  # the act keeps a plan built from its summary
            print(f"[VRGDG Story Mode] Scene plan for {act['id']} fell back to the act summary: {error}")
        for number in numbers:
            if only_scenes and scene_ids[number - 1] not in only_scenes:
                continue
            scene = scenes[number - 1]
            item = replies.get(number) or {}
            note_names = ("director_note", "video_note", "planning_note")
            if all(isinstance(item.get(key), str) and item[key].strip() for key in note_names):
                scene_note_updates[scene_ids[number - 1]] = {
                    "timeline_note": _clean_scene_text(item["director_note"], 4000),
                    "i2v_notes": _clean_scene_text(item["video_note"], 3000),
                    "notes": _clean_scene_text(item["planning_note"], 4000),
                }
            else:
                scene_note_warnings.append(f"Scene {number}: generated notes were missing or incomplete; existing notes retained.")
            performance = normalize_plan_performance(item.get("performance") or _default_performance(scene))
            # A resolved measurement is a real scene-planning input, not just a suggestion the LLM may ignore.
            # Mixed/unknown results carry no hint; explicitly selected manual performances are preserved below.
            measured_performance = str((vocal_mode_evidence.get(scene_ids[number - 1]) or {}).get("performance_hint") or "")
            if measured_performance in ("singing", "speaking", "instrumental"):
                performance = measured_performance
            performance = style_performance(performance, style)
            if scene.get("lyric_instrumental") or (_default_performance(scene) == "instrumental" and not measured_performance):
                performance = "instrumental"
            sources = list(_scene_notes(scene))
            if any(number in note.get("scene_numbers") or [] for note in timed_notes):
                sources.append("timeline")
            old = plan.get(scene_ids[number - 1]) or {}
            # A performance the user chose in the Scenes tab is theirs: a replan keeps it, and the measured
            # vocal-mode evidence never rewrites it (it only informs the prompt the LLM answers from).
            performance_fields = preserved_performance_fields(old, performance)
            vocal_override = str(scene.get("vocal_mode_override") or "").strip()
            if vocal_override in ("singing", "speaking", "no_lip_sync", "instrumental") and old.get("performance_mode_source") != "manual":
                performance_fields = {"performance_mode": vocal_override, "performance_mode_source": "manual"}
            # A continuation the user set by hand survives a replan, with its direction.
            manual = old.get("continuation_source") == "manual"
            # So does a cast the user set by hand. Otherwise the story's cast: names from the cast list only.
            if old.get("cast_source") == "manual":
                scene_cast, cast_source = list(old.get("cast_ids") or []), "manual"
            else:
                scene_cast = [ids_by_name[name] for name in _names(item.get("cast")) if name in ids_by_name]
                scene_cast = (list(dict.fromkeys(scene_cast))
                              or [cid for cid in act.get("cast_ids") or [] if cid in names_by_id]
                              or ([main_id] if main_id else []))
                cast_source = "story"
            performer = ids_by_name.get(str(item.get("performer") or "").strip().lower(), "")
            if performer not in scene_cast:
                performer = ""
            # Singers the user ticked survive a replan, as long as they are still in the scene.
            if old.get("performer_source") == "manual":
                performers = [cid for cid in old.get("performer_ids") or [] if cid in scene_cast]
                performer_source = "manual"
            else:
                performers = [performer] if performer else []
                performer_source = ""
            plan[scene_ids[number - 1]] = {
                "scene_id": scene_ids[number - 1],
                "act_id": act["id"],
                "story_slice": _clean_scene_text(item.get("story_slice") or act["summary"], 1200),
                "spot": _snap_to_made_place(made_cards, _clean_scene_text(item.get("spot") or "", 160)),
                **_replanned_mood_fields(old, item),
                **performance_fields,
                "note_sources": sources,
                "continues_previous": bool(old.get("continues_previous")) if manual else False,
                "continuation_source": "manual" if manual else "",
                "llm_continues": item.get("continues") is True,
                "continuation_direction": old.get("continuation_direction", "") if manual
                else _clean_scene_text(item.get("continuation") or "", 600),
                "cast_ids": scene_cast,
                "performer_ids": performers,
                "performer_id": performers[0] if performers else "",
                "performer_source": performer_source,
                "interaction": _clean_scene_text(item.get("interaction") or "", 600) if len(scene_cast) > 1 else "",
                "cast_source": cast_source,
                "user_note": old.get("user_note", ""),
            }
    # Spots are kept for a minimum run inside each chapter. Scenes with a user note, and (when only one act was
    # rebuilt) scenes outside that act, keep their spot.
    rebuilt = {sid for act in todo for sid in act["scene_ids"] if not only_scenes or sid in only_scenes}
    for chapter in chapters:
        ids = [sid for act in acts if act["chapter_id"] == chapter["id"] for sid in act["scene_ids"]]
        ids = [sid for sid in sorted(ids, key=number_by_id.get) if sid in plan]
        if not ids:
            continue
        locked = {i for i, sid in enumerate(ids) if plan[sid]["note_sources"] or sid not in rebuilt}
        spots = enforce_spot_runs([plan[sid]["spot"] for sid in ids], spot_min, locked)
        # A scene with no usable spot takes the setting, else the first place already made (loaded or built), and
        # only then the act title, so a card is never named "Act 1" while real place cards exist.
        made = made_place_cards(payload, chapter["setting_id"])
        fallback_spot = (settings.get(chapter["setting_id"]) or {}).get("name", "") or (made[0][0] if made else "") or chapter["title"]
        for sid, spot in zip(ids, spots):
            plan[sid]["spot"] = spot or fallback_spot
    timeline = [{"id": sid, "start": _seconds(scene.get("timeline_start", scene.get("start"))),
                 "end": _seconds(scene.get("timeline_end", scene.get("end")))} for sid, scene in zip(scene_ids, scenes)]
    ordered = resolve_story_continuations([plan[sid] for sid in scene_ids if sid in plan], timeline, acts,
                                          layer.get("story_continuation_mode"))
    if progress:
        progress(len(todo), len(todo), "done")
    return {
        "story_layer": {"story_scene_plan": ordered},
        "scene_note_updates": scene_note_updates,
        "scene_note_warnings": scene_note_warnings,
        "runner": run_info.get("runner", ""),
        "used_model": run_info.get("used_model", ""),
    }


def build_affect_suggestions(payload, progress=None, runner=None):
    """Optional per-scene mood suggestions from observed audio affect, for one act (``act_id``).

    This is a separate producer from ``build_story_scene_plan``: it returns only ``scene_id``,
    ``affect_suggestion`` and ``affect_analysis_id`` for the act's scenes and never reads or writes an accepted
    ``mood``, ``mood_source`` or ``mood_locked``. Saving is the caller's job (the client persists the entries
    through its existing ``saveLayer()`` path). Songs without valid evidence return empty suggestions without
    calling the runner.
    """
    layer = _normalize_story_layer(payload.get("story_layer") or payload.get("storyLayer") or {})
    scenes = _scenes(payload)
    scene_ids = [_scene_id(scene, index) for index, scene in enumerate(scenes)]
    acts = layer.get("story_acts") or []
    if not acts:
        raise ValueError("Create the acts first; affect suggestions follow the scene plan's acts.")
    act_id = str(payload.get("act_id") or "").strip()
    if not act_id:
        raise ValueError("act_id is required: affect suggestions are made one act at a time.")
    act = next((item for item in acts if item.get("id") == act_id), None)
    if not act:
        raise ValueError(f"Act '{act_id}' does not exist.")
    number_by_id = {sid: index + 1 for index, sid in enumerate(scene_ids)}
    numbers = sorted(number_by_id[sid] for sid in act.get("scene_ids") or [] if sid in number_by_id)
    if not numbers:
        raise ValueError("This act has no scenes on the timeline.")
    timed_notes = story_arc_timeline_notes({"scenes": [
        {**scene, "scene_number": index + 1} for index, scene in enumerate(scenes)
    ], "timeline_markers": payload.get("timeline_markers") or []})
    plan = {entry["scene_id"]: dict(entry) for entry in layer.get("story_scene_plan") or []}
    affect_evidence = affect_evidence_for_scenes(payload, scenes, scene_ids)
    act_evidence = {number: affect_evidence.get(scene_ids[number - 1]) for number in numbers}
    entries = [
        {
            "scene_id": scene_ids[number - 1],
            "affect_suggestion": "",
            "affect_analysis_id": "",
        }
        for number in numbers
    ]
    run_info = {}
    if not any(act_evidence.values()):
        return {
            "story_layer": {"story_scene_plan": entries},
            "entries": entries,
            "scene_affect": {},
            "suggestions": [],
            "called": False,
            "reason": "No valid observed audio affect evidence exists for this act. Nothing was suggested.",
            "runner": "",
            "used_model": "",
        }
    guidance = story_mode_lyric_guidance(layer.get("lyric_story_strength", 5))
    names_by_id = {subject["id"]: subject["name"] for subject in story_cast(payload) if subject.get("id")}
    instruction = affect_suggestion_instruction(
        act_title=act["title"],
        act_summary="\n".join(filter(None, [act.get("summary", ""), act_user_text(act)])),
        scenes_text="\n".join(
            _scene_line(n, scenes[n - 1], timed_notes, with_notes=True,
                        affect_line=_affect_line(act_evidence.get(n)))
            + _user_direction(plan.get(scene_ids[n - 1]) or {}, names_by_id)
            for n in numbers
        ),
        cast_text=cast_lines(payload),
        lyric_guidance=guidance,
    )
    replies = {}
    if progress:
        progress(0, 1, act["title"] or act["id"])
    call = runner or _run
    try:
        raw, run_info = call(payload, instruction, label="Story Mode Affect Suggestion", max_new_tokens=1200,
                             temperature=0.4, json_schema=AFFECT_SUGGESTION_SCHEMA)
        for item in _parse(raw, "suggestions"):
            try:
                replies.setdefault(int(item.get("scene")), item)
            except (TypeError, ValueError):
                continue
    except Exception as error:  # a failed suggestion step leaves every suggestion empty
        print(f"[VRGDG Story Mode] Affect suggestion for {act_id} fell back to empty suggestions: {error}")
    for index, number in enumerate(numbers):
        evidence = act_evidence.get(number)
        if not evidence:
            continue
        suggestion = _clean_scene_text((replies.get(number) or {}).get("suggestion") or "", 200)
        if suggestion:
            entries[index]["affect_suggestion"] = suggestion
            entries[index]["affect_analysis_id"] = str(evidence.get("analysis_id") or "")
    if progress:
        progress(1, 1, "done")
    return {
        "story_layer": {"story_scene_plan": entries},
        "entries": entries,
        "scene_affect": {scene_ids[number - 1]: str(evidence.get("observation_text") or "")
                         for number, evidence in act_evidence.items() if evidence},
        "suggestions": [
            {"scene": number, "suggestion": (replies.get(number) or {}).get("suggestion", "")}
            for number in sorted(replies)
        ],
        "called": True,
        "reason": "",
        "runner": run_info.get("runner", ""),
        "used_model": run_info.get("used_model", ""),
    }


def rewrite_act_summary(payload):
    """Rewrite one act's description (``act_id``) so it matches the scenes planned for it and the user's own words.

    Returns the story layer's ``story_acts`` with only that act's summary changed. Saving is the caller's job.
    """
    layer = _normalize_story_layer(payload.get("story_layer") or payload.get("storyLayer") or {})
    acts = layer.get("story_acts") or []
    act_id = str(payload.get("act_id") or "").strip()
    act = next((item for item in acts if item["id"] == act_id), None)
    if not act:
        raise ValueError(f"Act '{act_id}' does not exist.")
    scenes = _scenes(payload)
    scene_ids = [_scene_id(scene, index) for index, scene in enumerate(scenes)]
    number_by_id = {sid: index + 1 for index, sid in enumerate(scene_ids)}
    plan = {entry["scene_id"]: entry for entry in layer.get("story_scene_plan") or []}
    names_by_id = {subject["id"]: subject["name"] for subject in story_cast(payload) if subject.get("id")}
    lines = []
    for sid in sorted((sid for sid in act["scene_ids"] if sid in plan), key=lambda sid: number_by_id.get(sid, 0)):
        entry = plan[sid]
        who = ", ".join(names_by_id[cid] for cid in entry.get("cast_ids") or [] if cid in names_by_id)
        line = f"Scene {number_by_id.get(sid, '?')} ({entry.get('spot') or 'no spot'}"
        line += f"; {who})" if who else ")"
        lines.append(f"{line}: {entry.get('story_slice', '')}" + (f" {entry['interaction']}" if entry.get("interaction") else ""))
    if not lines:
        raise ValueError("Plan the scenes of this act first.")
    chapters = {chapter["id"]: chapter for chapter in normalize_story_book(layer.get("story_book"))["chapters"]}
    setting = (_settings_by_id(layer).get((chapters.get(act["chapter_id"]) or {}).get("setting_id", "")) or {}).get("name", "")
    instruction = story_act_summary_instruction(
        act_title=act["title"], setting_name=setting, scenes_text="\n".join(lines), user_text=act_user_text(act),
        cast_text=cast_lines(payload), old_summary=act["summary"],
    )
    raw, run_info = _run(payload, instruction, label="Story Mode Act Description", max_new_tokens=700,
                         temperature=0.5, json_schema=STORY_ACT_SUMMARY_SCHEMA)
    summary = _clean_scene_text(_extract_summary(raw), 2000)
    if not summary:
        raise ValueError("The LLM did not return a description. Try again.")
    updated = [{**item, "summary": summary} if item["id"] == act_id else item for item in acts]
    return {
        "story_layer": {"story_acts": updated},
        "summary": summary,
        "runner": run_info.get("runner", ""),
        "used_model": run_info.get("used_model", ""),
    }


def _extract_summary(raw):
    """The ``summary`` text from a JSON reply, or the plain reply when the model skipped the JSON."""
    data = _extract_json_object_from_text(raw)
    if isinstance(data, dict) and str(data.get("summary") or "").strip():
        return str(data["summary"])
    return "" if str(raw or "").lstrip().startswith("{") else str(raw or "")
