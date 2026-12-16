"""Plan a complete asset and all of its still views in one structured LLM call."""
import json

from ..llm.output_checks import _extract_json_object_from_text
from .story_book import _run


_FIELDS = {
    "location": ("north", "south", "east", "west", "centre", "floor", "overhead"),
    "character": ("face", "hair", "build", "wardrobe", "distinguishing_marks"),
}
_VIEWS = {
    "location": {
        "establishing": "Wide master from south looking north. Show the north landmark, west left and east right.",
        "reverse": "From north facing south. Name the SOUTH destination, east left, west right. Omit the north landmark entirely.",
        "side": "From west facing east. Face one section squarely. Show the east landmark, never duplicate the north feature.",
        "detail": "Tight material study of one named feature from the plan. Specify the junction, finish and wear.",
    },
    "character": {
        "portrait": "Straight-on face and shoulders, relaxed closed mouth, unobstructed features.",
        "angle": "Head and shoulders turned about 35 degrees towards frame left, both eyes visible.",
        "right": "Head and shoulders turned about 35 degrees towards frame right, both eyes visible.",
        "full": "Front view standing, entire figure from head to feet including footwear.",
        "rear": "Full-length back view facing away, back of hair and clothing clearly visible, no visible face.",
        "profile": "True 90-degree side profile facing frame right, one eye, nose and jaw silhouette.",
    },
}


def _object(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def _strings(keys):
    return _object({key: {"type": "string"} for key in keys})


def _read(data, key):
    value = data.get(key) if isinstance(data, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing asset field '{key}'. No directions were replaced.")
    return value.strip()


def plan_story_asset(payload):
    asset = payload.get("asset") or {}
    kind = asset.get("kind")
    if kind not in _FIELDS:
        raise ValueError("Choose a character or a location.")
    name = _read(asset, "name")
    keys = _FIELDS[kind]
    views = dict(_VIEWS[kind])
    if kind == "character" and not asset.get("legacy_right"):
        del views["right"]
    current = asset.get("plan") or {}
    views_only = bool(asset.get("views_only"))
    schema = {"views": _strings(views)}
    if views_only:
        plan = {"overview": _read(current, "overview"),
                "details": {k: _read(current.get("details"), k) for k in keys}}
        task = "The following design is fixed. Write only the views.\n" + json.dumps(plan, ensure_ascii=False)
    else:
        schema = {"overview": {"type": "string"}, "details": _strings(keys), **schema}
        task = ("First design the entire asset including the unseen sides. Write a short shared overview with "
                "invariant appearance, palette and light, without camera directions or directional landmarks. "
                "Then write one concrete sentence for each detail and use them to author all views together. "
                "Respect supplied facts. Invent only missing visual details.")
    if kind == "location":
        rules = ("Use a consistent compass within this place. Assign the primary focal point to north. "
                 "Each boundary has its own distinct landmarks. South is what was behind the establishing camera. "
                 "For a performance hall the stage is north and the rear entrance and audience are south. "
                 "For exteriors describe terrain and sky. Each view includes only the features visible in that "
                 "direction. No people. Never put a landmark on two walls.")
    else:
        rules = ("One individual in a neutral setting. Specify facial geometry, skin, eyes, hair front and back, "
                 "proportions, costume front and back, accessories and footwear. Specify asymmetry on the character's "
                 "anatomical left or right regardless of camera. Keep age, identity and outfit consistent. "
                 "For creatures adapt the anatomy naturally. Mention only features visible from each angle.")
    context = {k: str(asset.get(k) or "")[:2400] for k in ("description", "setting", "style", "notes", "story")}
    instruction = (
        f"Design reference photographs of one {kind} named {name}.\n{task}\n{rules}\n"
        f"Source material:\n{json.dumps(context, ensure_ascii=False)}\n"
        "Write each view as an independent still-image prompt of 35-80 words, specifying camera position, "
        "framing, visible features, materials and lighting. No comparisons with other images, no panels, text "
        "or captions. Return one JSON object with exactly the keys in this schema.\n"
        f"{json.dumps(_object(schema))}\nView requirements:\n{json.dumps(views)}"
    )
    raw, _ = _run(payload, instruction, label="Story Mode Asset Views", max_new_tokens=3000,
                  temperature=0.45, json_schema=_object(schema))
    result = _extract_json_object_from_text(raw)
    if not views_only:
        plan = {"overview": _read(result, "overview"),
                "details": {k: _read(result.get("details"), k) for k in keys}}
    prompts = {k: _read(result.get("views"), k) for k in views}
    if len({v.casefold() for v in prompts.values()}) != len(prompts):
        raise ValueError("The model repeated a view. Try generating the views again.")
    return {"plan": plan, "views": prompts}
