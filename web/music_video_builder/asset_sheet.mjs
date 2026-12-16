// The first view is the ordinary card image. Other angles stay on that card,
// never in the cast or location lists, so mappings survive a new sheet.
const profile = ["Profile", "True 90-degree profile facing frame right. Show one eye, nose, jaw and ear."];
const cast = [
  ["Main portrait", "Eye-level frontal portrait, head and shoulders, relaxed mouth, unobstructed facial features."],
  ["Left three-quarter", "Head and shoulders, face angled 35 degrees toward frame left. Both eyes visible."],
  profile,
  ["Full length", "Full-length standing view, head to feet in frame, relaxed arms, entire outfit visible."],
  ["Rear view", "Full-length view from behind, facing away. Show hair, clothing and footwear from the back."],
];
// Preserve the old right three-quarter image and slot when opening a four-view sheet.
const legacyCast = [...cast, profile];
legacyCast[2] = ["Right three-quarter", "Head and shoulders, face angled 35 degrees toward frame right. Both eyes visible."];
const places = [
  ["Establishing view", "Wide establishing view at eye level. Show the full layout and principal landmarks."],
  ["Reverse angle", "From the opposite end looking back toward the original camera position. Show the previously unseen entrance side and approach. The original focal point is behind the camera."],
  ["Side angle", "Turn 90 degrees to face the right side square on. Medium shot of one section in flat frontal elevation, straight horizontal lines, no view down the length of the space."],
  ["Architectural detail", "Extreme close-up of a single junction between two materials. Fill the frame with surface texture, edges and signs of wear. Shallow focus, no overview or horizon."],
];
// Each angle gets a different guide and noise pattern. Guide coordinates
// are fractions of the establishing image, never crops of previous outputs.
const placeGuides = [
  null,
  // Swap the outer edges and omit the far wall. Mirroring the full frame
  // would leave the forward landmark squarely in the reverse shot.
  { regions: [[0.8, 0, 0.2, 1], [0, 0, 0.2, 1]], megapixels: 0.065 },
  { region: [0.55, 0, 0.45, 1], megapixels: 0.18 },
  { region: [0.52, 0.32, 0.24, 0.38], megapixels: 0.28 },
];

export function sheetGeneration(card, kind, index, seed) {
  const guide = sheetType(card, kind) === "location" ? placeGuides[index] : null;
  return { guide, seed: (seed + (guide ? index * 1009 : 0)) >>> 0 };
}

const objects = [
  ["Front", "Straight-on view of the complete design."], ["Side", "Side view of the complete design."],
  ["Reverse", "Rear view of the complete design."], ["Detail", "Close detail of the distinctive materials and shapes."],
];

export function sheetType(card, kind) {
  if (kind === "location") return "location";
  const type = card.reference_type || "character";
  if (type === "animal") return "creature";
  if (type === "environment") return "location";
  return ["character", "creature", "prop", "object", "outfit", "vehicle", "style"].includes(type) ? type : "object";
}

// Name the visible destination of a reverse shot. Repeating the place name
// alone (especially "theatre") tends to bring its focal point back in front.
function reverseDirection(card) {
  const context = [card.name, card.description].join(" ");
  if (/\b(auditorium|theat(?:er|re)|concert hall|performance hall|proscenium)\b/i.test(context)) {
    return "Performer’s eye view looking out over the audience area toward the rear entrance doors. Fronts of empty chairs face the lens on both sides of a central aisle. The aisle ends at closed double doors in a plain back wall. Elevated camera looking slightly down. The performance platform is underfoot and the curtains are behind the camera.";
  }
  const name = String(card.name || "").trim();
  return name ? places[1][1] + " Location: " + name + "." : places[1][1];
}

export function sheetViews(card, kind) {
  const type = sheetType(card, kind);
  const third = card.sheet_views?.[2];
  const legacy = third?.key === "right" || (!third?.key && (third?.path || third?.direction));
  const people = ["character", "creature"].includes(type);
  const layout = type === "location" ? places : people ? (legacy ? legacyCast : cast) : objects;
  const keys = type === "location" ? ["establishing", "reverse", "side", "detail"]
    : people ? ["portrait", "angle", legacy ? "right" : "profile", "full", "rear", "profile"] : [];
  return layout.map(([label, direction], index) => {
    const saved = card.sheet_views?.[index];
    const image = index ? saved : card.image;
    return { label, key: keys[index], direction: saved?.direction || (layout === places && index === 1 ? reverseDirection(card) : direction), selected: saved?.selected !== false,
      path: image?.path || "", data: image?.data || "" };
  });
}

export const planFields = {
  location: { north: "North · establishing view", south: "South · reverse view", east: "East · side view",
    west: "West", centre: "Centre", floor: "Ground", overhead: "Overhead" },
  character: { face: "Face and complexion", hair: "Hair · front and back", build: "Build and proportions",
    wardrobe: "Wardrobe · front and back", distinguishing_marks: "Distinctive features and asymmetry" },
};

export function planKind(card, kind) {
  const type = sheetType(card, kind);
  return type === "location" ? type : ["character", "creature"].includes(type) ? "character" : "";
}

export function applyAssetPlan(card, kind, result, viewsOnly = false) {
  const type = planKind(card, kind);
  const plan = viewsOnly ? card.asset_plan : result.plan;
  const views = sheetViews(card, kind);
  const complete = value => typeof value === "string" && value.trim();
  if (!complete(plan?.overview) || !Object.keys(planFields[type]).every(key => complete(plan.details?.[key])) ||
      !views.every(view => complete(result.views?.[view.key]))) throw Error("Incomplete asset plan. No views were changed.");
  // Some models put the stage back in front of a reverse camera even after
  // being given the compass. Correct model output here, before the user edits it.
  const stage = /\b(stage|dais|proscenium)\b/i;
  const { north, south } = plan.details;
  const reverseConflict = type === "location" && stage.test(north) && !stage.test(south) && stage.test(result.views.reverse);
  card.asset_plan = plan;
  card.sheet_views = views.map(({ key }, i) => ({
    ...card.sheet_views?.[i], key,
    direction: key === "reverse" && reverseConflict
      ? "Elevated wide view over the audience area toward the rear entrance. " + south
      : result.views[key].trim(),
  }));
}

// Only the shared design belongs in the story. Sheet framing and instructions
// such as "empty of people" must never direct performances.
export function assetContinuity(card) {
  const plan = card.asset_plan;
  if (!plan?.overview) return card.description;
  return [plan.overview, ...Object.entries(plan.details || {}).filter(([, value]) => value)
    .map(([key, value]) => key.replaceAll("_", " ") + ": " + value)].join("\n");
}

export function sheetPrompt(card, kind, index) {
  const view = sheetViews(card, kind)[index];
  const type = sheetType(card, kind);
  const consistency = type === "location"
    ? "The exact same empty place. Preserve spatial relationships, landmarks, surface wear, light direction, palette and time of day. No people."
    : ["character", "creature"].includes(type)
      ? "One subject only. Preserve the exact identity, facial structure, proportions, hair, markings and clothing. Plain unobtrusive background."
      : "Isolate the same design. Preserve proportions, materials, markings, details and colors.";
  const description = /no image is visible|cannot (?:see|be described)/i.test(card.description) ? "" : card.description;
  if (card.asset_plan?.overview) {
    const { overview, details } = card.asset_plan;
    const visible = { establishing: "north", reverse: "south", side: "east" }[view.key];
    // A free-form overview can mention the far wall. Keep it out of the
    // other angles. Their authored prompts already contain the shared look.
    const boundary = visible && details?.[visible];
    return [view.direction, !index && overview,
      boundary && !view.direction.includes(boundary) && boundary,
      view.key === "reverse" && "Use the first reference on the left and the second on the right. Show one continuous space.",
      view.key === "detail" && "Extreme close-up. Fill the frame with one surface junction.",
      view.key === "rear" && "Show only the back of the subject. Match the clothing of the full-length reference when supplied.",
      type === "location" ? "Empty of people. Match materials and illumination. Follow the specified viewpoint."
        : index ? "Preserve the identity of the first reference. Follow the requested pose and framing." : "One subject, neutral background.",
      "Single photograph, no panels, captions or labels."].filter(Boolean).join("\n");
  }
  if (type === "location" && index === 1) {
    return [
      view.direction,
      "Wide photograph of the previously unseen side of this place. Extend the two sides into one continuous space.",
      "Use the first reference on the left and the second on the right. Match their light, materials, color and age. Empty of people. Single frame, no text.",
    ].join("\n");
  }
  if (type === "location" && index) {
    return [view.direction, "Make a new photograph of " + card.name + ". Use the reference for materials, color, lighting and weather only. Compose the requested view from scratch. Empty of people. Single continuous image, no text."].join("\n");
  }
  return [index ? "Edit the attached image. Change only the camera angle and framing." : card.name,
    view.direction, consistency, description, "One single uninterrupted image, no panels, borders, labels or typography."].filter(Boolean).join("\n");
}

export function sheetSpec(card, kind, name, alias) {
  const type = sheetType(card, kind);
  const role = ["character", "creature"].includes(type) ? "identity" : ["vehicle", "prop"].includes(type) ? "object" : type;
  const paths = sheetViews(card, kind).filter(v => v.selected && v.path).map(v => v.path);
  if (new Set(paths).size < 2 || new Set(paths).size !== paths.length) throw Error("Choose at least two distinct saved views.");
  return { name, type, description: assetContinuity(card) || "", quality: "balanced", overwrite: false,
    parts: [{ id: role, role, alias, label: card.name, description: assetContinuity(card) || "", default: true,
      sources: paths.map(image => ({ image })) }] };
}

// Failed decodes can also produce TV static or horizontal stripes. Use the
// full-size generated preview only. Never reject an artist's uploaded image.
export function sheetImageProblem(pixels, width) {
  if (pixels.every((value, i) => value === pixels[i % 4])) return "blank";
  let vertical = 0, horizontal = 0, stripes = 0;
  const stride = width * 4;
  for (let y = stride; y < pixels.length; y += stride) {
    let row = 0;
    for (let x = y + 4; x < y + stride; x += 4) {
      for (let channel = x; channel < x + 3; channel++) {
        const delta = pixels[channel] - pixels[channel - stride];
        row += delta;
        vertical += Math.abs(delta);
        horizontal += Math.abs(pixels[channel] - pixels[channel - 4]);
      }
    }
    stripes += Math.abs(row);
  }
  const samples = (pixels.length / stride - 1) * (width - 1) * 3;
  if (vertical + horizontal > 70 * samples) return "noisy";
  if (stripes > 2 * samples && (vertical > 2 * horizontal || vertical + horizontal > 20 * samples)) return "striped";
  return "";
}
