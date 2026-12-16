import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";
import { applyAssetPlan, assetContinuity, planFields, sheetGeneration, sheetPrompt, sheetViews, sheetSpec, sheetImageProblem } from "../web/music_video_builder/asset_sheet.mjs";
register("./stub_comfy_loader.mjs", import.meta.url);
globalThis.window = {};
const { normalizeFluxReferenceBuilder } = await import("../web/music_video_builder/reference_data.mjs");

const card = {
  id: "c1", name: "River", description: "Silver hair", reference_type: "character",
  image: { path: "/front.png" }, sheet_alias: "River", sheet_changed: true,
  sheet_views: [{ selected: false }, { path: "/left.png", direction: "Face the light." }, { path: "/right.png" }],
};

test("the primary image can guide the other angles without being packed", () => {
  assert.equal(sheetViews(card, "subject").length, 6);
  assert.match(sheetPrompt(card, "subject", 1), /attached image.*Face the light/s);
  assert.match(sheetPrompt(card, "subject", 1), /Silver hair/);
  assert.doesNotMatch(sheetPrompt({...card, description:"No image is visible."}, "subject", 1), /No image/);
  assert.match(sheetPrompt(card, "subject", 0), /Silver hair/);
  assert.doesNotMatch(sheetPrompt(card, "subject", 0), /attached image/);
  const spec = sheetSpec(card, "subject", "new", "River");
  assert.equal(spec.type, "character");
  assert.equal(spec.overwrite, false);
  assert.equal(spec.parts[0].role, "identity");
  assert.deepEqual(spec.parts[0].sources, [{image:"/left.png"}, {image:"/right.png"}]);
});

test("places use spatial directions and one multi-image location part", () => {
  const location = { name: "Studio", image: card.image, sheet_views: [{}, {path:"/back.png"}] };
  assert.match(sheetPrompt(location, "location", 1), /opposite end/);
  const spec = sheetSpec(location, "location", "studio", "");
  assert.equal(spec.type, "location");
  assert.equal(spec.parts[0].role, "location");
  assert.equal(spec.parts[0].sources.length, 2);
});

test("missing or repeated paths cannot make a multi-view pack", () => {
  for (const path of ["", "/front.png"]) {
    assert.throws(() => sheetSpec({...card, sheet_views:[{}, {path}]}, "subject", "test", ""), /distinct/);
  }
});

test("sheet edits survive normalization and stay on the mapped cards", () => {
  const location = {...card, id:"l1"};
  const data = { subjects:[card], subject_count:1, locations:[location], scene_map:{s:"l1"}, subject_scene_map:{s:["c1"]} };
  const saved = normalizeFluxReferenceBuilder(JSON.parse(JSON.stringify(normalizeFluxReferenceBuilder(data))));
  for (const item of [saved.subjects[0], saved.locations[0]]) {
    assert.equal(item.sheet_alias, "River");
    assert.equal(item.sheet_changed, true);
    assert.deepEqual(sheetViews(item, "subject"), sheetViews(card, "subject"));
  }
  assert.equal(saved.scene_map.s, location.id);
  assert.deepEqual(saved.subject_scene_map.s, [card.id]);
});

test("blank view recovery leaves busy ComfyUI queues alone", async () => {
  const { api } = await import("../../../scripts/api.js");
  const { unloadIdleSheetModels } = await import("../web/music_video_builder/comfy_api.mjs");
  const calls = [];
  let queue = { queue_running: [1] };
  const previous = api.fetchApi;
  api.fetchApi = async (path, options) => {
    calls.push([path, options]);
    return { ok: true, json: async () => queue };
  };
  try {
    assert.equal(await unloadIdleSheetModels(), false);
    queue = { queue_pending: [2] };
    assert.equal(await unloadIdleSheetModels(), false);
    queue = { queue_running: [], queue_pending: [] };
    assert.equal(await unloadIdleSheetModels(), true);
    assert.deepEqual(calls.map(([path]) => path), ["/queue", "/queue", "/queue", "/free"]);
    assert.equal(JSON.parse(calls.at(-1)[1].body).unload_models, true);
  } finally {
    api.fetchApi = previous;
  }
});

test("generated preview checks distinguish solid frames, static, scan lines and smooth gradients", () => {
  const problem = sample => {
    const pixels = new Uint8ClampedArray(64 * 64 * 4);
    for (let i = 0; i < 64 * 64; i++) {
      const value = sample(i % 64, Math.floor(i / 64));
      pixels.set([value, value, value, 255], 4 * i);
    }
    return sheetImageProblem(pixels, 64);
  };
  assert.equal(problem(() => 0), "blank");
  assert.equal(problem((x,y) => ((x + y) % 2) * 128), "noisy");
  assert.equal(problem((x,y) => x + (y % 2) * 15), "striped");
  assert.equal(problem((x,y) => x + y), "");
});

test("place angles vary their visual guides and seeds without carrying over the wide framing", () => {
  const room = {name:"Corridor", description:"Wide enough framing to see the full layout."};
  const shots = [0, 1, 2, 3].map(i => sheetGeneration(room, "location", i, 0xffffffff));
  assert.equal(new Set(shots.map(s => s.seed)).size, 4);
  assert.equal(shots[0].guide, null);
  assert.deepEqual(shots[1].guide.regions, [[0.8, 0, 0.2, 1], [0, 0, 0.2, 1]]);
  assert.ok(shots[2].guide.region[2] < 0.5);
  assert.ok(shots[3].guide.region[2] < shots[2].guide.region[2]);
  assert.match(sheetPrompt(room, "location", 0), /Wide enough framing/);
  for (const i of [1, 2, 3]) {
    assert.doesNotMatch(sheetPrompt(room, "location", i), /Wide enough framing|Preserve spatial relationships/);
    assert.deepEqual(sheetGeneration(card, "subject", i, 99), {guide:null, seed:99});
  }
  assert.match(sheetPrompt(room, "location", 2), /90 degrees/);
  assert.match(sheetPrompt(room, "location", 3), /Extreme close-up/);
  room.sheet_views = [{}, {}, {direction:"Focus on the frosted glass."}];
  assert.match(sheetPrompt(room, "location", 2), /^Focus on the frosted glass/);
});

test("auditorium reverse faces the audience and honors a manually directed back wall", () => {
  const hall = { name: "Industrial Auditorium Theatre", description: "Frontal view of the stage." };
  const prompt = sheetPrompt(hall, "location", 1);
  assert.match(prompt, /empty chairs face the lens/);
  assert.match(prompt, /entrance doors/);
  assert.doesNotMatch(prompt, /Frontal view|Industrial Auditorium Theatre/);
  hall.sheet_views = [{}, {direction:"Look toward the projection booth."}];
  assert.match(sheetPrompt(hall, "location", 1), /^Look toward the projection booth/);
  assert.doesNotMatch(sheetPrompt(hall, "location", 1), /empty chairs/);
  assert.match(sheetPrompt(hall, "location", 0), /Frontal view/);
});

function examplePlan(type, keys) {
  return { plan: { overview: "Shared look", details: Object.fromEntries(Object.keys(planFields[type]).map(k => [k, k + " landmark"])) },
    views: Object.fromEntries(keys.map(k => [k, k + " direction"])) };
}

test("a new character has five slots and a legacy right angle stays distinct from profile", () => {
  const fresh = {id:"fresh", name:"Kit"};
  const keys = ["portrait","angle","profile","full","rear"];
  assert.deepEqual(sheetViews(fresh, "subject").map(v => v.key), keys);
  const result = examplePlan("character", keys);
  applyAssetPlan(fresh, "subject", result);
  assert.match(sheetPrompt(fresh, "subject", 4), /rear direction/);
  const old = structuredClone(card);
  old.sheet_views.push({path:"/body.png"});
  result.views.right = "right direction";
  applyAssetPlan(old, "subject", result);
  const saved = normalizeFluxReferenceBuilder({subjects:[fresh,old],subject_count:2});
  assert.equal(sheetViews(saved.subjects[0], "subject").length,5);
  const views = sheetViews(saved.subjects[1], "subject");
  assert.equal(views[2].key, "right");
  assert.equal(views[2].path, "/right.png");
  assert.equal(views[3].path, "/body.png");
  assert.equal(views[5].key, "profile");
  assert.equal(views[0].selected, false);
  assert.match(assetContinuity(saved.subjects[0]), /wardrobe landmark/);
});

test("location design guides each viewpoint without copying the opposite wall or losing user work", () => {
  const place = {id:"l",name:"Hall",description:"Original wide view of stage",image:{path:"/stage.png"},
    sheet_views:[{}, {path:"/back.png",selected:false}], refmod:{name:"Linked"}};
  const result = examplePlan("location", ["establishing","reverse","side","detail"]);
  applyAssetPlan(place,"location",result);
  const saved = normalizeFluxReferenceBuilder({locations:[place]}).locations[0];
  assert.equal(saved.description,place.description);
  assert.equal(saved.sheet_views[1].path,"/back.png");
  assert.equal(saved.sheet_views[1].selected,false);
  assert.equal(saved.refmod.name,"Linked");
  saved.asset_plan.details.south = "Blue exit doors";
  applyAssetPlan(saved,"location",{views:{...result.views,reverse:"See the doors"}},true);
  assert.match(sheetPrompt(saved,"location",1), /See the doors.*Blue exit doors/s);
  assert.doesNotMatch(sheetPrompt(saved,"location",1), /north landmark|wide view/);
  assert.match(assetContinuity(saved),/north landmark.*Blue exit doors/s);
  assert.doesNotMatch(assetContinuity(saved),/direction|See the doors/);
  const before = structuredClone(saved);
  assert.throws(() => applyAssetPlan(saved,"location",{views:{}},true));
  assert.deepEqual(saved,before);
});

test("the reverse excludes a stage that the model put on the opposite wall", () => {
  const hall = {name:"Hall"};
  const result = examplePlan("location", ["establishing","reverse","side","detail"]);
  result.plan.overview = "A stage with red curtains";
  result.plan.details.north = "The stage";
  result.plan.details.south = "Double doors under a clock.";
  result.views.reverse = "The doors face the stage.";
  applyAssetPlan(hall, "location", result);
  assert.doesNotMatch(sheetPrompt(hall,"location",1), /stage/i);
  assert.match(sheetPrompt(hall,"location",1), /under a clock/);
  assert.match(assetContinuity(hall), /stage/);
  hall.sheet_views[1].direction = "Show the stage through a mirror.";
  assert.match(sheetPrompt(hall, "location", 1), /through a mirror/);
});
