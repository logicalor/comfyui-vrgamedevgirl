import test from "node:test";
import assert from "node:assert/strict";
import { cloneMiniMaxH3Settings } from "../web/music_video_builder/minimax_h3.mjs";

test("low-VRAM H3 is opt-in and survives a saved-settings round trip", () => {
  assert.equal(cloneMiniMaxH3Settings({}).two_pass_low_vram_h3, false);
  const settings = cloneMiniMaxH3Settings({ two_pass_low_vram_h3: true });
  const restored = cloneMiniMaxH3Settings(JSON.parse(JSON.stringify(settings)));
  assert.equal(restored.two_pass_low_vram_h3, true);
});
