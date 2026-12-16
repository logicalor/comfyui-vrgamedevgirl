// A preview must never replace a scene's continuation latent. The draft's
// independent pass-1 checkpoint remains available for an explicit finalize.
export function isolateSeedHuntGraph(graph) {
  const result = structuredClone(graph);
  const saved = new Set(Object.entries(result)
    .filter(([, node]) => node?.class_type === "VRGDG_MiniMaxH3SaveLatent")
    .map(([id]) => id));
  function resolve(value) {
    let link = value;
    const seen = new Set();
    while (Array.isArray(link) && link.length === 2 && saved.has(String(link[0]))) {
      const id = String(link[0]);
      if (link[1] !== 0 || seen.has(id)) throw new Error("Seed hunt cannot safely isolate this workflow's scene latent.");
      seen.add(id);
      link = result[id]?.inputs?.latent;
      if (!Array.isArray(link) || link.length !== 2) throw new Error("Seed hunt cannot safely isolate this workflow's scene latent.");
    }
    return link;
  }
  for (const [id, node] of Object.entries(result)) {
    if (saved.has(id)) continue;
    for (const [key, value] of Object.entries(node?.inputs || {})) node.inputs[key] = resolve(value);
  }
  for (const id of saved) delete result[id];
  return result;
}

export function seedHuntSeeds(start, count) {
  if (!Number.isSafeInteger(start) || start < 0 || !Number.isInteger(count) || count < 1 || count > 16 || count - 1 > Number.MAX_SAFE_INTEGER - start) {
    throw new Error("Choose 1–16 seeds starting at a non-negative safe integer.");
  }
  return Array.from({ length: count }, (_, i) => start + i);
}
