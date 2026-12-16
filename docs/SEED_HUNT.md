# Seed Hunt

Open **Seed Hunt** from the Builder’s Tools panel. The dialog renders a sequence of Pass 1 previews for the selected MiniMax H3 scene. It uses the scene's existing prompt, timing, audio, references, model and Pass 1 settings; consecutive seeds are the only intended change. Choose a starting seed and 1–16 previews. A preview is a draft, not a quality or lip-sync guarantee.

Completed previews and their seed numbers are saved with the scene. The selected take is not replaced during the hunt. **Use this draft** selects a preview and saves its seed in scene-specific settings; the previous take remains in history. Standard two-pass drafts can then use the Builder's normal Finalize Drafts flow. The experimental REF2VA MoE profile does not support Pass-2-only finalization: its selected seed must be rendered again through both passes. Single-pass INT8 MoE and scenes that automatically regenerate a continuity prompt are not supported by this tool.

Pass 1 still renders the full scene at the configured draft resolution and steps; it is faster than running both passes but is not necessarily a short or low-step preview. It does not run motion recovery, face refinement, TaoMate, FlashVSR or final stitching. Review identity, motion and vocal timing rather than assuming a selected seed will improve them.

Each run checks the known shared GPU queues before it starts. This preflight is not a machine-wide reservation: another client can enqueue work afterward. Draft previews avoid writing the scene's normal continuation latent, and an interrupted hunt leaves completed previews available. Check that upstream references and continuity inputs have not changed before choosing an older preview; the scene/settings check cannot detect edits to the contents of a file at the same path.


## Hunt for one shot

In **Story Builder → 7. Beats & Prompts**, select a shot and open **Seed Hunt** beside **Render shot**. This requires the standard two-pass MiniMax H3 shot workflow. Starting a run saves the shot plan. The previews use only that shot’s prompt, frame range and audio. Each shot keeps its own drafts.

**Use seed** saves the number for both passes of that shot. Close the dialog and use **Render shot** to make a full take. A draft alone never counts as a finished shot. Changes to the prompt, timing or render settings can make a saved draft unavailable for selection.

## Delete a draft

Choose **Delete draft** on a preview and confirm. This removes the entry from the hunt and deletes its unused project preview, thumbnail and Pass 1 checkpoint files. Files still referenced by the timeline, history or another draft stay on disk. Deleting a shot draft leaves its chosen seed in place.
