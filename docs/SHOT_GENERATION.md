# Shot generation in Story Builder

Use this for a Story Mode project with standard MiniMax H3 Reference to Video, an input soundtrack, and a single or two-pass workflow. Turn off masked scene continuation for this scene. Overlays, built-in speech, RefMod and experimental MoE workflows are outside this editor.

## Working on one scene

1. Select a base scene in the MiniMax video panel and choose **Edit & render shots**, or open **Story Builder → 7. Beats & Prompts → Generate by shot**.
2. The first breakdown uses the scene prompt's numbered shot blocks and cut times. A plain prompt starts as one shot. **Split in half** creates a blank second direction. Move the relevant text into it. **Merge with next** combines directions.
3. Select a tile. Enter the start or exclusive end in frames from the scene start. An interior cut changes both adjacent shots. The scene boundaries stay fixed. Move cuts out of timed vocal phrases.
4. Edit the direction using scene-relative timecodes such as `00:03.774`. **Exact H3 prompt** shows the single-shot prompt and its local timing. The shared sections appear in every shot. Check that each shot makes sense on its own. After a previous take exists, review its last frame and optionally describe matching light, screen position or eyeline in the notes. These notes add text to the prompt. Use the transition control to carry motion from the preceding take.
5. **Save shots** saves the breakdown separately from the scene prompt. **Rebuild from scene prompt** explicitly replaces it after confirmation. Rewriting the whole prompt alone leaves the saved shot edits intact.
6. **Render shot** produces a fresh take. Leave the seed blank to inherit the scene settings or enter one to apply to both passes. **Render missing or changed** checks prompts before queueing and saves each successful result. Run it again after a stop to resume. In two-pass mode, [Seed Hunt](SEED_HUNT.md) beside the render button lets you compare previews and save a seed for just this shot. Choose a take from its dropdown to compare performances. Restore a saved take's direction and seed when necessary.
7. **Assemble preview** combines current selected takes at 24 fps with one continuous read of the scene's playback audio. **Use on timeline** adds the preview to the scene history and selects it. Earlier scene takes remain available. To change one shot, render that shot and assemble again.

## Continue a shot within a scene

Select the incoming shot in Step 7. Starting with Shot 2, **Transition from Shot N** offers two choices.

- **Independent cut** is the default. Use it for a new camera position, a change of location or a jump in time.
- **Masked continuation** takes the end of the preceding selected take and preserves it during generation. Describe how the motion continues in the same camera setup. The editor keeps your direction and timed dialogue. Start with **39 frames** of context. Larger windows need a long enough source. H3 trims the protected opening from playback so the scene duration stays fixed.

The shot strip shows which shots are linked. If the source says **Needs latent**, it predates latent saving. **Render missing or changed** creates a fresh source take first and keeps the older one in history. Alternatively, render the source manually and then render the linked shot or use Seed Hunt. A draft cannot serve as a continuation source.

When you switch takes, edit a direction, change the context or move a cut, check the downstream badges. The Builder rechecks every linked shot until the next independent cut. Selecting the original source take again can restore the chain without a render. Assemble and promote the result when ready.

## Behaviour and limits

- The usual scene and batch render buttons still process whole scenes. The shot controls do not replace the timeline, create extra scene rows or change the scene prompt. The step uses the same shot prompt for both H3 passes.
- Each generation starts at its own audio offset. H3 alignment padding is trimmed before assembly. The editor keeps the song's original fractional scene endpoints and rounds each internal cut once on the 24 fps timeline.
- Each scene stores a `shot_plan` with cut positions, shared text, individual directions, selected takes and the latest assembly. Videos and workflow inputs are under `shot_takes/<plan ID>/` in the project. Each full take keeps its own latent files under `takes/<take ID>/latents/`. Seed Hunt previews do not save continuation latents.
- Changes to settings, reference assignments or source audio can require new renders. If a source file is replaced in place, rerender affected shots explicitly. If media has been removed, render that shot again.
- Automatic scene post-processing does not run on the individual shots. Review the result and apply scene processing separately as needed.


## Continue an assembled scene

1. Choose the outgoing scene’s final shot take and click **Assemble preview**. Look for **Final shot saved for masked continuation**. Earlier takes made before shot latents were supported can still be used anywhere else in the scene. If the assembly says **Playback only**, render the final shot again and reassemble.
2. Choose **Use on timeline**. On the following scene, select **Latent Continuation Masked** and render that scene. The status shows which predecessor and shot will supply its context. The context window must fit the outgoing shot.
3. To change the ending, select or render another final take, reassemble, promote it and render the next scene again. Each assembly in history keeps its own link to the final take. Changing the working shot plan alone leaves the timeline untouched.

Keep the assembly’s `.continuation.json` file and the take folder with the project. The Builder checks the assembly and latent files before rendering and refuses missing or mismatched data. The continuation uses the outgoing shot’s first-pass and final latents for two-pass renders. Existing whole-scene latents stay separate. The transition between scenes uses the final take regardless of how the shots within the scene were joined.
