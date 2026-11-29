---
name: comfy-assets
description: Generate game assets locally with ComfyUI through `um comfy`, with no API key or cloud, on the user's own GPU. Covers sprites with cut-out backgrounds, concept art, img2img variants, background removal, pixel art, upscaling, seamless textures, PBR maps, image-to-3D (Hunyuan3D 2), sound effects (Stable Audio Open), music (ACE-Step), TTS voice lines, image-to-video (Wan 2.2) and any custom ComfyUI workflow. Use when the user wants assets generated locally or offline, mentions ComfyUI, has no fal key, or wants to use their own checkpoints, LoRAs or workflows.
---

# Game assets with a local ComfyUI

`um comfy` mirrors the `um fal` recipes, but runs them on the user's ComfyUI. The trade-offs:
- **For it:** free, private and offline, and it works with the user's own checkpoints and LoRAs (a pixel-art
  LoRA beats any prompt).
- **Against it:** each model has to be downloaded once, it needs a GPU (8 GB VRAM is workable, 12 GB+ is
  comfortable), and some recipes are weaker than the cloud ones (see the table).

## Setup (check once per session)
1. **ComfyUI must be running.** `um comfy` looks for it at:
   - `COMFY_URL` (env or `.env`);
   - else `http://127.0.0.1:8188` (from source or portable);
   - else `:8000` (ComfyUI Desktop).

   If it's not running, run `um comfy start`: it starts ComfyUI headless (no window) from the command line
   it remembered and waits until it answers; `um comfy stop` ends only a server it started. It needs
   `um comfy start --remember` run once while the user's ComfyUI is up (or `COMFY_START` set to the command
   line). Only when neither exists, ask the user to start it. Don't install it into their system without asking.
   A second ComfyUI beside the user's open Desktop fails on the shared asset database; start one only when
   none answers.
2. **Run `um comfy check`.** It prints the GPU and VRAM, then one line per recipe:
   - `ok`, with the model files it will use;
   - or `missing`, with what to download or which node pack to install, and where to put it.

   Install node packs and download models only after the user agrees: they are gigabytes, and node packs
   run code.
3. **Run `um comfy models`** to list the files ComfyUI sees, per folder.

## Where to put the models
The folder is whatever the user's ComfyUI reads. Find it with
`curl -s http://127.0.0.1:8188/system_stats` (look at `argv`: `--extra-model-paths-config` and
`--base-directory` show where models live; Comfy Desktop keeps them in a shared `models` folder).
Downloads that were tested end to end (all public on Hugging Face or GitHub, no login):

| Recipe | File | Folder | Size |
|---|---|---|---|
| image, sprite, edit, texture, pbr | `stabilityai/stable-diffusion-xl-base-1.0` → `sd_xl_base_1.0.safetensors` | `checkpoints` | 6.9 GB |
| upscale | Real-ESRGAN v0.1.0 release → `RealESRGAN_x4plus.pth` | `upscale_models` | 67 MB |
| sfx, music (fallback) | `Comfy-Org/stable-audio-open-1.0_repackaged` → `stable-audio-open-1.0.safetensors` | `checkpoints` | 4.9 GB |
| sfx, music (fallback) | `google-t5/t5-base` → `model.safetensors`, saved as `t5_base.safetensors` | `text_encoders` | 0.9 GB |
| music | `Comfy-Org/ACE-Step_ComfyUI_repackaged` → `all_in_one/ace_step_v1_3.5b.safetensors` | `checkpoints` | 7.2 GB |
| model3d | `Comfy-Org/hunyuan3D_2.0_repackaged` → `split_files/hunyuan3d-dit-v2_fp16.safetensors` | `checkpoints` | 4.6 GB |
| video | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` → `split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors` | `diffusion_models` | 9.3 GB |
| video | same repo → `split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` | `text_encoders` | 6.3 GB |
| video | same repo → `split_files/vae/wan2.2_vae.safetensors` | `vae` | 1.3 GB |

Download with `curl -L -C - --fail -o <file> <url>` (resumable), then re-run `um comfy check`. Ask the user
before downloading: the whole set is about 41 GB. Check free disk space first.

## Measured on an RTX 3060 (12 GB), ComfyUI 0.38
- `sprite` (SDXL, 1024 px): about 30 s.
- `upscale` (128 → 256 px): about 1 s.
- `sfx` (1.5 s): a few seconds.
- `music` (20 s, ACE-Step): about 30 s.
- `model3d` (Hunyuan3D 2.0): about 1.5 min.
- `video` (Wan 2.2 5B, 480p, 2 s): about 3 min.

## Recipes (`um comfy <recipe> --help`)

| Asset | Command | Built-in workflow needs |
|---|---|---|
| Concept / key art | `um comfy image "<prompt>" --aspect 16:9` | any SDXL/Flux checkpoint (SDXL preferred; `--ckpt`, `COMFY_CKPT`) |
| Sprite, transparent | `um comfy sprite "<subject, view, style>" --name x` | same; generated on flat white, cut out locally (`x.png`, raw in `x_raw.png`) |
| Variants / frames | `um comfy edit "<change>" --ref base.png --strength 0.5` | same (img2img: low strength keeps the design, high changes more) |
| Background removal | `um comfy rmbg in.png [more.png ...] [--sam3 "<concept>" [--sam3-all]]` | `--sam3`: a local `facebook/sam3` snapshot (`--sam3-model`, `UM_SAM3` or the HF cache; torch + transformers 5, no ComfyUI; on the GPU when torch has CUDA, about 1.3 s an image on an RTX 3060 against 12.5 s on the CPU, plus about 20 s to load the model, so pass every image in one call), also on `um comfy sprite`; else ComfyUI-RMBG, BiRefNet or Inspyrenet node pack; else a local flood fill |
| Pixel art | `um comfy pixelate in.png --size 48x48 --colors 24` (or `--palette game_palette.png`: exactly its colours) | nothing (local) |
| Upscale | `um comfy upscale in.png --factor 2` | an ESRGAN-style model in `models/upscale_models`; keeps alpha |
| Seamless texture | `um comfy texture "mossy cobblestone"` | image checkpoint; tiled locally |
| PBR maps | `um comfy pbr "rusted sheet metal" [--directx] [--metal 1]` | image checkpoint; maps derived locally (heuristic, Materialize-style) |
| Image → 3D (GLB) | `um comfy model3d concept.png [--keep-thin] [--octree 384]` | Hunyuan3D 2 (core nodes). **Shape only, no texture.** A cut-out goes in without its thin parts (ropes, wires, aerials) unless `--keep-thin` |
| Auto-rig | `um rig char.glb out.glb` (Blender Rigify, humanoids) | not ComfyUI: `um comfy rig` only runs your own `--workflow` |
| Sound effect | `um comfy sfx "laser shot, punchy" --seconds 1.5` | Stable Audio Open 1.0 + t5_base (≤ 47 s) |
| Music | `um comfy music "boss battle, chiptune, 150 bpm" --seconds 90` | ACE-Step (falls back to Stable Audio Open) |
| Voice line | `um comfy voice "You dare?" [--voice male_01 \| --ref actor.wav] [--engine F5TTSEngineNode]` | the TTS Audio Suite node pack (default engine ChatterBox, ~2 GB on first use; F5-TTS ~1.4 GB). `--voice` picks one of the pack's example voices, `--ref` clones your own sample |
| Cutscene clip | `um comfy video still.png "camera orbits"` | Wan 2.2 TI2V 5B (≤ 5 s at 24 fps) |
| Anything else | `um comfy run wf_api.json prompt="..." KSampler.steps:=40 image=@ref.png` | whatever the workflow uses |

All recipes take:
- `--seed`, `--steps`, `--cfg`;
- `--set Class.input=value` (or `node_id.input:=json`) to patch any node;
- `--workflow` to swap the whole graph.

Image recipes also take `--ckpt`, `--lora name:strength` (repeatable) and `--negative`.

## How the built-in workflows work
- **Built from the live server.** They are assembled from ComfyUI's `/object_info`:
  - links are matched by type;
  - inputs you don't set get the node's defaults;
  - model files are picked by name.

  So they survive ComfyUI updates, and a missing node or file shows up as a clear error, not a broken graph.
- **Sampler settings follow the checkpoint name.** `flux` gets cfg 1 and FluxGuidance; `turbo`/`lightning`
  gets few steps; SD 1.5 gets 512 px. Override with `--steps` / `--cfg`.
- **Transparent inputs are flattened on white before upload.** This applies to edit, model3d and video, because
  `LoadImage` keeps junk colour under alpha 0.

## Things that surprise people
- **Base SDXL drifts to photographs.** A prompt with no style words, or with "studio photograph", gives a
  photoreal 1024 px image, whatever the game looks like. Put the game's own art direction in every prompt
  (e.g. "flat vector illustration, solid colours, no gradients, plain background") and the photo words in
  `--negative`.
- **Base SDXL doesn't know niche style names** (bonsai styles such as chokkan or fukinagashi, a game's own
  terms): the name is ignored. For a specific shape, draw a guide silhouette (PIL or by hand) and run
  `um comfy edit "<style words>" --ref guide.png --strength 0.7`; the silhouette carries the shape, the prompt
  the look. Use the same route for every image of one set so the set stays consistent.
- **Raw output goes where the project says.** `--out` defaults to `COMFY_OUT` (env or `.env`), else
  `assets/gen`. When the project keeps raw generations elsewhere (e.g. untracked `assets/raw/`), pass `--out`
  or set `COMFY_OUT`, so raw files never land in a tracked folder.
- **`texture` tiles, but not seamlessly.** The local tiling leaves the raw image's edges as a faint cross
  through the middle of each tile, so a line repeats once per tile. Heal it: roll the result by half a tile
  (the cross moves to the edges, the seamless edges to the middle), repaint the centre with
  `um comfy edit "<same prompt>" --ref rolled.png --strength 0.5`, and blend the repaint into the rolled image
  with a feathered mask that keeps the rolled pixels near the tile edges. A quiet, low-contrast texture can
  still show a faint tone step at its edges; draw such a one once across the screen instead of tiling it.
- **Name the material, not the object, in a `texture` prompt.** "bonsai pot surface" drew a whole pot on a
  background in 3 seeds of 5; "unglazed terracotta clay" draws the surface.
- **SDXL ignores view directions** ("side view facing left" often comes out front-on). Add a pixel-art LoRA
  and check the result; for a fixed orientation, mirror or regenerate rather than fight the prompt.
- **Sprites come out big** (about 1000 px). Scale once to the engine's frame:
  `um sprite pixelate in.png out.png --size 64x64 --colors 24`. `--colors` picks its own colours; to land on
  the game's palette pass `--palette palette.png` (an image of its colours) instead.
- **The flood fill is unfit for a subject touching the border or on a gradient or shaded background:** it cut
  away part of the subject in about 45 of 60 SDXL icon sources. Cut those out with `--sam3 "<concept>"`
  (a plain noun such as "log" or "rocks"; `--sam3-all` keeps every instance of a pile).
- **Check a cut-out's mask against the source before reducing it** (pixelate, palette): a missing limb or a
  kept background patch is plain at full size and invisible at 16 px.
- **`model3d` drops the thin parts of a cut-out** (anything thinner than about 1/72 of its longest side, and stray
  specks) before the image goes in, because they come out as lumpy or broken rods. Measured on a fishing boat with
  rigging: without them the mesh is clean in the same 100 s; `--octree 384` (233 s, 0.8 M triangles) and `512`
  (455 s, 1.4 M) only thin the lumps; a 30-step concept image did not help; four views from Qwen-Image-Edit into
  the multi-view checkpoint gave a cleaner deck and stern for 13 more minutes, with other hull proportions. Model
  ropes and aerials in Blender, or pass `--keep-thin` when the thin part is the subject. An opaque image (no
  cut-out) is left as it is: cut it out first (`um comfy rmbg --sam3`).
- **`model3d` is shape only**, with a dense mesh (hundreds of thousands of triangles) and no texture. Decimate
  it in Blender, or render it to sprites with `um render3d`.
- **`model3d` needs one clean object in the image, and suits organic, irregular props best** (a bollard, a tug,
  a rock). It fails when the concept is not one object: for a ship-to-shore crane SDXL drew a ship fused with
  cranes, for a ship a multi-view sheet, for a light mast a cropped lattice, and Hunyuan3D 2 made each one fused
  mesh (one held three ships and a backdrop) with nothing to split into parts or scale to the game. One
  hard-edged object can work: a fishing boat cut out with `--sam3` came out with a usable hull, wheelhouse and
  mast. A shape that must match the game's numbers (a hull sized to the physics, a crane, a building on the
  grid) is still quicker and exact as a Blender script.
- **Clean a `model3d` mesh in Blender before use.** Ask for one object, one view, on a plain background. The
  concept's drop shadow and base plate come out as geometry: cut the bottom slice off (about 15 % of a
  bollard's height) and keep the largest loose part. Collapse decimate stalls far above the asked face count
  on these meshes (3.4k of 400, 49k of 6000), and repeating it or merging vertices first does not help; after
  decimating, merge vertices on a grid of 1/40 to 1/80 of the shape's size (bollard 440 faces, tug 3113, with a
  crisp low-poly facet look).
- **`model3d` → sprites works end to end:** `um render3d drone.glb out/ --preset side --canvas 128 --length 110
  --engine eevee` renders the untextured Hunyuan3D mesh in about 20 s (grey clay look; texture it in Blender or
  paint the sprite afterwards). Blender is found on PATH, via `BLENDER=`, or in `Program Files\Blender Foundation`
  on any drive.
- **A node pack can fail silently.** Some packs catch their own error and return an empty clip, so ComfyUI says
  "success". `um comfy` flags silent `sfx` / `music` / `voice` output (needs ffmpeg) and prints the last errors from
  ComfyUI's log; `um comfy logs` shows the log tail. A common cause is a pack whose Python dependencies didn't
  install ("... not available - check installation"): fix that in ComfyUI Manager, not in `um`.
- **ACE-Step music is quiet** (around -30 dB mean): `ffmpeg -i x.flac -af loudnorm=I=-16 x.wav`.
- **Stable Audio Open stops at 47 s**; use ACE-Step for longer tracks.
- **TTS engines download their weights on first use** (the node pack does it, not `um comfy`), so the first
  `voice` call per engine is slow and needs disk space. `um comfy check` lists the engines the pack offers.
  Credit the engine in the mod's README; the manifest records it under `models`.
- **Some TTS engines refuse to speak without a reference voice** (F5-TTS, IndexTTS, CosyVoice, VibeVoice): `um comfy
  voice` gives them the pack's `male_01` example unless you pass `--voice` or `--ref`. A broken Python environment
  shows up as a silent clip plus the real error in `um comfy logs` (a half-removed package, e.g. scikit-learn
  without `sklearn/utils`, breaks `transformers` and with it most TTS packs; reinstall it with
  `pip install --ignore-installed --no-deps <pkg>==<version>` in ComfyUI's venv, with ComfyUI closed because Windows
  locks DLLs it has loaded).
- **Cloud "partner" nodes** (ElevenLabs, HeyGen, ...) show up in ComfyUI too. They are paid API nodes, not local
  models, and `um comfy` never picks them for `voice`.
- **Node updates change inputs.** `check` builds every recipe against the live server, so a ComfyUI update
  that renames a node shows up there first.
- **After installing a node pack, ComfyUI restarts** and `um comfy` fails with "can't reach ComfyUI" until it
  is back. Wait, then re-run `um comfy check`.

## Better results with your own workflows
The built-ins are deliberately plain. For hero assets, use what the user's ComfyUI already does well:
1. Build the workflow in ComfyUI.
2. Export it: Workflow → Export (API).
3. Replace the values with placeholders: `"{{prompt}}"`, `"{{seed}}"`, `"{{image}}"`, `"{{prefix}}"` for
   `filename_prefix`, ... (the full list is in `um comfy --help`).
4. Pass it with `--workflow`, or save it as `$UM_HOME/comfy_workflows/<recipe>.json` to make it that recipe's
   default.

Post-processing still runs on the result: sprite cut-out, texture tiling, PBR maps. Workflows worth setting up:
- **Edit:** Qwen-Image-Edit or Flux Kontext for consistent variants and multiple references. The built-in
  img2img only changes looks, not poses.
- **3D:** Hunyuan3D 2.1 or TRELLIS node packs for textured meshes.
- **Rigging:** a UniRig node pack.

## Prompting and pipeline
The same rules as the fal-assets skill apply:
- copy the game's own style, view and orientation;
- flat backgrounds;
- one hero image, then variants;
- go 3D for many angles (`um comfy model3d` → `um render3d`).

The asset-pipeline skill turns the outputs into files the game accepts. Audio comes out as FLAC: convert it
with `ffmpeg -i x.flac -ar 44100 x.wav` (or `.ogg`).

## Licenses and credits
- **Every call is recorded.** It appends to `<out>/comfy_manifest.jsonl`: models, seed, prompt id, files and the
  full API workflow. To regenerate an asset, pass that line's workflow back with `um comfy run`.
- **Check model licenses before a mod ships.** Some are non-commercial or restricted: Flux dev, Stable Audio
  Open, Hunyuan3D (territory limits) and some LoRAs.
- **Credit the models in the README.** `um publish check` warns when a manifest's models aren't named there.
