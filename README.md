# MiniMax H3 StoryBoard

**Storyboard-to-movie for ComfyUI.** Lay your story out as panels — each one a
start image, an animation prompt, an audio line and a duration — and get back a
single continuous video with native stereo audio.

*by [Geekatplay Studio](https://geekatplay.com) · Vladimir Chopine*

![How the pack works: panels feed a manager, which chains them into segments and one seam-free movie](docs/images/pipeline.svg)

Every consecutive pair of panels becomes a MiniMax H3 first/last-frame segment,
so the model animates *between* your drawings instead of guessing where each
shot should land. The last panel plays out as a closing image-to-video shot.
Connect a panel and the next socket appears by itself.

```
panel 1 ──(panel 1 prompt)──▶ panel 2      first/last-frame segment
panel 2 ──(panel 2 prompt)──▶ panel 3      first/last-frame segment
   …
panel N ──(panel N prompt)──▶ open end     image-to-video
```

---

## Why this pack

|  | |
|---|---|
| **Seam-free joins** | Each panel is fitted to the canvas *once* and reused on both sides of a cut, so joins are pixel-identical — no drift, no jump |
| **Crash-proof** | Every finished shot is written to disk immediately; re-running resumes instead of starting over |
| **Consistent cast & music** | Global references hold across the whole movie; per-scene references stay local to one shot |
| **Grows with your story** | Panel sockets appear as you connect them, up to 32 shots |
| **No frontend code** | Pure Python on ComfyUI's built-in Autogrow inputs — nothing to break on a frontend update |

## Install

Drop the folder into `ComfyUI/custom_nodes` and restart. The pack has **no extra
Python dependencies** — it only uses ComfyUI core modules.

Then fetch the models in one go:

- **Windows** — double-click `install_models.bat` (append `--turbo` for the Turbo LoRA)
- **Any OS** — `python download_models.py [--turbo]`

Downloads resume if interrupted, and files already present are skipped.

<details>
<summary><b>Required models</b> (click to expand)</summary>

| File | Folder |
|---|---|
| [minimax_h3_fl2va_pruned_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) | `models/diffusion_models` |
| [qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) | `models/text_encoders` |
| [minimax_h3_video_vae_fp16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors) | `models/vae` |
| [minimax_h3_audio_vae_fp32.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors) | `models/vae` |

**Optional — Turbo 4-step LoRA** (much faster):
[minimax_h3_turbo_4step_ckpt500_pruned_comfyui.safetensors](https://huggingface.co/drbaph/MiniMax-H3-Turbo-Lora-ComfyUI/resolve/main/minimax_h3_turbo_4step_ckpt500_pruned_comfyui.safetensors)
→ `models/loras`. Use **6–10 steps**, strength **0.8–1.8**, and switch on
`sigma_shift` (video **12**, audio **4–6**). A wrong shift sounds like audio
noise — the LoRA is not broken.

</details>

## Example workflows

| File | What it shows |
|---|---|
| `workflows/storyboard_minimax_h3.json` | Three panels chained into one continuous movie, with model links and notes inside the canvas |
| `workflows/storyboard_minimax_h3_refs.json` | The same storyboard plus a global character sheet and a music bed, with the `<Picture i>` / `<Audio j>` prompt tags explained |

---

## Nodes

### Storyboard Panel — `GAPStoryboardPanel`

One panel is one shot.

| Input | Meaning |
|---|---|
| `image` | Start frame of this shot — and the end frame of the previous one |
| `animation` | Motion and camera prompt carrying this panel toward the next panel's image |
| `audio` | Optional dialogue / SFX / music, appended as a separate `Audio:` line |
| `duration` | Shot length in seconds (snapped to the model's 17k+5 frame grid at 24 fps) |
| `ref_image_1` / `ref_image_2` | Optional scene-local reference images, this segment only |
| `ref_audio` | Optional scene-local reference audio (voice sample, effect) |

### Storyboard Manager — `GAPStoryboardManager`

Renders the connected panels in order. Segment *i* samples with `noise_seed + i`,
so one seed reproduces the whole movie.

**Settings** — resolution (`aspect` / `megapixels` / `multiple`), `noise_seed`,
the four model selectors, `steps`, `sampler_name`, `scheduler`, optional
model-only LoRA, and optional video/audio sigma shift.

**Outputs** — `video` (with audio, feed it into SaveVideo), `frames`, `audio`,
and `segment_paths` (one saved segment file per line).

**Output toggle**

- `full movie` *(default)* — every segment concatenated into one seam-free video.
- `segments only` — no concatenation. Each shot is saved as its own file,
  `segment_paths` lists them, and the node returns the last segment as a
  preview. Use this when you want to cut the shots yourself.

---

## Seam quality

![The same panel image fitted two different ways by ComfyUI core, versus fitted once by this pack](docs/images/seam-fix.svg)

ComfyUI core's fl2va node **stretches** `first_frame` to the canvas but
**center-crops** `last_frame`. Chaining shots means the same picture goes through
both paths — once closing a segment, once opening the next — so it arrives with
two different geometries and the cut visibly jumps.

This pack fits each panel to the canvas exactly once (`panel_fit`:
aspect-preserving crop by default, or stretch) and reuses that same tensor *and
its VAE latent* on both sides. The two sides of every join are identical by
construction. It also halves the VAE encodes.

## References — cast, environment, animation, music

![Global references on the manager apply to every segment; panel references apply to one](docs/images/references.svg)

Two levels, both optional, usable together.

**Global — on the manager**, encoded once and applied to *every* segment:

- `ref_image_1..8` *(grows as you connect)* — character sheets, environment or
  style boards. Prompt them as `<Picture 1>`, `<Picture 2>`, … Global refs keep
  **stable ordinals across all segments**, so one phrasing works movie-wide.
- `ref_video` + `ref_video_audio` — an animation/motion reference (24 fps frames,
  2–15 s), prompted as `<Video 1>`.
- `ref_music` — one music reference for the entire movie, so every scene shares
  the same musical identity. Always the *last* `<Audio j>`.

**Scene-local — on a panel**, applied to that segment only:

- `ref_image_1` / `ref_image_2` — a prop, secondary character or lighting
  reference. Ordinals continue after the global images.
- `ref_audio` — a voice or effect sample for that scene.

The split is deliberate. What must stay consistent movie-wide (cast, world,
music) belongs on the manager and is encoded once; what only one scene needs
belongs on its panel, so other segments aren't slowed down by references they
never use — reference tokens ride through *every* sampling step.

> **Experimental:** combining first/last-frame chaining with reference
> conditioning in a single pass works mechanically — this pack patches in the
> combined conditioning that core builds a layout for but never wires up — yet
> the published checkpoints were each trained on one task. `fl2va` follows
> keyframes best; if references dominate your look, try the
> [ref2va checkpoint](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors)
> in `unet_name`. `ref_image_size = max` is several times slower than `match`.

## Crash safety and resume

![Run 1 crashes at segment 3 but keeps segments 1 and 2; run 2 reuses them and renders only what is missing](docs/images/resume.svg)

A multi-minute storyboard can render for hours. Losing all of it to an
out-of-memory error on the last panel is not acceptable, so every segment is
checkpointed the moment it finishes.

| Setting | Default | What it does |
|---|---|---|
| `save_segments` | on | Writes each segment to `output/<segment_prefix>_NNN_<hash>.mp4` — video **and** audio — as soon as it renders |
| `resume` | on | Reuses segments already on disk instead of re-rendering them |
| `segment_prefix` | `storyboard/MiniMaxH3` | Where segment files go, relative to the ComfyUI output folder |
| `low_memory` | on | Holds assembled frames as 8-bit while rendering — roughly 4× less RAM on long movies (the delivered video is 8-bit either way) |

Reuse is decided by a fingerprint of everything that affects a segment: panel
image contents, prompt, duration, seed, resolution, references, models, LoRA and
sampler settings. A stale checkpoint is never silently used — **edit one panel
and only that segment re-renders.**

Segment files are written atomically, so a file half-written by the very crash
you are recovering from is detected and re-rendered rather than trusted. Each
saved segment is also a usable standalone shot, stored untrimmed, ready to hand
to an editor. Every segment's audio is pinned to its exact frame count, which
keeps the assembled soundtrack in sync no matter how many segments are stitched
or resumed.

---

## Baseline settings

- Sampler `res_multistep`, scheduler `simple`, **20 steps**, no CFG.
- Native canvas: 768 px short edge, capped at 768×1344, multiple of 32 —
  `0.98 MP @ 16:9 = 1344×768`.
- 24 fps, up to ~15 s per segment.

## Prompting tips

- Structure each panel prompt as **scene overview → shot description with
  framing and camera moves → a separate `Audio:` line**. The panel's `audio`
  field adds that line for you, and keeping audio on its own line is the single
  biggest fix for missing or wrong sound.
- Repeat **6–8 concrete character and scene attributes verbatim in every panel
  prompt**, plus one consistent voice description — otherwise identity drifts
  between segments.
- Design each panel so it is a plausible *ending* of the previous shot. The
  first/last-frame constraint forces continuity, and an implausible jump makes
  the model invent artifacts to explain it.

## Credits and prior art

- [MiniMax H3 tutorial](https://docs.comfy.org/tutorials/video/minimax/minimax-h3) — ComfyUI docs
- [MiniMax H3 prompting guide](https://fal.ai/learn/devs/minimax-h3-prompting-guide) — fal
- Chained-shot prior art: [ComfyUI-MiniMaxH3-Director](https://github.com/seesee75-commits/ComfyUI-MiniMaxH3-Director),
  [Civitai "MiniMax-H3 Multishot"](https://civitai.com/models/2833322)

## License

MIT — see [LICENSE](LICENSE).

*Diagrams above illustrate the pack's mechanics; they are not model output.*
