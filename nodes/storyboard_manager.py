"""Storyboard Manager node for MiniMax H3.

Consumes any number of Storyboard Panels (panel_1, panel_2, ... - the sockets
grow natively via the frontend's Autogrow support, same as the core MiniMax
reference node) and renders them sequentially into one continuous video with
native audio:

  segment 1: panel_1.image -> panel_2.image   (fl2va: first + last frame)
  segment 2: panel_2.image -> panel_3.image
  ...
  segment N: last panel rendered as plain image-to-video (first frame only)

Each segment uses its panel's animation prompt, audio line and duration.

Seam correctness: every panel image is resized to the canvas exactly once
(aspect-preserving crop by default) and that same tensor - and its VAE latent -
is used both as the last frame of segment i and the first frame of segment
i+1, so the two sides of a cut are pixel-identical. (Core's fl2va node
stretches the first frame but center-crops the last one, which is what caused
the visible few-pixel stretch at panel joins.)

References: global references on the manager (character sheets / environment
images, an animation video reference, and a music reference) apply to every
segment, while each panel can carry its own scene-local reference images and
audio. Reference conditioning composes with the first/last keyframes through a
small diffusion-model wrapper (core's extra_conds builds the packed layout for
both together but drops the keyframe latents from cond_video_latents; the
wrapper restores them in layout order).

Crash safety: finished segments are checkpointed to disk (video+audio, written
atomically) and reused on re-runs when their fingerprint is unchanged.
"""

import hashlib
import json
import math
import os

import torch
import torchaudio

import comfy.model_management
import comfy.model_sampling
import comfy.patcher_extension
import comfy.sample
import comfy.samplers
import comfy.utils
import folder_paths
import latent_preview
import node_helpers
import nodes as core_nodes

from fractions import Fraction

from comfy_api.latest import InputImpl, Types, io
from comfy_api.latest._util import VideoCodec, VideoContainer
from comfy_extras import nodes_minimax_h3 as h3
from comfy_extras.nodes_custom_sampler import Guider_Basic, Noise_RandomNoise

FPS = 24
MAX_PANELS = 32
MAX_GLOBAL_REF_IMAGES = 8

ASPECTS = {
    "16:9 (Landscape)": (16, 9),
    "9:16 (Portrait)": (9, 16),
    "1:1 (Square)": (1, 1),
    "4:3 (Classic)": (4, 3),
    "3:4 (Classic Portrait)": (3, 4),
    "21:9 (Cinematic)": (21, 9),
}

StoryboardPanelIO = io.Custom("GAP_STORYBOARD_PANEL")

# Loaded-model cache so re-queueing a storyboard doesn't reload 20+ GB of
# weights. Keyed by loader arguments; one entry per slot.
_MODEL_CACHE = {}


def _cached(kind, key, loader):
    entry = _MODEL_CACHE.get(kind)
    if entry is None or entry[0] != key:
        entry = (key, loader())
        _MODEL_CACHE[kind] = entry
    return entry[1]


def _resolution(aspect, megapixels, multiple):
    ar_w, ar_h = ASPECTS[aspect]
    total = megapixels * 1024 * 1024
    width = math.sqrt(total * ar_w / ar_h)
    height = total / width
    width = max(multiple, round(width / multiple) * multiple)
    height = max(multiple, round(height / multiple) * multiple)
    return int(width), int(height)


def _segment_prompt(panel):
    prompt = panel["animation"]
    audio = panel.get("audio", "")
    if audio and "audio:" not in prompt.lower():
        prompt = prompt.rstrip() + "\nAudio: " + audio
    return prompt


# ---------------------------------------------------------------------------
# fingerprinting / checkpointing

def _tensor_fingerprint(t):
    """Short content hash of a tensor, used to detect input changes."""
    if t is None:
        return "none"
    x = t.detach().cpu().contiguous()
    h = hashlib.blake2b(digest_size=8)
    h.update(str(tuple(x.shape)).encode())
    h.update(x.numpy().tobytes())
    return h.hexdigest()


def _audio_fingerprint(a):
    if a is None:
        return "none"
    return _tensor_fingerprint(a["waveform"]) + str(a.get("sample_rate"))


def _segment_fingerprint(**parts):
    """Hash of everything that affects a segment's output. Any change (prompt,
    duration, seed, models, keyframes, references, sampling settings) yields a
    new hash, so a stale checkpoint is never silently reused."""
    h = hashlib.blake2b(digest_size=8)
    h.update(json.dumps(parts, sort_keys=True, default=str).encode())
    return h.hexdigest()


def _segment_path(prefix, index, fingerprint):
    base = os.path.join(folder_paths.get_output_directory(),
                        *prefix.replace("\\", "/").split("/"))
    os.makedirs(os.path.dirname(base) or base, exist_ok=True)
    return "%s_%03d_%s.mp4" % (base, index, fingerprint)


def _save_segment(path, frames, waveform, sample_rate):
    """Write a finished segment to disk atomically, so a crash mid-write can
    never leave a half-file that a later resume would trust."""
    video = InputImpl.VideoFromComponents(Types.VideoComponents(
        images=frames,
        audio={"waveform": waveform, "sample_rate": sample_rate},
        frame_rate=Fraction(FPS)))
    tmp = path + ".part"
    video.save_to(tmp, format=VideoContainer.MP4, codec=VideoCodec.H264)
    os.replace(tmp, path)


def _load_segment(path):
    """Read a checkpointed segment back. Returns None if the file is
    truncated or has no audio track, so the segment is simply re-rendered."""
    try:
        components = InputImpl.VideoFromFile(path).get_components()
        if components.audio is None:
            return None
        return (components.images,
                components.audio["waveform"],
                components.audio["sample_rate"])
    except Exception as exc:
        # Most likely a file truncated by the very crash we are recovering from.
        print("[Geekatplay Storyboard] ignoring damaged checkpoint %s (%s)"
              % (os.path.basename(path), exc))
        return None


def _fit_audio(wave, num_frames, sample_rate):
    """Force a segment's audio to exactly match its frame count.

    Neither source is sample-exact on its own: the AAC encoder adds priming
    padding, so a segment restored from disk comes back a few ms longer than it
    went in, and the audio VAE's latent grid need not land precisely on the
    frame boundary either. Left alone, those few ms compound segment after
    segment into audible drift by the end of a long movie.
    """
    target = int(round(num_frames * sample_rate / FPS))
    length = wave.shape[-1]
    if length > target:
        return wave[..., :target]
    if length < target:
        pad = torch.zeros(*wave.shape[:-1], target - length,
                          dtype=wave.dtype, device=wave.device)
        return torch.cat([wave, pad], dim=-1)
    return wave


# ---------------------------------------------------------------------------
# reference encoding (mirrors core MiniMaxH3ReferenceToVideo)

def _encode_ref_image(vae, image, ref_image_size, width, height):
    """One reference image -> (presentation item, DiT ref block)."""
    h_, w_ = image.shape[1], image.shape[2]
    if ref_image_size == "match":
        scale = min(1.0, math.sqrt((width * height) / (w_ * h_)))
    else:
        scale = min(1.0, h3.REF_IMAGE_SHORT_EDGE / min(w_, h_))
    tw = max(h3.CANVAS_MULTIPLE, round(w_ * scale / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
    th = max(h3.CANVAS_MULTIPLE, round(h_ * scale / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
    resized = h3._resize(image[:1], tw, th, "disabled")
    z = vae.encode(resized)
    item = {"type": "image", "data": resized}
    block = {"kind": "image", "latent_h": th // 16, "latent_w": tw // 16, "latent": z}
    return item, block


def _encode_ref_audio(audio_vae, audio):
    waveform = audio["waveform"]  # [B, C, L]
    sr = audio["sample_rate"]
    vae_sr = getattr(audio_vae, "audio_sample_rate", 32000)
    if sr != vae_sr:
        waveform = torchaudio.functional.resample(waveform, sr, vae_sr)
    z = audio_vae.encode(waveform[:1].movedim(1, -1))  # [1, 32, 2, T]
    return z, z.shape[-1]


def _encode_ref_video(vae, audio_vae, video_frames, soundtrack, frame_count):
    """One reference video (+ optional soundtrack) -> (items, block).

    The soundtrack's <Audio j> label is emitted right before its <Video k>,
    exactly like core.
    """
    vh, vw = video_frames.shape[1], video_frames.shape[2]
    cw, ch = h3.adapt_canvas(vw, vh)
    if vw * vh < cw * ch:
        cw = max(h3.CANVAS_MULTIPLE, round(vw / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
        ch = max(h3.CANVAS_MULTIPLE, round(vh / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
    frames = h3._resize(video_frames, cw, ch, "disabled")
    if frames.shape[0] > frame_count:
        frames = frames[:frame_count]
    n = frames.shape[0]
    if n < 5:
        raise ValueError("MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps)")
    while n % 17 != 5:
        n -= 1
    frames = frames[:n]
    z = vae.encode(frames)
    audio_latent, ref_audio_t = (None, 0)
    items = []
    if soundtrack is not None:
        audio_latent, ref_audio_t = _encode_ref_audio(audio_vae, soundtrack)
        items.append({"type": "audio"})
    sample_idx = list(range(0, frames.shape[0], FPS // 2))  # Qwen sees 2 fps
    items.append({"type": "video", "data": frames[sample_idx],
                  "timestamps": [i / 2.0 for i in range(len(sample_idx))]})
    block = {"kind": "video_audio" if ref_audio_t else "video",
             "latent_t": z.shape[2], "latent_h": ch // 16, "latent_w": cw // 16,
             "ref_audio_t": ref_audio_t, "latent": z, "audio_latent": audio_latent}
    return items, block


_COMBINED_WRAPPER_KEY = "gap_storyboard_keyframes_plus_refs"


def _combined_cond_wrapper(executor, x, timestep, context, transformer_options, **kwargs):
    """Restore keyframe latents when keyframes and refs are used together.

    Core's extra_conds builds the packed layout for keyframes AND refs, but the
    refs branch overwrites cond_video_latents, dropping the keyframe latents the
    layout still expects. The DiT fills condition rows strictly in layout order
    (keyframe rows first, then reference rows), so the combined list is simply
    keyframe latents followed by ref latents.
    """
    payload = kwargs.get("minimax_payload")
    if payload and payload.get("keyframes") and payload.get("refs"):
        payload = dict(payload)
        payload["cond_video_latents"] = (
            [kf["latent"] for kf in payload["keyframes"]] +
            [r["latent"] for r in payload["refs"] if "latent" in r])
        kwargs["minimax_payload"] = payload
    return executor(x, timestep, context, transformer_options, **kwargs)


# ---------------------------------------------------------------------------
# conditioning / sampling / decoding

def _build_segment_cond(clip, prompt, width, height, length, keyframes, ref_items, ref_blocks):
    """Prompt + prepared keyframes + references -> (conditioning, AV latent).

    keyframes: list of {"resolved_frame_index": 0|-1, "image": ..., "latent": ...}
    with -1 meaning the segment's actual last frame. Images and latents are
    prepared once per panel by the caller so both sides of a cut share the
    exact same pixels and latent.
    """
    latent, frame_count = h3._empty_av_latent(width, height, length)

    resolved = []
    for kf in keyframes:
        idx = kf["resolved_frame_index"]
        resolved.append({"resolved_frame_index": frame_count - 1 if idx == -1 else idx,
                         "latent": kf["latent"]})

    if ref_items:
        # References keep the low, stable <Picture i> ordinals across every
        # segment; the keyframe images ride behind them in the presentation.
        items = list(ref_items) + [{"type": "image", "data": kf["image"]} for kf in keyframes]
        tokens = clip.tokenize(prompt, minimax_ref_items=items)
    else:
        tokens = clip.tokenize(prompt, images=[kf["image"] for kf in keyframes])
    cond = clip.encode_from_tokens_scheduled(tokens)

    values = {}
    if resolved:
        values["minimax_keyframes"] = resolved
        values["minimax_frame_count"] = frame_count
    if ref_blocks:
        values["minimax_refs"] = ref_blocks
    if values:
        cond = node_helpers.conditioning_set_values(cond, values)
    return cond, latent, frame_count


def _apply_sigma_shift(model, shift_video, shift_audio):
    """Local copy of core MiniMaxH3SigmaShift (needed for the Turbo LoRA)."""
    m = model.clone()

    class ModelSamplingAdvanced(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
        pass

    original = m.get_model_object("model_sampling")
    model_sampling = ModelSamplingAdvanced(model.model.model_config)
    model_sampling.set_parameters(shift=shift_video)
    if hasattr(original, "noise_scale"):
        model_sampling.set_noise_scale(original.noise_scale)
    m.add_object_patch("model_sampling", model_sampling)

    to = m.model_options["transformer_options"] = m.model_options.get("transformer_options", {}).copy()
    to["minimax_h3_sigma_shift_video"] = shift_video
    to["minimax_h3_sigma_shift_audio"] = shift_audio
    return m


def _sample_segment(model, cond, latent, sampler_name, scheduler, steps, seed):
    noise = Noise_RandomNoise(seed)
    guider = Guider_Basic(model)
    guider.set_conds(cond)
    sampler = comfy.samplers.sampler_object(sampler_name)
    sigmas = comfy.samplers.calculate_sigmas(
        model.get_model_object("model_sampling"), scheduler, steps
    ).cpu()

    latent_image = comfy.sample.fix_empty_latent_channels(model, latent["samples"])
    callback = latent_preview.prepare_callback(model, sigmas.shape[-1] - 1, {})
    samples = guider.sample(
        noise.generate_noise({"samples": latent_image}), latent_image, sampler, sigmas,
        denoise_mask=None, callback=callback,
        disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed,
    )
    return samples.to(comfy.model_management.intermediate_device())


def _decode_segment(samples, video_vae, audio_vae):
    video_latent = samples.unbind()[0] if samples.is_nested else samples
    images = video_vae.decode(video_latent)
    if len(images.shape) == 5:
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])

    audio_latent = samples.unbind()[-1] if samples.is_nested else samples
    waveform = audio_vae.decode(audio_latent).movedim(-1, 1)
    std = torch.std(waveform, dim=[1, 2], keepdim=True) * 5.0
    std[std < 1.0] = 1.0
    waveform /= std
    sample_rate = getattr(audio_vae, "audio_sample_rate_output",
                          getattr(audio_vae, "audio_sample_rate", 44100))
    return images, waveform, sample_rate


class GAPStoryboardManager(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GAPStoryboardManager",
            display_name="Storyboard Manager - MiniMax H3 (Geekatplay)",
            category="Geekatplay Studio - Vladimir Chopine/Storyboard",
            description=(
                "Renders connected Storyboard Panels into one continuous MiniMax H3 "
                "video with native audio. Every pair of consecutive panels becomes a "
                "first/last-frame segment; the last panel renders as plain image-to-"
                "video. Connect a panel and a new panel input appears automatically. "
                "Global references (character sheets, animation video, music) apply "
                "to every segment; panels can add scene-local references."
            ),
            inputs=[
                io.Combo.Input("aspect", options=list(ASPECTS.keys()), default="16:9 (Landscape)"),
                io.Float.Input("megapixels", default=0.98, min=0.1, max=2.0, step=0.01,
                               tooltip="0.98 at 16:9 = 1344x768, the model's native maximum canvas. Lower for faster previews."),
                io.Int.Input("multiple", default=32, min=16, max=128, step=16,
                             tooltip="Width/height are rounded to this multiple. MiniMax H3 requires 32."),
                io.Int.Input("noise_seed", default=0, min=0, max=0xffffffffffffffff,
                             control_after_generate=True,
                             tooltip="Segment i samples with noise_seed + i, so one seed drives the whole storyboard reproducibly."),
                io.Combo.Input("unet_name", options=folder_paths.get_filename_list("diffusion_models"),
                               tooltip="MiniMax H3 diffusion model: fl2va for keyframe chaining; try the ref2va checkpoint when leaning heavily on references."),
                io.Combo.Input("clip_name", options=folder_paths.get_filename_list("text_encoders"),
                               tooltip="Qwen3-VL 32B MiniMax H3 text encoder."),
                io.Combo.Input("vae_name", options=folder_paths.get_filename_list("vae"),
                               tooltip="MiniMax H3 video VAE."),
                io.Combo.Input("audio_vae_name", options=folder_paths.get_filename_list("vae"),
                               tooltip="MiniMax H3 audio VAE (native stereo audio decode)."),
                io.Int.Input("steps", default=20, min=1, max=100,
                             tooltip="20 is the H3 baseline. With the Turbo LoRA 6-10 steps work."),
                io.Combo.Input("sampler_name", options=comfy.samplers.SAMPLER_NAMES, default="res_multistep"),
                io.Combo.Input("scheduler", options=comfy.samplers.SCHEDULER_NAMES, default="simple"),
                io.Combo.Input("output", options=["full movie", "segments only"], default="full movie",
                               tooltip="'full movie' concatenates all segments into one seam-free video. 'segments only' skips concatenation: every panel's shot is saved as its own file (save_segments is forced on) and the node outputs the last segment as a preview."),
                io.Combo.Input("panel_fit", options=["crop (keep aspect)", "stretch"], default="crop (keep aspect)",
                               tooltip="How panel images are fitted to the canvas. Applied once per panel, so the frame is pixel-identical on both sides of every cut."),
                io.Combo.Input("lora_name", options=["None"] + folder_paths.get_filename_list("loras"),
                               default="None", optional=True,
                               tooltip="Optional model-only LoRA, e.g. the MiniMax H3 Turbo 4-step LoRA."),
                io.Float.Input("lora_strength", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                io.Boolean.Input("sigma_shift", default=False, optional=True,
                                 tooltip="Apply video/audio sigma shift. Required by the Turbo LoRA (video 12, audio 4-6); leave off for the base model."),
                io.Float.Input("shift_video", default=12.0, min=0.01, max=100.0, step=0.01, optional=True),
                io.Float.Input("shift_audio", default=5.0, min=0.01, max=100.0, step=0.01, optional=True),
                io.Boolean.Input("save_segments", default=True, optional=True,
                                 tooltip="Write each panel's segment to the output folder as soon as it finishes, so a crash or out-of-memory later in the run never loses completed work."),
                io.Boolean.Input("resume", default=True, optional=True,
                                 tooltip="Reuse segments already on disk instead of re-rendering them. A segment is only reused when its panel, prompt, duration, seed, references, models and sampling settings are unchanged."),
                io.String.Input("segment_prefix", default="storyboard/MiniMaxH3", optional=True,
                                tooltip="Output path prefix for the per-segment files, relative to the ComfyUI output folder."),
                io.Boolean.Input("low_memory", default=True, optional=True,
                                 tooltip="Hold assembled frames as 8-bit while rendering: about 4x less RAM on long movies. The delivered video is 8-bit either way."),
                io.Combo.Input("ref_image_size", options=["match", "max"], default="match", optional=True,
                               tooltip="Reference image sizing (same as core): 'match' scales refs to the generation's pixel area; 'max' keeps up to 2048px short edge for best identity fidelity but samples several times slower."),
                io.Image.Input("ref_video", optional=True,
                               tooltip="Global animation/motion reference: video frames at 24 fps (2-15s). Prompt it as <Video 1>. Applied to every segment."),
                io.Audio.Input("ref_video_audio", optional=True,
                               tooltip="Soundtrack of the reference video (prompted as its <Audio j>)."),
                io.Audio.Input("ref_music", optional=True,
                               tooltip="Global music reference applied to every segment, so the whole movie shares one musical identity. Prompt it as the last <Audio j>."),
                io.Autogrow.Input(
                    "ref_images", optional=True,
                    template=io.Autogrow.TemplateNames(
                        input=io.Image.Input(
                            "ref_image", optional=True,
                            tooltip="Global reference image (character sheet, environment, style). Prompt as <Picture i> in panel prompts. Applied to every segment."),
                        names=[f"ref_image_{i}" for i in range(1, MAX_GLOBAL_REF_IMAGES + 1)], min=1)),
                io.Autogrow.Input(
                    "panels", optional=True,
                    # TemplateNames, not TemplatePrefix: the prefix variant
                    # numbers sockets from 0 (panel_0, panel_1, ...), so spell
                    # the 1-based names out explicitly.
                    template=io.Autogrow.TemplateNames(
                        input=StoryboardPanelIO.Input(
                            "panel", optional=True,
                            tooltip="Storyboard panel. Connect one and the next socket appears automatically."),
                        names=[f"panel_{i}" for i in range(1, MAX_PANELS + 1)], min=1)),
            ],
            outputs=[
                io.Video.Output("video", display_name="video"),
                io.Image.Output("frames", display_name="frames"),
                io.Audio.Output("audio", display_name="audio"),
                io.String.Output("segment_paths", display_name="segment_paths"),
            ],
        )

    @classmethod
    def execute(cls, aspect, megapixels, multiple, noise_seed, unet_name, clip_name,
                vae_name, audio_vae_name, steps, sampler_name, scheduler,
                output="full movie", panel_fit="crop (keep aspect)",
                lora_name="None", lora_strength=1.0, sigma_shift=False,
                shift_video=12.0, shift_audio=5.0, save_segments=True, resume=True,
                segment_prefix="storyboard/MiniMaxH3", low_memory=True,
                ref_image_size="match", ref_video=None, ref_video_audio=None,
                ref_music=None, ref_images=None, panels=None) -> io.NodeOutput:
        # Autogrow hands us {"panel_1": {...}, "panel_2": {...}, ...}; keep
        # connected panels in socket order.
        def _idx(name):
            try:
                return int(name.rsplit("_", 1)[-1])
            except ValueError:
                return 0
        ordered = sorted((panels or {}).items(), key=lambda kv: _idx(kv[0]))
        panel_list = [p for _, p in ordered if p is not None]
        if not panel_list:
            raise ValueError("Storyboard Manager: connect at least one Storyboard Panel to panel_1.")
        global_ref_images = [img for _, img in sorted((ref_images or {}).items(),
                                                      key=lambda kv: _idx(kv[0]))
                             if img is not None]

        segments_only = (output == "segments only")
        if segments_only:
            save_segments = True

        width, height = _resolution(aspect, megapixels, multiple)
        crop_mode = "center" if panel_fit.startswith("crop") else "disabled"

        model = _cached("unet", unet_name,
                        lambda: core_nodes.UNETLoader().load_unet(unet_name, "default")[0])
        clip = _cached("clip", clip_name,
                       lambda: core_nodes.CLIPLoader().load_clip(clip_name, "minimax")[0])
        video_vae = _cached("vae", vae_name,
                            lambda: core_nodes.VAELoader().load_vae(vae_name)[0])
        audio_vae = _cached("audio_vae", audio_vae_name,
                            lambda: core_nodes.VAELoader().load_vae(audio_vae_name)[0])

        if lora_name and lora_name != "None":
            model = _cached("lora", (unet_name, lora_name, lora_strength),
                            lambda: core_nodes.LoraLoaderModelOnly().load_lora_model_only(
                                model, lora_name, lora_strength)[0])
        if sigma_shift:
            model = _apply_sigma_shift(model, shift_video, shift_audio)

        any_refs = bool(global_ref_images) or ref_video is not None or ref_music is not None \
            or any(p.get("ref_images") or p.get("ref_audio") is not None for p in panel_list)
        if any_refs:
            # Keyframes + references together need the cond-latent fix-up.
            model = model.clone()
            model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
                                       _COMBINED_WRAPPER_KEY, _combined_cond_wrapper)

        # ------------------------------------------------------------------
        # Prepare each panel image ONCE: a single resize to the canvas, and a
        # single VAE encode. Both sides of every cut then share the exact same
        # pixels and the exact same keyframe latent - no more seam stretching.
        panel_frames = []
        panel_latents = []
        for panel in panel_list:
            img = h3._resize(panel["image"][:1], width, height, crop_mode)
            panel_frames.append(img)
            panel_latents.append(video_vae.encode(img))

        # ------------------------------------------------------------------
        # Global references: encoded once, reused by every segment.
        global_items = []
        global_blocks = []
        global_ref_fp = []
        for img in global_ref_images:
            item, block = _encode_ref_image(video_vae, img, ref_image_size, width, height)
            global_items.append(item)
            global_blocks.append(block)
            global_ref_fp.append(_tensor_fingerprint(img))
        # The animation reference is trimmed against a segment's frame count;
        # encode lazily per distinct length so mixed durations stay correct.
        ref_video_cache = {}

        def global_refs_for(frame_count):
            items = list(global_items)
            blocks = list(global_blocks)
            if ref_video is not None:
                if frame_count not in ref_video_cache:
                    ref_video_cache[frame_count] = _encode_ref_video(
                        video_vae, audio_vae, ref_video, ref_video_audio, frame_count)
                v_items, v_block = ref_video_cache[frame_count]
                items.extend(v_items)
                blocks.append(v_block)
            return items, blocks

        music_item_block = None
        if ref_music is not None:
            z, rt = _encode_ref_audio(audio_vae, ref_music)
            music_item_block = ({"type": "audio"},
                                {"kind": "audio", "ref_audio_t": rt, "audio_latent": z})

        base_fingerprint = dict(
            width=width, height=height, steps=steps, sampler=sampler_name,
            scheduler=scheduler, unet=unet_name, clip=clip_name, vae=vae_name,
            audio_vae=audio_vae_name, panel_fit=panel_fit,
            lora=(lora_name, lora_strength) if lora_name != "None" else None,
            shift=(shift_video, shift_audio) if sigma_shift else None,
            ref_size=ref_image_size, global_refs=global_ref_fp,
            ref_video=_tensor_fingerprint(ref_video),
            ref_video_audio=_audio_fingerprint(ref_video_audio),
            ref_music=_audio_fingerprint(ref_music),
        )

        # ------------------------------------------------------------------
        all_frames = []
        all_waves = []
        segment_files = []
        sample_rate = None
        last_segment = None
        num_segments = len(panel_list)
        segment_bar = comfy.utils.ProgressBar(num_segments)

        for i, panel in enumerate(panel_list):
            comfy.model_management.throw_exception_if_processing_interrupted()

            prompt = _segment_prompt(panel)
            length = max(5, round(panel["duration"] * FPS))
            has_last = i + 1 < num_segments

            kind = "first/last-frame" if has_last else "image-to-video"
            print("[Geekatplay Storyboard] segment %d/%d (%s, %.1fs): %s"
                  % (i + 1, num_segments, kind, panel["duration"],
                     prompt.splitlines()[0][:80] if prompt else "<no prompt>"))

            panel_ref_images = panel.get("ref_images") or []
            panel_ref_audio = panel.get("ref_audio")

            fingerprint = _segment_fingerprint(
                prompt=prompt, length=length, seed=noise_seed + i,
                first=_tensor_fingerprint(panel_frames[i]),
                last=_tensor_fingerprint(panel_frames[i + 1]) if has_last else "none",
                panel_refs=[_tensor_fingerprint(r) for r in panel_ref_images],
                panel_audio=_audio_fingerprint(panel_ref_audio),
                **base_fingerprint,
            )
            path = _segment_path(segment_prefix, i + 1, fingerprint)

            restored = _load_segment(path) if resume and os.path.exists(path) else None
            if restored is not None:
                frames, wave, sr = restored
                print("[Geekatplay Storyboard]   reusing saved segment %s"
                      % os.path.basename(path))
            else:
                frame_count = h3.align_frame_count(length)
                ref_items, ref_blocks = global_refs_for(frame_count)
                for rimg in panel_ref_images:
                    item, block = _encode_ref_image(video_vae, rimg, ref_image_size, width, height)
                    ref_items.append(item)
                    ref_blocks.append(block)
                # Audio refs last: scene audio, then the shared music bed, so
                # music keeps the highest (and most stable) <Audio j> ordinal.
                if panel_ref_audio is not None:
                    z, rt = _encode_ref_audio(audio_vae, panel_ref_audio)
                    ref_items.append({"type": "audio"})
                    ref_blocks.append({"kind": "audio", "ref_audio_t": rt, "audio_latent": z})
                if music_item_block is not None:
                    ref_items.append(music_item_block[0])
                    ref_blocks.append(music_item_block[1])

                keyframes = [{"resolved_frame_index": 0,
                              "image": panel_frames[i], "latent": panel_latents[i]}]
                if has_last:
                    keyframes.append({"resolved_frame_index": -1,
                                      "image": panel_frames[i + 1],
                                      "latent": panel_latents[i + 1]})

                cond, latent, _ = _build_segment_cond(
                    clip, prompt, width, height, length, keyframes, ref_items, ref_blocks)
                samples = _sample_segment(
                    model, cond, latent, sampler_name, scheduler, steps, noise_seed + i)
                frames, wave, sr = _decode_segment(samples, video_vae, audio_vae)
                # Release the segment's sampling tensors before the next one so
                # a long storyboard doesn't accumulate dead VRAM.
                del cond, latent, samples
                comfy.model_management.soft_empty_cache()

                if save_segments:
                    # Saved untrimmed, so each file is a faithful standalone
                    # shot; the boundary-frame trim below is applied uniformly
                    # to fresh and restored segments alike.
                    _save_segment(path, frames, wave, sr)
                    print("[Geekatplay Storyboard]   saved %s" % os.path.basename(path))
            if save_segments:
                segment_files.append(path)
            sample_rate = sample_rate or sr

            if segments_only:
                last_segment = (frames, _fit_audio(wave, frames.shape[0], sr), sr)
                segment_bar.update(1)
                continue

            if i > 0:
                # The segment opens on the exact frame the previous one ended
                # on; drop that duplicate frame and the matching audio slice
                # so video and audio stay in sync across the whole cut.
                frames = frames[1:]
                wave = wave[..., int(round(sr / FPS)):]
            if sr != sample_rate:
                # A segment restored from its .mp4 can come back at the
                # container's rate rather than the audio VAE's; match the run's
                # rate or the soundtrack drifts out of sync at that join.
                wave = torchaudio.functional.resample(wave, sr, sample_rate)
            wave = _fit_audio(wave, frames.shape[0], sample_rate)
            if low_memory:
                frames = (frames.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
            all_frames.append(frames)
            all_waves.append(wave)
            segment_bar.update(1)

        paths_text = "\n".join(segment_files)

        if segments_only:
            frames, wave, sr = last_segment
            audio = {"waveform": wave, "sample_rate": sr}
            video = InputImpl.VideoFromComponents(
                Types.VideoComponents(images=frames, audio=audio, frame_rate=Fraction(FPS)))
            print("[Geekatplay Storyboard] segments-only run complete: %d file(s)" % len(segment_files))
            return io.NodeOutput(video, frames, audio, paths_text)

        frames = torch.cat(all_frames, dim=0)
        all_frames.clear()
        if frames.dtype == torch.uint8:
            frames = frames.float().div_(255.0)
        min_ch = min(w.shape[1] for w in all_waves)
        waveform = torch.cat([w[:, :min_ch] for w in all_waves], dim=-1)
        # Per-segment rounding can leave the sum a sample or two off the whole
        # movie's exact length; settle it once against the final frame count.
        audio = {
            "waveform": _fit_audio(waveform, frames.shape[0], sample_rate),
            "sample_rate": sample_rate,
        }
        video = InputImpl.VideoFromComponents(
            Types.VideoComponents(images=frames, audio=audio, frame_rate=Fraction(FPS)))
        return io.NodeOutput(video, frames, audio, paths_text)
