"""Storyboard Panel node.

One panel = one keyframe of the storyboard: the start image of a shot, the
animation prompt that carries the shot from this panel to the next one, an
optional dedicated audio line, and the shot duration in seconds.

A panel can also carry scene-local references that apply only to its own
segment: up to two reference images (a character sheet or prop that only
appears in this scene) and one reference audio (a voice or effect for this
scene). Global references that should hold across the whole movie - character
sheets, an animation reference video, the music bed - belong on the Storyboard
Manager instead.

Panels are consumed by the Storyboard Manager, which turns every consecutive
pair of panels into a MiniMax H3 first/last-frame segment.
"""


class GAPStoryboardPanel:
    CATEGORY = "Geekatplay Studio - Vladimir Chopine/Storyboard"
    RETURN_TYPES = ("GAP_STORYBOARD_PANEL",)
    RETURN_NAMES = ("panel",)
    FUNCTION = "build"
    DESCRIPTION = (
        "One storyboard panel: start image, animation prompt (motion from this "
        "panel to the next one), optional audio description, shot duration, and "
        "optional scene-local references (images / audio) that apply to this "
        "segment only. Connect to the Storyboard Manager - a new panel input "
        "appears there automatically for the next shot."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Start frame of this shot. It also becomes the last frame of the previous shot, so consecutive panels stitch seamlessly."}),
                "animation": ("STRING", {
                    "multiline": True,
                    "default": "The camera slowly pushes in while ...",
                    "tooltip": "Describe the motion, camera work and action that carries this panel toward the next panel's image.",
                }),
                "audio": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Optional. Dialogue / SFX / music for this shot. Added to the prompt as a separate 'Audio:' line (MiniMax H3 generates native audio from it).",
                }),
                "duration": ("FLOAT", {
                    "default": 5.0, "min": 0.5, "max": 15.0, "step": 0.1,
                    "tooltip": "Shot length in seconds. Snapped to the model's 17k+5 frame grid at 24 fps.",
                }),
            },
            "optional": {
                "ref_image_1": ("IMAGE", {"tooltip": "Scene-local reference image for this segment only (a prop, secondary character, lighting reference). Its <Picture i> ordinal comes after the manager's global reference images."}),
                "ref_image_2": ("IMAGE", {"tooltip": "Second scene-local reference image."}),
                "ref_audio": ("AUDIO", {"tooltip": "Scene-local reference audio for this segment only (a voice sample, a sound effect). Prompt it as its <Audio j>."}),
            },
        }

    def build(self, image, animation, audio, duration,
              ref_image_1=None, ref_image_2=None, ref_audio=None):
        panel = {
            "image": image,
            "animation": (animation or "").strip(),
            "audio": (audio or "").strip(),
            "duration": float(duration),
            "ref_images": [r for r in (ref_image_1, ref_image_2) if r is not None],
            "ref_audio": ref_audio,
        }
        return (panel,)
