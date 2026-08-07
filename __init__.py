"""ComfyUI-Geekatplay-MinMax-Storyboard

Storyboard-to-video pack for MiniMax H3 (Geekatplay Studio / Vladimir Chopine).
Chain storyboard panels into one continuous video with native audio using the
model's first/last-frame (fl2va) conditioning.
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

# No WEB_DIRECTORY: the manager's growing panel sockets use ComfyUI's built-in
# Autogrow input, so the pack ships no frontend code.

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
