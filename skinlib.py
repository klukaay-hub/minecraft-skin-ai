"""Skin extraction and conversion utilities.

The fine-tuned Stable Diffusion model (monadical-labs/minecraft-skin-generator)
was trained on 768x768 images where the TOP half is an upscaled (x12) classic
64x32 Minecraft skin texture, and the bottom half is a 3D character render.

Pipeline:
  generated 768x768 RGB
    -> crop top half, NEAREST-resize to 64x32 (classic texture)
    -> detect background colour from unused texture areas, fill "holes"
       (background bleed inside used areas) from nearest valid neighbours
    -> convert classic 64x32 layout to modern 64x64 layout
       (duplicate limbs mirrored for the left side, transparent 2nd layers)
"""
from collections import Counter, deque

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Classic 64x32 layout: dict part -> face -> (x, y, w, h)
# ---------------------------------------------------------------------------
CLASSIC = {
    "head": {
        "top": (8, 0, 8, 8), "bottom": (0, 0, 8, 8),
        "right": (0, 8, 8, 8), "front": (8, 8, 8, 8),
        "left": (16, 8, 8, 8), "back": (24, 8, 8, 8),
    },
    "torso": {
        "top": (20, 16, 8, 4), "bottom": (20, 28, 8, 4),
        "right": (16, 20, 4, 12), "front": (20, 20, 8, 12),
        "left": (28, 20, 4, 12), "back": (32, 20, 8, 12),
    },
    "right_arm": {
        "top": (44, 16, 4, 4), "bottom": (48, 16, 4, 4),
        "right": (40, 20, 4, 12), "front": (44, 20, 4, 12),
        "left": (48, 20, 4, 12), "back": (52, 20, 4, 12),
    },
    "right_leg": {
        "top": (4, 16, 4, 4), "bottom": (8, 16, 4, 4),
        "right": (0, 20, 4, 12), "front": (4, 20, 4, 12),
        "left": (8, 20, 4, 12), "back": (12, 20, 4, 12),
    },
}

# ---------------------------------------------------------------------------
# Modern 64x64 layout
# ---------------------------------------------------------------------------
MODERN_HEAD = {
    "top": (8, 0, 8, 8), "bottom": (0, 0, 8, 8),
    "right": (0, 8, 8, 8), "front": (8, 8, 8, 8),
    "left": (16, 8, 8, 8), "back": (24, 8, 8, 8),
}
MODERN_TORSO = {
    "top": (20, 16, 8, 4), "bottom": (20, 28, 8, 4),
    "right": (18, 20, 4, 12), "front": (20, 20, 8, 12),
    "left": (32, 20, 4, 12), "back": (40, 20, 8, 12),
}
MODERN_RIGHT_ARM = {
    "top": (44, 16, 4, 4), "bottom": (48, 16, 4, 4),
    "right": (40, 20, 4, 12), "front": (44, 20, 4, 12),
    "left": (48, 20, 4, 12), "back": (52, 20, 4, 12),
}
MODERN_RIGHT_LEG = {
    "top": (4, 16, 4, 4), "bottom": (8, 16, 4, 4),
    "right": (0, 20, 4, 12), "front": (4, 20, 4, 12),
    "left": (8, 20, 4, 12), "back": (12, 20, 4, 12),
}
MODERN_LEFT_LEG = {
    "top": (20, 48, 4, 4), "bottom": (24, 48, 4, 4),
    "right": (16, 52, 4, 12), "front": (20, 52, 4, 12),
    "left": (24, 52, 4, 12), "back": (28, 52, 4, 12),
}
MODERN_LEFT_ARM = {
    "top": (36, 48, 4, 4), "bottom": (40, 48, 4, 4),
    "right": (32, 52, 4, 12), "front": (36, 52, 4, 12),
    "left": (40, 52, 4, 12), "back": (44, 52, 4, 12),
}

FACES = ("top", "bottom", "right", "front", "left", "back")


def _rect_mask(w, h, rects):
    mask = np.zeros((h, w), dtype=bool)
    for (x, y, rw, rh) in rects:
        mask[y:y + rh, x:x + rw] = True
    return mask


def _classic_used_mask():
    rects = [r for part in CLASSIC.values() for r in part.values()]
    return _rect_mask(64, 32, rects)


def _paste(src, src_rect, dst, dst_rect, flip=False):
    sx, sy, sw, sh = src_rect
    dx, dy, dw, dh = dst_rect
    assert (sw, sh) == (dw, dh), (src_rect, dst_rect)
    tile = src.crop((sx, sy, sx + sw, sy + sh))
    if flip:
        tile = tile.transpose(Image.FLIP_LEFT_RIGHT)
    dst.paste(tile, (dx, dy))


def _fill_holes(arr, hole_mask, used_mask):
    """Fill hole pixels (inside used area) from nearest valid used neighbours (BFS)."""
    h, w = hole_mask.shape
    out = arr.copy()
    filled = hole_mask.copy()
    q = deque()
    # Seed with valid used pixels adjacent to a hole.
    ys, xs = np.nonzero(used_mask & ~hole_mask)
    valid = set(zip(xs.tolist(), ys.tolist()))
    for x, y in valid:
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < w and 0 <= ny < h and hole_mask[ny, nx] and not filled[ny, nx] is False:
                pass
    # Simpler multi-source BFS: queue all valid used pixels, expand into holes.
    visited = np.zeros_like(hole_mask)
    for x, y in valid:
        visited[y, x] = True
        q.append((x, y))
    remaining = int(hole_mask.sum())
    while q and remaining > 0:
        x, y = q.popleft()
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < w and 0 <= ny < h and not visited[ny, nx] and used_mask[ny, nx]:
                if hole_mask[ny, nx]:
                    out[ny, nx] = out[y, x]
                    remaining -= 1
                visited[ny, nx] = True
                q.append((nx, ny))
    # Any holes still unfilled (disconnected islands): use median used colour.
    if remaining > 0:
        used_px = arr[used_mask & ~hole_mask]
        if len(used_px):
            med = np.median(used_px, axis=0).astype(np.uint8)
        else:
            med = np.array([255, 0, 255], dtype=np.uint8)
        still = hole_mask & ~visited
        out[still] = med
    return out


def extract_classic_skin(generated: Image.Image, threshold: float = 30.0) -> Image.Image:
    """768x768 generated image -> classic 64x32 RGBA skin."""
    w, h = generated.size
    top = generated.crop((0, 0, w, h // 2)).resize((64, 32), Image.NEAREST).convert("RGB")
    arr = np.asarray(top).astype(np.int32)

    used = _classic_used_mask()
    # Background colour = most common colour among UNUSED pixels.
    unused_px = [tuple(c) for c in arr[~used].reshape(-1, 3)]
    bg = Counter(unused_px).most_common(1)[0][0]
    bg_arr = np.array(bg, dtype=np.int32)

    dist = np.sqrt(((arr - bg_arr) ** 2).sum(axis=2))
    hole = used & (dist < threshold)

    filled = _fill_holes(arr.astype(np.uint8), hole, used)

    out = Image.new("RGBA", (64, 32), (0, 0, 0, 0))
    rgb = Image.fromarray(filled, "RGB").convert("RGBA")
    alpha = np.where(used, 255, 0).astype(np.uint8)
    rgb.putalpha(Image.fromarray(alpha, "L"))
    out = rgb
    return out


def classic_to_modern(classic: Image.Image) -> Image.Image:
    """Classic 64x32 RGBA -> modern 64x64 RGBA (mirrored left limbs, transparent 2nd layers)."""
    modern = Image.new("RGBA", (64, 64), (0, 0, 0, 0))

    for face in FACES:
        _paste(classic, CLASSIC["head"][face], modern, MODERN_HEAD[face])
        _paste(classic, CLASSIC["torso"][face], modern, MODERN_TORSO[face])
        _paste(classic, CLASSIC["right_arm"][face], modern, MODERN_RIGHT_ARM[face])
        _paste(classic, CLASSIC["right_leg"][face], modern, MODERN_RIGHT_LEG[face])

    # Left limbs: mirrored copies of right limbs.
    mirror = {"front": "front", "back": "back", "left": "right", "right": "left",
              "top": "top", "bottom": "bottom"}
    for face in FACES:
        _paste(classic, CLASSIC["right_leg"][mirror[face]], modern, MODERN_LEFT_LEG[face], flip=True)
        _paste(classic, CLASSIC["right_arm"][mirror[face]], modern, MODERN_LEFT_ARM[face], flip=True)

    return modern


def generated_to_skin(generated: Image.Image, threshold: float = 30.0) -> Image.Image:
    """Full pipeline: generated image -> modern 64x64 skin PNG-ready image."""
    classic = extract_classic_skin(generated, threshold=threshold)
    return classic_to_modern(classic)


def render_front_preview(skin64: Image.Image, scale: int = 10) -> Image.Image:
    """Flat front-facing paper-doll preview of a modern 64x64 skin."""
    # Face rects in modern layout: (x, y, w, h)
    HEAD_FRONT = (8, 8, 8, 8)
    HEAD_HAT_FRONT = (40, 8, 8, 8)
    TORSO_FRONT = (20, 20, 8, 12)
    R_ARM_FRONT = (44, 20, 4, 12)
    L_ARM_FRONT = (36, 52, 4, 12)
    R_LEG_FRONT = (4, 20, 4, 12)
    L_LEG_FRONT = (20, 52, 4, 12)

    # Canvas in skin-pixel units: width 16 (arm+torso+arm), height 32 (head+torso+legs)
    canvas = Image.new("RGBA", (16 * scale, 32 * scale), (0, 0, 0, 0))

    def face(rect):
        x, y, w, h = rect
        return skin64.crop((x, y, x + w, y + h)).resize((w * scale, h * scale), Image.NEAREST)

    def place(rect, dx, dy):
        canvas.paste(face(rect), (dx * scale, dy * scale), face(rect))

    place(R_ARM_FRONT, 0, 8)    # right arm: x0..4, y8..20 (below head level)
    place(TORSO_FRONT, 4, 8)    # torso:   x4..12, y8..20
    place(L_ARM_FRONT, 12, 8)   # left arm: x12..16
    place(HEAD_FRONT, 4, 0)     # head:    x4..12, y0..8
    # hat layer over head front
    hat = face(HEAD_HAT_FRONT)
    head_img = canvas.crop((4 * scale, 0, 12 * scale, 8 * scale))
    head_img.alpha_composite(hat)
    canvas.paste(head_img, (4 * scale, 0), head_img)
    place(R_LEG_FRONT, 4, 20)   # legs: y20..32
    place(L_LEG_FRONT, 8, 20)
    return canvas


# ---------------------------------------------------------------------------
# Edit mode: modern 64x64 skin -> classic 64x32 -> 768x768 atlas image
# (the format the model was trained on), so a ready skin can be fed back
# into the model for img2img / inpainting edits.
# ---------------------------------------------------------------------------

def modern_to_classic(modern):
    """Modern 64x64 RGBA -> classic 64x32 RGBA (right limbs kept as-is)."""
    classic = Image.new("RGBA", (64, 32), (0, 0, 0, 0))
    for face in FACES:
        _paste(modern, MODERN_HEAD[face], classic, CLASSIC["head"][face])
        _paste(modern, MODERN_TORSO[face], classic, CLASSIC["torso"][face])
        _paste(modern, MODERN_RIGHT_ARM[face], classic, CLASSIC["right_arm"][face])
        _paste(modern, MODERN_RIGHT_LEG[face], classic, CLASSIC["right_leg"][face])
    return classic


def skin_to_atlas768(modern, bg=(141, 142, 144)):
    """Modern 64x64 skin -> 768x768 RGB image the model expects.

    Top half (768x384): classic 64x32 atlas upscaled x12 (NEAREST).
    Unused cells filled with neutral grey like real model outputs.
    Bottom half: plain background.
    """
    classic = modern_to_classic(modern.convert("RGBA"))
    top = classic.resize((768, 384), Image.NEAREST)
    canvas = Image.new("RGB", (768, 768), bg)
    bg_img = Image.new("RGBA", (768, 384), bg + (255,))
    bg_img.alpha_composite(top)
    canvas.paste(bg_img.convert("RGB"), (0, 0))
    return canvas


def classic_mask768(mask64x32):
    """64x32 L mask (255 = edit here) -> 768x384 L mask for the top half."""
    return mask64x32.convert("L").resize((768, 384), Image.NEAREST)


def _limb_mask_hit(mask, part):
    """True if any classic-layout pixel of `part` is marked in the mask."""
    m = np.asarray(mask.convert("L")) > 127
    for (x, y, w, h) in CLASSIC[part].values():
        if m[y:y + h, x:x + w].any():
            return True
    return False


def _classic_to_modern_mask(mask64x32):
    """Classic 64x32 edit mask -> modern 64x64 mask (same part/face mapping).

    Left limbs inherit the mask of their right counterpart, because a classic
    skin stores only one (right) copy and the modern left copy is its mirror.
    """
    m = np.zeros((64, 64), dtype=bool)
    src = np.asarray(mask64x32.convert("L")) > 127
    def take(part_dict, modern_dict):
        for face in FACES:
            sx, sy, sw, sh = part_dict[face]
            dx, dy, dw, dh = modern_dict[face]
            m[dy:dy + dh, dx:dx + dw] = src[sy:sy + sh, sx:sx + sw]
    take(CLASSIC["head"], MODERN_HEAD)
    take(CLASSIC["torso"], MODERN_TORSO)
    take(CLASSIC["right_arm"], MODERN_RIGHT_ARM)
    take(CLASSIC["right_leg"], MODERN_RIGHT_LEG)
    # Left limbs mirror the right ones.
    mirror = {"front": "front", "back": "back", "left": "right", "right": "left",
              "top": "top", "bottom": "bottom"}
    for face in FACES:
        sx, sy, sw, sh = CLASSIC["right_leg"][mirror[face]]
        dx, dy, dw, dh = MODERN_LEFT_LEG[face]
        m[dy:dy + dh, dx:dx + dw] = src[sy:sy + sh, sx:sx + sw]
        sx, sy, sw, sh = CLASSIC["right_arm"][mirror[face]]
        dx, dy, dw, dh = MODERN_LEFT_ARM[face]
        m[dy:dy + dh, dx:dx + dw] = src[sy:sy + sh, sx:sx + sw]
    return m


def composite_edit(original_modern, edited_modern, mask64x32):
    """Original modern skin with edited pixels taken ONLY inside the mask.

    The mask lives in classic 64x32 space. It is expanded to modern 64x64
    (left limbs inherit their right counterpart's mask). Every modern pixel
    outside that expanded mask is copied from the original bit-for-bit —
    including second layers and a distinct modern left limb when its right
    counterpart was not edited. Inside the mask the pixel comes from the
    edited skin (which the generator pipeline emits with transparent second
    layers, matching a fresh generation).
    """
    mask = mask64x32.convert("L")
    m = _classic_to_modern_mask(mask)
    orig = np.asarray(original_modern.convert("RGBA")).copy()
    edit = np.asarray(edited_modern.convert("RGBA"))
    out = orig.copy()
    out[m] = edit[m]
    return Image.fromarray(out, "RGBA")
