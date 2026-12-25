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
        "top": (20, 16, 8, 4), "bottom": (28, 16, 8, 4),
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
    "top": (20, 16, 8, 4), "bottom": (28, 16, 8, 4),
    "right": (16, 20, 4, 12), "front": (20, 20, 8, 12),
    "left": (28, 20, 4, 12), "back": (32, 20, 8, 12),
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
    TORSO_JACKET_FRONT = (20, 36, 8, 12)
    R_ARM_FRONT = (44, 20, 4, 12)
    R_ARM_SLEEVE_FRONT = (44, 36, 4, 12)
    L_ARM_FRONT = (36, 52, 4, 12)
    L_ARM_SLEEVE_FRONT = (52, 52, 4, 12)
    R_LEG_FRONT = (4, 20, 4, 12)
    R_LEG_PANTS_FRONT = (4, 36, 4, 12)
    L_LEG_FRONT = (20, 52, 4, 12)
    L_LEG_PANTS_FRONT = (4, 52, 4, 12)

    # Canvas in skin-pixel units: width 16 (arm+torso+arm), height 32 (head+torso+legs)
    canvas = Image.new("RGBA", (16 * scale, 32 * scale), (0, 0, 0, 0))

    def face(rect):
        x, y, w, h = rect
        return skin64.crop((x, y, x + w, y + h)).resize((w * scale, h * scale), Image.NEAREST)

    def place(rect, dx, dy):
        tile = face(rect)
        canvas.paste(tile, (dx * scale, dy * scale), tile)

    def place_over(base_rect, over_rect, dx, dy):
        # Base front, then its second-layer front composited on top.
        place(base_rect, dx, dy)
        x0, y0 = dx * scale, dy * scale
        w, h = base_rect[2] * scale, base_rect[3] * scale
        region = canvas.crop((x0, y0, x0 + w, y0 + h))
        region.alpha_composite(face(over_rect))
        canvas.paste(region, (x0, y0), region)

    place_over(R_ARM_FRONT, R_ARM_SLEEVE_FRONT, 0, 8)   # right arm: x0..4, y8..20
    place_over(TORSO_FRONT, TORSO_JACKET_FRONT, 4, 8)   # torso:   x4..12, y8..20
    place_over(L_ARM_FRONT, L_ARM_SLEEVE_FRONT, 12, 8)  # left arm: x12..16
    place_over(HEAD_FRONT, HEAD_HAT_FRONT, 4, 0)        # head:    x4..12, y0..8
    place_over(R_LEG_FRONT, R_LEG_PANTS_FRONT, 4, 20)   # legs: y20..32
    place_over(L_LEG_FRONT, L_LEG_PANTS_FRONT, 8, 20)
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


# ---------------------------------------------------------------------------
# Second layer (overlay): hat / jacket / sleeves / pants as own algorithm.
# The diffusion model was trained on classic skins and only emits the base
# layer, so the overlay is built procedurally from the base skin itself:
# edge detection on the base texture -> slightly darker/shaded outline pixels
# placed on the matching overlay faces, expanded by 0 (tight) to 2 px.
# This gives hats, jackets, sleeves and pants that actually render in-game
# (Minecraft shows the second layer when the player enables it) without any
# extra model weights.
# ---------------------------------------------------------------------------

# Modern second-layer (overlay) rectangles: part -> face -> (x, y, w, h)
MODERN_HEAD_HAT = {
    "top": (40, 0, 8, 8), "bottom": (32, 0, 8, 8),
    "right": (32, 8, 8, 8), "front": (40, 8, 8, 8),
    "left": (48, 8, 8, 8), "back": (56, 8, 8, 8),
}
MODERN_TORSO_JACKET = {
    "top": (20, 32, 8, 4), "bottom": (28, 32, 8, 4),
    "right": (16, 36, 4, 12), "front": (20, 36, 8, 12),
    "left": (28, 36, 4, 12), "back": (32, 36, 8, 12),
}
MODERN_RIGHT_ARM_SLEEVE = {
    "top": (44, 32, 4, 4), "bottom": (48, 32, 4, 4),
    "right": (40, 36, 4, 12), "front": (44, 36, 4, 12),
    "left": (48, 36, 4, 12), "back": (52, 36, 4, 12),
}
MODERN_RIGHT_LEG_PANTS = {
    "top": (4, 32, 4, 4), "bottom": (8, 32, 4, 4),
    "right": (0, 36, 4, 12), "front": (4, 36, 4, 12),
    "left": (8, 36, 4, 12), "back": (12, 36, 4, 12),
}
# Left leg overlay block is (0..15, 48..63); left arm sleeve block is (48..63, 48..63).
MODERN_LEFT_LEG_PANTS = {
    "top": (4, 48, 4, 4), "bottom": (8, 48, 4, 4),
    "right": (0, 52, 4, 12), "front": (4, 52, 4, 12),
    "left": (8, 52, 4, 12), "back": (12, 52, 4, 12),
}
MODERN_LEFT_ARM_SLEEVE = {
    "top": (52, 48, 4, 4), "bottom": (56, 48, 4, 4),
    "right": (48, 52, 4, 12), "front": (52, 52, 4, 12),
    "left": (56, 52, 4, 12), "back": (60, 52, 4, 12),
}

OVERLAY_PARTS = {
    "head": (MODERN_HEAD, MODERN_HEAD_HAT),
    "torso": (MODERN_TORSO, MODERN_TORSO_JACKET),
    "right_arm": (MODERN_RIGHT_ARM, MODERN_RIGHT_ARM_SLEEVE),
    "right_leg": (MODERN_RIGHT_LEG, MODERN_RIGHT_LEG_PANTS),
    "left_arm": (MODERN_LEFT_ARM, MODERN_LEFT_ARM_SLEEVE),
    "left_leg": (MODERN_LEFT_LEG, MODERN_LEFT_LEG_PANTS),
}

# Base face -> overlay face of the same orientation (identity, kept explicit).
_OVERLAY_FACE = {f: f for f in FACES}


def _shade_pixel(px, factor):
    r, g, b, a = px
    return (max(0, min(255, int(r * factor))),
            max(0, min(255, int(g * factor))),
            max(0, min(255, int(b * factor))), 255)


def build_second_layer(skin64, expand=1, shade=0.82, parts=("head", "torso", "right_arm", "left_arm", "right_leg", "left_leg")):
    """Build a second-layer overlay for a modern 64x64 skin.

    For each requested part, base-texture edges (where a pixel differs from
    its right/bottom neighbour) are traced onto the matching overlay faces,
    darkened by `shade`, and dilated by `expand` pixels (0 = outline only,
    1 = outline + inner fill, 2 = chunky). Hat/jacket/sleeve/pants then show
    in-game when the player enables the second layer. Returns a NEW skin;
    the base layer pixels of the input are never modified.
    """
    img = skin64.convert("RGBA")
    arr = np.array(img)
    expand = max(0, min(2, int(expand)))
    for part in parts:
        if part not in OVERLAY_PARTS:
            continue
        base_map, over_map = OVERLAY_PARTS[part]
        for face in FACES:
            bx, by, bw, bh = base_map[face]
            ox, oy, ow, oh = over_map[_OVERLAY_FACE[face]]
            face_px = arr[by:by + bh, bx:bx + bw]
            # Edge mask inside this face: differs from right or bottom neighbour.
            edge = np.zeros((bh, bw), dtype=bool)
            if bw > 1:
                d = np.abs(face_px[:, :-1, :3].astype(int) - face_px[:, 1:, :3].astype(int)).sum(axis=2)
                edge[:, :-1] |= d > 24
                edge[:, 1:] |= d > 24
            if bh > 1:
                d = np.abs(face_px[:-1, :, :3].astype(int) - face_px[1:, :, :3].astype(int)).sum(axis=2)
                edge[:-1, :] |= d > 24
                edge[1:, :] |= d > 24
            # Fallback for flat/uniform faces: outline the face border so a
            # solid-colour skin still gets a visible overlay contour instead
            # of an empty second layer.
            if not edge.any():
                edge[0, :] = True
                edge[-1, :] = True
                edge[:, 0] = True
                edge[:, -1] = True
            # Dilate edges by `expand` (keeps the overlay inside the face).
            m = edge.copy()
            for _ in range(expand):
                dil = m.copy()
                dil[1:, :] |= m[:-1, :]
                dil[:-1, :] |= m[1:, :]
                dil[:, 1:] |= m[:, :-1]
                dil[:, :-1] |= m[:, 1:]
                m = dil
            # Write shaded base colours into the overlay face.
            sub = arr[oy:oy + oh, ox:ox + ow].copy()
            for yy in range(oh):
                for xx in range(ow):
                    if m[yy, xx]:
                        sub[yy, xx] = _shade_pixel(tuple(face_px[yy, xx]), shade)
            arr[oy:oy + oh, ox:ox + ow] = sub
    return Image.fromarray(arr, "RGBA")


def clear_second_layer(skin64, parts=("head", "torso", "right_arm", "left_arm", "right_leg", "left_leg")):
    """Make the requested overlay areas fully transparent (base untouched)."""
    img = skin64.convert("RGBA")
    arr = np.asarray(img).copy()
    for part in parts:
        if part not in OVERLAY_PARTS:
            continue
        _, over_map = OVERLAY_PARTS[part]
        for face in FACES:
            ox, oy, ow, oh = over_map[face]
            arr[oy:oy + oh, ox:ox + ow, 3] = 0
    return Image.fromarray(arr, "RGBA")


def has_second_layer(skin64):
    """True if any overlay pixel is opaque."""
    arr = np.asarray(skin64.convert("RGBA"))
    for part in OVERLAY_PARTS.values():
        for (x, y, w, h) in part[1].values():
            if (arr[y:y + h, x:x + w, 3] > 0).any():
                return True
    return False


# ---------------------------------------------------------------------------
# Merge several skins into one: take chosen parts from different sources.
# Parts are taken in modern layout; left limbs follow the right limb choice
# unless an explicit left part is given (then that exact modern left limb,
# mirrored appropriately by the caller, is used as-is).
# ---------------------------------------------------------------------------

MODERN_PARTS = {
    "head": MODERN_HEAD,
    "torso": MODERN_TORSO,
    "right_arm": MODERN_RIGHT_ARM,
    "right_leg": MODERN_RIGHT_LEG,
    "left_arm": MODERN_LEFT_ARM,
    "left_leg": MODERN_LEFT_LEG,
}

# modern part -> (classic-side source part for mirroring when needed)
_MIRROR_FACE = {"front": "front", "back": "back", "left": "right", "right": "left",
                "top": "top", "bottom": "bottom"}


def _copy_part(src, part, dst, flip=False):
    mapping = MODERN_PARTS[part]
    for face in FACES:
        _paste(src, mapping[face], dst, mapping[face], flip=flip)


def merge_skins(base, donors):
    """Merge skins into one. `donors` maps part name -> skin image (or None).

    Rules:
      * base provides every part by default (including its second layer).
      * donor part replaces that part of the base, second layer included
        (overlay faces are copied too; transparent overlay in the donor
        clears the base overlay for that part).
      * 'right_arm'/'right_leg' donors also mirror onto the left limb
        (flipped) unless an explicit 'left_arm'/'left_leg' donor is given.
      * 'head' donor likewise brings its hat layer.
    Returns a new modern 64x64 RGBA image.
    """
    out = base.convert("RGBA").copy()
    # First copy right limbs + mirrors, then explicit left limbs override.
    order = ["head", "torso", "right_leg", "right_arm", "left_leg", "left_arm"]
    for part in order:
        donor = donors.get(part)
        if donor is None:
            continue
        donor = donor.convert("RGBA")
        _copy_part(donor, part, out, flip=False)
        # copy overlay of that part too (same face names)
        if part in OVERLAY_PARTS:
            over = OVERLAY_PARTS[part][1]
            for face in FACES:
                _paste(donor, over[face], out, over[face])
        if part == "right_arm" and donors.get("left_arm") is None:
            # mirror donor right arm onto base left arm (flipped faces)
            for face in FACES:
                _paste(donor, MODERN_RIGHT_ARM[_MIRROR_FACE[face]], out,
                       MODERN_LEFT_ARM[face], flip=True)
                _paste(donor, MODERN_RIGHT_ARM_SLEEVE[_MIRROR_FACE[face]], out,
                       MODERN_LEFT_ARM_SLEEVE[face], flip=True)
        if part == "right_leg" and donors.get("left_leg") is None:
            for face in FACES:
                _paste(donor, MODERN_RIGHT_LEG[_MIRROR_FACE[face]], out,
                       MODERN_LEFT_LEG[face], flip=True)
                _paste(donor, MODERN_RIGHT_LEG_PANTS[_MIRROR_FACE[face]], out,
                       MODERN_LEFT_LEG_PANTS[face], flip=True)
    return out


# ---------------------------------------------------------------------------
# Neural finish (v1.4): the SAME SD1.5 model polishes a result that was
# assembled pixel-exactly first (procedural second layer / donor merge).
# The diffusion model only understands the classic 64x32 base layer, so:
#   * the neural mask covers the base faces of the requested parts (the
#     model repaints clothing details there, which the procedural overlay
#     then follows), and
#   * the final assembly keeps the model output inside that mask, restores
#     every other base pixel from the assembled skin bit-for-bit, and
#     re-derives the second layer from the polished base. Donor parts and
#     untouched parts therefore can never be repainted away.
# ---------------------------------------------------------------------------

def _dilate_bool(mask, steps=1):
    m = mask.copy()
    for _ in range(max(0, int(steps))):
        dil = m.copy()
        dil[1:, :] |= m[:-1, :]
        dil[:-1, :] |= m[1:, :]
        dil[:, 1:] |= m[:, :-1]
        dil[:, :-1] |= m[:, 1:]
        m = dil
    return m


def _modern_part_mask(parts, include_overlay=False):
    m = np.zeros((64, 64), dtype=bool)
    for part in parts:
        if part not in MODERN_PARTS:
            continue
        for (x, y, w, h) in MODERN_PARTS[part].values():
            m[y:y + h, x:x + w] = True
        if include_overlay and part in OVERLAY_PARTS:
            for (x, y, w, h) in OVERLAY_PARTS[part][1].values():
                m[y:y + h, x:x + w] = True
    return m


def _modern_mask_to_classic(mask64):
    """Modern 64x64 bool mask -> classic 64x32 L image (right limbs)."""
    out = np.zeros((32, 64), dtype=np.uint8)
    pairs = ((MODERN_HEAD, CLASSIC["head"]), (MODERN_TORSO, CLASSIC["torso"]),
             (MODERN_RIGHT_ARM, CLASSIC["right_arm"]), (MODERN_RIGHT_LEG, CLASSIC["right_leg"]))
    for modern_map, classic_map in pairs:
        for face in FACES:
            sx, sy, sw, sh = modern_map[face]
            dx, dy, dw, dh = classic_map[face]
            out[dy:dy + dh, dx:dx + dw] = np.where(mask64[sy:sy + sh, sx:sx + sw], 255, 0)
    return Image.fromarray(out, "L")


def overlay_neural_mask(parts, dilate=1):
    """Classic-space mask of base faces whose clothing the model may polish
    when it invents the second layer (hat/jacket/sleeve/pants areas)."""
    m = _modern_part_mask(parts, include_overlay=False)
    return _modern_mask_to_classic(_dilate_bool(m, dilate))


def merge_neural_mask(donor_parts, dilate=1):
    """Classic-space mask around merged donor parts: the model may only
    blend the seams of these parts; everything else stays bit-for-bit."""
    m = _modern_part_mask(donor_parts, include_overlay=False)
    return _modern_mask_to_classic(_dilate_bool(m, dilate))


def _modern_border_mask(parts):
    """Modern bool mask of the 1-px border ring of each donor part's faces
    (the actual seams where parts meet), interiors excluded."""
    m = np.zeros((64, 64), dtype=bool)
    for part in parts:
        if part not in MODERN_PARTS:
            continue
        for (x, y, w, h) in MODERN_PARTS[part].values():
            m[y, x:x + w] = True
            if h > 1:
                m[y + h - 1, x:x + w] = True
            m[y:y + h, x] = True
            if w > 1:
                m[y:y + h, x + w - 1] = True
    return m


def assemble_neural_overlay(assembled, polished_classic_modern, parts, expand=1, shade=0.82):
    """Final second layer after neural polish.

    Base pixels come from the polished skin inside the classic mask of
    `parts` (expanded to modern, left limbs mirror right) and from the
    assembled skin everywhere else. The second layer is then rebuilt from
    that final base, so hat/jacket/sleeves/pants always follow the
    neural-polished clothing instead of the pre-polish outline.
    """
    mask = overlay_neural_mask(parts, dilate=0)
    base = composite_edit(assembled, polished_classic_modern, mask)
    return build_second_layer(base, expand=expand, shade=shade, parts=parts)


def assemble_neural_merge(assembled, polished_classic_modern, donor_parts):
    """Final merged skin after neural seam blending.

    Donor interiors (and their second layers) come from the pixel-exact
    assembly; the polished model output is accepted only on the 1-px
    border ring of donor faces — the seams where parts meet. Everything
    else, including donor interiors and untouched base parts, is restored
    bit-for-bit from the assembly.
    """
    seam = _modern_border_mask(donor_parts)
    orig = np.asarray(assembled.convert("RGBA")).copy()
    edit = np.asarray(polished_classic_modern.convert("RGBA"))
    out = orig.copy()
    out[seam] = edit[seam]
    return Image.fromarray(out, "RGBA")


# ---------------------------------------------------------------------------
# Style merge (v1.5): merge STYLES, not just parts.
#
# The user picks, pixel by pixel on the classic 64x32 atlas, which pixels
# come from which donor skin, and which skin is the MAIN one (the style
# reference). Assembly is still pixel-exact:
#   * start from the main skin;
#   * for every donor, copy only the marked classic pixels (and their
#     matching second-layer pixels when the donor has an opaque overlay
#     pixel at the corresponding position) onto the result;
#   * the marked classic pixels define the "adapt zone": the donor's
#     design taken from those pixels must be redrawn by the neural net in
#     the main skin's style (palette, shading, line/detail density).
#
# The same SD1.5 model then runs img2img on the assembled atlas with a
# prompt asking for ONE consistent pixel-art style matching the main skin.
# Final assembly after the model (assemble_style_merge):
#   * pixels that belong to the main skin (not marked by any donor) are
#     restored bit-for-bit;
#   * donor-marked pixels come from the model output (style-adapted),
#     but their second layer is rebuilt from the adapted base so hat /
#     jacket / sleeves / pants always match the adapted design;
#   * unmarked second-layer pixels of the main skin are preserved.
# Without the neural step the result is the pixel-exact assembly
# (donor pixels copied as-is) — the old fast behaviour.
# ---------------------------------------------------------------------------

def _modern_mask_from_classic(mask64x32):
    """Classic 64x32 L/bool mask -> modern 64x64 bool mask (mirrors limbs)."""
    return _classic_to_modern_mask(mask64x32)


def _overlay_mask_from_classic(mask64x32):
    """Modern bool mask of second-layer pixels matching a classic mask."""
    base_m = _classic_to_modern_mask(mask64x32)
    out = np.zeros((64, 64), dtype=bool)
    for part, (base_map, over_map) in OVERLAY_PARTS.items():
        for face in FACES:
            bx, by, bw, bh = base_map[face]
            ox, oy, ow, oh = over_map[face]
            out[oy:oy + oh, ox:ox + ow] = base_m[by:by + bh, bx:bx + bw]
    return out


def union_classic_masks(masks):
    """Union of classic 64x32 masks (PIL 'L' images or bool arrays)."""
    u = np.zeros((32, 64), dtype=bool)
    for m in masks:
        if m is None:
            continue
        if isinstance(m, np.ndarray):
            u |= m.astype(bool)
        else:
            u |= np.asarray(m.convert("L")) > 127
    return u


def assemble_style_merge(main_skin, donor_specs):
    """Pixel-exact style-merge assembly.

    `donor_specs` is a list of (donor_modern_skin, classic_mask64x32)
    tuples. Later donors win where masks overlap. Only marked classic
    pixels are copied from each donor; a marked base pixel also copies
    the donor's matching second-layer pixel when it is opaque, and
    clears the result's second-layer pixel when the donor's is
    transparent (so a donor hat/jacket never leaves main-skin remnants).
    Returns (assembled_modern, union_classic_mask_bool).
    """
    out = main_skin.convert("RGBA").copy()
    out_arr = np.asarray(out).copy()
    union = np.zeros((32, 64), dtype=bool)
    for donor, mask in donor_specs:
        if donor is None or mask is None:
            continue
        m = np.asarray(mask.convert("L")) > 127 if not isinstance(mask, np.ndarray) else mask.astype(bool)
        if not m.any():
            continue
        union |= m
        donor_arr = np.asarray(donor.convert("RGBA"))
        modern_m = _modern_mask_from_classic(mask)
        out_arr[modern_m] = donor_arr[modern_m]
        # second layer follows the donor at marked positions
        over_m = _overlay_mask_from_classic(mask)
        out_arr[over_m] = donor_arr[over_m]
    return Image.fromarray(out_arr, "RGBA"), union


def style_merge_adapt_mask(union_classic_mask, dilate=2):
    """Classic 64x32 L mask of the neural adapt zone for style merge.

    The zone is every donor-marked classic pixel dilated by `dilate`
    (default 2) so the model can also adjust the immediate surroundings
    and blend the donor design into the main skin around the marks.
    """
    m = union_classic_mask.astype(bool) if isinstance(union_classic_mask, np.ndarray) \
        else np.asarray(union_classic_mask.convert("L")) > 127
    return Image.fromarray((_dilate_bool(m, dilate) * 255).astype(np.uint8), "L")


def assemble_neural_style_merge(assembled, polished_classic_modern, union_classic_mask,
                                expand=1, shade=0.82):
    """Final style-merged skin after the neural style adaptation.

    * Main-skin pixels (outside every donor mask) are restored from the
      assembly bit-for-bit, second layer included.
    * Donor-marked base pixels come from the model output (redrawn in the
      main style).
    * The second layer inside donor-marked areas is rebuilt from the
      adapted base (like the neural overlay finish), so it always matches
      the adapted design; donor second-layer pixels outside marked areas
      were never copied in the first place.
    """
    mask_img = Image.fromarray((union_classic_mask.astype(np.uint8) * 255), "L") \
        if isinstance(union_classic_mask, np.ndarray) else union_classic_mask
    base = composite_edit(assembled, polished_classic_modern, mask_img)
    # Parts touched by the union (for the overlay rebuild below).
    m = np.asarray(mask_img.convert("L")) > 127
    parts = []
    for part in ("head", "torso", "right_arm", "left_arm", "right_leg", "left_leg"):
        classic_part = "right_arm" if part == "left_arm" else \
            "right_leg" if part == "left_leg" else part
        hit = False
        for (x, y, w, h) in CLASSIC[classic_part].values():
            if m[y:y + h, x:x + w].any():
                hit = True
                break
        if hit:
            parts.append(part)
    if not parts:
        return base
    # Start from the assembly (keeps donor second-layer pixels copied at
    # marked positions), then rebuild the overlay only where the base was
    # adapted by the model, following the adapted colours.
    # Clear the overlay of touched parts first: build_second_layer only
    # ADDS outline pixels, so donor overlay pixels copied by the assembly
    # would otherwise survive inside marked faces. After clearing, the
    # rebuilt overlay follows the adapted base exactly; the mask below
    # then restores unmarked overlay pixels from the assembly.
    cleared = clear_second_layer(base, parts=tuple(parts))
    rebuilt = build_second_layer(cleared, expand=expand, shade=shade, parts=tuple(parts))
    # Base layer must be the composite (assembled outside marks, polished
    # inside marks); the rebuilt overlay is accepted only inside marked
    # areas, everywhere else the assembled skin is restored exactly.
    out = np.asarray(assembled.convert("RGBA")).copy()
    base_arr = np.asarray(base)
    reb_arr = np.asarray(rebuilt)
    base_m = _classic_to_modern_mask(mask_img)
    over_m = _overlay_mask_from_classic(mask_img)
    out[base_m] = base_arr[base_m]
    # Rebuilt overlay is accepted only where the donor actually marked
    # pixels; unmarked overlay pixels of touched faces keep the assembly
    # (main skin's second layer) exactly.
    marked_over = over_m & _overlay_mask_from_classic(mask_img)
    out[marked_over] = reb_arr[marked_over]
    return Image.fromarray(out, "RGBA")
