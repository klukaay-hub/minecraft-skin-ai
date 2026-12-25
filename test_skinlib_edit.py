import sys
sys.path.insert(0, ".")
import numpy as np
from PIL import Image, ImageDraw
from skinlib import (CLASSIC, MODERN_LEFT_ARM, MODERN_LEFT_LEG, FACES,
                     classic_to_modern, composite_edit, modern_to_classic,
                     skin_to_atlas768, classic_mask768,
                     build_second_layer, clear_second_layer, has_second_layer,
                     merge_skins, render_front_preview,
                     MODERN_HEAD, MODERN_TORSO, MODERN_RIGHT_ARM, MODERN_RIGHT_LEG,
                     OVERLAY_PARTS)

def make_skin():
    # deterministic colorful modern skin
    arr = np.zeros((64,64,4), dtype=np.uint8)
    for y in range(64):
        for x in range(64):
            arr[y,x] = [(x*4)%256, (y*4)%256, ((x+y)*2)%256, 255]
    return Image.fromarray(arr, "RGBA")

def make_flat_skin():
    # Solid colours per base part, transparent overlay: like a fresh generation.
    arr = np.zeros((64,64,4), dtype=np.uint8)
    arr[:] = (200,200,200,0)
    parts = [(MODERN_HEAD, (220,60,60)), (MODERN_TORSO, (60,80,220)),
             (MODERN_RIGHT_ARM, (60,200,120)), (MODERN_RIGHT_LEG, (240,200,60)),
             (MODERN_LEFT_ARM, (200,120,220)), (MODERN_LEFT_LEG, (120,220,220))]
    for mp, rgb in parts:
        for (x,y,w,h) in mp.values():
            arr[y:y+h, x:x+w] = rgb + (255,)
    return Image.fromarray(arr, "RGBA")

def overlay_pixels(img, part=None):
    a = np.asarray(img)
    total = 0
    maps = OVERLAY_PARTS.items() if part is None else [(part, OVERLAY_PARTS[part])]
    for _, (_, over) in maps:
        for (x,y,w,h) in over.values():
            total += int((a[y:y+h, x:x+w, 3] > 0).sum())
    return total

def rect(mask, part):
    d = ImageDraw.Draw(mask)
    xs=[]; ys=[]
    for (x,y,w,h) in CLASSIC[part].values():
        d.rectangle([x,y,x+w-1,y+h-1], fill=255)
    return mask

orig = make_skin()
# make edited = completely different solid color via classic roundtrip trick:
edited = Image.new("RGBA", (64,64), (10,20,30,255))

# 1) head mask: outside classic mask unchanged; left limbs preserved exactly
mask = rect(Image.new("L",(64,32),0), "head")
out = composite_edit(orig, edited, mask)
oc, fc = np.asarray(modern_to_classic(orig)), np.asarray(modern_to_classic(out))
m = np.asarray(mask)>127
assert (oc[~m]==fc[~m]).all(), "outside head mask changed in classic space"
assert (oc[m]!=fc[m]).any(), "head mask area did not change"
# modern left arm/leg must equal orig exactly (mask didn't touch right limbs)
oa, fa = np.asarray(orig), np.asarray(out)
for face in FACES:
    x,y,w,h = MODERN_LEFT_ARM[face]
    assert (oa[y:y+h,x:x+w]==fa[y:y+h,x:x+w]).all(), "left arm changed on head edit"
    x,y,w,h = MODERN_LEFT_LEG[face]
    assert (oa[y:y+h,x:x+w]==fa[y:y+h,x:x+w]).all(), "left leg changed on head edit"
print("head mask OK")

# 2) right arm mask: left arm re-mirrored from edited right arm (differs from orig left)
mask2 = rect(Image.new("L",(64,32),0), "right_arm")
out2 = composite_edit(orig, edited, mask2)
oa2, fa2 = np.asarray(orig), np.asarray(out2)
changed=False
for face in FACES:
    x,y,w,h = MODERN_LEFT_ARM[face]
    if not (oa2[y:y+h,x:x+w]==fa2[y:y+h,x:x+w]).all():
        changed=True
assert changed, "left arm should be re-mirrored when right arm edited"
# right leg untouched -> left leg preserved
for face in FACES:
    x,y,w,h = MODERN_LEFT_LEG[face]
    assert (oa2[y:y+h,x:x+w]==fa2[y:y+h,x:x+w]).all(), "left leg changed on arm edit"
print("right arm mirror OK")

# 3) empty mask = identity pixel-for-pixel (modern)
mask3 = Image.new("L",(64,32),0)
out3 = composite_edit(orig, edited, mask3)
assert (np.asarray(orig)==np.asarray(out3)).all(), "empty mask must be identity"
print("empty mask identity OK")

# 4) atlas768 shape + mask768 shape
atlas = skin_to_atlas768(orig)
assert atlas.size==(768,768) and atlas.mode=="RGB"
assert classic_mask768(mask).size==(768,384)
print("atlas768 OK")

# 5) roundtrip classic->modern->classic preserves used pixels
c = modern_to_classic(orig)
rt = modern_to_classic(classic_to_modern(c))
used = np.asarray(mask)>-1  # all
oc2, rc = np.asarray(c), np.asarray(rt)
# compare only used rects union
from skinlib import _classic_used_mask
u=_classic_used_mask()
assert (oc2[u]==rc[u]).all(), "roundtrip changed used pixels"
print("roundtrip OK")

# 6) overlay rectangles must not overlap each other or base rectangles
seen = {}
for name, (base, over) in OVERLAY_PARTS.items():
    for kind, mp in (("base", base), ("over", over)):
        for face, (x,y,w,h) in mp.items():
            for yy in range(y, y+h):
                for xx in range(x, x+w):
                    key = (xx, yy)
                    assert key not in seen, "pixel %r shared by %r and %r" % (key, seen.get(key), (name, face, kind))
                    seen[key] = (name, face, kind)
print("overlay layout OK (no overlaps)")

# 7) second layer on a flat skin: border fallback creates overlay, base untouched
flat = make_flat_skin()
assert not has_second_layer(flat), "flat generated skin unexpectedly has overlay"
built = build_second_layer(flat, expand=1)
assert has_second_layer(built), "flat skin got no second layer"
fa, ba = np.asarray(flat), np.asarray(built)
for mp, face in ((MODERN_HEAD,"front"), (MODERN_TORSO,"back"), (MODERN_RIGHT_ARM,"front")):
    x,y,w,h = mp[face]
    assert (fa[y:y+h,x:x+w]==ba[y:y+h,x:x+w]).all(), "base face changed: %s" % face
assert overlay_pixels(built, "head") > 0
assert overlay_pixels(built, "torso") > 0
assert overlay_pixels(built, "left_arm") > 0
print("second layer flat OK")

# 8) second layer on a patterned skin: edges are traced, only requested parts get overlay
pat = make_skin()
# Real generated skins have transparent overlay areas; mirror that here so
# "not requested" parts start from zero opaque overlay pixels.
pa = np.asarray(pat).copy()
for _, (_, over) in OVERLAY_PARTS.items():
    for (x,y,w,h) in over.values():
        pa[y:y+h, x:x+w, 3] = 0
pat = Image.fromarray(pa, "RGBA")
pat_built = build_second_layer(pat, expand=0, parts=("head",))
assert overlay_pixels(pat_built, "head") > 0, "patterned head got no overlay"
assert overlay_pixels(pat_built, "torso") == 0, "torso overlay created although not requested"
assert np.asarray(pat).shape == np.asarray(pat_built).shape
print("second layer patterned OK")

# 9) clear removes overlay completely and only in requested parts
cleared = clear_second_layer(built)
assert not has_second_layer(cleared), "clear left overlay pixels"
assert overlay_pixels(cleared) == 0
partial = clear_second_layer(built, parts=("head",))
assert overlay_pixels(partial, "head") == 0 and overlay_pixels(partial, "torso") > 0
print("clear second layer OK")

# 10) merge: two donors, right-to-left mirror, untouched parts keep base
base = make_flat_skin()
donor_head = build_second_layer(make_flat_skin(), expand=1, parts=("head",))
donor_torso = Image.new("RGBA", (64,64), (250,250,250,255))
merged = merge_skins(base, {"head": donor_head, "torso": donor_torso})
ma = np.asarray(merged)
x,y,w,h = MODERN_HEAD["front"]
assert (ma[y:y+h,x:x+w]==np.asarray(donor_head)[y:y+h,x:x+w]).all(), "head donor not applied"
assert overlay_pixels(merged, "head") == overlay_pixels(donor_head, "head"), "head hat not copied"
x,y,w,h = MODERN_TORSO["front"]
assert (ma[y:y+h,x:x+w]==np.asarray(donor_torso)[y:y+h,x:x+w]).all(), "torso donor not applied"
x,y,w,h = MODERN_RIGHT_ARM["front"]
assert (ma[y:y+h,x:x+w]==np.asarray(base)[y:y+h,x:x+w]).all(), "untouched right arm changed"
# right-leg donor mirrors onto left leg unless explicit left donor wins
donor_leg = Image.new("RGBA", (64,64), (15,15,15,255))
m2 = np.asarray(merge_skins(base, {"right_leg": donor_leg}))
x,y,w,h = MODERN_LEFT_LEG["front"]
assert (m2[y:y+h,x:x+w,0]==15).all(), "right leg donor did not mirror to left leg"
donor_left = Image.new("RGBA", (64,64), (99,99,99,255))
m3 = np.asarray(merge_skins(base, {"right_leg": donor_leg, "left_leg": donor_left}))
assert (m3[y:y+h,x:x+w,0]==99).all(), "explicit left leg donor should win over mirror"
print("merge OK")

# 11) preview composites second-layer fronts (jacket visible over torso)
prev_plain = np.asarray(render_front_preview(flat, scale=2))
prev_over = np.asarray(render_front_preview(built, scale=2))
assert prev_plain.shape == prev_over.shape
assert not (prev_plain==prev_over).all(), "preview ignores second layer"
print("preview overlay OK")
print("ALL TESTS PASSED")
