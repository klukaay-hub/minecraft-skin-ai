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

# 12) neural-finish masks: classic space, only requested/donor parts
from skinlib import overlay_neural_mask, merge_neural_mask, assemble_neural_overlay, assemble_neural_merge
from skinlib import CLASSIC as _CL
om = np.asarray(overlay_neural_mask(("torso",), dilate=0)) > 127
tx, ty, tw, th = _CL["torso"]["front"]
assert om[ty:ty+th, tx:tx+tw].all(), "overlay mask misses torso front"
hx, hy, hw, hh = _CL["head"]["front"]
assert not om[hy:hy+hh, hx:hx+hw].any(), "overlay mask leaks into head"
mm = np.asarray(merge_neural_mask(("head",), dilate=0)) > 127
assert mm[hy:hy+hh, hx:hx+hw].all() and not mm[ty:ty+th, tx:tx+tw].any()
print("neural masks OK")

# 13) neural overlay assembly: polished base inside mask, base preserved
#     outside, second layer rebuilt from the polished base (not the old one)
flat2 = make_flat_skin()
assembled = build_second_layer(flat2, expand=1, parts=("torso",))
polished = Image.new("RGBA", (64,64), (30,30,30,255))  # fake neural output
final = assemble_neural_overlay(assembled, polished, ("torso",), expand=1, shade=0.82)
fa2, fin = np.asarray(flat2), np.asarray(final)
x,y,w,h = MODERN_HEAD["front"]
assert (fin[y:y+h,x:x+w]==fa2[y:y+h,x:x+w]).all(), "neural overlay repainted untouched head"
x,y,w,h = MODERN_TORSO["front"]
assert (fin[y:y+h,x:x+w]==np.asarray(polished)[y:y+h,x:x+w]).all(), "polished torso not accepted"
assert overlay_pixels(final, "torso") > 0, "overlay not rebuilt after polish"
# rebuilt overlay must follow the POLISHED colour (30*0.82=24), not the old blue
_, over = OVERLAY_PARTS["torso"]
ox,oy,ow,oh = over["front"]
front_over = fin[oy:oy+oh, ox:ox+ow]
opaque = front_over[front_over[:, :, 3] > 0]
assert len(opaque) and (opaque[:, 0] <= 30).all(), "overlay still follows pre-polish base"
print("neural overlay assembly OK")

# 14) neural merge assembly: donor interiors preserved bit-for-bit, only the
#     1-px seam ring of donor faces may take polished pixels, untouched
#     base parts preserved completely
base14 = make_flat_skin()
donor14 = Image.new("RGBA", (64,64), (250,250,250,255))
assembled14 = merge_skins(base14, {"head": donor14})
polished14 = Image.new("RGBA", (64,64), (5,5,5,255))
final14 = assemble_neural_merge(assembled14, polished14, ("head",))
f14, a14, b14 = np.asarray(final14), np.asarray(assembled14), np.asarray(base14)
x,y,w,h = MODERN_HEAD["front"]
sub14 = f14[y:y+h,x:x+w]
assert (sub14[1:-1,1:-1]==a14[y:y+h,x:x+w][1:-1,1:-1]).all(), "donor interior repainted by neural finish"
assert (sub14[0,:]==np.asarray(polished14)[y:y+h,x:x+w][0,:]).all(), "seam ring did not accept polished pixels"
x,y,w,h = MODERN_TORSO["front"]
assert (f14[y:y+h,x:x+w]==b14[y:y+h,x:x+w]).all(), "untouched torso changed by neural finish"
print("neural merge assembly OK")
print("ALL TESTS PASSED")

# 15) style merge (v1.5): pixel marks from donors onto the MAIN skin.
# Only marked classic pixels (and matching second layer) come from donors;
# everything else stays the main skin bit-for-bit. Later donors win.
from skinlib import (assemble_style_merge, style_merge_adapt_mask,
                     assemble_neural_style_merge, union_classic_masks)
main15 = make_flat_skin()
donorA15 = Image.new("RGBA", (64, 64), (250, 10, 10, 255))
donorB15 = Image.new("RGBA", (64, 64), (10, 250, 10, 255))
maskA15 = Image.new("L", (64, 32), 0)
_px = maskA15.load()
for yy in range(8, 16):      # head front face in classic space
    for xx in range(8, 16):
        _px[xx, yy] = 255
maskB15 = Image.new("L", (64, 32), 0)
_px = maskB15.load()
for yy in range(20, 32):     # torso front in classic space
    for xx in range(20, 28):
        _px[xx, yy] = 255
assembled15, union15 = assemble_style_merge(main15, [(donorA15, maskA15), (donorB15, maskB15)])
a15, m15 = np.asarray(assembled15), np.asarray(main15)
x, y, w, h = MODERN_HEAD["front"]
assert (a15[y:y+h, x:x+w, 0] == 250).all() and (a15[y:y+h, x:x+w, 1] == 10).all(), "donor A head-front pixels not taken"
x, y, w, h = MODERN_TORSO["front"]
assert (a15[y:y+h, x:x+w, 1] == 250).all(), "donor B torso-front pixels not taken"
x, y, w, h = MODERN_HEAD["back"]
assert (a15[y:y+h, x:x+w] == m15[y:y+h, x:x+w]).all(), "unmarked main head back changed"
x, y, w, h = MODERN_RIGHT_LEG["front"]
assert (a15[y:y+h, x:x+w] == m15[y:y+h, x:x+w]).all(), "unmarked main leg changed"
assert union15[8:16, 8:16].all() and union15[20:32, 20:28].all()
# adapt mask covers the union and is dilated by 2
adapt15 = np.asarray(style_merge_adapt_mask(union15, dilate=2)) > 127
assert adapt15[8:16, 8:16].all() and adapt15[20:32, 20:28].all()
assert adapt15[6, 8] and adapt15[19, 24], "adapt mask not dilated around marks"
print("style merge assembly OK")

# 16) neural style merge assembly: main pixels restored bit-for-bit,
# donor-marked pixels take the polished output, second layer inside
# marked areas is rebuilt from the adapted base.
polished16 = Image.new("RGBA", (64, 64), (30, 30, 30, 255))
final16 = assemble_neural_style_merge(assembled15, polished16, union15, expand=1, shade=0.82)
f16, a16 = np.asarray(final16), np.asarray(assembled15)
x, y, w, h = MODERN_HEAD["front"]
assert (f16[y:y+h, x:x+w, 0] == 30).all(), "adapted donor head pixels not accepted"
x, y, w, h = MODERN_HEAD["back"]
assert (f16[y:y+h, x:x+w] == a16[y:y+h, x:x+w]).all(), "main head back changed by style finish"
x, y, w, h = MODERN_RIGHT_LEG["front"]
assert (f16[y:y+h, x:x+w] == a16[y:y+h, x:x+w]).all(), "unmarked main leg changed by style finish"
_, over16 = OVERLAY_PARTS["head"]
ox, oy, ow, oh = over16["front"]
front_over16 = f16[oy:oy+oh, ox:ox+ow]
opaque16 = front_over16[front_over16[:, :, 3] > 0]
assert len(opaque16) and (opaque16[:, 0] <= 30).all(), "style overlay does not follow adapted base"
print("neural style merge assembly OK")
print("ALL TESTS PASSED")
