import sys
sys.path.insert(0, ".")
import numpy as np
from PIL import Image, ImageDraw
from skinlib import (CLASSIC, MODERN_LEFT_ARM, MODERN_LEFT_LEG, FACES,
                     classic_to_modern, composite_edit, modern_to_classic,
                     skin_to_atlas768, classic_mask768)

def make_skin():
    # deterministic colorful modern skin
    arr = np.zeros((64,64,4), dtype=np.uint8)
    for y in range(64):
        for x in range(64):
            arr[y,x] = [(x*4)%256, (y*4)%256, ((x+y)*2)%256, 255]
    return Image.fromarray(arr, "RGBA")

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
print("ALL TESTS PASSED")
