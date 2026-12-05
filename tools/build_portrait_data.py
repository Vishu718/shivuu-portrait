"""
Builds portrait-data.js for the Living ASCII Portrait from tools/photo.jpg.

Run from the project folder:
    python3 -m pip install Pillow numpy opencv-python
    python3 tools/build_portrait_data.py

All outlines below are traced on a 1024x576 version of photo.jpg (shown as D()-scaled
points because they were traced on a 1456px-wide preview). To use another photo:
replace photo.jpg and re-trace FACE / EYES / BINDI / HAND / BODY / HAIR below.
Use tools/preview_mask.png (written on every run) to check your tracing.
"""
import os, json, math
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_PATH = os.path.join(HERE, 'photo.jpg')
OUT_JS = os.path.join(HERE, '..', 'portrait-data.js')

COLS, ROWS = 220, 92
W, H = 1024, 576
CW, CH = W / COLS, H / ROWS

R_HAIR, R_FACE, R_EYE_L, R_EYE_R, R_BINDI, R_HAND, R_BODY = 1, 2, 3, 4, 5, 6, 7

K = 1456 / 1024.0          # tracing preview scale
def D(pts):                # preview coords -> 1024x576 coords
    return [(x / K, y / K) for x, y in pts]

# ---- traced outlines (preview coords) ---------------------------------------
FACE = D([(850,190),(900,150),(1000,125),(1120,140),(1190,260),(1200,330),(1185,380),(1150,420),
          (1100,455),(1030,470),(960,455),(900,420),(850,370),(822,300),(820,230)])
EARRING = D([(815,195),(826,195),(826,212),(815,212)])      # tiny stud; harmless
HAND = D([(1148,372),(1172,395),(1178,440),(1165,480),(1120,520),(1040,535),(965,545),(930,590),
          (900,640),(870,630),(872,560),(880,500),(920,485),(990,470),(1060,462),(1115,440),(1140,415)])
BODY = D([(60,819),(150,690),(250,540),(370,330),(480,230),(560,212),(620,215),(680,265),(715,300),
          (730,330),(760,420),(800,480),(835,540),(860,570),
          (860,640),(900,640),(985,630),(1000,819)])
NECK = D([(722,305),(800,315),(840,350),(870,410),(930,455),(965,458),(900,490),(875,520),(858,566),
          (835,540),(800,480),(760,420),(726,360)])
HAIR_ZONE = D([(670,235),(720,200),(820,190),(860,120),(960,40),(1060,15),(1180,50),(1260,120),(1290,230),
               (1270,340),(1220,420),(1180,470),(1175,560),(1150,640),(1090,680),(1010,640),(960,560),
               (900,500),(870,440),(840,380),(810,330),(740,310),(700,280)])

# eyes: cx, cy, rx, ry, tilt (positive = right side lower)
EYE_L = dict(cx=707.0, cy=156.0, rx=26.0, ry=12.5, tilt=0.15)
EYE_R = dict(cx=795.0, cy=231.0, rx=28.0, ry=12.5, tilt=0.25)
BINDI = dict(cx=-500.0, cy=-500.0, rx=1.0, ry=1.0)          # none in this photo
FACE_CENTER = (710.0, 225.0)

# -----------------------------------------------------------------------------
def poly_mask(poly):
    m = Image.new('L', (W, H), 0)
    ImageDraw.Draw(m).polygon(poly, fill=255)
    return np.array(m) > 0

def eye_local(x, y, e):
    dx, dy = x - e['cx'], y - e['cy']
    ct, st = math.cos(e['tilt']), math.sin(e['tilt'])
    u = (dx * ct + dy * st) / e['rx']
    v = (-dx * st + dy * ct) / e['ry']
    if abs(u) >= 1.0:
        return None
    mv = (1.0 - u * u) ** 0.70
    if abs(v) <= mv:
        return (u, v / (mv + 1e-6), mv)
    return None

def dist_to_poly(x, y, poly):
    best = 1e9
    for i in range(len(poly)):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % len(poly)]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        t = 0 if l2 < 1e-9 else max(0, min(1, ((x - x1) * dx + (y - y1) * dy) / l2))
        best = min(best, math.hypot(x - (x1 + t * dx), y - (y1 + t * dy)))
    return best

rgb = Image.open(IMG_PATH).convert('RGB').resize((W, H), Image.LANCZOS)
gray = np.array(rgb.convert('L'), dtype=np.uint8)
raw = gray.astype(float)
smooth = cv2.GaussianBlur(gray, (0, 0), 1.6).astype(float)

face_m, ear_m = poly_mask(FACE), poly_mask(EARRING)
hand_m, body_m = poly_mask(HAND), poly_mask(BODY)
hz_m = poly_mask(HAIR_ZONE)
body_m = body_m | poly_mask(NECK)

# hair = dark pixels inside hair zone, outside the other parts
dark = (cv2.GaussianBlur(gray, (0, 0), 2.0) < 92).astype(np.uint8)
dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
bangs = (cv2.GaussianBlur(gray, (0, 0), 0.9) < 78) & face_m & (np.arange(H)[:, None] < 190) & ~hand_m
hair_m = ((dark > 0) & hz_m & ~face_m & ~ear_m & ~hand_m & ~body_m) | bangs

# hair is black in this photo: lift it with local contrast so strands/sheen read as silver
clahe = cv2.createCLAHE(clipLimit=6.0, tileGridSize=(10, 10))
hair_lift = clahe.apply(cv2.GaussianBlur(gray, (0, 0), 0.8)).astype(float)
_sharp = cv2.addWeighted(gray, 1.9, cv2.GaussianBlur(gray, (0, 0), 3.0), -0.9, 0)
skin_lift = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8)).apply(_sharp)
skin_sm = cv2.GaussianBlur(skin_lift, (0, 0), 1.3).astype(float)
skin_raw = skin_lift.astype(float)

def stretch(mask, lo=2, hi=99):
    vals = skin_sm[mask]
    a, b = np.percentile(vals, lo), np.percentile(vals, hi)
    return a, b
st = {k: stretch(m) for k, m in dict(face=face_m | ear_m, hand=hand_m, body=body_m).items()}

def eye_range_of(e):
    ys, xs = np.mgrid[0:H, 0:W]
    m = np.zeros((H, W), bool)
    for yy in range(int(e['cy'] - 30), int(e['cy'] + 30)):
        for xx in range(int(e['cx'] - 50), int(e['cx'] + 50)):
            if 0 <= xx < W and 0 <= yy < H and eye_local(xx + .5, yy + .5, e) is not None:
                m[yy, xx] = True
    vals = smooth[m]
    return np.percentile(vals, 3), np.percentile(vals, 97)
eye_range = {R_EYE_L: eye_range_of(EYE_L), R_EYE_R: eye_range_of(EYE_R)}

RAMP = " .,:;-~=+*!?#%@08&$"
cells, counts = [], {i: 0 for i in range(1, 8)}
prev = Image.new('RGB', (1280, 720), (0, 0, 0)); pd = ImageDraw.Draw(prev)
try:
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', int(720 / ROWS * 1.08))
except Exception:
    font = ImageFont.load_default()
ovl = np.array(rgb).copy()
rgb_arr = np.array(rgb)
raw_cols = []

def cell_slice(r, c):
    y0, y1 = int(r * CH), max(int(r * CH) + 1, int((r + 1) * CH))
    x0, x1 = int(c * CW), max(int(c * CW) + 1, int((c + 1) * CW))
    return y0, y1, x0, x1

def norm(val, key, gamma=0.95, gain=1.0):
    a, b = st[key]
    t = np.clip((val - a) / max(1.0, b - a), 0, 1)
    return (t ** gamma) * 255.0 * gain

for r in range(ROWS):
    y0, y1 = int(r * CH), max(int(r * CH) + 1, int((r + 1) * CH))
    cy = (r + 0.5) * CH
    for c in range(COLS):
        y0, y1, x0, x1 = cell_slice(r, c)
        cx = (c + 0.5) * CW
        ix, iy = min(W - 1, int(cx)), min(H - 1, int(cy))

        el, er = eye_local(cx, cy, EYE_L), eye_local(cx, cy, EYE_R)
        bd = ((cx - BINDI['cx']) / BINDI['rx']) ** 2 + ((cy - BINDI['cy']) / BINDI['ry']) ** 2

        sl = (slice(y0, y1), slice(x0, x1))
        val = 0.55 * smooth[sl].mean() + 0.45 * raw[sl].mean()
        sval = 0.55 * skin_sm[sl].mean() + 0.45 * skin_raw[sl].mean()
        extra = {}
        if el is not None:
            region = R_EYE_L; extra = dict(u=el[0], v=el[1])
        elif er is not None:
            region = R_EYE_R; extra = dict(u=er[0], v=er[1])
        elif bd <= 1.0:
            region = R_BINDI
        elif bangs[sl].mean() > 0.45:
            region = R_HAIR
        elif ear_m[iy, ix] or face_m[iy, ix]:
            region = R_FACE
        elif hand_m[iy, ix]:
            region = R_HAND
        elif body_m[iy, ix]:
            region = R_BODY
        elif hair_m[sl].mean() > 0.5:
            region = R_HAIR
        else:
            continue

        if region in (R_FACE, R_EYE_L, R_EYE_R, R_BINDI):
            v = norm(sval, 'face', 0.8, 1.0)
            pass
            thr = -1.0 if region in (R_EYE_L, R_EYE_R) else (26.0 if region == R_BINDI else 10.0)
            if region == R_BINDI:
                v = max(0.0, 255 - (255 - v) * 0.6)  # keep bindi readable as a dark mark (low v)
                v = min(v, 40.0) if v < 90 else v
        elif region == R_HAND:
            v = norm(sval, 'hand', 0.8); thr = 10.0
        elif region == R_BODY:
            v = norm(sval, 'body', 1.35) * 0.78; thr = 10.0
        else:
            hv = 0.7 * hair_lift[sl].mean() + 0.3 * val * 2.0
            v = min(255.0, max(0.0, (hv - 25.0) * 1.45)); thr = 20.0
        if region in (R_EYE_L, R_EYE_R):
            # eyes: keep contrast between sclera/iris/lids
            e = EYE_L if region == R_EYE_L else EYE_R
            a, b = eye_range[region]
            t = min(1.0, max(0.0, (val - a) / max(1.0, b - a)))
            v = 255.0 * (t ** 1.25)
        if v < thr:
            continue

        hw = hs = hz = 0
        u_or_edge, v_int = 0, 0
        if region == R_HAIR:
            d_face = dist_to_poly(cx, cy, FACE)
            w_dist = min(1.0, d_face / 80.0)
            w_vert = min(1.0, max(0.0, (cy - 10.0) / 200.0))
            hwf = max(0.08, min(1.0, 0.25 * w_dist + 0.75 * (w_dist ** 0.65) * (0.38 + 0.62 * w_vert)))
            if cy > 330: hwf = min(1.0, hwf * 1.18)
            hw = int(round(hwf * 100))
            if cy < 75 and 560 < cx < 880:
                hz = 0; hs = int((cx - 560) / 32) % 8
            elif cx <= 700:
                hz = 3 if (cy > 330) else 1
                hs = int(((cx + math.sin(cy * 0.014) * 28.0) - 600) / 34.0) % 10
            else:
                hz = 4 if (cy > 330) else 2
                hs = (10 + int(((cx - 700) + math.sin(cy * 0.016 + 1.2) * 20.0) / 28.0)) % 16
            oc = max(0, c - 2) if cx < 700 else min(COLS - 1, c + 2)
            ox = min(W - 1, int((oc + 0.5) * CW))
            u_or_edge = 1 if (not hair_m[iy, ox] and cy > 40) else 0
        elif region in (R_EYE_L, R_EYE_R):
            u_or_edge = int(round(extra['u'] * 100)); v_int = int(round(extra['v'] * 100))

        idx = 0 if v < 10 else min(len(RAMP) - 1, max(1, int((v / 255.0) ** 0.90 * (len(RAMP) - 1))))
        lum = int(min(255, 0 if v < 10 else (50 + v * 0.82)))
        cells.append([c, r, idx, lum, region, hw, hs, hz, u_or_edge, v_int])
        raw_cols.append((rgb_arr[y0:y1, x0:x1].reshape(-1, 3).astype(float).mean(0), region))
        counts[region] += 1
        if idx > 0:
            pd.text((c * 1280 / COLS, r * 720 / ROWS), RAMP[idx], fill=(lum, lum, lum), font=font)
        col = {R_HAIR: (40,140,255), R_FACE: (255,200,80), R_EYE_L: (80,255,110), R_EYE_R: (80,255,110),
               R_BINDI: (255,40,80), R_HAND: (230,110,255), R_BODY: (170,170,170)}[region]
        ovl[y0:y0 + 3, x0:x0 + 3] = col

prev.save(os.path.join(HERE, 'preview_ascii.png'))
Image.fromarray(ovl).resize((1536, 864)).save(os.path.join(HERE, 'preview_mask.png'))

# ---- colour: each cell gets a base colour from the photo (quantised to a small palette) ----------
def base_colour(rc, region):
    mx = max(rc.max(), 1.0)
    c = (rc / mx).astype(np.float32)
    w = float(np.clip((rc.max() - 25.0) / 90.0, 0, 1))          # hue of very dark pixels is unreliable
    c = w * c + (1 - w) * np.array([0.90, 0.93, 1.0], np.float32)
    hsv = cv2.cvtColor(c.reshape(1, 1, 3), cv2.COLOR_RGB2HSV)[0, 0].copy()
    hsv[1] = hsv[1] * (0.55 if region == R_HAIR else 1.25)
    hsv[1] = min(1.0, hsv[1]); hsv[2] = 1.0
    return cv2.cvtColor(hsv.reshape(1, 1, 3), cv2.COLOR_HSV2RGB)[0, 0]
BASE = np.array([base_colour(rc, rg) for rc, rg in raw_cols], np.float32)
K_COL = 22
_, lab, ctr = cv2.kmeans(BASE, K_COL, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
PALETTE_OUT = [[236, 242, 255]] + [[int(round(v * 255)) for v in cc] for cc in ctr]
for cell, l in zip(cells, lab.flatten()):
    cell.append(int(l) + 1)

payload = dict(
    cols=COLS, rows=ROWS, srcW=W, srcH=H, ramp=RAMP,
    faceCenter=[FACE_CENTER[0] / W, FACE_CENTER[1] / H],
    camera=dict(activeX0=0, zoomMin=1.5, zoomMax=2.2, closeW=500, closeH=330),
    eyes=dict(
        left=dict(cx=EYE_L['cx'] / W, cy=EYE_L['cy'] / H, rx=EYE_L['rx'] / W, ry=EYE_L['ry'] / H),
        right=dict(cx=EYE_R['cx'] / W, cy=EYE_R['cy'] / H, rx=EYE_R['rx'] / W, ry=EYE_R['ry'] / H)),
    palette=PALETTE_OUT,
    cells=cells)
with open(OUT_JS, 'w') as f:
    f.write('// Auto-generated from tools/photo.jpg (220x92 grid)\nwindow.PORTRAIT_DATA = ')
    json.dump(payload, f, separators=(',', ':'))
    f.write(';\n')
print('cells', len(cells), counts, 'JS KB', round(os.path.getsize(OUT_JS) / 1024, 1))
