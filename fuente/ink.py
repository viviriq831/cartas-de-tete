import cairocffi as cairo, numpy as np, cv2, math, random
rng = np.random.default_rng(11); random.seed(11)

def hx(h): h = h.lstrip('#'); return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

def lowfreq(h, w, div, amp):
    n = rng.normal(0, 1, (max(2, h // div), max(2, w // div))).astype(np.float32)
    return cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) * amp

def text_mask(lines, font, size, W, H, lh, align='center', x0=None, y0=None, jitter=0.0, per_char_alpha=False):
    s = cairo.ImageSurface(cairo.FORMAT_A8, W, H); c = cairo.Context(s)
    c.select_font_face(font); c.set_font_size(size)
    y = y0 if y0 is not None else size
    for ln in lines:
        ext = c.text_extents(ln)
        x = (W - ext[4]) / 2 if align == 'center' else (x0 or 0)
        if per_char_alpha:
            for ch in ln:
                a = random.uniform(.6, 1.0)
                c.set_source_rgba(0, 0, 0, a)
                c.move_to(x + random.uniform(-jitter, jitter), y + random.uniform(-jitter, jitter)); c.show_text(ch)
                x += c.text_extents(ch)[4]
        else:
            c.set_source_rgba(0, 0, 0, 1); c.move_to(x, y); c.show_text(ln)
        y += lh
    s.flush()
    st = s.get_stride()
    return np.ndarray((H, st), np.uint8, s.get_data())[:, :W].astype(np.float32) / 255

def ink(mask, color, sheen=False, shadow=0.0, pool=0.3, grain=0.25, bleed=0.15, shadow_off=(3, 5), shadow_blur=5):
    H, W = mask.shape
    m = cv2.GaussianBlur(mask, (0, 0), .5)
    dens = np.clip(.88 + lowfreq(H, W, 40, .1) + lowfreq(H, W, 6, .05), .6, 1)
    tooth = 1 - grain * np.clip(rng.normal(0, 1, (H, W)) - .6, 0, 1)
    halo = cv2.GaussianBlur(mask, (0, 0), 1.6) * bleed
    a = np.clip(np.maximum(m * dens * tooth, halo), 0, 1)
    bin_ = (mask > .5).astype(np.uint8)
    dist = cv2.distanceTransform(bin_, cv2.DIST_L2, 3)
    edge = np.exp(-dist / 1.6) * bin_
    col = np.array(color[::-1], np.float32)[None, None, :] * np.ones((H, W, 1), np.float32)
    col = col * (1 - pool * edge[:, :, None])
    if sheen:
        hgt = cv2.GaussianBlur(mask, (0, 0), 2.2)
        gx = cv2.Sobel(hgt, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(hgt, cv2.CV_32F, 0, 1, ksize=3)
        spec = np.clip(-(gx + gy) * 1.6, 0, 1) ** 1.6
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        band = .5 + .5 * np.sin((xx * .7 + yy) / (W * .18))
        light = np.array(hx('#7E9BD0')[::-1], np.float32)
        k = (spec * .34 + band * .0 * m)[:, :, None]
        col = col * (1 - k) + light * k
    out = np.zeros((H, W, 4), np.float32)
    if shadow:
        sh = cv2.GaussianBlur(np.roll(np.roll(mask, shadow_off[1], 0), shadow_off[0], 1), (0, 0), shadow_blur) * shadow
        out[:, :, :3] = np.array(hx('#3A2208')[::-1], np.float32); out[:, :, 3] = sh
    # composite ink over shadow (straight alpha)
    A = a + out[:, :, 3] * (1 - a)
    rgb = (col * a[:, :, None] + out[:, :, :3] * (out[:, :, 3] * (1 - a))[:, :, None]) / np.maximum(A, 1e-4)[:, :, None]
    return np.dstack([np.clip(rgb, 0, 255), A * 255]).astype(np.uint8)

def crop_alpha(img, pad=8):
    ys, xs = np.where(img[:, :, 3] > 3)
    return img[max(0, ys.min() - pad):ys.max() + pad, max(0, xs.min() - pad):xs.max() + pad]

NAVY = hx('#1B2A50')

# --- Title ---
W, H = 1500, 760
m = text_mask(['Las Cartas', 'de Teté'], 'Monsieur La Doulaise', 330, W, H, 300, y0=330)
m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
cv2.imwrite('web/title.webp', crop_alpha(ink(m, hx('#13204A'), sheen=True, shadow=.42, pool=.3, grain=.12, shadow_off=(4, 10), shadow_blur=10)), [cv2.IMWRITE_WEBP_QUALITY, 90])

# --- Hand-drawn flourish (broad-nib pen) ---
W, H = 1100, 190
s = cairo.ImageSurface(cairo.FORMAT_A8, W, H); c = cairo.Context(s)
def nib(pts, wmax):
    n = len(pts)
    for i, (x, y) in enumerate(pts):
        t = i / (n - 1)
        press = (math.sin(math.pi * t) ** .6) * (.75 + .25 * math.sin(t * 9))
        c.save(); c.translate(x, y); c.rotate(math.radians(-38)); c.scale(wmax * press + 1.2, 1.6)
        c.arc(0, 0, 1, 0, 2 * math.pi); c.restore(); c.fill()
def bez(p0, p1, p2, p3, n=400):
    out = []
    for i in range(n):
        t = i / (n - 1); u = 1 - t
        out.append((u**3*p0[0]+3*u*u*t*p1[0]+3*u*t*t*p2[0]+t**3*p3[0], u**3*p0[1]+3*u*u*t*p1[1]+3*u*t*t*p2[1]+t**3*p3[1]))
    return out
tremor = lambda pts: [(x + math.sin(i * .05) * .8 + random.uniform(-.25, .25), y + math.sin(i * .037 + 1) * .9) for i, (x, y) in enumerate(pts)]
cx, cy = W / 2, H / 2
left = bez((40, cy + 6), (220, cy - 40), (380, cy + 50), (cx - 40, cy + 4))
loop = bez((cx - 40, cy + 4), (cx + 40, cy - 30), (cx - 10, cy - 70), (cx - 30, cy - 30)) + bez((cx - 30, cy - 30), (cx - 50, cy + 10), (cx + 30, cy + 40), (cx + 45, cy))
right = bez((cx + 45, cy), (W - 380, cy - 50), (W - 220, cy + 40), (W - 40, cy - 8))
nib(tremor(left), 10); nib(tremor(loop), 11); nib(tremor(right), 10)
for dx in (-1, 1):
    c.arc(cx + dx * 95, cy + 14 * (1 if dx > 0 else -1) * 0 - 2, 4.2, 0, 2 * math.pi); c.fill()
s.flush()
m = np.ndarray((H, s.get_stride()), np.uint8, s.get_data())[:, :W].astype(np.float32) / 255
cv2.imwrite('web/flourish.webp', crop_alpha(ink(m, hx('#24345C'), pool=.25, shadow=.0)), [cv2.IMWRITE_WEBP_QUALITY, 90])

# --- Typewriter hint ---
W, H = 1300, 120
m = text_mask(['toca el sobre para abrirlo'], 'Special Elite', 64, W, H, 70, y0=80, per_char_alpha=True, jitter=1.4)
cv2.imwrite('web/hint.webp', crop_alpha(ink(m, hx('#2A2A33'), pool=.15, grain=.45, bleed=.2)), [cv2.IMWRITE_WEBP_QUALITY, 90])

# --- Envelope front with everything baked in ---
env = cv2.imread('env_front.jpg').astype(np.float32)
EH, EW = env.shape[:2]
def paste(dst, img, x, y, rot=0, scale=1, multiply=False, shadow=0.0):
    h, w = img.shape[:2]
    S = int(math.hypot(h, w) * scale) + 4
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rot, scale); M[0, 2] += S / 2 - w / 2; M[1, 2] += S / 2 - h / 2
    r = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_CUBIC, borderValue=(0, 0, 0, 0)).astype(np.float32)
    x0, y0 = int(x - S / 2), int(y - S / 2)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(dst.shape[1], x0 + S), min(dst.shape[0], y0 + S)
    sub = r[ya - y0:yb - y0, xa - x0:xb - x0]; a = sub[:, :, 3:4] / 255; reg = dst[ya:yb, xa:xb]
    if shadow:
        sh = cv2.GaussianBlur(np.roll(np.roll(a[:, :, 0], 3, 0), 2, 1), (0, 0), 3)[:, :, None] * shadow
        reg[:] = reg * (1 - sh) + reg * np.array(hx('#6A4A20')[::-1], np.float32) / 255 * sh
    if multiply: reg[:] = reg * (1 - a) + reg * sub[:, :, :3] / 255 * a
    else: reg[:] = reg * (1 - a) + sub[:, :, :3] * a

# airmail etiquette: printed navy on label paper
LW, LH = 330, 130
lab = np.empty((LH, LW, 3), np.float32); lab[:] = hx('#F1E6CA')[::-1]
lab += lowfreq(LH, LW, 10, 6)[:, :, None] + rng.normal(0, 3, (LH, LW, 1))
pm = text_mask(['VÍA AÉREA', 'PAR AVION'], 'Bitstream Charter', 40, LW, LH, 48, y0=58)
s = cairo.ImageSurface(cairo.FORMAT_A8, LW, LH); c = cairo.Context(s)
c.rectangle(10, 10, LW - 20, LH - 20); c.fill(); s.flush()
box = np.ndarray((LH, s.get_stride()), np.uint8, s.get_data())[:, :LW].astype(np.float32) / 255
s2 = cairo.ImageSurface(cairo.FORMAT_A8, LW, LH); c2 = cairo.Context(s2); c2.set_line_width(2.5); c2.rectangle(17, 17, LW - 34, LH - 34); c2.stroke(); s2.flush()
frame = np.ndarray((LH, s2.get_stride()), np.uint8, s2.get_data())[:, :LW].astype(np.float32) / 255
printed = np.clip(box - np.roll(pm, 1, 1) - frame, 0, 1)
pl = ink(printed, hx('#22335A'), pool=.1, grain=.5, bleed=.1)
pa = np.clip(pl[:, :, 3:4].astype(np.float32) / 255 * 1.25, 0, 1) * np.clip(.92 + lowfreq(LH, LW, 8, .15), .6, 1)[:, :, None]
lab = lab * (1 - pa) + pl[:, :, :3] * pa
lab_rgba = np.dstack([np.clip(lab, 0, 255), np.full((LH, LW), 255, np.float32)]).astype(np.uint8)
# soften/wear the label corners
lab_rgba[:, :, 3] = (np.clip(.9 + lowfreq(LH, LW, 3, .3), 0, 1) * 255 * (cv2.GaussianBlur(np.pad(np.ones((LH - 4, LW - 4), np.float32), 2), (0, 0), .8))).astype(np.uint8)
paste(env, lab_rgba, 150 + LW / 2 * .9, 105 + LH / 2 * .9, rot=2, scale=.9, shadow=.35)

stamp = cv2.imread('stamp_a.png', cv2.IMREAD_UNCHANGED)
paste(env, stamp, EW - 150, 160, rot=-4, scale=1.15, shadow=.4)
pmk = cv2.imread('pm_chicago.png', cv2.IMREAD_UNCHANGED)
paste(env, pmk, EW - 290, 230, rot=-6, scale=1.25, multiply=True)

addr = text_mask(['Srita. Ma. Esther Turrent'], 'Pinyon Script', 74, 1000, 120, 80, y0=86)
paste(env, crop_alpha(ink(addr, hx('#1A2546'), pool=.35, grain=.2)), 560, 410, rot=-1.5, multiply=True)
pres = text_mask(['Presente'], 'Pinyon Script', 62, 500, 110, 70, y0=78)
paste(env, crop_alpha(ink(pres, hx('#1A2546'), pool=.35, grain=.2)), 650, 500, rot=-1.5, multiply=True)
mac = text_mask(['M.A.C.'], 'Pinyon Script', 46, 300, 90, 50, y0=62)
paste(env, crop_alpha(ink(mac, hx('#2A3150'), pool=.3, grain=.3)), 150, 610, rot=-3, multiply=True)
cv2.imwrite('web/env_full.webp', np.clip(env, 0, 255).astype(np.uint8), [cv2.IMWRITE_WEBP_QUALITY, 88])
print('ok')
