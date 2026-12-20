import numpy as np, cv2, math, random, cairocffi as cairo

rng = np.random.default_rng(7)
random.seed(7)

def lowfreq(h, w, div, amp):
    n = rng.normal(0, 1, (max(2, h // div), max(2, w // div))).astype(np.float32)
    return cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) * amp

def load_rgba(p):
    a = cv2.imread(p, cv2.IMREAD_UNCHANGED).astype(np.float32)
    return a[:, :, :3], a[:, :, 3:4] / 255

def paper(w, h, base, edge, fibers=900, fox=70, stains=3, flowers=0, vign=1.0, seed=0):
    img = np.empty((h, w, 3), np.float32); img[:] = base[::-1]  # BGR
    tone = lowfreq(h, w, 60, 7) + lowfreq(h, w, 16, 2.5) + lowfreq(h, w, 3, 1.8) + rng.normal(0, 3.0, (h, w))
    img += tone[:, :, None]
    # faded printed sunflowers
    if flowers:
        minis = [load_rgba('mini.png'), load_rgba('mini2.png')]
        gridn = int(math.sqrt(flowers)) + 1
        for i in range(flowers):
            rgb, al = minis[i % 2]
            s = random.uniform(.32, .6)
            sz = int(260 * s)
            M = cv2.getRotationMatrix2D((130, 130), random.uniform(0, 360), s)
            M[:, 2] += (sz / 2 - 130)
            r2 = cv2.warpAffine(rgb, M, (sz, sz)); a2 = cv2.warpAffine(al, M, (sz, sz))[:, :, None]
            gx, gy = i % gridn, i // gridn
            x = int((gx + random.uniform(.1, .9)) * w / gridn - sz / 2); y = int((gy + random.uniform(.1, .9)) * h / gridn - sz / 2)
            x0, y0 = max(0, x), max(0, y); x1, y1 = min(w, x + sz), min(h, y + sz)
            if x1 <= x0 or y1 <= y0: continue
            sub_r = r2[y0 - y:y1 - y, x0 - x:x1 - x]; sub_a = a2[y0 - y:y1 - y, x0 - x:x1 - x]
            gray = sub_r.mean(axis=2, keepdims=True)
            faded = sub_r * .8 + gray * .2
            breakup = np.clip(.55 + lowfreq(y1 - y0, x1 - x0, 6, .5), 0, 1)[:, :, None]
            op = random.uniform(.24, .34) * breakup * sub_a
            region = img[y0:y1, x0:x1]
            img[y0:y1, x0:x1] = region * (1 - op) + (region * faded / 255) * op
    # fibers
    lay = np.zeros((h, w), np.float32)
    for _ in range(fibers):
        x, y = random.uniform(0, w), random.uniform(0, h); a = random.uniform(0, math.pi); L = random.uniform(6, 30)
        pts = np.array([[x, y], [x + math.cos(a) * L / 2 + random.uniform(-3, 3), y + math.sin(a) * L / 2 + random.uniform(-3, 3)], [x + math.cos(a) * L, y + math.sin(a) * L]], np.int32)
        cv2.polylines(lay, [pts], False, random.choice((-1, 1)) * random.uniform(4, 10), 1, cv2.LINE_AA)
    img += cv2.GaussianBlur(lay, (0, 0), .6)[:, :, None]
    # foxing spots
    fx = np.zeros((h, w), np.float32)
    for _ in range(fox):
        cx, cy = random.uniform(0, w), random.uniform(0, h)
        for _ in range(random.randint(1, 4)):
            cv2.circle(fx, (int(cx + random.uniform(-8, 8)), int(cy + random.uniform(-8, 8))), random.randint(1, 7), random.uniform(.15, .5), -1, cv2.LINE_AA)
    fx = cv2.GaussianBlur(fx, (0, 0), 2.2)
    img = img * (1 - fx[:, :, None] * np.array([.62, .48, .3], np.float32))
    # tide-line stains
    for _ in range(stains):
        st = np.zeros((h, w), np.float32)
        cx, cy, R = random.uniform(0, w), random.uniform(0, h), random.uniform(60, 200)
        ring = np.zeros((h, w), np.float32)
        cv2.ellipse(ring, (int(cx), int(cy)), (int(R), int(R * random.uniform(.75, 1))), random.uniform(0, 180), 0, 360, 1, 3, cv2.LINE_AA)
        cv2.ellipse(st, (int(cx), int(cy)), (int(R), int(R * .9)), 0, 0, 360, .35, -1, cv2.LINE_AA)
        st = cv2.GaussianBlur(st, (0, 0), 18) + cv2.GaussianBlur(ring, (0, 0), 2.5) * .9
        st *= np.clip(.6 + lowfreq(h, w, 20, .6), 0, 1)
        img = img * (1 - st[:, :, None] * np.array([.2, .15, .09], np.float32) * random.uniform(.6, 1))
    # vignette / aged edges
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.minimum(np.minimum(xx, w - xx), np.minimum(yy, h - yy)) / (min(w, h) * .5)
    d = np.clip(d + lowfreq(h, w, 30, .08), 0, 1)
    v = (1 - d) ** 3 * vign
    ed = np.array(edge[::-1], np.float32)
    img = img * (1 - v[:, :, None] * .55) + (img * ed / 255) * (v[:, :, None] * .55)
    return np.clip(img, 0, 255).astype(np.uint8)

def hx(h): h = h.lstrip('#'); return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

# 1. page background
bg = paper(1500, 1500, hx('#EBD6A2'), hx('#A8743A'), fibers=2600, fox=160, stains=4, flowers=26, seed=1)
cv2.imwrite('bg.jpg', bg, [cv2.IMWRITE_JPEG_QUALITY, 80])

# 2. envelope front with airmail border, and back
EW, EH = 760, 470
def airmail_border(img, worn=True):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.float32); col = np.zeros((h, w, 3), np.float32)
    band = 22; step = 34
    navy = np.array(hx('#2E4775')[::-1], np.float32); ochre = np.array(hx('#C4892A')[::-1], np.float32)
    k = 0
    for t in range(-step, 2 * (w + h) + step, step):
        c = navy if k % 2 == 0 else ochre; k += 1
        quad = []
        for tt in (t, t + step * .55):
            if tt < w: p = (tt, 0); q = (tt + band, band)
            elif tt < w + h: p = (w, tt - w); q = (w - band, tt - w + band)
            elif tt < 2 * w + h: p = (w - (tt - w - h), h); q = (w - (tt - w - h) - band, h - band)
            else: p = (0, h - (tt - 2 * w - h)); q = (band, h - (tt - 2 * w - h) - band)
            quad.append(p); quad.append(q)
        poly = np.array([quad[0], quad[2], quad[3], quad[1]], np.int32)
        m = np.zeros((h, w), np.float32); cv2.fillPoly(m, [poly], 1, cv2.LINE_AA)
        inner = np.zeros((h, w), np.float32); cv2.rectangle(inner, (band - 2, band - 2), (w - band + 2, h - band + 2), 1, -1)
        m *= (1 - inner)
        mask = np.maximum(mask, m); col += m[:, :, None] * c
    wear = np.clip(.8 + lowfreq(h, w, 5, .35) + rng.normal(0, .08, (h, w)), 0, 1) if worn else 1
    m3 = (mask * wear * .85)[:, :, None]
    out = img.astype(np.float32)
    return np.clip(out * (1 - m3) + (col * out / 235) * m3, 0, 255).astype(np.uint8)

front = paper(EW, EH, hx('#F0E1BC'), hx('#B98B4A'), fibers=700, fox=16, stains=1, vign=.6)
front = airmail_border(front)
# a soft fold crease
cr = np.zeros((EH, EW), np.float32); cv2.line(cr, (int(EW * .62), 0), (int(EW * .55), EH), 1, 2, cv2.LINE_AA)
cr = cv2.GaussianBlur(cr, (0, 0), 1.6)
front = np.clip(front.astype(np.float32) * (1 - cr[:, :, None] * .12) + cv2.GaussianBlur(np.roll(cr, 3, axis=1), (0, 0), 2)[:, :, None] * 10, 0, 255).astype(np.uint8)
cv2.imwrite('env_front.jpg', front, [cv2.IMWRITE_JPEG_QUALITY, 82])

back = paper(EW, EH, hx('#EBDAB2'), hx('#B08048'), fibers=700, fox=14, stains=1, vign=.6)
b = back.astype(np.float32)
sh = np.zeros((EH, EW), np.float32)
cv2.line(sh, (0, EH), (int(EW * .4), int(EH * .5)), 1, 2, cv2.LINE_AA); cv2.line(sh, (EW, EH), (int(EW * .6), int(EH * .5)), 1, 2, cv2.LINE_AA)
b *= (1 - cv2.GaussianBlur(sh, (0, 0), 1.4)[:, :, None] * .22)
pm_ = np.full((EH, EW), 255, np.uint8)
cv2.fillPoly(pm_, [np.array([[-2, -2], [EW + 2, -2], [EW // 2, int(EH * .52)]], np.int32)], 0, cv2.LINE_AA)
cv2.imwrite('pocket.png', np.dstack([np.clip(b, 0, 255).astype(np.uint8), pm_]))
inside = paper(EW, EH, hx('#BFA06A'), hx('#8A6230'), fibers=300, fox=5, stains=0, vign=.8)
cv2.imwrite('inside.jpg', inside, [cv2.IMWRITE_JPEG_QUALITY, 78])

# flap (triangle) as its own transparent image
flap = paper(EW, int(EH * .58), hx('#E6D2A4'), hx('#A87A40'), fibers=500, fox=25, stains=0, vign=.3)
fm = np.zeros(flap.shape[:2], np.uint8)
FH = flap.shape[0]
cv2.fillPoly(fm, [np.array([[0, 0], [EW, 0], [EW // 2 + 30, FH - 8], [EW // 2, FH - 1], [EW // 2 - 30, FH - 8]], np.int32)], 255, cv2.LINE_AA)
edge = cv2.morphologyEx(fm, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(np.float32) / 255
flap = np.clip(flap.astype(np.float32) * (1 - edge[:, :, None] * .35), 0, 255).astype(np.uint8)
cv2.imwrite('flap.png', np.dstack([flap, fm]))
# flap inside (seen when open)
fin = paper(EW, FH, hx('#D9C291'), hx('#9A6E3A'), fibers=400, fox=15, stains=0, vign=.3)
cv2.imwrite('flap_in.png', np.dstack([fin, fm]))

# 3. stamps (cairo)
def stamp(path, W, H, bgcol, frame, lines, flower, fpos, fscale, ink='#F3E6C4'):
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H); c = cairo.Context(s)
    # perforated paper
    c.set_source_rgb(*[v / 255 for v in hx('#F4EAD0')]); c.rectangle(0, 0, W, H); c.fill()
    c.set_operator(cairo.OPERATOR_CLEAR)
    r = 5; gap = 14
    for x in np.arange(gap / 2, W, gap):
        c.arc(x, 0, r, 0, 2 * math.pi); c.fill(); c.arc(x, H, r, 0, 2 * math.pi); c.fill()
    for y in np.arange(gap / 2, H, gap):
        c.arc(0, y, r, 0, 2 * math.pi); c.fill(); c.arc(W, y, r, 0, 2 * math.pi); c.fill()
    c.set_operator(cairo.OPERATOR_OVER)
    m = 12
    c.set_source_rgb(*[v / 255 for v in hx(bgcol)]); c.rectangle(m, m, W - 2 * m, H - 2 * m); c.fill()
    c.set_source_rgb(*[v / 255 for v in hx(frame)]); c.set_line_width(2); c.rectangle(m + 6, m + 6, W - 2 * m - 12, H - 2 * m - 12); c.stroke()
    fl = cairo.ImageSurface.create_from_png(flower)
    c.save(); c.rectangle(m + 8, m + 8, W - 2 * m - 16, H - 2 * m - 16); c.clip()
    c.translate(*fpos); c.scale(fscale, fscale); c.set_source_surface(fl, -130, -130); c.paint_with_alpha(.95); c.restore()
    for txt, size, y, font, slant in lines:
        c.select_font_face(font, cairo.FONT_SLANT_ITALIC if slant else cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        c.set_font_size(size); ext = c.text_extents(txt)
        c.set_source_rgb(*[v / 255 for v in hx(ink)])
        c.move_to(W / 2 - ext[2] / 2 - ext[0], y); c.show_text(txt)
    s.write_to_png(path)
    a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    h, w = a.shape[:2]
    # print wear: lighten ink randomly + paper grain
    wear = np.clip(lowfreq(h, w, 4, 22) + rng.normal(0, 7, (h, w)), -40, 40)[:, :, None]
    a[:, :, :3] = np.clip(a[:, :, :3].astype(np.float32) + wear * .6, 0, 255).astype(np.uint8)
    cv2.imwrite(path, a)

stamp('stamp_a.png', 180, 220, '#23355A', '#C4892A', [('CORREO AÉREO', 14, 42, 'Bitstream Charter', False), ('1954', 14, 172, 'Bitstream Charter', True), ('20c', 19, 192, 'Bitstream Charter', False)], 'mini.png', (90, 112), .5)
stamp('stamp_b.png', 200, 170, '#C4892A', '#23355A', [('MÉXICO', 16, 40, 'Bitstream Charter', False), ('35c', 16, 140, 'Bitstream Charter', False)], 'mini2.png', (100, 92), .38, ink='#1E2B48')
stamp('stamp_c.png', 150, 180, '#5C6E8E', '#F0DFA8', [('CORREOS', 13, 40, 'Bitstream Charter', False), ('10c', 15, 152, 'Bitstream Charter', False)], 'mini.png', (75, 98), .36)

# 4. postmarks
def postmark(path, top, mid, bottom, waves=True, W=420, H=200, col='#26324F'):
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H); c = cairo.Context(s)
    c.set_source_rgb(*[v / 255 for v in hx(col)])
    cx, cy, R = 100, 100, 80
    c.set_line_width(4); c.arc(cx, cy, R, 0, 2 * math.pi); c.stroke()
    c.set_line_width(2.2); c.arc(cx, cy, R - 30, 0, 2 * math.pi); c.stroke()
    c.select_font_face('Courier 10 Pitch', cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    def arc_text(txt, radius, center_ang, size, inward=False):
        c.set_font_size(size)
        widths = [c.text_extents(ch)[4] for ch in txt]
        total = sum(widths) / radius
        a = center_ang - total / 2 if not inward else center_ang + total / 2
        for ch, wd in zip(txt, widths):
            da = wd / radius
            mid_a = a + da / 2 if not inward else a - da / 2
            c.save(); c.translate(cx + math.cos(mid_a) * radius, cy + math.sin(mid_a) * radius)
            c.rotate(mid_a + math.pi / 2 if not inward else mid_a - math.pi / 2)
            c.move_to(-wd / 2, 0); c.show_text(ch); c.restore()
            a = a + da if not inward else a - da
    arc_text(top, R - 22, -math.pi / 2, 19)
    arc_text(bottom, R - 6, math.pi / 2, 17, inward=True)
    c.set_font_size(17)
    for i, ln in enumerate(mid):
        e = c.text_extents(ln); c.move_to(cx - e[2] / 2 - e[0], cy - 6 + i * 20); c.show_text(ln)
    if waves:
        c.set_line_width(3.2)
        for k in range(5):
            y = 46 + k * 27
            c.move_to(196, y)
            for x in range(196, W - 6, 4):
                c.line_to(x, y + math.sin((x - 196) / 15) * 6)
            c.stroke()
    s.write_to_png(path)
    a = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32)
    h, w = a.shape[:2]
    ink = np.clip(.55 + lowfreq(h, w, 10, .45) + lowfreq(h, w, 2, .25), 0, 1) * np.clip(1 - (rng.random((h, w)) < .08) * .7, 0, 1)
    a[:, :, 3] *= ink * .82
    a[:, :, 3] = cv2.GaussianBlur(a[:, :, 3], (0, 0), .6)
    cv2.imwrite(path, np.clip(a, 0, 255).astype(np.uint8))

postmark('pm_chicago.png', 'CHICAGO ILL', ['AUG 2', '1954'], '2 PM')
postmark('pm_ny.png', 'NEW YORK N.Y.', ['JUL 18', '1954'], '9 AM', waves=False, W=210)
print('ok')

# 5. seamless letter-paper tile
T = 640
t = paper(T, T, hx('#F4E8CC'), hx('#F4E8CC'), fibers=500, fox=10, stains=0, vign=0).astype(np.float32)
yy, xx = np.mgrid[0:T, 0:T].astype(np.float32)
m = (np.minimum(np.minimum(xx, T - xx), np.minimum(yy, T - yy)) / (T / 2))[:, :, None]
m = np.clip(m * 2.2, 0, 1)
rolled = np.roll(np.roll(t, T // 2, 0), T // 2, 1)
tile = t * m + rolled * (1 - m)
cv2.imwrite('letter_tile.jpg', np.clip(tile, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 78])

# 6. wax seal
S = 220
yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
ang = np.arctan2(yy - S / 2, xx - S / 2); rad = np.hypot(xx - S / 2, yy - S / 2)
edge_r = 88 + 6 * np.sin(ang * 5 + 1) + 4 * np.sin(ang * 9) + 3 * np.sin(ang * 13 + 2)
alpha = np.clip((edge_r - rad) * 1.5, 0, 1)
height = np.clip((edge_r - rad) / 14, 0, 1) ** .6
ring = np.exp(-((rad - 62) ** 2) / 18) * .5
height = height - ring * .6 + np.clip((56 - rad) / 4, 0, 1) * .15
height = cv2.GaussianBlur(height.astype(np.float32), (0, 0), 1.5)
gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3)
light = np.clip(.75 - gx * 2.2 - gy * 2.2, .3, 1.5)
base = np.array(hx('#22335A')[::-1], np.float32)
col = base[None, None, :] * light[:, :, None] + rng.normal(0, 4, (S, S, 1))
cv2.imwrite('seal.png', np.dstack([np.clip(col, 0, 255).astype(np.uint8), (alpha * 255).astype(np.uint8)]))
print('ok2')
