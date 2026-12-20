import numpy as np, cv2, sys
sys.argv = ['x']
exec(open('/home/claude/build/ink.py').read().split('NAVY = ')[0])

def pen(mask, color, rough=1.6, dry=.35, shadow=.5, seed=0):
    H, W = mask.shape
    r = np.random.default_rng(seed)
    # rough, quill-like edges
    nx = cv2.resize(r.normal(0, 1, (H // 3, W // 3)).astype(np.float32), (W, H)) * rough
    ny = cv2.resize(r.normal(0, 1, (H // 3, W // 3)).astype(np.float32), (W, H)) * rough
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    m = cv2.remap(mask, gx + nx, gy + ny, cv2.INTER_LINEAR)
    m = np.clip((cv2.GaussianBlur(m, (0, 0), .7) - .35) * 3.2, 0, 1)
    # dry-pen streaks: long thin noise stretched along the pen slant
    st = r.normal(0, 1, (H // 2, W // 18)).astype(np.float32)
    st = cv2.resize(st, (W, H), interpolation=cv2.INTER_CUBIC)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), 28, 1)
    st = cv2.warpAffine(st, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    gaps = np.clip((st - 1.25) * 1.4, 0, 1) * dry
    a = np.clip(m * (1 - gaps) * np.clip(.92 + lowfreq(H, W, 30, .08), .7, 1), 0, 1)
    dist = cv2.distanceTransform((m > .5).astype(np.uint8), cv2.DIST_L2, 3)
    edge = np.exp(-dist / 1.4) * (m > .5)
    col = np.array(color[::-1], np.float32)[None, None, :] * (1 - .3 * edge[:, :, None]) * np.ones((H, W, 1), np.float32)
    sh = cv2.GaussianBlur(np.roll(np.roll(m, 7, 0), 3, 1), (0, 0), 7) * shadow
    A = a + sh * (1 - a)
    shc = np.array(hx('#2A1806')[::-1], np.float32)
    rgb = (col * a[:, :, None] + shc * (sh * (1 - a))[:, :, None]) / np.maximum(A, 1e-4)[:, :, None]
    return np.dstack([np.clip(rgb, 0, 255), A * 255]).astype(np.uint8)

if __name__ == '__main__':
    import sys as _s
    fonts = [('Monsieur La Doulaise', 330, 300, 'A'), ('Mrs Saint Delafield', 300, 290, 'B'), ('Herr Von Muellerhoff', 330, 290, 'C'), ('Meddon', 170, 250, 'D'), ('La Belle Aurore', 230, 260, 'E')]
    for f, size, lh, k in fonts:
        W, H = 1600, 820
        m = text_mask(['Las Cartas', 'de Teté'], f, size, W, H, lh, y0=size + 40)
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4)))
        cv2.imwrite(f'/home/claude/build/web/title_{k}.webp', crop_alpha(pen(m, hx('#0F1834'))), [cv2.IMWRITE_WEBP_QUALITY, 90])
    print('ok')
