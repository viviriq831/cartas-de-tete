import numpy as np, cv2, random, cairocffi as cairo
exec(open('ink.py').read().split('NAVY = ')[0])
text = ("Estas cartas nos las regaló Teté a Juli y a mí hace algunos años. Nos dijo que las atesoráramos "
        "y que las podíamos compartir con la familia cuando Teté ya no estuviera con nosotros. "
        "Las voy a ir transcribiendo, pero esta primera es una que me pidió que le leyera y era su más preciada. "
        "Se las comparto.|Feliz Navidad, ¡los quiero!")
W, size, lh = 1000, 42, 70
s = cairo.ImageSurface(cairo.FORMAT_A8, 10, 10); c = cairo.Context(s); c.select_font_face('Special Elite'); c.set_font_size(size)
lines = []
for para in text.split('|'):
    cur = ''
    for w in para.split(' '):
        t = (cur + ' ' + w).strip()
        if c.text_extents(t)[4] > W - 40: lines.append(cur); cur = w
        else: cur = t
    lines.append(cur); lines.append('')
lines = lines[:-1]
H = lh * len(lines) + 40
random.seed(5)
m = text_mask(lines, 'Special Elite', size, W, H, lh, y0=size + 10, per_char_alpha=True, jitter=1.1)
out = crop_alpha(ink(m, hx('#2A2A33'), pool=.15, grain=.45, bleed=.2))
cv2.imwrite('web/dedic.webp', out, [cv2.IMWRITE_WEBP_QUALITY, 90]); print(out.shape, len(lines))
