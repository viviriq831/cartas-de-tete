import re, base64
from collections import Counter
src = open(__import__('os').path.join(__import__('os').path.dirname(__file__),'index.src.html')).read()
scans = []
if scans:
    src = src.replace('<!--SCANS-->', ''.join(f'<img src="{p}" alt="Carta original, página {i+1}">' for i, p in enumerate(scans)))
else:  # no scans yet: leave the whole section out
    src = re.sub(r'\s*<section class="scan" id="scan">.*?</section>', '', src, flags=re.S)
def datauri(path):
    ext = path.rsplit('.', 1)[1]
    mime = {'webp': 'image/webp', 'woff2': 'font/woff2', 'jpg': 'image/jpeg', 'png': 'image/png'}[ext]
    return f'data:{mime};base64,' + base64.b64encode(open(path, 'rb').read()).decode()
pat = r'(?:\.\./fonts|web)/[\w./-]+\.(?:webp|woff2|jpg|png)'
cnt = Counter(re.findall(r'url\((' + pat + r')\)', src))
vars_ = {}
for i, (p, n) in enumerate(cnt.items()):
    if n > 1:
        vars_[p] = f'--u{i}'
        src = src.replace(f'url({p})', f'var(--u{i})')
root = ':root{' + ''.join(f'{v}:url({datauri(p)});' for p, v in vars_.items()) + '}\n'
src = src.replace('<style>', '<style>\n' + root, 1)
src = re.sub(pat, lambda m: datauri(m.group(0)), src)
open('dist/index.html', 'w').write(src)
print(len(src) // 1024, 'KB; shared:', list(vars_))
