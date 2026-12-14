import sys
import json

from pathlib import Path


if len(sys.argv) != 2:
    raise SystemExit('Usage: python publish_results.py results_<id>')

root = Path(__file__).resolve().parent
p = Path(sys.argv[1]).resolve()

rel = p.relative_to(root).as_posix()

text = (p / 'RESULTS.md').read_text(encoding='utf-8')
report = (p / 'REPORT.md').read_text(encoding='utf-8')

conclusions = (
    report
    .split('## 4. Выводы', 1)[1]
    .split('## 5. Источники', 1)[0]
    .strip()
)

text = (
    text
    .replace('(learning_curves.png)', f'({rel}/learning_curves.png)')
    .replace('(REPORT.md)', f'({rel}/REPORT.md)')
)

readme = root / 'README.md'

old = (
    readme.read_text(encoding='utf-8')
    .split('\n<!-- GENERATED RESULTS -->')[0]
)

readme.write_text(
    old
    + '\n<!-- GENERATED RESULTS -->\n\n'
    + text
    + '\n### Выводы\n\n'
    + conclusions
    + '\n',
    encoding='utf-8'
)

print('README updated')