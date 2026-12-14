import hashlib
import json
import random
import re

from pathlib import Path
from collections import defaultdict, Counter
from PIL import Image, ImageOps


EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
BREED = re.compile(r'^n\d{8}[-_]')


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp = path.with_suffix(path.suffix + '.tmp')

    temp.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding='utf-8'
    )

    temp.replace(path)


def read(path):
    return json.loads(
        Path(path).read_text(encoding='utf-8')
    )


def locate(root):
    root = Path(root).resolve()

    if not root.is_dir():
        raise ValueError('Укажите существующую папку датасета')

    candidates = [root] + [
        p for p in root.rglob('*')
        if p.is_dir() and p.name.lower() == 'images'
    ]

    for p in candidates:
        dirs = sorted(
            q for q in p.iterdir()
            if q.is_dir() and BREED.match(q.name)
        )

        if len(dirs) == 120:
            return p, dirs

    raise ValueError(
        'Не найдена папка Images с 120 каталогами '
        'nXXXXXXXX-порода (Stanford Dogs).'
    )


def split_counts(n):
    # Метод наибольших остатков с гарантией
    # хотя бы одного изображения в каждой выборке при n >= 3.

    if n < 3:
        raise ValueError('В классе менее 3 уникальных изображений')

    exact = [n * 0.70, n * 0.15, n * 0.15]
    counts = [int(x) for x in exact]

    for i in sorted(
        range(3),
        key=lambda i: (-(exact[i] - counts[i]), i)
    )[:n - sum(counts)]:
        counts[i] += 1

    for i in range(3):
        if not counts[i]:
            j = max(range(3), key=lambda j: counts[j])

            counts[j] -= 1
            counts[i] = 1

    return counts


def allocation(sizes):
    """
    Распределение изображений по классам методом наибольших
    остатков с последующей корректировкой общего количества.
    """

    counts = [split_counts(n) for n in sizes]
    target = split_counts(sum(sizes))

    totals = [
        sum(r[i] for r in counts)
        for i in range(3)
    ]

    fractions = (0.70, 0.15, 0.15)

    while totals != target:
        choices = []

        for k, r in enumerate(counts):
            for i in range(3):
                if totals[i] <= target[i] or r[i] <= 1:
                    continue

                for j in range(3):
                    if totals[j] >= target[j]:
                        continue

                    # Изменение квадратичного отклонения
                    # при переносе одного изображения.
                    cost = 2 * (
                        r[j] - sizes[k] * fractions[j]
                        - r[i] + sizes[k] * fractions[i]
                    ) + 2

                    choices.append((cost, k, i, j))

        # Возможно только для небольших нестандартных датасетов.
        if not choices:
            break

        _, k, i, j = min(choices)

        counts[k][i] -= 1
        counts[k][j] += 1

        totals[i] -= 1
        totals[j] += 1

    return counts


def manifest_id(m):
    return hashlib.sha256(
        json.dumps(
            [m['classes'], m['items'], m['seed']],
            sort_keys=True,
            ensure_ascii=False
        ).encode()
    ).hexdigest()


def prepare(root, output, seed, log, progress, stop):
    root, dirs = locate(root)

    classes = [
        BREED.sub('', p.name)
        for p in dirs
    ]

    files = [
        (f, i)
        for i, d in enumerate(dirs)
        for f in sorted(d.rglob('*'))
        if f.is_file() and f.suffix.lower() in EXT
    ]

    if not files:
        raise ValueError('Нет изображений')

    groups = defaultdict(list)
    seen = {}
    invalid = []
    duplicates = []
    conflicts = set()

    for j, (f, i) in enumerate(files):
        if stop():
            raise InterruptedError('Подготовка остановлена')

        try:
            with Image.open(f) as im:
                im.verify()

            with Image.open(f) as im:
                rgb = ImageOps.exif_transpose(im).convert('RGB')
                rgb.load()

                digest = hashlib.sha256(
                    str(rgb.size).encode() + rgb.tobytes()
                ).hexdigest()

            rel = f.relative_to(root).as_posix()

            if digest in seen:
                old = seen[digest]

                duplicates.append({
                    'path': rel,
                    'original': old['path'],
                    'conflict': old['label'] != i
                })

                if old['label'] != i:
                    conflicts.add(digest)

            else:
                rec = {
                    'path': rel,
                    'label': i,
                    'sha256_pixels': digest
                }

                seen[digest] = rec
                groups[i].append(rec)

        except (OSError, ValueError, Image.DecompressionBombError) as e:
            invalid.append({
                'path': str(f.relative_to(root)),
                'error': str(e)
            })

        if j % 50 == 0 or j + 1 == len(files):
            progress(
                j + 1,
                len(files),
                f'Проверка {j + 1}/{len(files)}'
            )

    rng = random.Random(seed)
    items = []

    clean = [
        [
            r for r in groups[i]
            if r['sha256_pixels'] not in conflicts
        ]
        for i in range(len(classes))
    ]

    counts = allocation([len(r) for r in clean])

    for i, records in enumerate(clean):
        rng.shuffle(records)

        a, b, c = counts[i]

        for part, chunk in zip(
            ('train', 'val', 'test'),
            (
                records[:a],
                records[a:a + b],
                records[a + b:]
            )
        ):
            items.extend(
                dict(r, split=part)
                for r in chunk
            )

    m = {
        'root': str(root),
        'classes': classes,
        'seed': seed,
        'items': items,
        'counts': dict(Counter(r['split'] for r in items)),
        'scanned': len(files),
        'invalid': invalid,
        'duplicates': duplicates,
        'conflicting_unique': len(conflicts)
    }

    m['id'] = manifest_id(m)

    dump(output, m)

    log(
        f"Разбиение сохранено: {m['counts']}; "
        f"повреждённых: {len(invalid)}, "
        f"дублей: {len(duplicates)}, "
        f"конфликтов: {len(conflicts)}"
    )

    return m


def load_manifest(path):
    m = read(path)

    if m['id'] != manifest_id(m):
        raise ValueError(
            'Манифест изменён: подготовьте датасет повторно'
        )

    if (
        len(m['classes']) != 120
        or len({
            r['sha256_pixels'] for r in m['items']
        }) != len(m['items'])
    ):
        raise ValueError('Неверные классы или дубликаты')

    return m


class Dogs:
    def __init__(self, m, split, transform):
        self.root = Path(m['root'])

        self.items = [
            r for r in m['items']
            if r['split'] == split
        ]

        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        r = self.items[index]

        with Image.open(self.root / r['path']) as im:
            x = self.transform(
                ImageOps.exif_transpose(im).convert('RGB')
            )

        return x, r['label'], index