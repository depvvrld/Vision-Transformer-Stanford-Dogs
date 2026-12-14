"""Export publication-ready figures, CSV and a Markdown laboratory report."""

from pathlib import Path
import csv
import shutil

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image, ImageOps

from data import read
from engine import RUNS


COLORS = ['#2563eb', '#0d9488', '#e8790c']

SOURCES = '''1. Stanford Dogs Dataset: https://www.kaggle.com/datasets/jessicali9530/stanford-dogs-dataset/data
2. Dosovitskiy et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. https://arxiv.org/abs/2010.11929
3. Kingma, Ba. Adam: A Method for Stochastic Optimization. https://arxiv.org/abs/1412.6980
4. Huang et al. SPAM: Spike-Aware Adam with Momentum Reset for Stable LLM Training. ICLR 2025. https://arxiv.org/abs/2501.06842 ; https://github.com/TianjinYellow/SPAM-Optimizer
5. TorchVision ViT-B/16: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vit_b_16.html
6. PyTorch: https://docs.pytorch.org/docs/stable/index.html
7. scikit-learn: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html
'''

THEORY = '''## 1. Цель и постановка задачи
Исследовать влияние переноса обучения и алгоритма оптимизации на классификацию 120 пород собак из Stanford Dogs Dataset. Сравнить три запуска одной архитектуры ViT-B/16: предобученная модель + Adam, предобученная модель + SPAM, модель со случайной инициализацией + Adam.

## 2. Теоретическая база
ViT-B/16 делит изображение 224×224 на 196 патчей 16×16. Патчи проецируются в векторы размерности 768; добавляются CLS-токен и позиционные эмбеддинги. 12 блоков Transformer (12 голов внимания) обрабатывают последовательность. Механизм self-attention вычисляет softmax(QKᵀ/√d) V. Выход CLS поступает в линейную голову на 120 классов. В первых двух запусках загружаются веса ImageNet-1K, голова заменяется, все слои дообучаются. В третьем веса случайны, архитектура и голова те же.

Функция потерь — CrossEntropyLoss: L = −(1/N) Σ log p(yᵢ|xᵢ). Adam вычисляет экспоненциальные средние градиента m и квадрата градиента v, корректирует смещение и обновляет веса: w ← w − η m̂/(√v̂ + ε). SPAM (Spike-Aware Adam with Momentum Reset) дополнительно сравнивает g² с θv, ограничивает всплески до sign(g)√(θv), каждые ΔT шагов обнуляет m и v, применяет косинусный разогрев после сброса. Первые grace_steps шагов цикла используются для накопления статистики без отсечения. Собственная плотная реализация (density=1, без разреженных масок) в spam.py основана на разделе 3 и приложении C статьи Huang et al.; параметры защиты указаны ниже. SPAM первоначально разработан для языковых моделей, его преимущество на изображениях не гарантировано.

Precisionᵢ = TPᵢ/(TPᵢ+FPᵢ), Recallᵢ = TPᵢ/(TPᵢ+FNᵢ). Macro Precision и Macro Recall — простое среднее по всем 120 классам, при нулевом знаменателе используется 0. Accuracy — доля верных ответов; Macro F1 — среднее F1 по классам. Лучшие веса выбираются по максимальной accuracy на val (при равенстве — более ранняя эпоха). Test используется только после завершения всех трёх запусков.
'''


def figure():
    f = Figure(figsize=(10, 6), layout='constrained')
    FigureCanvasAgg(f)
    return f


def history_plot(fig, group, selected=None):
    fig.clear()
    axes = fig.subplots(2, 2)
    group = Path(group)

    for i, (run, title) in enumerate(RUNS.items()):
        if selected and run != selected:
            continue

        p = group / run / 'history.json'

        if not p.exists():
            continue

        h = read(p)
        x = [r['epoch'] for r in h]

        for ax, metric in zip(
            axes.flat, ['loss', 'accuracy', 'precision', 'recall']
        ):
            ax.plot(
                x,
                [r['train_' + metric] for r in h],
                color=COLORS[i],
                ls='--',
                label=title + ' train',
                alpha=0.8
            )

            ax.plot(
                x,
                [r['val_' + metric] for r in h],
                color=COLORS[i],
                label=title + ' val'
            )

    for ax, title in zip(
        axes.flat,
        ['Cross-entropy loss', 'Accuracy', 'Macro precision', 'Macro recall']
    ):
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.grid(alpha=0.18)

        if ax.lines:
            ax.legend(fontsize=6, loc='best')

    return fig


def confusion_plot(fig, group, run):
    fig.clear()
    ax = fig.add_subplot(111)
    path = Path(group) / run / 'confusion.csv'

    if not path.exists():
        ax.text(0.5, 0.5, 'Test ещё не выполнен', ha='center', va='center')
        return fig

    mat = np.loadtxt(path, delimiter=',')
    im = ax.imshow(mat, cmap='Blues', interpolation='nearest')
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(RUNS[run])
    ax.set_xlabel('Predicted class index (0–119)')
    ax.set_ylabel('True class index (0–119)')

    return fig


def export_report(group, manifest, target):
    group = Path(group)
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)

    m = read(manifest)
    meta = read(group / 'config.json')

    if m['id'] != meta['manifest_id']:
        raise ValueError('Разбиение не соответствует экспериментам')

    results = read(group / 'comparison.json')
    c = meta['config']
    h = meta['hardware']
    counts = meta['counts']

    import json
    from engine import csv_save

    csv_save(target / 'split.csv', m['items'])

    (target / 'parameters.json').write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding='utf-8'
    )

    f = figure()
    history_plot(f, group)
    f.savefig(target / 'learning_curves.png', dpi=180)

    table = (
        '| Эксперимент | Лучшая эпоха | Accuracy | Precision macro | '
        'Recall macro | F1 macro |\n'
        '|---|---:|---:|---:|---:|---:|\n'
    )

    for run, name in RUNS.items():
        r = results[run]
        table += (
            f'| {name} | {r["best_epoch"]} | {r["accuracy"]:.2%} | '
            f'{r["precision"]:.2%} | {r["recall"]:.2%} | {r["f1"]:.2%} |\n'
        )

    text = (
        '# Лабораторная работа № 1 · Вариант 13\n\n'
        '**Реализация и исследование алгоритмов глубокого обучения '
        'для классификации изображений**\n\n'
        + THEORY
        + '\n## 3. Результаты\n\n'
    )

    total = sum(counts.values())
    text += (
        'Датасет проверен декодированием изображений, точные дубликаты RGB '
        'исключены по SHA-256, конфликтующие копии разных классов удалены. '
        'Стратифицированное разбиение с согласованием общих целочисленных '
        'размеров: '
        + ', '.join(f'{k}: {v} ({v / total:.2%})' for k, v in counts.items())
        + f'. Seed разбиения: {m["seed"]}.\n\n'
    )

    text += (
        f'Проверено {m["scanned"]}; повреждено {len(m["invalid"])}, '
        f'повторных изображений {len(m["duplicates"])}, '
        f'конфликтующих уникальных изображений {m["conflicting_unique"]}. '
        f'ID разбиения: `{m["id"]}`.\n\n'
    )

    text += (
        'Train: RandomResizedCrop, горизонтальное отражение и нормализация '
        'ImageNet. Val/Test: Resize 256, CenterCrop 224 и нормализация '
        'без случайных преобразований.\n\n'
        '| Параметр | Значение |\n|---|---|\n'
        + ''.join(f'| {k} | {v} |\n' for k, v in {**c, **h}.items())
        + '\n'
    )

    text += table + '\n![Кривые обучения](learning_curves.png)\n\n'

    for run, name in RUNS.items():
        sub = target / run
        sub.mkdir(exist_ok=True)

        for filename in [
            'history.csv',
            'per_class.csv',
            'confusion.csv',
            'predictions.csv',
            'test.json',
            'complete.json'
        ]:
            shutil.copy2(group / run / filename, sub / filename)

        f = figure()
        history_plot(f, group, run)
        f.savefig(sub / 'history.png', dpi=160)

        f = figure()
        confusion_plot(f, group, run)
        f.savefig(sub / 'confusion.png', dpi=160)

        text += (
            f'### {name}\n\n'
            f'![Кривые обучения]({run}/history.png)\n\n'
            f'![Матрица ошибок]({run}/confusion.png)\n\n'
            'Индексы классов соответствуют строкам `per_class.csv` (с нуля).\n\n'
        )

        with (sub / 'predictions.csv').open(
            encoding='utf-8-sig', newline=''
        ) as fp:
            rows = list(csv.DictReader(fp))

        for typ, correct in [('correct', 'True'), ('error', 'False')]:
            row = next((r for r in rows if r['correct'] == correct), None)

            if row:
                with Image.open(Path(m['root']) / row['path']) as im:
                    im = ImageOps.exif_transpose(im).convert('RGB')
                    im.thumbnail((400, 400))
                    im.save(sub / (typ + '.jpg'), quality=85)

                text += (
                    f'Пример {"верной" if correct == "True" else "ошибочной"} '
                    f'классификации: истинный класс **{row["actual"]}**, '
                    f'прогноз **{row["predicted"]}**, '
                    f'softmax {float(row["confidence"]):.1%}.\n\n'
                    f'![Пример]({run}/{typ}.jpg)\n\n'
                )
            else:
                text += f'Пример {typ}: отсутствует в тестовой выборке.\n\n'

    a, b, z = [results[k] for k in RUNS]
    text += '## 4. Выводы\n\n'

    for left, right, name in [
        (a, z, 'Перенос обучения при одинаковом Adam (ImageNet − с нуля)'),
        (b, a, 'Влияние оптимизатора на предобученную модель (SPAM − Adam)')
    ]:
        text += (
            f'{name}: разность Accuracy '
            f'{(left["accuracy"] - right["accuracy"]) * 100:+.2f} п.п., '
            f'Precision macro '
            f'{(left["precision"] - right["precision"]) * 100:+.2f} п.п., '
            f'Recall macro '
            f'{(left["recall"] - right["recall"]) * 100:+.2f} п.п.\n\n'
        )

    text += (
        'Предобучение переносит признаки, полученные на большом наборе '
        'данных; обучение с нуля может требовать больше данных и эпох. '
        'Различия оптимизаторов могут объясняться отсечением всплесков, '
        'сбросом моментов и разогревом SPAM. Причинность и статистическая '
        'значимость не установлены: исследование выполнено с одним seed '
        'и общими гиперпараметрами.\n\n'
        '## 5. Источники\n\n'
        + SOURCES
    )

    (target / 'REPORT.md').write_text(text, encoding='utf-8')

    (target / 'RESULTS.md').write_text(
        '# Результаты экспериментов\n\n'
        + table
        + '\n![Графики](learning_curves.png)\n\n'
        'Полный анализ: [REPORT.md](REPORT.md).\n',
        encoding='utf-8'
    )

    return str(target / 'REPORT.md')
