import csv
import hashlib
import json
import math
import os
import platform
import random
import time
import gc
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.models import ViT_B_16_Weights
from model import VisionTransformer
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

from data import Dogs, dump, read, load_manifest
from pytorch_optimizer import SPAM


RUNS = {
    'pre_adam': 'ViT · ImageNet + Adam',
    'pre_spam': 'ViT · ImageNet + SPAM',
    'scratch_adam': 'ViT · с нуля + Adam'
}
DEFAULT = dict(
    epochs=20,
    batch=16,
    lr=0.0001,
    workers=2,
    seed=42,
    device='auto',
    amp=True,
    scheduler='cosine',
    reset_interval=500,
    warmup_steps=150,
    grace_steps=20,
    threshold=5000.0,
    image_size=224,
    loss='CrossEntropyLoss',
    architecture='ViT-B/16',
    betas=[0.9, 0.999],
    eps=1e-06,
    weight_decay=0.0,
    min_lr_ratio=0.1
)


def device_for(c):
    d = c['device']
    d = (
        'cuda' if d == 'auto' and torch.cuda.is_available()
        else 'cpu' if d == 'auto' else d
    )
    if d == 'cuda' and (not torch.cuda.is_available()):
        raise RuntimeError('CUDA недоступна. Проверьте драйвер NVIDIA и версию PyTorch.')
    return torch.device(d)


def hardware(c):
    d = device_for(c)
    return dict(
        device=str(d),
        name=torch.cuda.get_device_name(0) if d.type == 'cuda' else platform.processor() or platform.machine(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        os=platform.platform(),
        bf16=bool(c['amp'] and d.type == 'cuda' and torch.cuda.is_bf16_supported())
    )


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def worker_seed(_):
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)


def transforms_for(train=False):
    if not train:
        return ViT_B_16_Weights.IMAGENET1K_V1.transforms()
    return T.Compose([
        T.RandomResizedCrop(224, scale=(0.75, 1.0), interpolation=T.InterpolationMode.BILINEAR),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


def build_model(n, pretrained=False):
    # Создаём ViT вручную, сохраняя исходную структуру и имена параметров.
    model = VisionTransformer(num_classes=1000)
    if pretrained:
        weights = ViT_B_16_Weights.IMAGENET1K_V1
        model.load_state_dict(weights.get_state_dict(progress=True, check_hash=True), strict=True)
    # Как и раньше, заменяем голову ImageNet на голову для пород собак.
    model.heads.head = nn.Linear(model.heads.head.in_features, n)
    return model


def group_path(base, m, c):
    key = hashlib.sha256(json.dumps(
        [m['id'], c, hardware(c)],
        sort_keys=True
    ).encode()).hexdigest()[:12]
    return Path(base) / key


def make_loader(m, part, c, d):
    gen = torch.Generator().manual_seed(c['seed'] + {'train': 1, 'val': 2, 'test': 3}[part])
    ds = Dogs(m, part, transforms_for(part == 'train'))
    return DataLoader(
        ds,
        batch_size=c['batch'],
        shuffle=part == 'train',
        num_workers=c['workers'],
        pin_memory=d.type == 'cuda',
        worker_init_fn=worker_seed,
        generator=gen,
        persistent_workers=c['workers'] > 0,
        **{'multiprocessing_context': 'spawn'} if c['workers'] else {}
    )


def metric(y, p, n):
    pr, re, f1, _ = precision_recall_fscore_support(
        y,
        p,
        labels=list(range(n)),
        average='macro',
        zero_division=0
    )
    return dict(
        accuracy=float(np.mean(np.asarray(y) == np.asarray(p))),
        precision=float(pr),
        recall=float(re),
        f1=float(f1)
    )


def amp_context(d, h):
    return torch.autocast('cuda', dtype=torch.bfloat16) if h['bf16'] else nullcontext()


def save_weights(path, model, classes, epoch, score, m, c, run):
    temp = path.with_suffix('.tmp')
    torch.save(
        dict(
            state_dict=model.state_dict(),
            classes=classes,
            epoch=epoch,
            val_accuracy=score,
            manifest_id=m['id'],
            config=c,
            run=run
        ),
        temp
    )
    os.replace(temp, path)


def csv_save(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def phase(model, loader, d, h, stop, progress, caption, optimizer=None):
    model.train(optimizer is not None)
    ys = []
    ps = []
    loss_sum = 0.0
    seen = 0
    for i, (x, y, _) in enumerate(loader):
        if stop():
            raise InterruptedError('Остановлено пользователем')
        x, y = (x.to(d, non_blocking=True), y.to(d, non_blocking=True))
        if optimizer:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(optimizer is not None):
            with amp_context(d, h):
                logits = model(x)
                loss = nn.functional.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError('Loss стал NaN/Inf; уменьшите LR после проверки на val')
            if optimizer:
                loss.backward()
                optimizer.step()
        seen += y.size(0)
        loss_sum += loss.item() * y.size(0)
        ys.extend(y.detach().cpu().tolist())
        ps.extend(logits.detach().argmax(1).cpu().tolist())
        if i % 10 == 0 or i + 1 == len(loader):
            progress(
                i + 1,
                len(loader),
                f'{caption} · {i + 1}/{len(loader)} · loss {loss_sum / seen:.4f} · acc {np.mean(np.asarray(ys) == np.asarray(ps)):.1%}'
            )
    return dict(loss=loss_sum / seen, **metric(ys, ps, model.heads.head.out_features))


def train_suite(manifest, base, c, selected, log, progress, stop, update):
    m = load_manifest(manifest)
    h = hardware(c)
    d = device_for(c)
    group = group_path(base, m, c)
    group.mkdir(parents=True, exist_ok=True)
    if (group / 'comparison.json').exists():
        raise ValueError(
            'Этот набор уже протестирован. Для нового исследования измените '
            'параметры или каталог; не подбирайте параметры по test.'
        )
    dump(
        group / 'config.json',
        dict(
            config=c,
            hardware=h,
            manifest_id=m['id'],
            counts=m['counts'],
            classes=m['classes'],
            data_audit={k: m[k] for k in ('scanned', 'invalid', 'duplicates', 'conflicting_unique')}
        )
    )
    for run in selected:
        if stop():
            raise InterruptedError('Остановлено')
        folder = group / run
        folder.mkdir(exist_ok=True)
        if (folder / 'complete.json').exists():
            log(f'{RUNS[run]} уже завершён; пропуск')
            continue
        for name in ('history.json', 'history.csv', 'best.pt', 'complete.json'):
            (folder / name).unlink(missing_ok=True)
        seed_all(c['seed'])
        log(f"{RUNS[run]} · {h['name']} · {('BF16' if h['bf16'] else 'FP32')}")
        log('Загрузка/инициализация ViT-B/16…')
        model = build_model(len(m['classes']), run != 'scratch_adam').to(d)

        # Reset augmentation RNG after model initialization for equal data order/augmentation.
        seed_all(c['seed'])
        train = make_loader(m, 'train', c, d)
        val = make_loader(m, 'val', c, d)
        opts = dict(
            lr=c['lr'],
            betas=tuple(c['betas']),
            eps=c['eps'],
            weight_decay=c['weight_decay']
        )

        if run == 'pre_spam':
            optimizer = SPAM(
                model.parameters(),
                **opts,
                density=1.0,
                update_proj_gap=c['reset_interval'],
                warmup_epoch=c['warmup_steps'],
                grad_accu_steps=c['grace_steps'],
                threshold=c['threshold']
            )
        else:
            optimizer = torch.optim.Adam(
                model.parameters(),
                **opts
            )
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=c['epochs'],
                eta_min=c['lr'] * c['min_lr_ratio'],
            )
            if c['scheduler'] == 'cosine'
            else None
        )
        history = []
        best = -1.0
        start = time.monotonic()
        try:
            for epoch in range(1, c['epochs'] + 1):
                if stop():
                    raise InterruptedError('Остановлено')
                tick = time.monotonic()
                lr = optimizer.param_groups[0]['lr']
                label = f"{RUNS[run]} · эпоха {epoch}/{c['epochs']}"
                a = phase(model, train, d, h, stop, progress, label + ' Train', optimizer)
                b = phase(model, val, d, h, stop, progress, label + ' Val')
                row = dict(
                    epoch=epoch,
                    lr=lr,
                    seconds=round(time.monotonic() - tick, 2),
                    **{'train_' + k: v for k, v in a.items()},
                    **{'val_' + k: v for k, v in b.items()}
                )
                history.append(row)
                if b['accuracy'] > best:
                    best = b['accuracy']
                    save_weights(folder / 'best.pt', model, m['classes'], epoch, best, m, c, run)
                dump(folder / 'history.json', history)
                csv_save(folder / 'history.csv', history)
                log(f"{label} | Train {a['accuracy']:.2%} | Val {b['accuracy']:.2%} | Loss {b['loss']:.4f} | Precision {b['precision']:.2%} | Recall {b['recall']:.2%}")
                update(str(group), run, history)
                if scheduler:
                    scheduler.step()
            dump(
                folder / 'complete.json',
                dict(epochs=c['epochs'], best_val_accuracy=best, seconds=time.monotonic() - start)
            )
        finally:
            del model, optimizer, scheduler, train, val
            gc.collect()
            if d.type == 'cuda':
                torch.cuda.empty_cache()
    return str(group)


def load_model(checkpoint, d):
    cp = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = build_model(len(cp['classes']), False)
    model.load_state_dict(cp['state_dict'])
    model.to(d).eval()
    return (model, cp)


def evaluate_suite(manifest, group, log, progress, stop):
    m = load_manifest(manifest)
    group = Path(group)
    meta = read(group / 'config.json')
    c = meta['config']
    if m['id'] != meta['manifest_id']:
        raise ValueError('Выбрано другое разбиение')
    if not all(((group / r / 'complete.json').exists() for r in RUNS)):
        raise ValueError('Сначала завершите все три эксперимента')
    if (group / 'comparison.json').exists():
        return read(group / 'comparison.json')
    d = device_for(c)
    h = hardware(c)
    loader = make_loader(m, 'test', c, d)
    results = {}
    n = len(m['classes'])
    for run in RUNS:
        folder = group / run
        model, cp = load_model(folder / 'best.pt', d)
        if (
            cp['manifest_id'] != m['id']
            or cp['config'] != c
            or cp['run'] != run
            or cp['classes'] != m['classes']
        ):
            raise ValueError('Несовместимые веса')
        y = []
        pred = []
        rows = []
        total_loss = 0.0
        with torch.inference_mode():
            for i, (x, t, idx) in enumerate(loader):
                if stop():
                    raise InterruptedError('Оценка остановлена')
                with amp_context(d, h):
                    logits = model(x.to(d, non_blocking=True))
                    loss = nn.functional.cross_entropy(logits, t.to(d), reduction='sum')
                total_loss += loss.item()
                probs = logits.float().softmax(1)
                confidence, p = probs.max(1)
                t = t.tolist()
                p = p.cpu().tolist()
                y.extend(t)
                pred.extend(p)
                for a, b, k, s in zip(t, p, idx.tolist(), confidence.cpu().tolist()):
                    rows.append(dict(
                        path=loader.dataset.items[k]['path'],
                        actual=m['classes'][a],
                        predicted=m['classes'][b],
                        confidence=s,
                        correct=a == b
                    ))
                if i % 5 == 0 or i + 1 == len(loader):
                    progress(i + 1, len(loader), f'Test · {RUNS[run]} · {i + 1}/{len(loader)}')
        p, r, f, s = precision_recall_fscore_support(
            y,
            pred,
            labels=list(range(n)),
            zero_division=0
        )
        result = dict(
            **metric(y, pred, n),
            loss=total_loss / len(y),
            test_count=len(y),
            best_epoch=cp['epoch'],
            best_val_accuracy=cp['val_accuracy'],
            test_hardware=h
        )
        results[run] = result
        dump(folder / 'test.json', result)
        csv_save(folder / 'predictions.csv', rows)
        csv_save(
            folder / 'per_class.csv',
            [dict(
                breed=name,
                precision=float(p[i]),
                recall=float(r[i]),
                f1=float(f[i]),
                support=int(s[i])
            ) for i, name in enumerate(m['classes'])]
        )
        np.savetxt(
            folder / 'confusion.csv',
            confusion_matrix(y, pred, labels=list(range(n))),
            delimiter=',',
            fmt='%d'
        )
        log(f"Test {RUNS[run]}: P={result['precision']:.2%}, R={result['recall']:.2%}")
        del model, cp
        gc.collect()
        if d.type == 'cuda':
            torch.cuda.empty_cache()
    dump(group / 'comparison.json', results)
    return results


def predict(checkpoint, image):
    from PIL import Image, ImageOps
    d = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, cp = load_model(checkpoint, d)
    with Image.open(image) as im:
        x = transforms_for()(ImageOps.exif_transpose(im).convert('RGB')).unsqueeze(0).to(d)
    with torch.inference_mode():
        prob = model(x).softmax(1)[0]
        values, indices = prob.topk(min(5, len(cp['classes'])))
    return [(cp['classes'][i], v) for i, v in zip(indices.cpu().tolist(), values.cpu().tolist())]
