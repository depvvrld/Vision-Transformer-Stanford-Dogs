# Лабораторная работа № 1 · Вариант 13

**Реализация и исследование алгоритмов глубокого обучения для классификации изображений**

## 1. Цель и постановка задачи
Исследовать влияние переноса обучения и алгоритма оптимизации на классификацию 120 пород собак из Stanford Dogs Dataset. Сравнить три запуска одной архитектуры ViT-B/16: предобученная модель + Adam, предобученная модель + SPAM, модель со случайной инициализацией + Adam.

## 2. Теоретическая база
ViT-B/16 делит изображение 224×224 на 196 патчей 16×16. Патчи проецируются в векторы размерности 768; добавляются CLS-токен и позиционные эмбеддинги. 12 блоков Transformer (12 голов внимания) обрабатывают последовательность. Механизм self-attention вычисляет softmax(QKᵀ/√d) V. Выход CLS поступает в линейную голову на 120 классов. В первых двух запусках загружаются веса ImageNet-1K, голова заменяется, все слои дообучаются. В третьем веса случайны, архитектура и голова те же.

Функция потерь — CrossEntropyLoss: L = −(1/N) Σ log p(yᵢ|xᵢ). Adam вычисляет экспоненциальные средние градиента m и квадрата градиента v, корректирует смещение и обновляет веса: w ← w − η m̂/(√v̂ + ε). SPAM (Spike-Aware Adam with Momentum Reset) дополнительно сравнивает g² с θv, ограничивает всплески до sign(g)√(θv), каждые ΔT шагов обнуляет m и v, применяет косинусный разогрев после сброса. Первые grace_steps шагов цикла используются для накопления статистики без отсечения. Собственная плотная реализация (density=1, без разреженных масок) в spam.py основана на разделе 3 и приложении C статьи Huang et al.; параметры защиты указаны ниже. SPAM первоначально разработан для языковых моделей, его преимущество на изображениях не гарантировано.

Precisionᵢ = TPᵢ/(TPᵢ+FPᵢ), Recallᵢ = TPᵢ/(TPᵢ+FNᵢ). Macro Precision и Macro Recall — простое среднее по всем 120 классам, при нулевом знаменателе используется 0. Accuracy — доля верных ответов; Macro F1 — среднее F1 по классам. Лучшие веса выбираются по максимальной accuracy на val (при равенстве — более ранняя эпоха). Test используется только после завершения всех трёх запусков.

## 3. Результаты

Датасет проверен декодированием изображений, точные дубликаты RGB исключены по SHA-256, конфликтующие копии разных классов удалены. Стратифицированное разбиение с согласованием общих целочисленных размеров: train: 14318 (70.00%), val: 3068 (15.00%), test: 3068 (15.00%). Seed разбиения: 42.

Проверено 20580; повреждено 0, повторных изображений 89, конфликтующих уникальных изображений 37. ID разбиения: `f1d229a0355a8d34a7eb93665bdc9c8b7e707fe62bfc59d8386caa835d8bbcf1`.

Train: RandomResizedCrop, горизонтальное отражение и нормализация ImageNet. Val/Test: Resize 256, CenterCrop 224 и нормализация без случайных преобразований.

| Параметр | Значение |
|---|---|
| epochs | 30 |
| batch | 32 |
| lr | 3e-05 |
| workers | 4 |
| seed | 42 |
| device | cuda |
| amp | True |
| scheduler | cosine |
| reset_interval | 2000 |
| warmup_steps | 150 |
| grace_steps | 20 |
| threshold | 5000.0 |
| image_size | 224 |
| loss | CrossEntropyLoss |
| architecture | ViT-B/16 |
| betas | [0.9, 0.999] |
| eps | 1e-06 |
| weight_decay | 0.0 |
| min_lr_ratio | 0.1 |
| name | NVIDIA GeForce RTX 4070 Ti SUPER |
| torch | 2.6.0+cu124 |
| cuda | 12.4 |
| os | Windows-10-10.0.19045-SP0 |
| bf16 | True |

| Эксперимент | Лучшая эпоха | Accuracy | Precision macro | Recall macro | F1 macro |
|---|---:|---:|---:|---:|---:|
| ViT · ImageNet + Adam | 3 | 90.45% | 90.98% | 90.14% | 90.15% |
| ViT · ImageNet + SPAM | 3 | 90.65% | 91.13% | 90.33% | 90.35% |
| ViT · с нуля + Adam | 18 | 17.08% | 17.88% | 16.78% | 16.48% |

![Кривые обучения](learning_curves.png)

### ViT · ImageNet + Adam

![Кривые обучения](pre_adam/history.png)

![Матрица ошибок](pre_adam/confusion.png)

Индексы классов соответствуют строкам `per_class.csv` (с нуля).

Пример верной классификации: истинный класс **Chihuahua**, прогноз **Chihuahua**, softmax 91.6%.

![Пример](pre_adam/correct.jpg)

Пример ошибочной классификации: истинный класс **Chihuahua**, прогноз **toy_terrier**, softmax 98.7%.

![Пример](pre_adam/error.jpg)

### ViT · ImageNet + SPAM

![Кривые обучения](pre_spam/history.png)

![Матрица ошибок](pre_spam/confusion.png)

Индексы классов соответствуют строкам `per_class.csv` (с нуля).

Пример верной классификации: истинный класс **Chihuahua**, прогноз **Chihuahua**, softmax 93.5%.

![Пример](pre_spam/correct.jpg)

Пример ошибочной классификации: истинный класс **Chihuahua**, прогноз **toy_terrier**, softmax 98.4%.

![Пример](pre_spam/error.jpg)

### ViT · с нуля + Adam

![Кривые обучения](scratch_adam/history.png)

![Матрица ошибок](scratch_adam/confusion.png)

Индексы классов соответствуют строкам `per_class.csv` (с нуля).

Пример верной классификации: истинный класс **Chihuahua**, прогноз **Chihuahua**, softmax 18.0%.

![Пример](scratch_adam/correct.jpg)

Пример ошибочной классификации: истинный класс **Chihuahua**, прогноз **Irish_setter**, softmax 29.5%.

![Пример](scratch_adam/error.jpg)

## 4. Выводы

Перенос обучения при одинаковом Adam (ImageNet − с нуля): разность Accuracy +73.37 п.п., Precision macro +73.10 п.п., Recall macro +73.36 п.п.

Влияние оптимизатора на предобученную модель (SPAM − Adam): разность Accuracy +0.20 п.п., Precision macro +0.15 п.п., Recall macro +0.19 п.п.

Предобучение переносит признаки, полученные на большом наборе данных; обучение с нуля может требовать больше данных и эпох. Различия оптимизаторов могут объясняться отсечением всплесков, сбросом моментов и разогревом SPAM. Причинность и статистическая значимость не установлены: исследование выполнено с одним seed и общими гиперпараметрами.

## 5. Источники

1. Stanford Dogs Dataset: https://www.kaggle.com/datasets/jessicali9530/stanford-dogs-dataset/data
2. Dosovitskiy et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. https://arxiv.org/abs/2010.11929
3. Kingma, Ba. Adam: A Method for Stochastic Optimization. https://arxiv.org/abs/1412.6980
4. Huang et al. SPAM: Spike-Aware Adam with Momentum Reset for Stable LLM Training. ICLR 2025. https://arxiv.org/abs/2501.06842 ; https://github.com/TianjinYellow/SPAM-Optimizer
5. TorchVision ViT-B/16: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vit_b_16.html
6. PyTorch: https://docs.pytorch.org/docs/stable/index.html
7. scikit-learn: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html
