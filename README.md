# DogVision Lab 13 — классификация пород собак с ViT-B/16

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white)  [PyQt6](https://img.shields.io/badge/PyQt6-6.8-41CD52?logo=qt&logoColor=white) ![CUDA](https://img.shields.io/badge/CUDA-12.4-76B900?logo=nvidia&logoColor=white)

Настольное приложение на Python и PyQt6 для подготовки Stanford Dogs Dataset, обучения, сравнения и тестирования моделей классификации 120 пород собак.

**Вариант 13: Vision Transformer (ViT-B/16), оптимизаторы Adam и SPAM.**

## Эксперименты

| Эксперимент | Начальные веса | Оптимизатор |
|---|---|---|
| `pre_adam` | ImageNet-1K | Adam |
| `pre_spam` | ImageNet-1K | SPAM |
| `scratch_adam` | Случайная инициализация | Adam |

Цель — сравнить перенос обучения с обучением с нуля и исследовать влияние оптимизатора на качество классификации.

## Архитектура ViT-B/16

Архитектура реализована вручную в `model.py` средствами `torch.nn`. Для предобученных экспериментов веса ImageNet-1K загружаются из `torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1`. В проекте не вызывается готовая функция `vit_b_16()` для создания модели.

- Вход: RGB 224 × 224.
- Размер патча: 16 × 16; всего 196 патчей.
- Размерность эмбеддинга: 768.
- CLS-токен и позиционные эмбеддинги.
- 12 блоков Transformer Encoder, 12 голов self-attention.
- Размерность MLP: 3072.
- Выходной классификатор: 120 классов.

## Adam и SPAM

Adam берётся из `torch.optim.Adam`.

SPAM используется как готовая сторонняя реализация из библиотеки **`pytorch-optimizer`**. В коде `engine.py` класс импортируется так:

```python
from pytorch_optimizer import SPAM
```

SPAM создаётся только для эксперимента `pre_spam`. Для `pre_adam` и `scratch_adam` используется `torch.optim.Adam`. Отдельного файла `spam.py` в проекте нет — реализация SPAM поставляется установленной библиотекой.

Теоретический источник алгоритма: Huang et al., *SPAM: Spike-Aware Adam with Momentum Reset for Stable LLM Training*, ICLR 2025.

## Датасет и разбиение

Используется [Stanford Dogs Dataset](https://www.kaggle.com/datasets/jessicali9530/stanford-dogs-dataset/data): 20 580 изображений 120 пород.

После проверки изображений, исключения точных дубликатов и конфликтующих копий осталось 20 454 изображения:

| Выборка | Доля | Количество |
|---|---:|---:|
| Train | 70% | 14 318 |
| Validation | 15% | 3 068 |
| Test | 15% | 3 068 |
| **Всего** | **100%** | **20 454** |

Проверено 20 580 файлов; повреждённых файлов — 0, повторных изображений — 89, конфликтующих уникальных изображений — 37. Разбиение зафиксировано в `manifest.json`, seed — 42. Все три эксперимента используют один manifest.

## Параметры фактически выполненной серии

Параметры взяты из `results_a94968536775/parameters.json`:

| Параметр | Значение |
|---|---|
| Эпохи | 30 |
| Batch size | 32 |
| Learning rate | 0.00003 |
| DataLoader workers | 4 |
| Seed | 42 |
| Устройство | CUDA |
| Видеокарта | NVIDIA GeForce RTX 4070 Ti SUPER |
| PyTorch / CUDA | 2.6.0+cu124 / 12.4 |
| Смешанная точность | BF16 |
| Scheduler | Cosine |
| Функция потерь | CrossEntropyLoss |
| Betas / epsilon | (0.9, 0.999) / 1e-6 |
| Weight decay | 0.0 |
| SPAM: update_proj_gap | 2000 |
| SPAM: warmup_epoch | 150 |
| SPAM: grad_accu_steps | 20 |
| SPAM: threshold | 5000 |
| SPAM: density | 1.0 |

## Результаты на Validation

Веса `best.pt` выбирались по максимальной Accuracy на Validation. Значения ниже — метрики на лучшей эпохе соответствующего эксперимента.

| Модель | Лучшая эпоха | Train Accuracy | Val Accuracy | Val Precision macro | Val Recall macro | Val Loss |
|---|---:|---:|---:|---:|---:|---:|
| ViT + ImageNet + Adam | 3 | 95.42% | **91.98%** | 92.28% | 91.79% | 0.3214 |
| ViT + ImageNet + SPAM | 3 | 95.38% | 91.85% | 92.25% | 91.64% | 0.3137 |
| ViT с нуля + Adam | 18 | 82.43% | 19.88% | 19.94% | 19.58% | 3.8493 |

**Важно:** 91.98% у Adam и 91.85% у SPAM — это лучшая Validation Accuracy, а не итоговая точность на Test.

## Итоговые результаты на независимой Test-выборке

Итоговый Test выполнен на 3 068 изображениях с использованием `best.pt`, выбранных по Validation Accuracy.

| Модель | Лучшая эпоха | Accuracy | Precision macro | Recall macro | F1 macro |
|---|---:|---:|---:|---:|---:|
| ViT + ImageNet + Adam | 3 | 90.45% | 90.98% | 90.14% | 90.15% |
| ViT + ImageNet + SPAM | 3 | **90.65%** | **91.13%** | **90.33%** | **90.35%** |
| ViT с нуля + Adam | 18 | 17.08% | 17.88% | 16.78% | 16.48% |

На Test SPAM превзошёл Adam на 0.20 п.п. по Accuracy и F1 macro. На Validation, наоборот, лучшая Accuracy у Adam выше на 0.13 п.п. Различия небольшие: по одному запуску нельзя утверждать об универсальном превосходстве одного оптимизатора.

Обучение с нуля показало выраженное переобучение: Train Accuracy на последней эпохе составила 99.77%, а Validation Accuracy — 19.72%. Результаты подтверждают важность переноса обучения на данном объёме данных.

## Графики и матрицы ошибок

Общие кривые обучения (Cross-entropy Loss, Accuracy, Macro Precision и Macro Recall):

![Графики обучения](results_a94968536775/learning_curves.png)

Матрицы ошибок на тестовой выборке:

| ViT + Adam | ViT + SPAM |
|---|---|
| ![Матрица ошибок Adam](results_a94968536775/pre_adam/confusion.png) | ![Матрица ошибок SPAM](results_a94968536775/pre_spam/confusion.png) |

![Матрица ошибок модели с нуля](results_a94968536775/scratch_adam/confusion.png)

В матрицах Adam и SPAM основная масса верных предсказаний расположена на главной диагонали. У модели, обученной с нуля, значительно больше ошибок вне диагонали.

Полный экспорт эксперимента, включая `parameters.json`, `REPORT.md`, `history.csv`, `test.json`, матрицы ошибок и примеры классификации, находится в каталоге `results_a94968536775/`.

## Установка и запуск

Рекомендуемая среда: Windows 10/11, Python 3.11 x64. Для ускоренного обучения нужна NVIDIA GPU и актуальный драйвер.

### 1. Создать виртуальное окружение

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. Установить PyTorch и TorchVision

Для NVIDIA GPU, CUDA 12.4:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```

Для CPU вместо `cu124` используйте `cpu`:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
```

### 3. Установить остальные зависимости

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 4. Запустить приложение

```powershell
.\.venv\Scripts\python.exe app.py
```

Проверить доступность CUDA:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Порядок работы в приложении

1. Во вкладке **«Датасет»** выберите каталог `Images` с папками пород и выполните проверку и разбиение 70/15/15.
2. Во вкладке **«Эксперименты»** задайте параметры и выберите один или все три эксперимента.
3. После обучения откройте **«Результаты»**, изучите Validation-кривые и выполните итоговый Test.
4. Во вкладке **«Распознавание»** выберите `best.pt` и фотографию — приложение покажет Top-5 предсказаний.
5. Экспортированные метрики, графики и матрицы ошибок сохраняются в каталоге эксперимента.

## Структура проекта

```text
.
├── app.py                 # Интерфейс PyQt6
├── data.py                # Проверка, очистка и разбиение датасета
├── model.py               # Ручная архитектура ViT-B/16
├── engine.py              # Обучение, выбор Adam/SPAM, Test и predict
├── reports.py             # Графики, метрики, матрицы ошибок и экспорт
├── publish_results.py     # Публикация результатов в README
├── requirements.txt       # Зависимости, включая pytorch-optimizer
├── tests.py               # Проверки
├── results_a94968536775/  # Экспорт фактической серии экспериментов
└── README.md
```

## Источники

1. [Stanford Dogs Dataset](https://www.kaggle.com/datasets/jessicali9530/stanford-dogs-dataset/data).
2. Dosovitskiy et al. [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929).
3. Kingma, Ba. [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).
4. Huang et al. [SPAM: Spike-Aware Adam with Momentum Reset for Stable LLM Training](https://arxiv.org/abs/2501.06842).
5. [pytorch-optimizer на PyPI](https://pypi.org/project/pytorch-optimizer/).
6. [Документация pytorch-optimizer: SPAM](https://pytorch-optimizers.readthedocs.io/en/stable/optimizer/).
7. [PyTorch](https://docs.pytorch.org/docs/stable/index.html), [TorchVision ViT-B/16](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vit_b_16.html).
8. [scikit-learn: precision_recall_fscore_support](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html).
