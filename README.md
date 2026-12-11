# Геометрия скрытых представлений и нейронный коллапс

Исследование представлений CIFAR-10 на CIFAR-адаптированной ResNet-18. Исследуемое представление — выход `avgpool` размерности 512 перед классификатором `fc`.

## Итоги seed 123

| Эксперимент | Эпоха | Test accuracy | Максимум test accuracy |
|---|---:|---:|---:|
| Fine, 10 классов | 300 | 83,84% | 88,13% на эпохе 208 |
| Coarse, 5 групп | 100 | 79,74% | 87,90% на эпохе 99 |

K-means с `K=2` обучается отдельно внутри каждой coarse-группы. На test группу выбирает coarse-классификатор. Сквозная точность восстановления исходных классов составила 59,74% (ARI 0,358; NMI 0,524). Условная точность при известной coarse-группе — 71,90%; это вспомогательная оценка.

Компактные журналы, метрики и графики находятся в [`results/seed123`](results/seed123). Полные чекпоинты и остальные выходные файлы сохранены в [nc-research-results на Google Drive](https://drive.google.com/drive/folders/16kODQm5vCWld9l-2F84vARDZnEVnJWbg?usp=drive_link).

## Запуск в Google Colab

Логика запуска находится в коде проекта и CLI; ноутбук не является частью репозитория. В Colab выберите GPU и выполните команды в ячейках.

Смонтируйте Drive:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Склонируйте проект и установите зависимости:

```bash
!git clone --depth 1 https://github.com/Aleksandr-Tokmashov/-The-Geometry-of-Latent-Representations-and-Neural-Collapse.git /content/nc-research
%cd /content/nc-research
!pip install -q -r requirements.txt
!pip install -q -e . --no-deps
```

Подготовьте датасет. Скрипт восстановит сохранённую копию `MyDrive/nc-research-cifar10`; если её нет, torchvision скачает CIFAR-10 и скрипт сохранит копию на Drive:

```bash
!python scripts/prepare_colab_data.py --config configs/colab_seed123.yaml
```

Обучите модели. Выводится только номер эпохи и процент; метрики каждой эпохи записываются в CSV:

```bash
!python -u -m nc_research.cli train --config configs/colab_seed123.yaml --experiment coarse --epochs 100 --progress
!python -u -m nc_research.cli train --config configs/colab_seed123.yaml --experiment fine --epochs 300 --progress
```

После обучения запустите кластеризацию и анализ геометрии:

```bash
!python -u -m nc_research.cli cluster --config configs/colab_seed123.yaml --checkpoint coarse/latest.pt
!python -u -m nc_research.cli analyze-geometry --config configs/colab_seed123.yaml --window-size 50
!python -u -m nc_research.cli neural-collapse --config configs/colab_seed123.yaml
```

`analyze-geometry` строит карты всех попарных расстояний по эпохам, графики исходных пар, динамику NC1/NC2 и сводку поздних окон. `neural-collapse` вычисляет NC1–NC4 по чекпоинтам fine и coarse. Кластерная PCA сохраняется командой `cluster`.

Финальные чекпоинты можно загрузить в модель функцией `load_checkpoint`:

```python
from nc_research.model import CIFARResNet18, load_checkpoint

model = CIFARResNet18(num_classes=10)
state = load_checkpoint(model, "artifacts/checkpoints/fine/latest.pt")
print("Эпоха checkpoint:", state["epoch"])
```

`--epochs` задаёт число эпох текущего запуска. Для продолжения checkpoint добавьте `--resume`; указанное число эпох будет добавлено к сохранённой эпохе.

## Локальная подготовка

Требуется Python 3.10–3.13. Установите PyTorch и зависимости, затем установите пакет проекта:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Проверка среды и короткий запуск:

```bash
python -m nc_research.cli env
python -m nc_research.cli prepare-data --config configs/default.yaml
python -m nc_research.cli smoke --config configs/default.yaml
```

Для быстрого прогона добавьте `--limit 256`. CIFAR-10 загружается штатными средствами torchvision.

## Структура

- `src/nc_research/` — данные, модель, обучение, метрики, кластеризация и анализ геометрии.
- `scripts/prepare_colab_data.py` — восстановление и кэширование CIFAR-10 в Google Drive.
- `configs/` — настройки экспериментов.
- `docs/` — построение иллюстраций и PDF-отчёта.
- `results/seed123/` — журналы, геометрические массивы, метрики и компактные графики.

Чекпоинты весят около 86 МБ каждый и хранятся на Google Drive, а не в Git. В репозитории оставлены исходный код и лёгкие результаты, необходимые для просмотра анализа.
