# Геометрия скрытых представлений и нейронный коллапс

Воспроизводимый проект для изучения геометрии представлений ResNet-18 на CIFAR-10. Долгие запуски намеренно не входят в подготовительный этап.

## Запуск в Google Colab

Для запуска или продолжения обучения в Google Colab откройте [ноутбук проекта](https://colab.research.google.com/github/Aleksandr-Tokmashov/-The-Geometry-of-Latent-Representations-and-Neural-Collapse/blob/main/colab_resume_gpu.ipynb). В нём есть шаги настройки GPU, загрузки проекта и запуска экспериментов.

## Среда

Нужен Python 3.10–3.13. PyTorch выбирайте для своей ОС и CUDA по официальному селектору установки PyTorch; для CPU подходит обычная команда `pip install torch torchvision`. Остальные зависимости перечислены в `requirements.txt`. Установка пакетов и первая загрузка CIFAR-10 требуют доступа к интернету.

```bash
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install torch torchvision
python -m pip install -r requirements.txt
python -m pip install -e .
```

Проверка Python, версий библиотек и CUDA:

```bash
python -m nc_research.cli env
```

## Подготовительный пробный запуск

Скачать CIFAR-10 средствами `torchvision.datasets.CIFAR10` в `data/cifar10/` и сохранить лист изображений:

```bash
python -m nc_research.cli prepare-data --config configs/default.yaml
```

Проверить forward, извлечение признаков, один малый оптимизационный шаг и геометрические метрики (без обучения модели):

```bash
python -m nc_research.cli smoke --config configs/default.yaml
```

Проверка модели и метрик без загрузки данных (случайные тензоры, не экспериментальный результат):

```bash
python -m nc_research.cli smoke --config configs/default.yaml --synthetic
```

После подготовки полный обучающий запуск явно задаётся числом эпох, например:

```bash
python -m nc_research.cli train --config configs/default.yaml --experiment fine --epochs 2
python -m nc_research.cli train --config configs/default.yaml --experiment coarse --epochs 2
python -m nc_research.cli cluster --config configs/default.yaml
python -m nc_research.cli plot artifacts/history/fine.csv artifacts/history/coarse.csv
python -m nc_research.cli compare artifacts/history/fine.csv artifacts/history/coarse.csv
```

Для продолжения последнего checkpoint используйте `train ... --resume --epochs N`; `N` означает число дополнительных эпох. Для короткого прогона с подмножеством данных добавьте `--limit 256`. Полный эксперимент не запускается автоматически при установке.

Кластерный pipeline можно проверить на небольшом срезе и checkpoint короткого coarse-прогона:

```bash
python -m nc_research.cli cluster --checkpoint coarse_limit256/latest.pt --limit 256
```

Четвёртый эксперимент продолжает fine-модель с теми же парами, seed и optimizer, но с длительным режимом:

```bash
python -m nc_research.cli train --config configs/long_training.yaml --experiment fine --resume
```

Он добавит 300 эпох к существующему fine checkpoint (если базовые 100 эпох завершены) и продолжит записывать loss, accuracy, внутриклассовый разброс и расстояния центров. Сравните их на одной диаграмме командой `plot`, чтобы увидеть геометрические изменения и после плато точности.

## Методика и проектные решения

- ResNet-18 использует CIFAR-совместимый stem: свёртка 3×3 со stride 1 и без начального max-pooling.
- Исследуемое представление — выход `avgpool`, тензор размерности 512 до классификатора `fc`. Это penultimate representation; его фиксированное определение устраняет расхождение формулировок «последний»/«предпоследний скрытый слой». Классификационная голова в embedding не входит.
- В режиме `fine` целью служит исходная метка из 10 классов. В `coarse` две метки объединяются в одну из пяти явно заданных групп `class_pairs`; датасет при этом всегда возвращает и исходную метку отдельно.
- Обучающие признаки получают случайное отражение и crop; оценка и извлечение признаков детерминированы. CIFAR-10 train/test не смешиваются. Нормализация использует стандартные статистики CIFAR-10.
- Для класса `c` центр `mu_c = mean_i z_i`. Внутриклассовый разброс `W_c = mean_i ||z_i - mu_c||_2^2` — средний квадрат евклидова расстояния, а не стандартное отклонение. Матрица центров `D_ij = ||mu_i-mu_j||_2`. Относительное расстояние для пары `i,j`: `D_ij / sqrt(W_i W_j)`; нулевой знаменатель даёт `NaN`. Значения зависят от масштаба представлений, поэтому дополнительно хранятся сами центры, `W_c` и `D`.
- В кластерном эксперименте K-means с `K=2` обучается отдельно внутри каждой из пяти групп на train embeddings. Исходные метки используются только после получения кластеров для Hungarian matching accuracy, ARI и NMI; тестовые метки не участвуют ни в подборе, ни в фиксации кластеров. Тестовые embeddings назначаются ближайшему центру train-кластеров. PCA обучается на обучающих представлениях, затем преобразует и тестовые; сохраняется explained variance ratio.
- Эти показатели характеризуют отдельные признаки коллапса и сами по себе не доказывают полный Neural Collapse. Для полного вывода нужны отдельные проверки свойств NC1–NC4 и аккуратное описание этапа обучения.

## Как устроен PyTorch в проекте

- `Dataset` реализует доступ к одному примеру. `CIFAR10WithOriginalLabels.__getitem__` возвращает `(image, target, original)`: нормализованный `Tensor` изображения, метку текущей задачи и исходную метку CIFAR-10. Для coarse-задачи первые две метки различаются, но третья всегда остаётся нетронутой.
- `DataLoader` собирает отдельные примеры в батчи, перемешивает только train-поток и при необходимости использует worker-процессы. `pin_memory` ускоряет передачу батча на CUDA, а фиксированный seed задаёт генератор перемешивания.
- `CIFARResNet18` — `nn.Module`. Его `forward(images)` возвращает logits — оценки десяти или пяти классов. `forward_features(images)` вручную проходит convolutional backbone и возвращает 512-мерный вектор после `avgpool`, до слоя `fc`; так архитектура скрытого слоя явно определена и её выход можно анализировать независимо от классификатора.
- При обучении `model.train()` включает обучающее поведение BatchNorm; PyTorch autograd записывает операции тензоров в вычислительный граф. `CrossEntropyLoss` сравнивает logits с целевыми индексами классов, `loss.backward()` вычисляет градиенты, а `optimizer.step()` меняет параметры. Перед каждым батчем `zero_grad(set_to_none=True)` очищает прошлые градиенты.
- При оценке вызывается `model.eval()`, что фиксирует поведение BatchNorm, и `torch.inference_mode()`, который не строит autograd-граф. Для замороженного анализа `freeze_model` дополнительно выключает `requires_grad` у параметров.
- `collect_embeddings` переносит батчи на выбранное устройство, получает `forward_features` и возвращает NumPy-массив признаков вместе с обеими метками. Он используется для геометрии и кластеризации; test-метки применяются только после того, как кластеры и назначение test-точек уже зафиксированы.
- Checkpoint хранит `state_dict` модели и optimizer, эпоху, параметры запуска и состояния генераторов случайных чисел. Это позволяет продолжить обучение и сохраняет контекст, нужный для анализа.

## Результаты и продолжение

Данные, конфигурации, веса, история, признаки, метрики, графики и отчёты разделены по каталогам `data/`, `configs/`, `artifacts/checkpoints/`, `artifacts/history/`, `artifacts/embeddings/`, `artifacts/metrics/`, `artifacts/plots/`, `artifacts/results/`. Метрики точности и геометрии сериализуются по эпохам; графики и сравнительная таблица строятся из сохранённых CSV без повторного обучения. Чекпоинт содержит модель, optimizer, эпоху, конфигурацию и RNG-состояния для продолжения запуска.

Конфигурация `configs/default.yaml` задаёт классовые пары, seed, batch size, эпохи и параметры DataLoader. По умолчанию используются пары: airplane–automobile, bird–cat, deer–dog, frog–horse, ship–truck. Состав пар — исследовательский выбор; его следует обосновать в курсовой и не менять между повторами.

## Структура

```text
configs/                 YAML-конфигурации
data/cifar10/            автоматически скачиваемый torchvision CIFAR-10
artifacts/{checkpoints,history,embeddings,metrics,plots,results}/
src/nc_research/         данные, модель, обучение, метрики, CLI
```
