# Результаты seed 123

- `history/` — CSV с метриками обучения fine (300 эпох) и coarse (100 эпох).
- `metrics/` — геометрия представлений по эпохам, NC1–NC4 на конечных чекпоинтах и сравнение поздних интервалов.
- `clustering/` — метрики K-means для восстановления исходных меток.
- `figures/` — графики обучения, попарных расстояний, PCA, кластеризации и NC1–NC2.

Полный цикл повторяется командами из корневого README: `train`, `cluster`, `analyze-geometry`, `neural-collapse`.

Модельные checkpoint-файлы и полные frozen embeddings размещены отдельно в [Google Drive](https://drive.google.com/drive/folders/16kODQm5vCWld9l-2F84vARDZnEVnJWbg?usp=drive_link).
