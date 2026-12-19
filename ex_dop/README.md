# Сегментация лейкоцитов методом kNN

Откройте [WBC_kNN.ipynb](WBC_kNN.ipynb) в Jupyter или VS Code. В ноутбуке сохранены расчёты и иллюстрации. Для повторного запуска в каталоге задания выполните команды ниже (проверено на Python 3.14).

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Выберите ядро `.venv/bin/python` и выполните все ячейки. При отсутствии `wbc.zip` ноутбук загрузит [WBC Image Dataset](https://github.com/zxaoyou/segmentation_WBC) с GitHub (около 23 МБ). Используется Dataset 1, предоставленный Jiangxi Tecom Science Corporation, China.

- [Карты текстурных признаков](results/textures.png)
- [Сравнение с экспертной разметкой](results/examples.png)
- [Метрики по каждому тестовому снимку](results/metrics.csv)
- [Предсказанные маски](results/masks) с исходной нумерацией. Белые пиксели соответствуют лейкоциту.
