<h1 align="center">Контур · Детекция оружия на изображениях</h1>

<p align="center">Учебный проект по компьютерной графике с YOLOv8n. Фотографии обрабатываются прямо в браузере.</p>

<p align="center">
  <a href="https://shamil65.github.io/weapon-detection-yolov8/"><strong>Открыть демо</strong></a> ·
  <a href="#быстрый-запуск">Быстрый запуск</a> ·
  <a href="#обучение-yolov8n">Обучение</a> ·
  <a href="docs/Kursovaya_gotovaya_Ziganshin.docx">Курсовая работа</a>
</p>

## Быстрый запуск

Понадобятся Python 3 и современный браузер. Модель ONNX и браузерные библиотеки входят в репозиторий.

```bash
git clone https://github.com/Shamil65/weapon-detection-yolov8.git
cd weapon-detection-yolov8
python serve.py
```

Откройте [http://localhost:8000](http://localhost:8000), выберите JPG, PNG или WebP до 15 МБ и нажмите **Запустить детекцию**. Порог уверенности можно менять после запуска. При занятом порте используйте `python serve.py --port 8001`.

Главная страница автоматически запускает проверку демонстрационного кадра. **Детальный** режим проверяет фото целиком и по девяти перекрывающимся фрагментам. Так небольшие объекты занимают больше пикселей на входе модели. Рамки переводятся в координаты исходного кадра, а повторные детекции объединяются. **Быстрый** режим делает один проход по всему фото. Анализ выполняется в Web Worker, чтобы страница оставалась отзывчивой.

Номера на рамке и в списке результатов совпадают. Порог уверенности действует на уже рассчитанные результаты.

## Обучение YOLOv8n

1. Подготовьте размеченный датасет в формате YOLOv8 Detect с файлом `data.yaml` и выборками `train` и `val`. В курсовой использовался Roboflow `muha/gun-soqmi`, версия 2. При наличии доступа выгрузите эту версию в формате YOLOv8 и распакуйте в `datasets/gun-soqmi/`. Скрипт также поддерживает собственный набор в том же формате. [Инструкция Roboflow по экспорту](https://docs.roboflow.com/datasets/versions/dataset-versions/exporting-data)
2. Создайте окружение на Python 3.12. Команды для Windows PowerShell:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
   .\.venv\Scripts\python.exe train.py --data datasets/gun-soqmi/data.yaml
   ```

   На macOS и Linux используйте `python3.12 -m venv .venv` и замените путь к интерпретатору на `.venv/bin/python`.
3. Первый запуск создаёт каталог `runs/coursework/`. В нём сохраняются метрики в `results.csv`, веса `weights/best.pt` и экспортированные файлы `weights/best.onnx` и `weights/best.json`. Для следующих запусков скрипт печатает фактический путь к модели.

   ```bash
   python serve.py --model runs/coursework/weights/best.onnx
   ```

По умолчанию используются `yolov8n.pt`, 50 эпох, размер изображения 640 и батч 16. Для короткой проверки на CPU добавьте к команде обучения `--epochs 1 --batch 2 --imgsz 320 --device cpu`. Если уже есть свой `best.pt` от YOLOv8 Detect, экспортируйте его с помощью `python export_model.py путь/к/best.pt` в окружении для обучения и передайте полученный ONNX в `serve.py`.

### Объединённая выборка Roboflow

| Экспорт | Изображения | Формат |
|---|---:|---|
| [Pistols v1](https://universe.roboflow.com/gesture-detection-z6p56/pistols-p6x3w/dataset/1) | 8 968 | [YOLO, зеркало HandGuns](https://huggingface.co/datasets/PranomVignesh/HandGuns/tree/97b8b7f99cbe2a9d8f40c9922c9470f6ca6af778) |
| [Gun Object Detection v1](https://universe.roboflow.com/ashish-cuamw/test-y7rj3/dataset/1) | 4 666 | [COCO, зеркало fcakyon](https://huggingface.co/datasets/fcakyon/gun-object-detection/tree/0c8e46cbfe8edf71e592f495face94ba22155b46/data) |

Оба экспорта указывают лицензию CC BY 4.0. Скрипт переводит разметку в YOLO, объединяет классы огнестрельного оружия и удаляет точные и близкие повторы. Тестовые и валидационные файлы получают приоритет при дедупликации. Выборка содержит 4 026 обучающих, 140 валидационных и 140 тестовых фото. Числа учитывают удаление повторов и ограничение контрольных выборок. Датасеты и журналы обучения хранятся локально.

Сохраните распакованный YOLO-экспорт в `datasets/handguns/`, а архивы `train.zip` и `valid.zip` из зеркала COCO в `datasets/gun-coco/`. Запускайте команды в окружении для обучения.

```bash
python prepare_dataset.py datasets/handguns datasets/gun-coco datasets/roboflow-sample --train-per-source 650 --eval-per-source 70 --exclude docs/example.jpg
python prepare_dataset.py datasets/handguns datasets/gun-coco datasets/roboflow-full --eval-per-source 70 --exclude docs/example.jpg
python train.py --data datasets/roboflow-sample/data.yaml --initial models/demo.pt --epochs 3 --imgsz 320 --batch 12 --freeze 10 --export-imgsz 640 --device cpu --project runs/roboflow-v2
python train.py --data datasets/roboflow-full/data.yaml --initial runs/roboflow-v2/coursework/weights/best.pt --epochs 1 --imgsz 352 --batch 16 --freeze 10 --export-imgsz 640 --device cpu --project runs/roboflow-full
```

Для первого шага обучения сохраните опубликованный чекпойнт Subh775 как `models/demo.pt`. [Исходный чекпойнт](https://huggingface.co/Subh775/Firearm_Detection_Yolov8n/blob/22d4dc22cfa70f5a967b9c44f27a3fa795110bc2/weights/best.pt)

### Проверка модели

Все три чекпойнта проверены на одних и тех же 140 тестовых фото при размере входа 640 и одном проходе по кадру.

| Чекпойнт | mAP@0,5 | mAP@0,5:0,95 | Recall при пороге 20% |
|---|---:|---:|---:|
| Исходный YOLOv8n Subh775 | 0,251 | 0,147 | 34,1% |
| Дообучение на 1 300 фото | 0,312 | 0,175 | 38,5% |
| Дополнительная эпоха на 4 026 фото | **0,349** | **0,190** | **39,6%** |

На главной работает третий чекпойнт в формате ONNX. Детальный режим при пороге 20% выделил все четыре объекта на демонстрационном фото. На проверочных кадрах с плотно перекрывающимися объектами оставались пропуски и ложные рамки.

## Курсовая работа и демонстрационная модель

Курсовая «Распознавание объектов на изображении» содержит постановку задачи, описание архитектуры, эксперимент и листинг. Зиганшин Ш. Э., УГНТУ, 2026. В публикуемой копии удалены локальные пути в свойствах рисунков и служебные метаданные Word. [Курсовая работа](docs/Kursovaya_gotovaya_Ziganshin.docx)

| Метрика из курсовой | Значение |
|---|---:|
| Precision | 0,944 |
| Recall | 0,884 |
| mAP@0.5 | 0,946 |
| mAP@0.5:0.95 | 0,602 |

Значения в таблице относятся к эксперименту из курсовой. Браузерная модель с классом `Gun` обучена отдельно, начиная с открытого чекпойнта Subh775. [Карточка исходной модели](https://huggingface.co/Subh775/Firearm_Detection_Yolov8n)

## Структура проекта

| Путь | Назначение |
|---|---|
| `docs/` | Сайт, курсовая и ресурсы для GitHub Pages |
| `docs/model/` | Веса ONNX и параметры демонстрационной модели |
| `docs/detector-worker.js` | Подготовка кадра, запуск модели и обработка фрагментов в браузере |
| `serve.py` | Локальный запуск сайта |
| `train.py` | Обучение YOLOv8n и сохранение лучшей модели |
| `prepare_dataset.py` | Объединение экспортов Roboflow и дедупликация |
| `export_model.py` | Экспорт весов и метаданных для браузера |

Код распространяется по [AGPL-3.0](LICENSE). Браузерный модуль ONNX Runtime Web 1.20.1 поставляется со своей [лицензией MIT](docs/vendor/LICENSE) и [уведомлениями о зависимостях](docs/vendor/ThirdPartyNotices.txt). Демонстрационный кадр предоставлен U.S. Customs and Border Protection и находится в общественном достоянии в США. [Фотография на Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Border_Patrol_agents_seize_handguns,_rifle,_more_than_200_rounds_of_ammo_(33157615801).jpg)
