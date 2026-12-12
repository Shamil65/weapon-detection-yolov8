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

**Детальный** режим проверяет фото целиком и по девяти перекрывающимся фрагментам. Так небольшие объекты занимают больше пикселей на входе модели. Рамки переводятся в координаты исходного кадра, а повторные детекции объединяются. **Быстрый** режим делает один проход по всему фото. Анализ выполняется в Web Worker, чтобы страница оставалась отзывчивой.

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

## Курсовая работа и демонстрационная модель

Курсовая «Распознавание объектов на изображении» содержит постановку задачи, описание архитектуры, эксперимент и листинг. Зиганшин Ш. Э., УГНТУ, 2026. В публикуемой копии удалены локальные пути в свойствах рисунков и служебные метаданные Word. [Курсовая работа](docs/Kursovaya_gotovaya_Ziganshin.docx)

| Метрика из курсовой | Значение |
|---|---:|
| Precision | 0,944 |
| Recall | 0,884 |
| mAP@0.5 | 0,946 |
| mAP@0.5:0.95 | 0,602 |

Демо использует отдельный открытый чекпойнт **Subh775/Firearm_Detection_Yolov8n** с классом `Gun`, экспортированный в ONNX с помощью `export_model.py`. Значения в таблице относятся к эксперименту из курсовой. [Карточка модели](https://huggingface.co/Subh775/Firearm_Detection_Yolov8n) · [Исходный чекпойнт](https://huggingface.co/Subh775/Firearm_Detection_Yolov8n/blob/22d4dc22cfa70f5a967b9c44f27a3fa795110bc2/weights/best.pt)

## Структура проекта

| Путь | Назначение |
|---|---|
| `docs/` | Сайт, курсовая и ресурсы для GitHub Pages |
| `docs/model/` | Веса ONNX и параметры демонстрационной модели |
| `docs/detector-worker.js` | Подготовка кадра, запуск модели и обработка фрагментов в браузере |
| `serve.py` | Локальный запуск сайта |
| `train.py` | Обучение YOLOv8n и сохранение лучшей модели |
| `export_model.py` | Экспорт весов и метаданных для браузера |

Код распространяется по [AGPL-3.0](LICENSE). Браузерный модуль ONNX Runtime Web 1.20.1 поставляется со своей [лицензией MIT](docs/vendor/LICENSE) и [уведомлениями о зависимостях](docs/vendor/ThirdPartyNotices.txt). Демонстрационный кадр предоставлен U.S. Customs and Border Protection и находится в общественном достоянии в США. [Фотография на Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Border_Patrol_agents_seize_handguns,_rifle,_more_than_200_rounds_of_ammo_(33157615801).jpg)
