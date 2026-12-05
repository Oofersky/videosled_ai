# Видеослед

Локальный сервис подготовки видеоматериалов по официальным запросам к АПК «Безопасный город»: от PDF-обращения до пакета файлов и черновика ответа.

**Миссия:** быстрее закрывать запросы на видеозаписи — проверка обращения, поиск в архиве, материалы и проект ответа — и возвращать время оператора к мониторингу.

Логотип: [`fixtures/brand/logo-videosled.png`](fixtures/brand/logo-videosled.png).

## Возможности

- Загрузка и разбор PDF (текст / OCR), статусы и уточнение недостающих полей
- Подбор камер по адресу и зоне обзора (карта Leaflet, реестр WGS 84)
- Поиск в индексе видеоархива по дате и интервалу
- Просмотр эпизодов: кадр ситуации, архив, метки ИИ на шкале
- Подтверждение оператором → локальный ZIP (видео / кадр / описание) и редактируемый DOCX
- Главная с очередью обращений, обучение-шпаргалка, светлая / тёмная тема

Сервис не отправляет письма, не подписывает документы и не подключается к чужим камерам вне реестра.

## Стек

| Слой | Технологии |
|------|------------|
| Backend | Python, FastAPI, Uvicorn |
| Frontend | HTML / CSS / JS, Leaflet |
| Данные | SQLite (обращения), PostgreSQL + SQLAlchemy (отчёты) |
| PDF / OCR | PyMuPDF, pypdf, Tesseract (опционально) |
| Видео / CV | OpenCV, Ultralytics YOLO, PyTorch, FFmpeg |
| LLM | GigaChat (опционально) |
| Документы | python-docx |
| Запуск | Docker Compose / локальный venv |

## Экраны

| Раздел | Назначение |
|--------|------------|
| **Главная** | Обращения, требующие действия; сводка; обучение сервису |
| **Запросы** | PDF, карточка, поля, уточнение, камеры |
| **Карта** | Реестр, FOV, поиск адреса, ручное добавление камеры |
| **Видео** | Список записей, плеер, подтверждение, ZIP |
| **Очередь** | Статусы, источники архива, история |

Статусы: Загружен → Анализируется → Требует уточнения / Камеры найдены → Готов к проверке → Завершён.

## Быстрый старт

### Docker (рекомендуется)

```powershell
docker compose up -d --build
```

Откройте http://127.0.0.1:8202/

PostgreSQL: порт `5433`, БД `reports` (см. `docker-compose.yml`).

### Локально

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\build_demo_archive.py
uvicorn app:app --reload --port 8202
```

OCR сканов: установите [Tesseract](https://github.com/tesseract-ocr/tesseract) с языком `rus`. Без него текстовые PDF работают; сканы потребуют ручного ввода полей.

### Переменные окружения

Скопируйте / создайте `.env` при необходимости:

| Переменная | Назначение |
|------------|------------|
| `DATABASE_URL` | PostgreSQL для отчётов |
| `GIGACHAT_CREDENTIALS` | Опциональный разбор через GigaChat |
| `GIGACHAT_SCOPE`, `GIGACHAT_MODEL` | Параметры API (см. compose) |

## Сквозной сценарий

1. **Главная** / **Запросы** → загрузить PDF из `fixtures/requests/`  
   - `sample_mvd_lenina.pdf` — ДТП, Ленинский  
   - `test_zapros_chern_fire.pdf` — возгорание  
   - `test_zapros_pravaya_nab_no_cam.pdf` — участок без камер (отказ)  
2. Дождаться статуса «Камеры найдены» или «Требует уточнения»; при необходимости поправить поля.
3. Выбрать камеру на **Карте** или в карточке.
4. **Видео** → проверить кадр и метки → «Подтвердить результат и собрать ZIP».
5. Скачать пакет; при наличии — DOCX-черновик ответа.
6. **Видеоархив** → «Загрузить ролик» — ИИ сама определяет события на mp4 (без PDF).

Пример координат сценария: адрес «Ленинский, 30», дата `2026-12-04`, время `14:20–14:40` → камера `KGD-LEN-30`.

## Видеоархив

- Источники: `data/archive_sources.json`, API `/api/archive/sources`, `/api/archive/reindex`
- Индекс: `data/archive_index.json` (метаданные по имени/ffprobe, не mtime)
- Встроенное дерево: `fixtures/demo_archive/{camera_id}/{YYYY-MM-DD}/{HH-MM-SS}.mp4`
- Сборка: `python scripts/build_demo_archive.py`
- Клипы: `clip_extract.py` → `data/uploads/clips/`
- Подключение HDD: **Очередь** → режим подключённого архива, структура как выше

Обращения: `data/uploads/videoassistant.db` (SQLite).

## Реестр камер

Файл `data/cameras.json`. На **Карте** — ручное добавление (ID, адрес, широта/долгота WGS 84, азимут, FOV, дальность, владелец). API: `POST /api/cameras`. Запись в реестре не означает автоматически доступ к архиву.

## Модели

Веса и источники: [`models/SOURCES.md`](models/SOURCES.md).

| Задача | Модель | Лицензия |
|--------|--------|----------|
| ДТП | [traffic-accident-detection-yolo11x](https://huggingface.co/Enos-123/traffic-accident-detection-yolo11x) | MIT |
| Огонь / дым | [accident-evaluator-yolov8x](https://huggingface.co/Enos-123/accident-evaluator-yolov8x) | MIT |
| Трещины / ямы | [pothole-detection-yolov8](https://huggingface.co/vinothvikas1987/pothole-detection-yolov8) | Apache-2.0 |

Также используются веса для драк (`fight.pt`) при наличии в `models/`.

## Тесты

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

Точечно:

```powershell
python tests\test_archive_pipeline.py -v
python tests\test_geo_search.py -v
python -m unittest discover -s tests -p "test_detect_video.py" -v
python -m unittest discover -s tests -p "test_export_package.py" -v
```

## Структура (кратко)

```
app.py                 # FastAPI
static/                # UI (app.css, app.js, experience.css)
index.html             # Оболочка приложения
archive*.py            # Архив и индекс
detect_video.py        # YOLO / таймлайны
export_package.py      # ZIP
export_response.py     # DOCX
data/                  # cameras, archive, SQLite uploads
fixtures/              # бренд, PDF, видео, demo_archive
models/                # веса YOLO
docs/                  # гайды оператора / обучения
tests/
```

Доп. инструкции: [`docs/GUIDE_VIDEOASSISTANT.md`](docs/GUIDE_VIDEOASSISTANT.md).

## Ограничения

- Фикстуры камер и роликов — для разработки и демонстрации прототипа.
- Панорамы и внешние ИС — вне текущего MVP.
- Выдача материалов и официальная подпись выполняются по регламенту учреждения вне сервиса.
