# Карта проекта Ultimate RVC

Этот документ помогает быстро понять, где в репозитории находятся точки запуска, интерфейс, основная логика генерации, управление моделями и тестовая инфраструктура.

## Быстрый маршрут

- `pyproject.toml` - зависимости, Python-версии, entrypoint-команды, настройки `uv`, `pytest`, `ruff`, `black` и `pyright`.
- `urvc` - bash-лаунчер для Linux: установка, запуск веб-интерфейса, dev-режим, CLI, обновление и удаление локального окружения.
- `src/ultimate_rvc/web/main.py` - сборка Gradio-приложения, вкладки интерфейса, инициализация выпадающих списков и запуск сервера.
- `src/ultimate_rvc/cli/main.py` - корневой Typer CLI, который подключает команды `generate` и `train`.
- `src/ultimate_rvc/core/main.py` - первичная инициализация: prerequisites RVC, sample-модели, sox/audio-separator и флаг завершенной установки.

## Точки входа

### Локальный лаунчер

`./urvc install` устанавливает системные зависимости, CUDA 12.8 для поддерживаемого Ubuntu, `uv`, Python-окружение и запускает первичную инициализацию через `src/ultimate_rvc/core/main.py`.

`./urvc run` запускает веб-интерфейс через `src/ultimate_rvc/web/main.py`.

`./urvc dev` запускает Gradio dev-режим с горячей перезагрузкой.

`./urvc cli ...` запускает CLI через `src/ultimate_rvc/cli/main.py`.

### Python package entrypoints

В `pyproject.toml` объявлены две команды:

- `urvc = "ultimate_rvc.cli.main:app"` - CLI для генерации и обучения.
- `urvc-web = "ultimate_rvc.web.main:app_wrapper"` - запуск Gradio-приложения через Typer wrapper.

## Подсистемы

### Web UI

`src/ultimate_rvc/web/main.py` создает `gr.Blocks`, подключает тему, строит вкладки и на загрузке обновляет выпадающие списки моделей, аудио, датасетов и конфигов.

Основные вкладки лежат в `src/ultimate_rvc/web/tabs/`:

- `generate/song_cover/` - генерация каверов в один клик и по шагам.
- `generate/speech/` - TTS через Edge TTS и последующая RVC-конверсия.
- `manage/models.py` - UI для скачивания, загрузки и удаления моделей.
- `manage/audio.py` - UI для просмотра и удаления сохраненного аудио.
- `manage/settings.py` - UI для сохранения, загрузки и удаления конфигураций интерфейса.

Если нужно менять текст, кнопки, поля, вкладки или привязки событий Gradio, обычно начинать стоит с `web/tabs/...` и конфигов в `web/config/...`.

### CLI

`src/ultimate_rvc/cli/main.py` подключает две группы команд:

- `src/ultimate_rvc/cli/generate/` - генерация аудио, каверов, речи и отдельная RVC-конверсия.
- `src/ultimate_rvc/cli/train/` - подготовка датасетов, preprocessing, извлечение features, информация о GPU и обучение.

CLI-команды в основном являются тонкой оболочкой над `core`: они валидируют аргументы через Typer, запускают core-функции и красиво печатают результат через Rich.

### Core generation

`src/ultimate_rvc/core/generate/common.py` содержит общие строительные блоки генерации:

- `wavify` - приводит аудио к WAV при необходимости.
- `convert` - центральная RVC-конверсия через `ultimate_rvc.rvc.infer.infer.VoiceConverter`.
- `mix_audio` - смешивание дорожек и сохранение результата.
- `get_unique_base_path` - кеширование промежуточных результатов через hash аргументов и `.json` metadata рядом с аудио.

`src/ultimate_rvc/core/generate/song_cover.py` описывает pipeline кавера:

1. получить аудио из YouTube, файла или уже сохраненной song directory;
2. отделить вокал и инструментал;
3. отделить main/backing vocals;
4. убрать reverb;
5. сконвертировать вокал через RVC;
6. применить эффекты;
7. сдвинуть pitch инструментала и backing vocals;
8. смешать итоговый кавер.

`src/ultimate_rvc/core/generate/speech.py` описывает pipeline озвучки:

1. получить список Edge TTS voices;
2. преобразовать текст или `.txt` в speech audio;
3. сконвертировать speech через RVC;
4. смешать и сохранить итоговый файл.

### Core management

`src/ultimate_rvc/core/manage/models.py` отвечает за модели:

- списки voice/custom embedder/custom pretrained/training моделей;
- таблицу публичных моделей из `public_models.json`;
- скачивание voice models по URL;
- загрузку `.zip`, `.pth`, `.index`, custom embedder и pretrained моделей;
- удаление отдельных моделей или целых категорий.

`src/ultimate_rvc/core/manage/audio.py` отвечает за сохраненное аудио:

- output audio;
- speech audio;
- intermediate song directories;
- training datasets;
- удаление выбранных файлов/папок и очистку категорий.

`src/ultimate_rvc/core/manage/config.py` отвечает за сохранение и загрузку конфигураций UI.

### RVC internals

`src/ultimate_rvc/rvc/` - низкоуровневая RVC-часть: inference, training, feature extraction, prerequisites и внутренние модели. В обычной работе ее лучше трогать только когда изменение прямо касается алгоритма RVC, совместимости весов или training/inference behavior.

## Директории данных и переменные окружения

`src/ultimate_rvc/common.py` задает основные пути. По умолчанию они считаются от текущей рабочей директории:

- `URVC_MODELS_DIR` или `./models` - модели.
- `URVC_AUDIO_DIR` или `./audio` - аудио.
- `URVC_TEMP_DIR` или `./temp` - временные файлы.
- `URVC_CONFIG_DIR` или `./config` - сохраненные UI-конфиги.
- `URVC_VOICE_MODELS_DIR` или `models/rvc/voice_models` - voice models.
- `GRADIO_NODE_PATH`/`NODE_PATH` - Node.js для Gradio/YouTube загрузки.

README также упоминает `YT_COOKIEFILE`, `URVC_ACCELERATOR` и `URVC_CONFIG` как важные runtime-настройки.

## Куда идти при типовых задачах

- Изменить UI-текст, кнопку, поле или вкладку: `src/ultimate_rvc/web/tabs/...`.
- Изменить значения/состояния UI-компонентов: `src/ultimate_rvc/web/config/...` и `src/ultimate_rvc/web/main.py`.
- Изменить генерацию каверов: `src/ultimate_rvc/core/generate/song_cover.py`.
- Изменить TTS/RVC-озвучку: `src/ultimate_rvc/core/generate/speech.py`.
- Изменить общую RVC-конверсию, WAV-конвертацию или микширование: `src/ultimate_rvc/core/generate/common.py`.
- Изменить скачивание/загрузку/удаление моделей: `src/ultimate_rvc/core/manage/models.py`.
- Изменить управление аудио и датасетами: `src/ultimate_rvc/core/manage/audio.py`.
- Изменить команды терминала: `src/ultimate_rvc/cli/generate/...` или `src/ultimate_rvc/cli/train/main.py`.
- Изменить зависимости, entrypoints, test/lint config: `pyproject.toml`.

## Проверка изменений

Для документации достаточно проверить, что ссылки на реальные файлы и команды соответствуют репозиторию.

Для будущих code changes:

- UI: `./urvc dev`, затем проверить нужную вкладку в браузере.
- CLI: `./urvc cli --help` и help/запуск конкретной команды.
- Core generation: точечные тесты вокруг затронутого pipeline, затем `pytest`, если изменение влияет на shared-логику.
- Dependencies/runtime: отдельно проверить `uv`, CUDA/ROCm extras и локальное окружение, потому что аудио/ML-зависимости тяжелые и платформозависимые.
