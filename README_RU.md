# Splitter Time-Consistent (`splitter-time-consistent`)

**[English README](README.md)** · **[Полная визуальная галерея](docs/visual_gallery.md)** · **[Архитектура (`D02`)](docs/architecture.md)** · **[Обучение (`D03`)](docs/training_and_objectives.md)** · **[Инференс и K22 (`D04`/`D05`)](docs/inference_and_k22.md)** · **[Результаты (`T053`–`T061-B`)](docs/evaluation_and_results.md)** · **[История развития](docs/historical_lineage.md)** · **[Воспроизводимость](docs/reproducibility_and_mlops.md)**

> **Исследовательский вопрос и ограниченный вклад:** Может ли бездекодерный временной латентный оператор (`Splitter V3c`, `6,29M` параметров) в замороженном латентном пространстве **Kandinsky 2.2** ($\mathbb{R}^{1280}$) генерировать согласованные многошаговые траектории за счёт явной параметризации локального приращения ($\Delta_t = h \cdot r_t$)? Статья 3 **не** заявляет новизну авторегрессии или обучения на изменениях (оба элемента уже присутствовали в Статье 2), а фиксирует **смену научного объекта** — явную параметризацию локальной скорости с сохраняющей якорь каузальной историей и многомасштабной диагностикой, с полной публикацией **положительных, смешанных, неоднозначных и отрицательных** результатов (`T053`–`T061-B`).

---

## 1. Обзор системы и эволюция метода (`D04` и `D01`)

![D04 Сравнение базового K22 T2I и конвейера OFL T2V](docs/diagrams/D04_standard_vs_modified_k22_pipeline.png)

![D01 Эволюция метода и геометрия](docs/diagrams/D01_historical_vs_v3_output.png)

- **Ключевое отличие:** `Splitter V3c` (`d_model=256`, **`6 288 129` параметров**: `5 958 912` активных в `mode="local"`, `329 217` неактивных необученных в `anchor_direction_head` и `hybrid_gate`; **без RoPE**) предсказывает неограниченную линейную локальную скорость $r_t$, явно масштабирует её на шаг нормализованного прогресса $h = p_{\mathrm{dst}} - p_{\mathrm{src}}$ ($\Delta_t = h \cdot r_t$, **не** физическое время) и выполняет отдельное обновление состояния $z_{t+1} = z_t + \alpha \cdot \Delta_t$.
- **Структурное тождество нулевого шага vs устойчивость:** $h = 0 \implies \Delta_t \equiv \mathbf{0}$ — математическое свойство для конечного $r_t$, **не** доказательство устойчивости на длинном горизонте или физической корректности.
- **Все 7 технических диаграмм (`300 DPI PNG`, редактируемые SVG в приватном архиве):** [`D01`](docs/diagrams/D01_historical_vs_v3_output.png) · [`D02`](docs/diagrams/D02_splitter_v3c_architecture.png) · [`D03`](docs/diagrams/D03_teacher_forced_training_and_gradients.png) · [`D04`](docs/diagrams/D04_standard_vs_modified_k22_pipeline.png) · [`D05`](docs/diagrams/D05_recursive_rollout_and_history_cap.png) · [`D06`](docs/diagrams/D06_empirical_interpretation_overview.png) · [`D07`](docs/diagrams/D07_s3p_dataset_construction.png) — см. [`docs/diagrams/DIAGRAM_REGISTRY.md`](docs/diagrams/DIAGRAM_REGISTRY.md).

---

## 2. Представительные визуальные результаты (живое превью + компактные листы — [Полная галерея 20 файлов](docs/visual_gallery.md))

Чтобы сразу показать нативное движение без загрузки всех 13 тяжёлых GIF на первом экране, ниже приведён **один выбранный нативный `3100 ms` GIF от публично доступного чекпоинта `scratch_42`** (пример ограниченного отрицательного результата по жёсткому 3D-движению), а затем **4 лёгких сравнительных листа**. Все **13 нативных GIF и 7 листов** (включая публичные ролики `scratch_42` и контроли `Static/Hold` для сфер; пины K22: `9fc51ad5732afc5d031724219d22e6c42179c5a8` / `9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3`) доступны в [`docs/visual_gallery.md`](docs/visual_gallery.md).

| Живое нативное превью (`scratch_42` PUBLIC, `N30 = 31` кадр, `10 fps`) | Научная интерпретация и прямые ссылки |
| :---: | --- |
| ![T061-B colored_cube scratch_42 native GIF](media/demos/t061_b_colored_cube_scratch_42_n30.gif) | **`T061-B` `colored_cube` (`scratch_42` Apache-2.0, `alpha=1.0`, `seed=8599`):** видимое изменение кадров (`3/3`), но **`0/3` жёсткого 3D-движения** — контур и грани неподвижны, жёлтая грань перекрашивается в красную.<br>- [Открыть полную галерею 20 файлов](docs/visual_gallery.md)<br>- [Скачать `scratch_42` на Hugging Face](https://huggingface.co/Mike030668/splitter-time-consistent)<br>- [Исходные `TRAIN320` MP4 на Hugging Face](https://huggingface.co/datasets/Mike030668/splitter3d-physics) |

| Режим и компактный лист сравнения (`PNG`) | Зафиксированный результат (рубрики не объединяются) |
| :---: | --- |
| ![T059-GAIN phoenix_monet](media/sheets/t059_phoenix_monet_alpha1_vs_alpha2_sheet.png) | **1. Компромисс усиления шага (`T059-GAIN` `phoenix_monet`, `Arm A`):** `alpha=2.0` занял `#1` (сильнее взмах крыльев, но поздний дрейф), а на `dog_grass` `#1` занял `alpha=1.0` — промпт-зависимый компромисс (`6/6` CPU-гейтов PASS). |
| ![T060-BF-F battement_frappe](media/sheets/t060_battement_frappe_alpha1_vs_alpha2_sheet.png) | **2. Артикулированное движение человека (`T060-BF-F` `battement_frappe`, `Arm A`):** рост активности при `alpha=2.0`, снижение согласованности, целевое движение не установлено, морфология спорна. |
| ![T061-B patterned_sphere](media/sheets/t061_b_patterned_sphere_comparison_sheet.png) | **3. Сфера с ориентирами (`T061-B` `patterned_sphere`, 4 ветки вкл. `Static/Hold` и публичную `scratch_42`):** `3/3` видимых изменений; **`2/3` неоднозначное кажущееся движение** (`ft_42`, `scratch_42`), **`1/3` нет жёсткого движения** (`frozen_a42`). |
| ![T061-B colored_cube](media/sheets/t061_b_colored_cube_comparison_sheet.png) | **4. Цветной куб (`T061-B` `colored_cube`, 4 ветки вкл. `Static/Hold` и публичную `scratch_42`):** **`3/3` видимых изменений, `0/3` жёсткого 3D-движения** — контур и грани неподвижны, жёлтая грань перекрашивается в красную. |

---

## 3. Быстрый старт и публичные релизы на Hugging Face

- **Публичная модель (`Apache-2.0`, ТОЛЬКО `scratch_42`):** [`https://huggingface.co/Mike030668/splitter-time-consistent`](https://huggingface.co/Mike030668/splitter-time-consistent) (обучена исключительно на синтетике `S3P TRAIN`; `frozen_a42` и `ft_42` **удерживаются внутренне** до очистки прав TGIF).
- **Публичный датасет 3D-примитивов (`CC BY 4.0` / генератор `MIT`):** [`https://huggingface.co/datasets/Mike030668/splitter3d-physics`](https://huggingface.co/datasets/Mike030668/splitter3d-physics) (`320` исходных `TRAIN` MP4, `64` контрастные группы, `0` эмбеддингов, `0` закрытых сплитов `dev`/`test` — см. [`D07`](docs/diagrams/D07_s3p_dataset_construction.png)).

```bash
pip install -e .
pip install -e ".[hf]"
splitter-tc check-env && splitter-tc rollout --config configs/v3c_rollout_smoke.json
```

---

## 4. Эмпирическая интерпретация (`D06`) и ключевые ограничения

![D06 Сводка эмпирической интерпретации](docs/diagrams/D06_empirical_interpretation_overview.png)

1. **Барьер представлений (Representation Firewall):** разности CLIP Vision $E_{t+1} - E_t$, сдвинутые на якорь K22 Prior $z_0$ ($\|z_0 - E_0\|_2 \approx 38.46$ на `S3P`), являются прокси, а не истинной траекторией unCLIP; при обучении `0` вызовов декодера (`D03`).
2. **Ограниченные отрицательные результаты (`T060-B1` и `T061-B`):** на `Probe40` (`SL1 beta=1.0`) `0/6` обученных моделей не превзошли статический `Hold` (`0.035077`). В `T061-B` видимое изменение кадров (`3/3`) не доказывает жёсткого 3D-движения (`0/3` на кубе).
3. **Закрытые сплиты:** `DEV8`, `TEST8`, `RESERVE23`, `HELDOUT50` и `EXCLUDED13` строго исключены.

---

## 5. Проверка и лицензии

```bash
python -m compileall -q src tests frozen_sources
python -m unittest discover -s tests -v
```

- **Код, конфиги, документация и диаграммы:** [`LICENSE`](LICENSE) (**MIT**) | **Демонстрационные медиа (`media/`):** [`media/LICENSE_CC_BY_4_0.md`](media/LICENSE_CC_BY_4_0.md) (**CC BY 4.0**)
