# Splitter Time-Consistent (`splitter-time-consistent` v3.0.0)

**[English Version / Основной README](README.md)** · **[Архитектура](docs/architecture.md)** · **[Математика и брандмауэр](docs/math_and_firewall.md)** · **[Обучение](docs/training_and_objectives.md)** · **[Инференс и K22](docs/inference_and_k22.md)** · **[Результаты (`T053`–`T061-B`)](docs/evaluation_and_results.md)** · **[Воспроизводимость и MLOps](docs/reproducibility_and_mlops.md)** · **[История исследований](docs/historical_lineage.md)**

> **Operator Field Learning (OFL)** — модульный, воспроизводимый исследовательский PyTorch-пакет и MLOps-репозиторий для изучения **бездекодерных временных латентных операторов (`Splitter V3c`)**, работающих в замороженном пространстве image-prior модели **Kandinsky 2.2** ($\mathbb{R}^{1280}$) с явным шаговым масштабированием локального приращения ($\Delta_t = h \cdot v_t$), структурным тождеством нулевого шага и полной фиксацией положительных, смешанных, неоднозначных и отрицательных результатов от `T053` до `T061-B`.

---

## 1. Выборочные визуальные демонстрации (парные сравнения на одном промпте, нативный K22, `N=30`, `3100 ms`)

Ниже представлены **выборочные репрезентативные нативные раскадровки `768x768` декодера Kandinsky 2.2** (`kandinsky-community/kandinsky-2-2-prior` @ `9fc51ad5732afc5d031724219d22e6c42179c5a8`, `kandinsky-community/kandinsky-2-2-decoder` @ `9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3`, `FP16`, `50` шагов декодера, `25` шагов prior, `guidance_scale=4.0`, `seed=8599`, фиксированные `init_latents` и `negative_image_embeds`, `10 fps`, **без интерполяции, без сглаживания оптическим потоком, без клиппинга латентов**). Полный SHA-256 реестр всех **16** медиафайлов (`9` GIF + `7` сравнительных листов): [`media/MEDIA_PROVENANCE.csv`](media/MEDIA_PROVENANCE.csv).

### 1.1 Согласованные пары усиления шага (`alpha=1.0` vs `alpha=2.0` на одном и том же промпте)

Чтобы исключить некорректное сравнение разных сцен, каждая иллюстрация сопоставляет `alpha=1.0` и `alpha=2.0` при **идентичном промпте, якоре и seed декодера**:

| Промпт и результат | Нативный GIF (`alpha = 1.0`) | Нативный GIF (`alpha = 2.0`) | Согласованный лист |
| --- | :---: | :---: | :---: |
| **`T059-GAIN` `phoenix_monet`**<br>(`alpha=2.0` ранг `#1`: более выраженный взмах крыльев; поздний дрейф масштаба/хвоста) | ![phoenix_monet alpha=1](media/demos/t059_phoenix_monet_arm_a_alpha1_n30.gif) | ![phoenix_monet alpha=2](media/demos/t059_phoenix_monet_arm_a_alpha2_n30.gif) | [Сравнительный лист](media/sheets/t059_phoenix_monet_alpha1_vs_alpha2_sheet.png) |
| **`T059-GAIN` `dog_grass`**<br>(`alpha=1.0` ранг `#1`: при `alpha=2.0` раньше проявляется дрейф масштаба/травы — промпт-специфический компромисс) | ![dog_grass alpha=1](media/demos/t059_dog_grass_arm_a_alpha1_n30.gif) | ![dog_grass alpha=2](media/demos/t059_dog_grass_arm_a_alpha2_n30.gif) | [Сравнительный лист](media/sheets/t059_dog_grass_alpha1_vs_alpha2_sheet.png) |
| **`T060-BF-F` `battement_frappe`**<br>(Повышенная активность при `alpha=2.0`, более низкая связность/непрерывность, целевое действие не установлено, морфология спорна) | ![battement_frappe alpha=1](media/demos/t060_battement_frappe_arm_a_alpha1_n30.gif) | ![battement_frappe alpha=2](media/demos/t060_battement_frappe_arm_a_alpha2_n30.gif) | [Сравнительный лист](media/sheets/t060_battement_frappe_alpha1_vs_alpha2_sheet.png) |

### 1.2 Выборочная диагностика переноса на примитивы (`T061` и `T061-B`, `alpha=1.0`)

| Трансляция примитива (`T061`, `sphere_translate`, `FT42`) | Сфера с паттерном (`T061-B`, `patterned_sphere`, `FT42`) | Куб с цветными гранями (`T061-B`, `colored_cube`, `Scratch42`) |
| :---: | :---: | :---: |
| ![T061 sphere_translate FT42](media/demos/t061_sphere_translate_ft_42_n30.gif) | ![T061-B patterned_sphere FT42](media/demos/t061_b_patterned_sphere_ft_42_n30.gif) | ![T061-B colored_cube Scratch42](media/demos/t061_b_colored_cube_scratch_42_n30.gif) |
| **Отрицательный результат трансляции** (`0/3` нейросетевых; оптическая неоднозначность) | **Видимое изменение (`3/3`), неоднозначное движение (`2/3` неоднозначно, `1/3` нет жёсткого движения)** | **Видимое изменение (`3/3`), `0/3` жёсткого движения** (силуэт/рёбра сохранены; перекраска граней) |

Согласованные сравнительные листы 4 веток (`Static/Hold`, `Frozen A42`, `FT42`, `Scratch42`):
- [`media/sheets/t061_sphere_translate_comparison_sheet.png`](media/sheets/t061_sphere_translate_comparison_sheet.png) · [`media/sheets/t061_sphere_interact_comparison_sheet.png`](media/sheets/t061_sphere_interact_comparison_sheet.png) (ограничение раскладки) · [`media/sheets/t061_b_patterned_sphere_comparison_sheet.png`](media/sheets/t061_b_patterned_sphere_comparison_sheet.png) · [`media/sheets/t061_b_colored_cube_comparison_sheet.png`](media/sheets/t061_b_colored_cube_comparison_sheet.png)

---

## 2. Идея и архитектура `Splitter V3c`

![Архитектура Splitter V3c](docs/diagrams/D02_splitter_v3c_architecture.svg)

По однократному якорю замороженного K22 Prior $z_0 \in \mathbb{R}^{1280}$, текущему состоянию $z_t \in \mathbb{R}^{1280}$, каузальной истории с сохранением якоря $H_t \in \mathbb{R}^{L \times 1280}$ ($L \le 16$, с сырыми первыми и вторыми конечными разностями — без деления на $\Delta p$ или время), скрытым состояниям CLIP-текста $T \in \mathbb{R}^{77 \times 1280}$ и 5-кортежу перехода $c_5 = (h, p_{\mathrm{dst}}, p_{\mathrm{src}}, p_{\mathrm{dst}}, |h|)$ по нормированному прогрессу $p \in [0, 1]$ ($h = p_{\mathrm{dst}} - p_{\mathrm{src}}$, **не** физическое время):

$$\Delta_t = h \cdot f_\theta(z_0, z_t, H_t, T, c_5), \qquad z_{t+1} = z_t + \alpha \cdot \Delta_t$$

- **Точное число параметров:** **`6,288,129` всего** (`5,958,912` активных в каноническом `mode="local"`; `329,217` неактивных и необученных в `anchor_direction_head` и `hybrid_gate`). RoPE в `V3c` не используется.
- **Структурное тождество нулевого шага vs устойчивость:** при $h = 0$ приращение $\Delta_t \equiv \mathbf{0}$ структурно для любого конечного выхода $v_t$; это не гарантирует многошаговой рекурсивной устойчивости.
- **Проверенный паритет тензоров vs поведенческая эквивалентность:** `src/splitter_tc/model.py` (`SplitterV3cModel`) совпадает с `frozen_sources/stc_stage_a_t032_v3_ladder_core_v1.py` с **`max_abs_diff == 0.0`** по всем 80 ключам на проверенных входах (это не тождественно полной поведенческой эквивалентности в произвольных средах).
- **Ноль вызовов декодера при обучении:** `T053` использует `SmoothL1` ($\beta=0.05$; Arm B добавляет $0.25\,\mathcal{L}_{\mathrm{dir}} + 0.10\,\mathcal{L}_{\mathrm{mag}}$ с квадратом разности стабилизированных лог-норм, $\epsilon=10^{-6}$ и маской только по ненулевым целям; расписание `512` общих + сброс AdamW + `3584` шага); `T060-B1` использует `SL1_BETA = 1.0`. Подробнее: [`docs/training_and_objectives.md`](docs/training_and_objectives.md) и [`docs/math_and_firewall.md`](docs/math_and_firewall.md).

Все 5 редактируемых диаграмм `SVG + PNG` (`D01`–`D05`) описаны в [`docs/diagrams/DIAGRAM_REGISTRY.md`](docs/diagrams/DIAGRAM_REGISTRY.md).

---

## 3. Быстрый старт (установка на CPU, CLI и Python API)

```bash
pip install -e .          # Базовый CPU-пакет (PyTorch, NumPy, Pillow, safetensors)
pip install -e ".[dev]"   # + pytest и инструменты разработки
pip install -e ".[gpu]"   # + diffusers / transformers / accelerate для декодирования K22
pip install -e ".[hf]"    # + huggingface_hub
```

```bash
splitter-tc check-env
splitter-tc validate-config --config configs/v3c_rollout_smoke.json
splitter-tc rollout --config configs/v3c_rollout_smoke.json
```

Интерактивный CPU-ноутбук: [`examples/quickstart_synthetic_cpu.ipynb`](examples/quickstart_synthetic_cpu.ipynb).

---

## 4. Сводка принятых результатов (`T053` – `T061-B`)

Подробные таблицы и границы выводов приведены в [`docs/evaluation_and_results.md`](docs/evaluation_and_results.md) и [`CLAIM_TO_ARTIFACT_MAP.md`](CLAIM_TO_ARTIFACT_MAP.md). Визуальные рубрики `T058` (`0–4`), `T059-GAIN` (`1–5`), `T061` (`1–5` 6-осевая) и `T061-B` (`0–4` дословная `T058`) **не объединяются и не сравниваются численно между собой**.

| Этап | Основной научный результат | Принятый статус |
| --- | --- | --- |
| **`T053`** | `TRAIN364` (`512 + 3584` шагов, `SmoothL1 beta=0.05`): Arm B (`+0.25 dir + 0.10 sq-log-norm`) снизил `log_norm_err` (`1.097 -> 0.508`), но ухудшил `SL1` (`0.335 -> 0.355`), ДИ косинуса включает `0`, усилилась угловая гомогенизация. | **Arm A каноничен; 0 продвижений** |
| **`T056-D1`** | Чувствительность дескриптора и контроль вытеснения истории на шаге 17 ($\le 1.50\%$ Arm A, $\le 0.55\%$ Arm B); сохранено erratum `R1`. | **Принято с erratum `R1`** |
| **`T057-SAD`** | Вспомогательный вариант Arm C схлопнулся (`rank_G = 1.041–1.055`). | **Отклонён** |
| **`T058-VIS`** | `148` логических слотов (`142` уникальных состояния: `121` новых PNG + `2` повтора, `21` переиспользован); закреплена 7-осевая рубрика `0–4`. | **Ограниченная визуальная реализуемость** |
| **`T059-DIAG`** | Диагностировано доминирование угловой общей моды (`T059-DIAG-F01`, `F02`, `F03`); сопутствующий рисунок `T059-DIAG-F01B` показывает **только среднюю L2-дистанцию и норму состояния** (2 панели). | **Диагностика принята** |
| **`T059-GAIN`** | Пройдены все `6/6` исходных порогов DS (`cross_cos = 0.5156 < 0.70`, `max_amp = 1.644x >= 1.35x`, `max_norm = 46.83 < 120.0`; канонический рисунок `T059-GAIN-F01B` заменяет `F01`). Промпт-специфический компромисс (`phoenix_monet` `#1` при `alpha=2.0`; `dog_grass` `#1` при `alpha=1.0`). | **Промпт-специфический компромисс (`GAIN_BOUNDED_ACCEPTED`)** |
| **`T060-B1`** | Адаптация на `S3P TRAIN` (`SL1_BETA=1.0`, не сопоставим напрямую с `T053` `beta=0.05`), первичная метрика `prefix_warm_k30` (`Probe40`): **`Hold = 0.035077`** против `Frozen = 0.126308`, `FT = 0.049039–0.050069`, `Scratch = 0.045964–0.051998`. | **Ограниченный отрицательный (`0/6` лучше `Hold`; преимущество `FT` над `Scratch` не установлено)** |
| **`T060-BF-F`** | *Battement frappé*: `5/5` CPU-экранов (`1.6099x`); обязательная трактовка: повышенная активность при `alpha=2.0`, ниже связность/непрерывность, целевое действие не установлено, морфология спорна. | **Ограниченный отрицательный / спорная морфология** |
| **`T061`** | Перенос на примитивы K22: `sphere_translate` **`0/3` нейросетевых** (отрицательный); `sphere_interact` **`0/3` нейросетевых** (лимит раскладки); `Static/Hold` — контроль нулевого движения. Неслепые заметки Владельца отделены. | **Ограниченный отрицательный / лимит раскладки** |
| **`T061-B`** | Ориентиры (`2` Prior / `192` CPU / `184` K22; дословная 7-осевая рубрика `T058`): **`3/3` видимое изменение** в обоих сценариях; `patterned_sphere` (`2/3` неоднозначно, `1/3` нет жёсткого движения); `colored_cube` (`3/3` нет жёсткого движения, приближённое сохранение силуэта/рёбер с перекраской граней; отсутствие красной верхней грани в якоре раскрыто). | **Отрицательный по жёсткому движению (видимое изменение != жёсткое 3D-движение)** |

---

## 5. Релизы Hugging Face, лицензии и цитирование

- **Публичные релизы Hugging Face (`Mike030668`):**
  - **Чекпоинт модели (`Apache-2.0`):** `https://huggingface.co/Mike030668/splitter-time-consistent` (`v3.0.0`) — опубликован исключительно синтетический чекпоинт **`scratch_42`** (`safetensors` + `config.json`, кастомный загрузчик `splitter_tc`). Чекпоинты `frozen_a42` (`TRAIN364`) и `ft_42` (наследующий инициализацию `TRAIN364`) **не публикуются** и удерживаются внутренне до отдельного урегулирования прав перераспространения TGIF.
  - **Исходный 3D-датасет (`CC BY 4.0` данные / `MIT` референс-генератор):** `https://huggingface.co/datasets/Mike030668/splitter3d-physics` (`v0.9.2-train-public`) — **`320` оригинальных `TRAIN` MP4-клипов** (`64` группы), проспективные описания и сцены, а также очищенный `TRAIN`-only референс-генератор PyBullet (`generator_reference/`, `0` специфичных эмбеддингов, `0` запечатанных сплитов). *Раскрытие:* включённый 8-шаблонный референс-генератор не является сертифицированным точным пайплайном воспроизведения всех 320 исторических видео.
- **Проверка:** `python -m compileall -q src tests frozen_sources && python -m unittest discover -s tests -v`.
- **Лицензии:** код, конфиги, документация и диаграммы — [`LICENSE`](LICENSE) (**MIT**); кураторские демонстрационные медиа (`media/`) — [`media/LICENSE_CC_BY_4_0.md`](media/LICENSE_CC_BY_4_0.md) (**CC BY 4.0**). См. также [`CITATION.cff`](CITATION.cff), [`DATA_AND_WEIGHTS_RIGHTS.md`](DATA_AND_WEIGHTS_RIGHTS.md), [`THIRD_PARTY_NOTICES_AND_RIGHTS.md`](THIRD_PARTY_NOTICES_AND_RIGHTS.md) и [`SECURITY.md`](SECURITY.md).
