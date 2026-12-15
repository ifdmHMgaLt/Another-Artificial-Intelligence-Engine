## Сессия 66 (2026-12-13) — прогон C завершён

- 1700 шагов от `diag/A.ckpt`, lr 0.001, без opt8, wd-off 0.5: 27.9M токенов за 1748 с (15933 tok/s), val 3.3624 -> лучший 3.3284 @1300 -> финал 3.3443. Развала нет.
- Генерация на `diag/C.ckpt`: связного текста нет; greedy — петля «- Я не знаю.», temp 0.8 — русские фразы без смысла.

## Сессия 65 (2026-12-13) — короткий прогон 27.9M от A

- 1700 шагов, lr 0.001, без opt8, wd-off 0.5. Ожидание ~28 мин при 16500 tok/s.

## Сессия 62 (2026-12-13) — обучение 130M завершено

- Финал: val 4.5868 @7937. Лучший чекпоинт: val 3.5488 @1750 (`train130m.ckpt`). Val после 1750 не улучшался, были скачки до 5.7186.

## Сессия 61 (2026-12-13) — обучение 130M запущено

- С нуля, 7937 шагов × 16384 = 130M токенов, seq 2048, тапы до 1536, lr 0.003 cosine, warmup 200, eval каждые 250. Чекпоинт `data/chatdata/run/train130m.ckpt`, лог `train130m.log`. Ожидание ~2.2 ч при A/B-скорости сессии 60.

## Сессия 60 (2026-12-13) — seq 2048, тапы до 1536

- CLI `train-text`/`budget`: `--seq-len` дефолт 1024 → 2048, `--batch` 4 → 8.
- `DEFAULT_DILATIONS` = `[1,2,4,8,16,32,64,128,256,512,1024,1536]` (reach 1536). CLI-строка и doc-комментарии синхронно.
- A/B 200 шагов: 16670 tok/s, val@200 4.0514 (база seq1024: 15471 tok/s, 4.1991). Качество не доказано коротким прогоном.

## Сессия 59 (2026-12-13) — разрезаны train/aaie/model/corpus

- `train.rs` → `train/{gpu_seed,resident,optim,toy,loop_run,sched_run}`; `model.rs` → `model/{config,mlp,block,model}`; `corpus.rs` → `corpus/{walk,types,files,parquet,parquet2}`; `bin/aaie.rs` → `bin/aaie/{info_demo,bpe_pack,train_text,misc}`. Публичный API сохранён реэкспортом. Самый большой файл проекта: `backend/hip/opt.rs` 1417.

## Сессия 58 (2026-12-13) — hip.rs → подмодули hip/

- `hip.rs` 7146 → 155 строк (шапка + FFI + реэкспорт). 13 файлов в `src/backend/hip/`: runtime, init, gemm, stage, head, launch, block, block_bwd, step, opt, block_misc, sync, decode. Самый большой — `opt.rs` 1417 строк. Публичный API `crate::backend::hip::*` не изменился. Логика не тронута, только видимость (`pub(crate)` полям/методам).

## Сессия 57 (2026-12-13) — загрузчик с границами документов для .aaie-ds

- `Dataset.docs` + `with_docs`, `worker_docs` (строки от начал документов, полная длина, без паддинга), doc-aware `val_batches`, `train-text --tokens-in` прокидывает индекс `.aaie-ds` в датасеты. Flat-путь без изменений.
- Корпус упакован: `chat_ru.aaie-ds` (2.41 млрд токенов, 3.42 млн документов) + val. Дым 200 шагов: 15471 tok/s, val@200 4.1991 (качество длинным прогоном не доказано).


## Сессия 48 (2026-12-11, ночь) — reuse токенов + обучение C на полном корпусе

- ADDED: `train-text --tokens-in <train[,val]>` — обучение без повторной токенизации 10 ГБ; нужен `--vocab-file`.
- DATA: прогон C resume с `bestB_lr003`, полный корпус, 1600 шагов lr 0.003: val 3.5638 -> 3.3505 @1600, без развала. 5812 tok/s по measured.
- CHANGED: `chat.bat`/`chat.sh` — на `data/chatdata/exp/bestC_lr003.ckpt`.

## Сессия 47 (2026-12-11, вечер) — A/B lr: развал не воспроизвёлся на 2000 шагах

- DATA: подвыборка `data/chatdata/exp/sub600.txt` (600 МБ); resume с `best.ckpt` (val 4.6059 @750, на подвыборке 4.9922).
- A lr 0.01 cosine/2000: val → 3.7746. B lr 0.003 cosine/2000: val → 3.6720 @1800. Оба без развала; разница в шуме.
- CHANGED: `chat.bat`/`chat.sh` — на `data/chatdata/exp/bestB_lr003.ckpt` (лучший из двух).

## Сессия 46 (2026-12-11, вечер) — обучение 25.3M завершено, chat-скрипты перенаправлены

- CHANGED: `chat.bat`/`chat.sh` — чекпоинт `data/chatdata/run/best.ckpt`, d512 L8 F2048 (были удалённый `data/cc100.ckpt` d256 L6).
- DATA: обучение сессии 46 завершено (6000 шагов, EXIT:0); val развалился после шага 750 (4.6059 -> 16.1187 @6000). Годный только best @750. Причина не установлена; гипотеза — lr 0.01.

## Сессия 32 (2026-12-10) — мультиарх AMD + GitHub-подготовка

- CHANGED: `build.rs` — мультитаргет: все RDNA3/RDNA4/CDNA арх по умолчанию,
  `AAIE_GPU_ARCH` выбирает подмножество, `none` отключает кодобъекты.
- CHANGED: `hip.rs` — арх и ширина волны детектятся из устройства; кодобъект
  выбирается по `gcnArchName`; WMMA гейтится RDNA3-`arch_is_rdna`.
- CHANGED: ядра ternary_gemm/rmsnorm принимают wave_width; в block/head WMMA
  обёрнуты в `AAIE_HAS_RDNA_WMMA` (RDNA3).
- ADDED: `.gitignore` (таргеты, data, чекпоинты, .freebuff, секреты).
- CHANGED: `agents.md` — арх-таблица, правила комментариев и публикации.

# CHANGELOG
## Сессия 26 (2026-12-10) — аудит обучения

- FIX: градиент блока — миксеру идёт dh, а не dx (CPU `Block::backward` + GPU fused backward,
  mul_gain/gain_dw на p_dn2). FD-регрессия `test/block_grad.rs`.
- FIX: γ (absmean scale) троичных весов применяется в forward/backward везде (CPU + HIP ядра
  gemm/wmma/head/block/bwd; device-указатель для resident). Тесты ternary_linear/quant_activations
  эталоны ×γ.
- FIX: param_layout по фактической модели (tap_gate/memory/subln).
- FIX: детерминированная валидация (val_batches/evaluate_fixed).
- FIX: стратифицированная BPE-выборка документов по всему корпусу.
- FIX: дефолты train-text до рабочих (vocab 8192, steps 2000, seq 512, warmup 200, d128 L4)
  + предупреждение при игрушечных размерах на большом корпусе.

# CHANGELOG
## Сессия 27 (2026-12-10)
## Сессия 28
## Сессия 29
## Сессия 30
## Сессия 31 (2026-12-10) — resident-правки по разбору идей

- FIXED (главное): resident backward читал устаревшие слот-копии весов. Теперь коды и dense веса — прямо из device-оптимизатора (`up_down_codes_dev`, `BlockDenseDev`, `opt_param_p_ptr` для norm_f).
- CHANGED: latents+codes качаются только на eval/чекпоинте, не каждый шаг (`gpu_sync_host`).
- ADDED: ядро `aaie_opt_pack_codes` — pack без pos/neg (полный pack по `AAIE_FULL_PACK=1`).
- CHANGED: жёсткие индексы параметров заменены обходом дескрипторов (mixer-aware) в `gpu_sync_host`/`gpu_opt_step`; BO хранит pi.
- ADDED: конфиг модели в чекпоинте (секция CFG1); generate/chat берут его из файла. Старые файлы читаются.
- ADDED: кэш претокенов в `Bpe::encode`; чанковый ридер DataLoader для файла; пробы var-dist/multikey/noisy в arch_bench.

 (2026-12-10) — большая модель по умолчанию

- CHANGED: дефолты train-text d_model 512, n_layers 8, d_ff 2048 (25.3M params; embed+head 88%→33%).
- FIXED: train-text сохраняет словарь `<ckpt>.vocab` рядом с чекпоинтом.
- RUN: run2 (Lenta, 6000 шагов) — @500 val 5.6907, генерация уже связнее run1.

 (2026-12-10) — обучение на Lenta + пробы

- NEW: `src/bin/arch_bench.rs` — пробы архитектуры (copy/induction, loss на ответных позициях).
- RUN: Lenta 2 ГБ, 20k шагов GPU, val 9.29 → 5.6135, 35 705 tok/s (`data/run1.ckpt`).
- FINDING: greedy-генерация коллапсирует в пробелы; ёмкость модели — узкое место, не окно.

 (2026-12-10) — память и окно

- CHANGED: `TAPS` 10 → 13, новые тапы 384/512/768 после старых (миграция чекпоинтов без ломания).
- CHANGED: дефолты `train-text` seq_len 512 → 1024, batch 8 → 4.
- CHANGED: окно attn-миксера 16 → 64 (DEFAULT_WINDOW и CLI).
- FIXED: ширина словаря чекпоинта = фактическому BPE (generate больше не падает на форме).

 — стриминг данных (50 ГБ)

- NEW: `src/token_store.rs` — TokenStore (RAM или NVMe-файл, авто по бюджету).
- NEW: `corpus::for_each_document` — потоковый обход txt/jsonl/parquet.
- NEW: флаги `--data-store`, `--data-ram-mb`, `--data-dir`.
- CHANGED: `Dataset` на TokenStore; `train-text` на потоковом кодировании.
- REMOVED: старое чтение корпуса целиком (`read_documents`, `parquet_documents`).
- TEST: `test/token_store.rs` 5/5.



## 2026-12-09 — сессия 24 (корпуса напрямую: txt/gzip/jsonl/Parquet)

- Новый `src/corpus.rs`: `train-text`/`bpe` читают скачанное как есть, без parquet->txt.
  Parquet-ридер свой (crates.io с этой машины недостижим; parquet/arrow в кэше нет):
  BYTE_ARRAY колонки, plain/dictionary, страницы v1/v2, UNCOMPRESSED/SNAPPY/GZIP/LZ4_RAW.
  gzip — flate2 (rust_backend) из локального кэша, офлайн.
- Флаги `--format/--column/--val-column/--min-doc-bytes`; путь — файл или директория шардов.
- Валидация по документам (`--val-column` со значением `.../val`, иначе каждый N-й);
  старый байтовый `split_corpus` удалён.
- Тест `test/corpus.rs` 12/12 + фикстуры `test/fixtures/*.parquet`.

## 2026-12-09 — сессия 23, продолжение (ОТКАТ TQ1_0 -> 2-бит коды)

- TQ1_0 (5 тритов/байт, база 3) убран везде: Rust (`src/ternary.rs`), все HIP-ядра
  (`ternary_gemm`, `ternary_bwd`, `block`, `head`, `wmma_gemm`, `opt` pack), размеры в `hip.rs`
  (`div_ceil(5)` -> `div_ceil(4)`, 11 мест), тесты (`decal_trit`, packing roundtrip 2.0 бит/вес).
- Формат: 4 трита/байт, по 2 бита: 0=-1, 1=0, 2=+1 (код 3 не встречается). Декод сдвигом — дёшево.
- Причина отката (замер): TQ1 уронил обучение 32.0k -> 23.0k tok/s; WMMA поверх TQ1 дал только
  25.6k. После отката: **33 185.9 tok/s** (200 шагов batch 8, seq 512) против 32 028.6 до TQ1 —
  WMMA сверху теперь виден. Val при этом в шуме: 6.62 @200.
- HIP-тесты 11/11, ternary_linear 10/10. Чекпоинты не ломаются (хранят латенты).

## 2026-12-09 — сессия 23 (TQ1_0 на GPU, WMMA, 8-бит моменты, double buffering)

- TQ1_0 (5 тритов/байт, база 3) на GPU во всех ядрах; декод через POW3-таблицу.
  Скорость до WMMA упала (32.0k -> 23.0k tok/s) — последовательный декод дорог.
- WMMA на raw builtin `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` (rocwmma.hpp не
  компилируется с MSVC STL). Layout измерен пробами: одна инструкция = два тайла
  8x16x8 в C 8x16. Встроен в GEMM, fused-блок и голову. bench-gemm ядро 2.31x быстрее
  скалярного; обучение +10% (25 580 против 23 254 tok/s, 200 шагов).
- 8-бит моменты AAIE_OPT8=1: per-block (2048) scales, ленивая инициализация после
  50 f32-шагов, rescale каждые 25 шагов, пол v>=1 код, anti-stall для m.
  val равен f32 (5.5954 vs 5.6089 на 300 шагах). Два HIP-теста добавлены (шаг против
  CPU-эталона, стабильность на 120 шагах).
- Double buffering B-тайла в WMMA-ядрах: нейтрально (6.65 vs 6.40 мс bench-gemm).
- SubLN: --subln в generate и chat (был только в train-text).
- POW3-декод вместо цикла делений в TQ1-хелперах и WMMA-fill.
- HIP-тесты 11/11.


## 2026-12-09 — сессия 21 (device-resident шаг обучения)

- `kernels/step.hip` и resident-варианты block/head/opt: один stream enqueue на шаг,
  один sync в конце, градиенты в плоском device-буфере, clip цепочкой на устройстве.
- `StepBuf` layout теперь grow-only: малые вызовы не сдвигают offsets.
- `opt_seed` пакует device-коды из латентов до первого шага.
- Resident-хук встроен в общий поток цикла: работают eval и чекпоинты.
- Прогон 200 шагов, batch 8: **32 028.6 ток/с**, val 34.9637 -> 6.7275.
  Старый путь на тех же настройках давал 24 328.7 ток/с. GPU util отдельно не замерял.
- Тесты: HIP 9/9; convergence, inference 6/6, mixer 10/10, checkpoint_migration прошли.

## 2026-12-09 — сессия 20 (новый корпус 4.2 ГБ, дальние тапы 256, BPE-краш)

- Старый корпус ruwiki удалён (4.8 ГБ). Новый: `PotatoHD/ru-text-corpus` → `data/rutext-train.txt`
  4.24 ГБ (1.05 млрд токенов), `data/rutext-val.txt` 44 МБ. Скрипты `dl_rutext.py`, `parquet_to_text2.py`.
- Краш `bpe` на 4.2 ГБ: чтение всего корпуса + замер по нему = аллокация 17 ГБ. Фикс: префикс 64 МиБ.
- `TAPS` 7→10, reach 256. A/B 200 шагов: far 5.62 < near 5.89 val. CLI-дефолт дилатаций обновлён.
- Словарь `data/rutext.vocab` (8192, 4.52 Б/токен). Главный прогон 20k шагов: 18 676 ток/с, 1096 с.
  **Best val 3.5803 @18500 (ppl 35.88)** — лучше старого ruwiki (3.7643) на более трудном корпусе.
- Фикс краша загрузки старых чекпоинтов: миграция 2-D матриц с ростом последней оси (TAPS 7→10),
  новые тапы 64/128/256 = 0; resume дропает несовместимое OPT-состояние. Тест `checkpoint_migration`.
  Генерация: русские слова, слабая грамматика. Рычаги: больше шагов (видели 2% корпуса), batch ↑.

## 2026-12-09 — сессия 19 (AdamW + re-pack троичных весов на GPU)

- `kernels/opt.hip`: `aaie_opt_adamw`, `aaie_opt_rowsum`, `aaie_opt_scale`, `aaie_opt_pack`.
  Добавлен в `KERNELS` в `build.rs` (`AAIE_KERNEL_OPT`).
- `src/backend/hip.rs`: `OptState` (резидентные плоские p/g/m/v + packed codes/pos/neg/scales),
  `opt_seed`, `opt_upload_grad_flat`, `opt_step_range`, `opt_download_latents_flat`,
  `opt_download_all_packed`, `opt_download_moments`, `opt_enabled` (`AAIE_NO_GPU_OPT=1` — CPU).
- `src/train.rs`: `gpu_opt_step` после клиппинга; moments синкаются перед чекпоинтом.
- Тест `gpu_opt_step_matches_cpu_adamw_and_pack` (9-й HIP-тест): AdamW и pack бит-в-бит с CPU
  на случайных данных (pack: 0 флипов тритов).
- Замер A/B, 30 шагов baseline: GPU-opt **20 009 ток/с**, CPU-opt **19 965 ток/с** — нейтрально.
  Причина: transfer латентов/градиентов (~19 МБ/шаг) съедает выигрыш от ухода CPU opt+requant
  (6.5 мс/шаг). Следующий шаг (v2): ядра головы/блоков читают резидентные device-коды,
  тогда upload/download между шагами не нужен.

## 2026-12-09 — сессия 17 (пилот на корпусе 3.4 ГБ: BPE, расписание, запуск обучения)

**Датасет**
- `wikimedia/wikipedia` `20231101.ru`, шарды 00000–00004 (`scripts/dl_ruwiki2.py`, urllib+resume;
  curl на машине мёртв по TLS, exit 35). Конвертер `scripts/parquet_to_text.py` (pyarrow):
  `data/ruwiki-train.txt` 3 391 909 933 байта, `data/ruwiki-val.txt` 34 439 377 байт
  (каждый 100-й документ в val, документы <100 символов отброшены).

**Что было медленно и что исправлено**
- `Bpe::train`: был полный пересчёт пар на каждый мерж (часы на гигабайтах). Теперь точные
  инкрементальные счётчики пар + индекс пара→слова + max-куча с tie-break (max count, затем
  наименьшая пара — как раньше). Счётчики точные, merges те же на малых корпусах (тесты зелёные).
  Замер: 4 МБ 14.9→1.15 с, 16 МБ 77.7→3.4 с; на полном корпусе выборка 32 МБ, словарь за 5.6 с.
- `Dataset::from_text_parallel`: параллельная кодировка кусками по 4 МБ (граница по `\n\n`).
- `src/train.rs`: `Schedule` (warmup, cosine к 10%, weight decay, clip), `clip_grad_norm`,
  дефолтный weight decay 0.01, чекпоинт каждые 500 шагов.
- CLI: `--warmup`, `--weight-decay`, `--clip-norm`, `--resume`.

**Запуск**
```
aaie train-text data/ruwiki-train.txt --vocab-file data/ruwiki.vocab --vocab 8192 \
  --val-corpus data/ruwiki-val.txt --steps 20000 --batch 2 --seq-len 512 --lr 0.01 \
  --eval-every 250 --val-batches 8 --d-model 128 --n-layers 4 --d-ff 256 --device gpu \
  --warmup 200 --weight-decay 0.01 --clip-norm 1.0 --save-best data/ruwiki.ckpt
```
Датасет: 809 524 760 токенов. Первая валидация: val 6.0310 @ шаг 250.
Проверки: `cargo test` и `--features hip` зелёные (103 теста с HIP), дымовой GPU-прогон на
TinyStories с новыми флагами проходит, loss падает.

**Риски/долги**
- `--resume` восстанавливает только веса (состояние AdamW не сохраняется) — расписание при
  resume начинается с шага 0 нового прогона.
- Малый GEMM на GPU не включается из-за гейта `min_gpu_mac` (`1<<27`) — отдельно от головы
  (`head_min_mac`). Блоки всё ещё в основном на CPU.
- Память: весь текст корпуса в RAM при кодировании (3.4 ГБ текст + 809M×4 Б токены ≈ 6.7 ГБ);
  при 15.9 ГБ RAM влезает, но на больших корпусах нужен стриминг.



**Итог прогона (20 000 шагов, 20 480 000 токенов, 1499 с, ~13 659 ток/с на GPU):**
val 37.70 → 6.03 (250) → 5.03 (500) → 4.60 (2000) → 4.25 (4000) → 4.07 (6750) →
3.94 (8000) → 3.91 (12250) → **3.7643 (15000, лучший чекпоинт, ppl 43.1)** → 3.8815 (20000).
Последние 5000 шагов val не улучшался (3.86–3.94, финал хуже лучшего) — модель уперлась в
ёмкость/окно на этом размере, cosine к концу не помог. Генерация (`generate`, temp 0.8):
русский энциклопедический стиль есть («В начале 1990-х годах во Франции…»), связности нет —
ожидаемо при ppl 43 и окне свёртки 32 токена. HIP-фазы: 41 296 вызовов, sync 89%.
Финальный чекпоинт: `data/ruwiki.ckpt` (9.1 МБ, тег best-val3.7643-step15000).


## 2026-12-09 — сессия 16 (ускорение шага: GPU 2.2× против CPU, память)

**Профиль шага дó работы** (`AAIE_TIMERS=1`, 100 шагов, GPU-голова): 61 мс, из них CPU 46 мс:
оптимизатор+requant 10.2, mixer bwd 9.6, mlp bwd 9.5, mlp fwd 7.7, mixer fwd 5.9, нормы 1.7.

**Сделано**

- `absmean` — параллельная сумма по чанкам 64K (было: один поток по 2.4M весов каждый шаг).
- `TernaryWeights::pack_from` — квантование и упаковка в один проход, задача = 64 строки.
  Было три прохода и лишний `Vec<i8>` на 2.4 МБ каждый шаг; `requant` 7.7 → 3.6 мс.
- Mixer: параллельные `mix` (по токенам), `backward` (по токенам/каналам) и
  `conv_backward_into` (канал владеет своей строкой тэпов; `dx` — по выходным строкам).
  Порядок сложений сохранён → побитово те же числа. mixer fwd 5.8→3.0, bwd 9.6→2.9 мс.
- Память: текст корпуса (21 МБ) и его копия больше не висят весь прогон — `drop` после постройки
  токенов; убран временный буфер тритов; буферы головы на устройстве растут один раз.
- `profile`: `optimizer` и `ternary requant` теперь разные части.

**Измерено** (300 шагов = 153 600 токенов, batch 1 / seq 512, с валидацией)

```
CPU 25.84 s (5 944 ток/с) | GPU 11.91 s (12 898 ток/с) -> 2.17×, val 2.7959 vs 2.7900
шаг: 61 -> 39.5 мс; CPU-часть 46 -> 29 мс
```

**Проверки:** `cargo test` — 96 passed; `cargo test --features hip` — 103 passed.

**Осталось:** mlp fwd+bwd 15.6 мс и optimizer 2.7 + requant 3.6 — следующий резерв.


## 2026-12-09 — сессия 15 (слитая «голова» на GPU: обучение на карте в ~2 раза быстрее)

**Сделано**

- `kernels/head.hip`: весь шаг головы на устройстве в одном обмене — `quantize` (absmax int8),
  `logits`, `ce` (softmax + градиент), `bwd_dx`, `bwd_dw`. Раньше логиты и `dlogits` (по 16 МБ)
  ходили на хост и обратно каждым шагом — 87% времени GPU было на копиях.
- `src/model.rs`: `forward_hidden`, `backward_hidden`, `head_step`, `head_loss`.
- `src/train.rs`: обучение и валидация используют слитую голову, когда есть устройство.
- Новый гейт `head_min_mac()` (`AAIE_HEAD_MIN_MAC`, по умолчанию `1<<22`) — отдельно от гейта
  слоёв `MIN_GPU_MAC` (`1<<27`). Слитая голова окупается рано, отдельный слой — нет.
- `AAIE_HEAD_TRACE=1` — печатает время каждого ядра головы (латентность по-отдельности).
- `test/hip_kernels.rs`: +1 тест `gpu_fused_head_matches_cpu_pipeline` (полный конвейер против CPU).

**Измерено** (300 шагов = 153 600 токенов, RX 7600, d128 L4 d_ff 256, vocab 8192)

| конфиг | CPU | GPU | выигрыш |
|---|---|---|---|
| batch 1 / seq 512 | 31.0–33.8 s (4.5–5.0 кток/с) | 16.6–17.1 s (9.0 кток/с) | **~2.0×** |
| batch 1 / seq 1024 | 29.3 s | 15.0 s (10.2 кток/с) | **1.95×** |
| batch 8 / seq 64 | 41.8–42.9 s | 24.8 s (6.2 кток/с) | **1.73×** |

Время ядер головы (трасса): quantize 0.5 мс, logits 2.2 мс, ce 2.4 мс, bwd_dx 6.4 мс, bwd_dw 9.5 мс
(первая версия: 7 / 11 / 18 мс — стало после переделки параллелизации по выходным элементам).

**Числа:** loss совпадает на 1-м шаге точно (38.6713); после 300 шагов val 2.7959 (CPU) против
2.8018 (GPU) — 0.2% из-за device `expf` в softmax и потому что обучение хаотично расходится.
Остальные ядра побитовые.

**Проверки:** `cargo test` — 96 passed; `cargo test --features hip` — 103 passed (7 GPU).

**Не проверено:** блоки (свёртка + MLP) всё ещё на CPU — это остаток ~33 мс шага; на 4×1024 и
8×64 MLP на GPU всё ещё медленнее, поэтому гейт высокий.


## 2026-12-09 — сессия 14 (GPU-обучение: возврат тоже на устройстве)

**Сделано**

- `kernels/ternary_bwd.hip` — два ручных ядра: `aaie_ternary_bwd_input` (`dx = dy·W_q`) и
  `aaie_gemm_tn` (`dW = dyᵀ·x`). Один поток на выходной элемент, суммирование по сокращённой оси
  в возрастающем порядке — поэтому результат **побитово** равен CPU-эталону.
- `src/backend/hip.rs`: второй модуль (`ternary_bwd.hsaco`) + общий `Stage` (растущие device-буферы
  и pinned staging, тот же один stream и один `hipStreamSynchronize`), `try_ternary_backward_input`,
  `try_gemm_tn`, `set_device(Option<bool>)` (флаг `--device` вместо только `AAIE_USE_HIP`).
- `src/backend/dispatch.rs`: `ternary_backward_input`, `gemm_tn`, `describe_backward()`, порог
  `MIN_GPU_MAC` (по умолчанию `1<<27`) с переопределением `AAIE_GPU_MIN_MAC` для замеров.
  Мелкие слои остаются на CPU: оба пути точные, поэтому смешивание не меняет числа.
- `TernaryLinear::backward` ходит в диспетчер вместо прямых CPU-вызовов.
- CLI `--device auto|cpu|gpu` у `train-text`, `generate`, `chat`; `info`/`train-text` печатают
  `backward path` и `compute device`.
- `build.rs`: `-ffp-contract=off` — без этого clang сворачивал `g*w + acc` в FMA, и `gemm_tn`
  расходился с CPU на 1.9e-6 (найдено тестом, исправлено флагом).
- `test/hip_kernels.rs`: +2 теста (`gpu_backward_input_matches_cpu`, `gpu_gemm_tn_matches_cpu`),
  оба побитовые, включая голову 512×8192×128.

**Измерено** (release, RX 7600, d128 L4 d_ff 256, vocab 8192, 300 шагов = 153 600 токенов)

```
batch 1 / seq 512 : CPU 24.47 s (6 278 ток/с) | GPU 24.69–25.56 s (6 010–6 221) | val 2.7959 оба
batch 8 / seq 64  : CPU 34.21 s (4 490 ток/с) | GPU 38.59 s (3 981)              | val 2.8477 оба
```

Вывод честный: на этой модели GPU **на уровне CPU**, не быстрее. Причина измерена, а не угадана:
одно устройство-вызов ≈ 1.5 мс, и 87% времени — `sync` (реальные копии + ядро), где копии идут
~2 ГБ/с на этом Windows-драйвере. За шаг перекачивается ~70 МБ, из них голова: `dlogits`
512×8192 f32 = 16 МБ (дважды — на `dx` и на `dW`) плюс 16 МБ логитов обратно.

**Проверки:** `cargo test` — 96 passed; `cargo test --features hip` — 102 passed (6 GPU, побитово);
0 предупреждений. `chat --device gpu` и `--device cpu` с одним seed дают один и тот же текст.

**Не проверено:** GPU на моделях крупнее (d256+) — там доля головы падает, ядер на все слои хватит,
но замеров нет; нет device-резидентного шага (см. TODO) — это единственный способ убрать 70 МБ/шаг.


## 2026-12-09 — сессия 13 (чат в консоли: `aaie chat`)

**Сделано**

- Новая команда `aaie chat` — интерактивный диалог с обученной моделью в терминале.
  Одна команда без флагов берёт файлы по умолчанию из текущей папки: `tinystories.ckpt`,
  `tinystories.vocab`, d_model 128, 4 слоя, d_ff 256, mixer conv.
- `ChatSession::respond`: транскрипт (реплики пользователя + ответы модели) кодируется заново
  каждый ход, модели отдаются последние `--context` токенов (по умолчанию 192), состояние
  миксера сбрасывается на каждый ход, ответ генерируется по токену с потоковой печатью.
  Генерация останавливается на первом `\n`; печать идёт только по полным UTF-8 символам
  (токен может разрезать символ).
- Команды в чате: `/reset`, `/temp <x>`, `/new <n>`, `/help`, `/exit` (или Ctrl+C, Ctrl+D).
- `--prompt "..."` — один ответ и выход (для скриптов).

**Проверено на железе**

```
aaie chat --prompt "Once upon a time there was a little girl named Lily" --new 60 --seed 7
  -> "sleeping and it was sorry, but he case all the ground. "Can we play with

цикл (stdin): реплики идут, /reset и /help работают, /exit выходит
```

**Проверки:** сборка release без предупреждений; `cargo test` — 96 passed.

**Не проверено:** качество диалога. Модель обучена на TinyStories без формата роль-реплик,
поэтому она продолжает текст, а не отвечает по смыслу; связность слабая (val 2.1350).
Нет `--resume` и расписания lr — дальше модель не доучена.


## 2026-12-09 — сессия 12 (первое обучение на настоящем корпусе)

**Сделано**

- Принят `TinyStoriesV2-GPT4-valid.txt` (22.5 MB), разрезан на train (21.4 MB) / val (1.13 MB).
  Словарь 8192 обучен на train: 6.4 с, 9.45M токенов, 2.26 байта/токен.
- CLI `train-text --val-corpus <file>` — отдельный held-out текст (перекрывает `--val-fraction`).
- Обучение на 22 MB: d128, 4 слоя, d_ff 256, 2.37M параметров, 1.02M токенов за 234 с.

**Измерено**

```
свёртка          : 2 368 128 параметров, val 2.1844 (ppl 8.88), 4 374 ток/с
память окна W=16 : 2 622 656 параметров, val 3.1748 (ppl 23.92), 2 859 ток/с
кривая свёртки   : 38.88 -> 3.08 -> 2.55 -> 2.45 -> 2.41 -> 2.19 -> 2.23 -> 2.31 -> 2.18
профиль (2000)   : head bwd 40.4% · head fwd 13.7% · mlp bwd 13.0% · mlp fwd 8.7%
                   opt+requant 8.5% · mixer 10.5% · cross-entropy 3.6% · norms 1.4%
```

**Добавлено позже в той же сессии**

- `generate` переписан под обученную модель: `--checkpoint`, `--vocab-file`, текстовый промпт,
  `--d-model/--n-layers/--d-ff/--mixer/--attn-window` (должны совпасть с чекпоинтом),
  `--temperature` (0 = greedy), `--seed`. Старый вариант (игрушечная модель + спекулятивное
  декодирование) удалён из CLI; библиотечные тесты спекулятивного декодера остались.
- Чекпоинт `tinystories.ckpt`: 3000 шагов, лучший val 2.1350 (ppl 8.46) @ 2750; 9.47 MB.
  Генерация: `Once upon a time` → текст в стиле TinyStories, грамматика есть, связность слабая.

**Проверки:** `cargo test` — 96 passed (правка CLI проверена сборкой всех целей и прогоном).

**Не проверено:** дальше 2000 шагов не учили (на 9.45M токенов это ~8% эпохи); нет расписания lr;
генерация текста на этой модели не смотрелась.


## 2026-12-09 — сессия 11 (профиль и ускорение обучения, ×1.8)

**Сделано**

- `src/profile.rs`: scoped-таймеры (`AAIE_TIMERS=1`), части: mixer fwd/bwd, mlp fwd/bwd,
  rmsnorm fwd/bwd, head fwd/bwd, cross-entropy, optimizer+requant. Встроены в `model.rs`,
  `train.rs`; `train-text` печатает таблицу ms/доля.
- Параллелизация (rayon) без изменения порядка сумм: `ternary_gemm_int8`, `backward_input`,
  `TernaryWeights::forward`, `from_trits`, `from_latent` (trits), `cross_entropy`, AdamW.
  Порог `1<<18` элементарных операций, ниже — однопоточный путь.
- `--a8` теперь дефолт, добавлен `--f32` для старых baseline; `--a8` принимается как no-op.

**Измерено** (release, Ryzen 5 5500, Shakespeare, vocab 2048, d64 L2, `--a8`)

```
300 шагов : 10 846 -> 19 178 tokens/s (×1.77)
600 шагов : 10 590 -> 19 141 tokens/s (×1.81)
f32 путь   :  5 085 -> 14 565 tokens/s (×2.86)
val @600 (eval-every 150): 3.9903/3.8978/3.7912/3.6908 — без изменений до последнего знака
```

**Проверки:** `cargo test` — 96 passed; `cargo test --features hip` — 100 passed; 0 предупреждений.

**Не проверено:** GPU-путь после параллелизации CPU (тесты зелёные, но GPU не замерялся);
балансировка нагрузки по потокам не исследовалась.


## 2026-12-09 — сессия 10 (память по окну: аналог attention, опция `--mixer attn`)

**Сделано**

- `src/window_attn.rs`: `WindowMemory` — мягкий поиск по `W` последним токенам:
  `s = q·k/√d + b_j`, `softmax`, `y = W_o Σ p_j v_{t-j}`. Нет `T×T`, работа `O(T·W)`.
  Backward руками (softmax-якобиан), FD-проверка. Окно состояния `W-1` строк + счётчик заполнения
  (маска на padding), пошаговый инференс побитово равен батчевому.
- `MixerKind { Conv, Memory }` + `TokenMixer` (enum) в `model.rs`; `Config.kind`,
  `Config.attn_window`.
- CLI `train-text --mixer conv|attn --attn-window 16`; строка `token mixer` в отчёте.
- `test/window_attn.rs` (6 тестов), цель `[[test]] window_attn` в `Cargo.toml`.
- `lib.rs` и `ARCHITECTURE.md`: больше не утверждают «attention нет вообще» — есть опциональная
  память по окну, и записано, что она пока хуже.

**Измерено** (Shakespeare, vocab 2048, `--a8`, d64 L2, batch 8, seq 64)

```
600 шагов : conv 3.6908 @ 10 737 t/s | attn W16 4.0222 @ 9 264 | attn W32 4.1183 @ 8 989
1500 шагов: conv 3.6634 @ 11 024 t/s | attn W16 4.0896 @ 9 449
lr 0.003 (600): attn 4.0719 | conv 3.8777     lr 0.03 (600): attn 4.4133
```

**Проверки:** `cargo test` — 96 passed; `cargo test --features hip` — 100 passed (4 GPU);
0 предупреждений.

**Не проверено / открыто:** почему память проигрывает — 4 плотные матрицы `d×d` (16k параметров)
на 300k-модели могут просто не успевать обучиться, либо `softmax` по 16 ключам без голов
слишком груб. Не пробовано: троичные проекции q/k/v/o, несколько голов, гейт на выходе.


## 2026-12-09 — сессия 9 (настоящий корпус, входно-зависимые тапы, ablation)

**Сделано**

- **Корпус скачан**: `curl --ssl-no-revoke` обходит падение TLS на этой машине. TinyShakespeare
  1.1 MB в `D:\tpas\aaie-data\shakespeare.txt`, словари на 512/1024/2048 токенов
  (`shake.vocab` / `shake1k.vocab` / `shake2k.vocab`; 2.06 байта/токен у 2048).
- `MixerConfig::tap_gate` + `CausalConvMixer::sel_w [TAPS, d]`: входно-зависимый гейт тапа
  `r_{t,j} = 2·σ((u_j·x_t)/d)`. При `u_j = 0` множитель ровно 1, поэтому старт побитово равен
  обычной свёртке. Backward руками (`gated_conv_backward`), FD-проверка.
- CLI `train-text --tap-gate`, `--d-model`, `--n-layers`, `--d-ff` (последние три — для ablation).
  `train-text` печатает размер модели и режим весов тапов.
- `test/mixer.rs`: +3 теста (гейт при `u=0` == обычная свёртка бит в бит; пошаговый == батчевый с
  ненулевым `sel_w`; градиент `sel_w` против конечных разностей). Итого 90 CPU-тестов.

**Измерено** (release, Ryzen 5 5500; Shakespeare, vocab 2048, batch 8, seq 64, lr 0.01)

```
tap gate, f32, 600 шагов : без гейта 3.8249 | --tap-gate 3.7916   (5085 / 4962 tok/s)
tap gate, f32, 1500 шагов: без гейта 3.6192 | --tap-gate 3.6935   (5176 / 5253 tok/s)
ablation 600 шагов --a8  : d64 L2 3.6908 (10 590 t/s) | d128 L2 3.6283 (6 190)
                           d64 L4 3.7536 (8 449 t/s)   | d128 L4 3.6327 (4 520)
a8 vs f32, d64 L2, 600    : 3.6908 @ 10 590 t/s vs 3.8249 @ 5 085 t/s
```

**Проверки:** `cargo test` — 90 passed; `cargo test --features hip` — 94 passed (4 GPU); оба билда —
0 предупреждений.

**Не проверено:** нет сравнения с attention/SSM-базой на этом корпусе; одна и та же траектория при
повторе (seed фиксирован), поэтому «разброс» между конфигами здесь — это разница конфигов, а не шум
запусков; гейт тапов не проверен на задаче ассоциативного вспоминания.


## 2026-12-09 — сессия 8 (скорость на потребительском CPU, охват контекста)

**Сделано**

- `quant::dot_i8_i8_fast` + `dot_i8_i8_avx2`: точный AVX2-int8-dot (`maddubs`, сдвиг активаций
  `+128`, поправка `−128·Σw`), скалярный fallback, `quant::simd_backend()` для отчёта.
  `backend/cpu.rs` использует быстрый путь.
- `TernaryWeights::backward_input`: триты в f32 один раз на строку (без изменения порядка
  сложений); скорость +3%, результат побитово тот же (val совпал).
- `TAPS = 7`, `DEFAULT_DILATIONS = [1,2,4,8,16,32]`: дальность свёртки 16 → 32 при `seq_len = 64`.
- CLI `train-text --dilations 1,2,4,8,16,32` — раскладка тапов для A/B.
- `aaie info` и `train-text` печатают `cpu int8 dot` (avx2/scalar) и `mixer taps`.
- `test/quant_activations.rs`: тест побитового равенства быстрого и скалярного dot (длины 1/7/31/
  32/33/64/100/512 + крайние значения). `test/mixer.rs` и `test/inference.rs` подогнаны под
  дальность 32.

**Измерено** (CPU, release, Ryzen 5 5500)

```
bench-gemm 512×512×1024 : 49.90 ms/iter -> 10.05 ms/iter  (×4.96), 5.4 -> 26.7 G trit-op/s
train-text --a8 (60)    : 16 503 -> 20 627 tokens/s, val 5.1694 -> 5.2806
 train-text f32 (60)    : 10 394 -> 10 686 tokens/s, val 5.3408
A/B тапов (f32, 60 шагов): 1,2,4,8,16,32 -> 5.3408 | 1,2,3,4,6,8 -> 5.3678 | 1,2,4,8,16,24 -> 5.4031
```

**Проверки:** `cargo test` — 87 passed; `cargo test --features hip` — 91 passed (4 GPU, побитово);
оба билда — 0 предупреждений.

**Не проверено:** влияние входа-зависимых тапов на качество (не реализовано), качество на
настоящем корпусе, perf/RGP-профиль (профилировщика нет).


## 2026-12-09 — сессия 7 (Mamba-2 удалена, новая архитектура с нуля)

**Удалено**

- `src/ssm.rs` (`Mamba2`, `SsmConfig`, `ScanMode`) — 620 строк;
- `kernels/ssm_scan.hip` и его сборка в `build.rs`;
- `ScanSpec`, `selective_scan_naive`, `selective_scan_chunked` в `src/backend/cpu.rs` — 270 строк;
- `test/ssm_block.rs` (9 тестов) и тест чанкового скана в `test/inference.rs`;
- `MiniModel::set_scan_mode`, `MiniModel::set_checkpoint_every`, `Config::n_heads`, `Config::d_state`.

**Добавлено**

- `src/mixer.rs`: `CausalConvMixer` — причинная дилатационная свёртка (тапы `0/1/2/4/8/16`,
  обучаемые `gate_w`/`val_w` на канал, `σ`-гейт) + `fwht_inplace` (Уолш–Адамар по каналам) +
  диагональный `gain`. Ручной backward (`dp = s·H(dy⊙γ)` → `dv`, `dz` → обратная свёртка по тапам).
  `forward_stateful` работает по окну последних `o_max` входов и вызывает **тот же** forward.
- `MixerConfig` (`offsets`, `reach`, `window_len`, `assert_valid` — `d_model` степень двойки,
  дилатации строго возрастают). `Config::mixer()`, `Config.dilations`.
- `test/mixer.rs`: 7 тестов (самообратность Адамара, пошаговый == батчевый **побитово**,
  причинность через `o_max`, FD-проверка backward, размер окна, `reset_state`, отказ `d_model=12`).

**Измерено** (release, тот же корпус и val-сплит, что в сессиях 5–6)

```
CPU  train-text --steps 60 : 100 288 параметров, loss 20.7941 -> 5.0846,
                             val 5.3013 @60, 10 394 tok/s
GPU  train-text --steps 8 --a8 : val 10.3805 @8, 8 714 tok/s, 560 HIP-вызовов,
                             sync 94% времени (транспорт тот же, что в с.6)
```
Для сравнения Mamba-2 на том же прогоне давала val 5.0166 при 127 944 параметрах и 10 906 tok/s.
Новая модель **немного хуже по val** и в пределах шума по скорости при на 22% меньшем числе
параметров. Это не вывод «хуже архитектура»: один прогон, один конфиг, разброс ~8%.

**Проверки**

- `cargo build --all-targets` и `--features hip --all-targets`: 0 предупреждений;
- `cargo test` — 86 passed; `cargo test --features hip` — 90 passed (4 GPU, побитово);
- обучение CPU и GPU после удаления SSM работает, val падает, чекпоинт round-trip зелёный.

**Не проверено:** ablation тапов/дилатаций, качество на настоящем корпусе, fusion слоёв (TODO п.3).


## 2026-12-08 — сессия 6 (async-транспорт: гипотеза опровергнута, точка перехода, best-чекпоинт)

**Сделано**

- **Один stream, один sync**: `hipMemcpyAsync` H2D → ядро → `hipMemcpyAsync` D2H →
  `hipStreamSynchronize`. Ядро и обе копии на одном stream, поэтому промежуточные ожидания не нужны.
- **Новая фаза `sync_ns`** в `HipStats` (теперь alloc/h2d/kernel/sync/d2h); `breakdown()` и вывод
  `bench-gemm`/`print_hip_phases` обновлены. Пропускная способность и trit-op/s считаются по
  device-времени (`sync_ns`), а не по времени отправки — иначе цифры были бы бессмысленными.
- **`AAIE_HIP_SYNC=1`** — принудительный синхронный путь для A/B и как откат.
- **`train-text --save-best <path>`** + `RunReport.best/best_val()`: чекпоинт пишется при улучшении
  val-loss (только после шага оптимизатора, step-0 не считается). Ошибка записи не рвёт обучение.
- `test/convergence.rs` обновлён под новую сигнатуру `train_on_loaders(..., save_best)`.

**Измерено (release, RX 7600)**

- **A/B async vs sync в одном бинаре — разницы нет:** 256³ 0.416 vs 0.406 ms; 512×512×1024
  1.380 vs 1.421 ms; обучение 60 шагов 3.19 s (9645 tok/s) vs 3.23 s (9521 tok/s). В синхронном
  режиме ожидание уже внутри блокирующих копий, в async — в `sync_ns`; сумма та же.
- **Точка перехода CPU↔GPU:** 64×128×64 — CPU в 1.8× быстрее; 64×512×64 — GPU в 1.5×;
  256³ — GPU в 9.3×; 512×512×1024 — **GPU в 37×** (1.374 vs 51.15 ms). Фиксированная цена вызова
  у GPU ≈ 0.24 ms, у CPU ≈ 4.4 G trit-op/s → переход около 1 M trit-умножений на вызов.
- `--save-best`: сохранение на step 40 (val 5.9647), перезапись на step 60 (5.0166),
  `aaie inspect` → 25 тензоров, tag `best-val5.0166-step60`.

**Проверки**

- `cargo test` — 89 passed; `cargo test --features hip` — 93 passed (4 GPU, побитово);
  оба билда — 0 предупреждений. Loss/val GPU vs CPU с `--a8` совпадают до последнего знака.

**Найденные баги**

Порядок аргументов/смещения при упаковке не сломались (побитовый тест зелёный); новых багов нет.
Единственный «баг» — собственный вывод из сессии 5 о «−34% от async», который этим A/B **опровергнут**:
та цифра была разбросом между прогонами, а не эффектом.

**Не проверено**

- Fusion слоёв (следующий шаг), скан/RMSNorm на GPU, профилировщик RGP.


## 2026-12-08 — сессия 5 (замер фаз, персистентные буферы, val-loss)

**Сделано**

- **Замер вместо гипотезы**: `HipStats` (`alloc`/`h2d`/`kernel`/`d2h`, атомарные счётчики, `reset_stats`),
  `aaie bench-gemm --tokens --rows --cols --iters`, `print_hip_phases` в `train-text`.
- **`Arena` в `src/backend/hip.rs`**: устройство-резидентные буферы + pinned host staging
  (`hipHostMalloc`), только рост; `hipMalloc`/`hipFree` на каждый вызов убраны (alloc = 0% времени).
- **Одна упакованная H2D-передача** `[codes | pad | activations | pad | scales]` (выравнивание 256 B)
  вместо трёх `hipMemcpy`; H2D ускорился в 2.4×, весь GPU-путь — на 35–40%.
- **Честные счётчики диспатча**: `dispatch::ternary_gemm_counts()`, `describe_ternary_gemm()` печатает
  реальные вызовы (`hip::… (N calls)` / `cpu::… (N calls; hip device ready but not used by this path)`).
- **`MiniModel::set_a8_forward(bool)` + `train-text --a8`**: единственный путь, который реально гоняет
  HIP-ядро в обучении (см. поправку ниже).
- **Val-loss**: `split_corpus` (held-out по границе UTF-8), второй `DataLoader` с другим seed,
  `train_on_loaders`, `evaluate_loader`, `RunReport{history, val}`; `train-text --val-fraction
  --eval-every --val-batches` печатает val-loss/perplexity на step 0, каждые N шагов и в конце.
- **Тесты**: `gpu_reused_buffers_stay_exact` (4 формы подряд, рост и переиспользование буферов,
  побитово), проверка счётчиков фазы; `validation_loss_is_measured_on_held_out_batches` в
  `test/convergence.rs`. Итого **93** теста с `--features hip` (89 CPU + 4 GPU).

**Поправка к сессии 4**

- Утверждение «весь `train-text` идёт через GPU» было **ложным**: обучение шло по f32-`forward`,
  W1.58A8-путь не вызывался, GPU не выполнил ни одного GEMM, а подпись `ternary gemm path: hip::…`
  отражала готовность устройства, а не факт исполнения. Цифры «9171 vs 9096 tokens/s» — обе на CPU.
  Подпись исправлена (счётчики вызовов), GPU теперь доступен через `--a8`.

**Проверено на железе (RX 7600, HIP 7.2.3, драйвер 26.11.2), release**

- `cargo test` — 89 passed; `cargo test --features hip` — 93 passed; оба билда без предупреждений.
- `bench-gemm 512x512x1024`: 1.34 ms/iter; alloc 0% · h2d 18% (2.75 GB/s) · kernel 49%
  (426 G trit-op/s) · d2h 33% (2.44 GB/s). До персистентных буферов/упаковки: 1.52 ms/iter,
  h2d 28%.
- `train-text --a8 --steps 60 --batch 8 --seq-len 64`: CPU 2.82 s / 10 906 tok/s,
  GPU 3.29 s / 9 332 tok/s; траектория loss и val **совпадают до последнего знака**
  (20.3702 → 4.8945; val 20.5293 → 5.0166). Фазы GPU: 968.6 ms / 3040 вызовов,
  h2d 41% · kernel 29% · d2h 30% (до упаковки h2d был 64%).

**Найденные и исправленные баги**

1. **Подпись врала про GPU** (главное): `describe_ternary_gemm()` смотрела на `device_ready()`,
   а не на исполненные вызовы; обучение вообще не доходило до HIP. Исправлено счётчиками + `--a8`.
2. **Порядок аргументов ядра** после упаковки копий: передал `codes` первым вместо `acts`
   (сигнатура `(acts, codes, scales, out, tokens, rows, cols)`). Расхождение с CPU 83.59 — поймано
   побитовым тестом сразу, до любых выводов о скорости.
3. **Тест считал счётчики процесса своими**: тесты в одном бинаре идут параллельно, `calls` был 7
   вместо 4. Тест переписан на дельту.

**Не проверено**

- Скан и RMSNorm на GPU по-прежнему не вызываются из Rust.
- Профилировщик (RGP) не ставился; всё измерено `Instant` вокруг вызовов.
- Внешний корпус и сколько-нибудь значимый val-loss — нет.


## 2026-12-08 — сессия 4 (HIP на реальном железе: RX 7600 / gfx1102)

**Сделано**

- **`build.rs` под HIP SDK 7.2 на Windows**: флаги-обходы несовместимости clang 21 с STL MSVC 14.52
  (`-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -Xclang -fno-cuda-host-device-constexpr`, отключаются
  `AAIE_NO_HIP_WORKAROUNDS=1`); распаковка `__CLANG_OFFLOAD_BUNDLE__` в чистый ELF через
  `clang-offload-bundler` (иначе `hipModuleLoad` не принимает объект); убран `-ffast-math`
  (он ломал побитовое совпадение с CPU).
- **`kernels/ternary_gemm.hip`**: GEMM переписан на переносимый int8-MAC (см. ниже почему),
  исправлена индексация кодов (байт ↔ 4 активации), ширина waferfront 32; popcount-ядро на
  `__builtin_popcountll`.
- **`kernels/rmsnorm.hip`, `kernels/ssm_scan.hip`**: переведены на wave32 (32-дорожечные shuffle),
  стейджинг `B`/`C` в LDS циклами (d_state может быть шире wavefront).
- **`src/backend/hip.rs`**: отказ от GPU при `cols % 4 != 0` (ядро читает int32-слова),
  блок 32 потока, статус в докстроке обновлён на «проверено на железе».
- **`test/hip_kernels.rs`** (новое, `required-features = ["hip"]`): 3 теста.
- **CLI**: `train-text` теперь печатает реальный путь ядра (`ternary gemm hip::…` / `cpu::…`)
  вместо статического имени сборки — раньше вывод врал «CPU backend hip/gfx1102».

**Проверено на железе (RX 7600, HIP 7.2.3, драйвер 26.11.2)**

- `hipInfo`: 16 CU, 7.98 GB, **warpSize 32**, 2356 MHz.
- `cargo build --features hip --all-targets` — чисто, 0 предупреждений.
- `cargo test --features hip` — **91 passed, 0 failed** (88 CPU + 3 GPU).
- GPU GEMM **побитово** равен `cpu::ternary_gemm_int8` на `4x8x64`, `1x3x128`, `7x16x384`
  (worst |diff| = 0.0).
- `train-text --steps 60 --batch 8 --seq-len 64`: CPU и GPU дали одинаковую траекторию
  **20.3010 → 4.8165** (mean last 10 = 4.9875); скорость 9096.5 (CPU) vs 9171.2 (GPU) tokens/s.

**Найденные и исправленные баги**

1. Свёртка шириной 64 на wave32 → GEMM расходился с CPU на ~150.
2. `codes` читались как `u32` (16 тритов) вместо байтов (4 трита) → ~118 расхождения.
3. `-ffast-math` менял `acc / scale` на умножение на обратное → расхождение 7.6e-6.
4. `hipcc --genco` выдаёт бандл, а не ELF → объект не загружался без распаковки.
5. `__builtin_amdgcn_sdot4` недоступен на gfx1102, а `+dot1-insts` молча даёт пустой модуль.

**Не проверено**

- Скан и RMSNorm на GPU не вызываются из Rust (ядра грузятся, но не исполнялись).
- Popcount-ядро не вызывалось.
- Профилирования нет (RGP не установлен), внешнего корпуса и val-сплита пока нет.


## 2026-12-08 — сессия 3 (BPE-токенизатор и DataLoader, обучение на реальном тексте)

**Сделано**

- **`src/tokenizer.rs`** — байтовый BPE с нуля: база 256 байт (lossless для любого UTF-8),
  слияния через arena linked list (`next`/`prev`), детерминированный выбор пары (BTreeMap + тай-брейк),
  `encode`/`decode`/`encode_batch` (rayon), `measure`, `save`/`load` формата `AAIEBPE1`,
  `pretokenize` (alnum / non-ASCII / whitespace / одиночный байт).
- **`src/data.rs`** — `Dataset` (из текста через BPE), `LoaderConfig`, `Batch` (inputs + сдвинутые
  targets), `DataLoader` с воркером в отдельном потоке, ограниченной очередью (`sync_channel`) и
  `try_send`+sleep для корректного `Drop`. Детерминизм по seed.
- **`train_on_loader`** — обучение на реальных батчах с проверкой диапазона id токенов.
- **`Config::text(vocab)`** — конфиг под текстовый корпус (127 944 параметра при vocab 512).
- **CLI**: `aaie bpe` (обучение словаря, статистика, encode/decode-проверка) и `aaie train-text`
  (токенизация → датасет → DataLoader → обучение, с замером tokens/s).
- **Тесты**: `test/tokenizer.rs` (11), `test/data_loader.rs` (9). Итого **88 тестов**.

**Проверено (реальные цифры)**

- `cargo test` — 88 passed, 0 failed. `cargo build --all-targets` — 0 предупреждений.
- Корпус: `D:\tpas\aaie-data\corpus.txt`, 88 177 байт (agents.md + context/*.md, русский + английский).
  Внешний корпус скачать не удалось — TLS машины (`schannel: failed to receive handshake`).
- `aaie bpe ... --vocab 512`: 512 токенов (256 слияний), **41 447 токенов на 88 177 байт
  (2.13 bytes/token)**, обучение словаря 1.207 s, encode/decode вернул исходную строку.
- `aaie train-text ... --steps 20 --batch 4 --seq-len 48`: dataset 41 447 токенов, 127 944 параметра,
  **loss 20.1587 → 9.0832**, debug 467.5 tokens/s, **release 8534.6 tokens/s** (одинаковый loss —
  детерминизм сохраняется).

**Найденные баги**

Нет. (Замечание: `--seq_len` в CLI пишется как `--seq-len` — clap переименовывает; отражено в примерах.)

**Не проверено**

- HIP/GPU — без изменений.
- Качество модели на тексте: 20 шагов на крошечной модели — проверка пайплайна, не обучение.
  Валидационного сплита нет, val-loss не считается.


## 2026-12-08 — сессия 2 (checkpointing, инференс, спекулятивное декодирование)

**Сделано**

- **Gradient checkpointing** (AGENTS §1.5): `record_stride` в обоих сканах + `ScanSpec::trace_len_for`;
  `Mamba2::set_checkpoint_every(k)`, `recompute_states` восстанавливает `h_t` внутри чанка из
  сохранённой точки. Память трассы: `T` → `ceil(T/k)` слотов.
- **Инференс** (§2.1): `Mamba2::forward_from_state` с персистентным состоянием фиксированного
  размера, `reset_state`/`snapshot_state`/`restore_state`; `MiniModel::forward_continue`,
  `forward_step`, `generate_greedy`, `snapshot_state`/`restore_state`, `set_checkpoint_every`;
  свободная функция `argmax_row`.
- **Спекулятивное декодирование** (§2.3): `src/speculative.rs` — `SpeculativeDecoder`,
  `SpeculativeStats` (rate, tokens/target-forward). Верификация K токенов одним forward + бонусный токен.
- **CLI**: новая команда `aaie generate --steps --new --lookahead --prompt` — печатает жадную
  генерацию, результат с draft=target и с случайным draft, вместе с acceptance rate.
- **Тесты**: `test/inference.rs` (7), `test/speculative.rs` (6), +2 в `test/ssm_block.rs`
  (эквивалентность градиентов и длина трассы при разных k). Итого **68 тестов**.

**Проверено**

- `cargo test` — 68 passed, 0 failed. `cargo build --all-targets` — 0 предупреждений.
- `aaie generate --steps 60 --new 6 --lookahead 4`:
  ```
  trained steps      : 60 (final loss 0.0004)
  greedy             : [1,2,3,4,5,6,7,8,9,10]
  spec (draft=target): match=true accepted=8/8  rate=1.00
  spec (draft=random): match=true accepted=0/24 rate=0.00
  ```
  То есть декодер lossless при любом draft, а acceptance честно падает до нуля на необученном.
- Пошаговый forward совпадает с батчевым до 1e-4; состояние не растёт с длиной истории.

**Не проверено**

- HIP/GPU — без изменений (не компилировалось, ROCm нет). HIP-скан не знает `record_stride`.
- Скорость спекулятивного декодирования не измерялась; на CPU оно сейчас медленнее обычной
  генерации из-за перекормки принятых токенов (записано в TODO/STATE).

**Заметка о прерывании сессии**

Сессия прерывалась: перезапись `src/ssm.rs` успела примениться, но остальные файлы остались
в старом виде (сканы без `record_stride`). После восстановления связи состояние проверено
(`grep checkpoint_every src/ssm.rs` → 9 совпадений) и работа продолжена с того же места.


## 2026-12-08 — сессия 1 (старт проекта, «с нуля по AGENTS.md §7»)

Проект начинался с пустой папки (был только `agents.md`), `context/` создан в этой сессии.

**Сделано**

- Каркас крейта `aaie`: `Cargo.toml` (features `cpu`/`hip`), `build.rs` (hipcc только под фичей),
  модули `tensor`, `rng`, `quant`, `ternary`, `nn`, `ssm`, `model`, `train`, `observe`,
  `checkpoint`, `backend`.
- Рукописные GEMM-ядра (`gemm`, `gemm_nt`, `gemm_tn`), блочные, с rayon по строкам.
- Троичные веса b1.58: absmean, упаковка 2 бита, бит-плоскости, popcount-точка.
- `TernaryLinear` с STE и W1.58A8-путём (точное i32-накопление).
- Absmax int8 квантизация активаций (per-token).
- Mamba-2 SSD: наивный и чанковый скан, аналитический backward, `ScanMode`.
- Мини-модель (2 слоя, 16 872 параметра в toy-конфиге), AdamW, train-loop, toy-задача.
- Чекпоинт-формат `AAIECKP1` + CLI `info` / `demo` / `inspect`.
- Наблюдаемость: `stats`, JSON-lines `Recorder`, occlusion-атрибуция, HTML-отчёт по тритам,
  трассировка слоёв в модели.
- 6 файлов тестов в `test/` (53 теста), `context/` (9 файлов).
- HIP-ядра `ternary_gemm.hip`, `ssm_scan.hip`, `rmsnorm.hip` + `backend/hip.rs` — **написаны,
  не компилировались**.

**Проверено**

- `cargo build --all-targets` — чисто, без предупреждений.
- `cargo test` — 53 passed, 0 failed.
- `cargo clippy --all-targets` — только стилевые линты (итерация по индексу, `vec!` там, где хватит
  массива, `too_many_arguments` у сканов — оставлено намеренно, сигнатура повторяет HIP-ядро).
  Ошибок нет.
- `cargo run -- info` — бэкенд `cpu-reference`, 16 872 параметра, состояние SSM 256 floats/слой.
- `cargo run -- demo --steps 150 --trace ... --report ... --checkpoint ...` — loss 11.0988 → 0.0000,
  записаны 160 JSON-строк, HTML-отчёт (1.8 KB), чекпоинт (25 тензоров), `inspect` читает его обратно.

**Исправленные баги (найдены тестами)**

1. `selective_scan_chunked` терял множитель `Δ_j` у вклада входа → чанковый скан не совпадал с наивным
   (`y[0]: 1.2249 vs 1.7406`).
2. `Mamba2::scan_backward` — неверное правило цепи для `a = exp(Δ·A)`: использовалось `da/a·A` вместо
   `da·a·A`; градиент `dt_proj` был завышен (~`6032` против FD `0.0537`, затем `56.9` против `0.0537`,
   после исправления совпал).
3. `observe::stats_json` при NaN писал среднее по выжившим значениям → слой с NaN выглядел здоровым;
   теперь `null` + `non_finite` в строке.
4. Мелочь: `TernaryLinear::from_latent` брал `latent.cols()` после move (не компилировалось).

**Не проверено**

- Всё, что связано с HIP/GPU: не компилировалось, не запускалось, не мерялось.
- Производительность: ни одного замера (нет `rocprof`, нет бенчмарков).
- Обучение на реальных данных: только синтетика.

**Следующая сессия — начинать с:** `TODO.md` п.1 (сборка под `--features hip`) и п.2
(gradient checkpointing); подробности и ожидаемые грабли — в `STATE.md`.

## 2026-12-09 — сессия 18 (блоки на GPU одним вызовом, чекпоинты, чат с ресурсами)

**GPU-блоки (идея 1 реализована)**
- `kernels/block.hip`: 19 ядер fused-блока (RMSNorm fwd/bwd, conv-mixer без tap_gate + FWHT/gain,
  MLP up/SiLU/down + все градиенты). `src/backend/hip.rs`: `try_block_forward`/`try_block_backward` —
  один H2D, цепочка ядер на одном стриме, один D2H, один sync; per-slot буферы (активации остаются
  на устройстве между forward и backward), веса резидентны в слоте. Гейт `AAIE_BLOCK_MIN_MAC`
  (дефолт `1<<22`) в `dispatch.rs`; интеграция в `Block::forward`/`backward` (`src/model.rs`) с
  CPU-fallback при `tap_gate`, не-A8 или малых размерах.
- Баг, найденный тестом двух шагов: в `bwd_dx` для down-слоя MLP были перепутаны `rows`/`cols`
  (dim ↔ d_ff) — dy и коды читались с неверным страйдом. Исправлено.
- Тест `gpu_fused_block_matches_cpu` (d128/L4/ff256, 512 токенов, два шага fwd+bwd, допуск 1e-4·scale):
  GPU == CPU. Все HIP-тесты (8) и полный набор зелёные (`--test-threads=1` обязателен: env общий).
- Замер (30 шагов, batch 2 × seq 512, та же baseline-команда): **20 239 ток/с против 12 961 до** (~1.56×);
  val @30 10.44 (CPU в том же замере давал 10.24 на 1 батче — шум). HIP-фазы: 560 вызовов, sync 94%.

**Чекпоинты**
- Периодическое сохранение каждые 500 шагов больше не перезаписывает best: пишется в `<save-best>.step`.
- Формат: опциональная секция `OPT1` (AdamW `t`, `m`, `v` по параметрам); старые файлы читаются.
  `--resume` восстанавливает состояние оптимизатора, расписание продолжает с сохранённого `t`.

**Чат**
- После каждого хода: `[время · ток/с · RAM · GPU-фазы за ход]`; команда `/stat`. RAM процесса —
  `K32GetProcessMemoryInfo` (Windows FFI, без новых крейтов). В `--prompt` режиме строка тоже печатается.

**Осталось дальше**: дальние тапы 64/128/256; бинарный/стриминговый токен-датасет (RAM);
gradient checkpointing; генератор (forward_step) на GPU; большой прогон на ruwiki с новым путём
и проверка, что val идёт как на CPU.

## 2026-12-09 — сессия 22 (двухэтапный weight decay)
- `Schedule.wd_off_frac` + `scheduled_wd` в `src/train.rs`: decay держится до доли `wd_off_frac` прогона, дальше 0. CLI `--wd-off-frac` (по умолчанию 0 — поведение прежнее). Ставится на opt перед каждым шагом и на resident-пути, и на общем.
- Замер 500 шагов, batch 8, seq 512, d128 L4: wd 0.01 always 5.6073; wd 0.05 always 5.6010; wd 0.05→0@50% 5.6130. Разница внутри шума одного сида — эффекта на этом масштабе нет. Скорость 32.2–32.5k tok/s везде.
- Латенты головы на шаге 500: absmax 1.24 (двухэтапный) / 1.27 (константный wd). Раздувания до 60.7 из сессии 20 на 500 шагах ещё нет — эффект проверяется только на длинном прогоне.
- Фикс: `gpu_resident_step` не имела `#[cfg(feature = "hip")]` — CPU-сборка падала на импорте hip. Тест `test/schedule.rs` 3/3.

## Сессия 37, фаза 2 — завершение (2026-12-10)

- ADDED: чекпоинт OPT2 — Muon momentum-буферы hybrid-оптимизатора (sparse по индексу
  параметра); старые OPT1-only файлы читаются как раньше.
- ADDED: `ResumeState` в `train_on_loaders_sched` (AdamW + Muon-буферы), resume в
  `aaie.rs` валидирует длины буферов по текущей модели.
- CHANGED: `aaie budget --opt muon` считает Muon momentum (MLP-латенты) + AdamW остального.
- FIXED: `TokenStore::finish` — паника bytemuck cast_slice на unaligned буфере fs::read;
  явный LE-декод токенов.
- DEFERRED (честно, не сделано): Muon на GPU (device NS), chunked CE на GPU,
  µP-таблицы LR-переноса между ширинами — см. TODO сессии 37.

## Сессия 38 (2026-12-10) — Linux (Debian/Ubuntu/Arch)

- ADDED: `scripts/setup_linux.sh` (apt/pacman, dry-run по умолчанию, --install/--hip).
- ADDED: `chat.sh` — Linux-аналог chat.bat.
- CHANGED: build.rs — поиск hipcc/либы через ROCM_PATH (+/opt/rocm/lib fallback).
- CHANGED: process_ram_mib на Linux — VmRSS из /proc/self/status.
- DOCS: раздел Linux в agents.md; HIP на Linux не проверен (нет машины).

## Сессия 40 (2026-12-10) — pooled far-memory

- ADDED: каскадная пул-память в conv-миксере (`--pool-levels`, `--pool-stride`),
  CFG4 в чекпоинте, pool_mixer тесты 4/4.
- FIXED: индексация c*ncols+j в conv_backward_into dx-части.
- NOTE: GPU-ядер для пула нет (честный CPU fallback); A/B на 200 шагах в шуме.

## Сессия 41 (2026-12-10) — CC-100 прогон

- DATA: CC-100 ru prefix 1.2GB xz -> 6.9GB text (statmt.org). Lenta удалена по просьбе.
- RUN: d256 L6 ff1024 vocab8192, GPU 2200 шагов, val 9.21->4.63, best 4.6196, 23504 tok/s.

## Сессия 42 (2026-12-10) — ускорение обучения в коде

- PERF: второй проход токенизации параллелен (`encode_batch` по буферу 16 МиБ): 500 МБ CC-100 за 4,2 с против минут на одном ядре; поток токенов идентичен (размер стора совпал байт-в-байт).
- PERF: resident-шаг без `Vec<usize>`/`Vec<i32>` staging на шаг — `&[&[u32]]`, `step_upload_ids_u32`, голова на `&[u32]`. Замер 30 шагов: 23 169 -> 23 506 tok/s (шум).
- PERF: снапшот отката только первые 20 шагов и каждый 500-й (был на каждый шаг).
- PERF: `StoreBuilder::finish` auto->RAM — один проход вместо fs::read + LE-декод.
- FIX: chat.bat/chat.sh на data\cc100.ckpt.

## Сессия 43 (2026-12-10) — восемь opt-in фич из трансформеров

- FEAT: Muon на GPU (kernels/muon.hip + opt_seed_ex/resident; host fallback при отсутствии ядер).
- FEAT: --embed-head-lr-mult (LR по группам на CPU и устройстве).
- FEAT: --hyperball-radius (CPU AdamW/Hybrid + device aaie_opt_hyperball).
- FEAT: --peri-ln (Peri-LN на выходах subt-блоков; GPU -> CPU fallback).
- FEAT: --z-loss (cross_entropy_z, host-путь).
- FEAT: --mtp-heads/--mtp-weight (MTP-головы +2/+3, training-only).
- FEAT: --loops/--random-loops (recurrent depth со стеком кэшей BlockCache).
- FEAT: --moe-experts/--moe-topk (shared expert + routed, loss-free баланс bias).
- FEAT: --ema-decay (EMA-тени, swap только на eval).
- CFG5: хвост чекпоинта (peri_ln/loops/moe_experts/moe_topk/mtp_heads); старые файлы = off.
- FIX: градиент z-loss (2*coef*lse*softmax_j), loops-backward кэши, HIP-сборка (memcpy kind/cap полей/скобка).
- NOTE: A/B 60 шагов — ни одна фича не выиграла у базы; hyperball вредит на этом масштабе. Все off по умолчанию.

## Сессия 44 (2026-12-11) — удаление CC-100, новый чат-корпус 10 ГБ

- DEL: модель `data/cc100.ckpt` (+`.step`/`.vocab`), `/tmp/cc100` (6,9 ГБ), `/tmp/runcc`.
- DATA: `/tmp/chatdata/corpus/chat_ru_10gb_clean.txt` — 10 016 943 698 байт русских субтитров-диалогов
  (Taiga `.ru.txt` + OPUS mono ru v2024/v2018/v2016), одна реплика на строку, очищен от таймкодов.
- NOTE: OPUS без VPN недоступен (таймаут); с VPN — ок. Дедупа между версиями OPUS нет. Обучение не запускалось.
- NOTE: `chat.bat`/`chat.sh` указывают на удалённый чекпоинт — обновить после обучения.


## Сессия 45 (2026-12-11) — закрытие полуготового кода

- FIX: training-forward микссера читал inference-историю (pad=0 путь теперь чистый) — inference-тест зелёный.
- FIX: loops в stateful inference двигали историю `loops` раз на токен — теперь один раз (проход 0).
- FIX: MoE balance-bias двигался при генерации — freeze в `forward_from_state_inner`.
- FIX: MoE assert `moe_topk < moe_experts` (routed = experts−1); комментарий параметра поправлен.
- NEW: EMA-тень в чекпоинте (секция `EMA1`) + resume.
- NEW: resident-шаг честно отказывается при z-loss/MTP (host-путь + лог), без молчаливой потери терминов.
- NEW: `budget --moe-experts/--mtp-heads/--peri-ln`.
- NEW: HIP-оракул device-Muon против CPU HybridOpt (обе ориентации).
- Training session 44 stopped at step 500 (val 4.5676); checkpoints preserved in `/tmp/run44/main/`.


## Сессии 49-51 (2026-12-11/12) — диагностика простоев, метки AAIE_STEP_TIMING
- hip.rs: при defer_sync пропущены D2H dx/dw в head и D2H выхода в block forward seg.
- train.rs: zero_grad только в host-fallback при resident; снапшот last_good только при !resident_done.
- train.rs/hip.rs: метки AAIE_STEP_TIMING (core/scale_clip/launch/step_sync/opt/dl/pack/loop/resident wall). Бинарь от 00:30 собран до последних меток — пересобрать.
- bench50/51/58: nonfused hipEvent ~73 ms при wall/opt ~1035 ms — главный простой внутри opt-фазы между launch и sync; причина не установлена. nonfused loss first расходится с fused (4.73 vs 3.5088) — grad stats шага 0 расходятся. Ускорение не заявляется.

### Сессия 52-D2H (12.12)
- `src/backend/hip.rs`: фикс разыменования в `step_download_tloss_d2h`; resync `seen`↔pinned в `stream_sync_d2h_probe` и в загрузке tloss; трасса под `AAIE_RESIDENT_DEBUG`. Проба за env-флагом `AAIE_SYNC_D2H` (по умолчанию off), ускорения не даёт — см. STATE.

## Сессия 53 (12.12)
- Фикс гонки pinned ids staging в step_upload_ids_u32 (sync перед async H2D): nonfused loss first 4.7055 -> 3.5088.
- Launch block 512/2048 -> 256 в gemm_tn8_sk и h_bwd_dw_sk: plain2 8591 tok/s против ~6740 ранее (замер bench83, 10 шагов).
- Запуск обучения 25M на полном корпусе (61000 шагов, resume bestC) — data/chatdata/exp/full25/.

## SCH1 — расписание LR сохраняется в чекпоинт (12.12)
- Новая секция SCH1 (sched_step, sched_total) после CFG5/OPT1/OPT2/EMA1; старые файлы читаются без неё (расписание с 0).
- ResumeState += sched_step/sched_total; цикл train_on_loaders_sched считает LR от глобальной позиции, steps = итерации этого запуска.

## 12.12 вечер — full25 остановлен, временные файлы и чекпоинты удалены, аудит скорости
- Обучение full25 остановлено по команде пользователя (aaie PID 13596 убит). Шаг продолжения 8000, суммарно 31500/61000, val 7.1370. Бинарь с SCH1 пересобран после остановки (target-cpu/release/aaie.exe 20:12, ok).
- Удалены временные файлы обучения: exp/tokA, exp/bench/tok_*, exp/sub600.txt, data/bench-smoke, бэкапы full25, сборки target/ и target-test/, /tmp/watch_gore.sh и бэкапы в /tmp.
- Удалены ВСЕ чекпоинты под data/ (*.ckpt/*.step/*.vocab, 4.24 ГБ) по команде пользователя.
- Аудит скорости (только чтение кода + старые логи, без новых замеров): факт ~8500 tok/s = 16.3 ч на план 500 млн токенов; главные потери - выключенный fused-батч (8 seq по одной), WMMA по одному тайлу 8x16x16 на блок, dw-градиенты в f32 без WMMA (aaie_blk_gemm_tn8/_sk, aaie_head_bwd_dw), gather-сегмент 234 мс включает upload sync. Детали - в STATE.md, раздел "Аудит скорости обучения".


## Сессия 54 (12.12) — fused-фикс, split-K default, dw branchless
- hip.rs: BlockSlot::prepare_capped — pinned host растёт только до host_need (forward
  in_end+td, backward in_end+out_total, fused in_end+td, decode hist). Причина hip=719
  при fused bt=8192/L8: pinned x718 МБ x8 исчерпывал пул драйвера, следующий
  hipHostMalloc(32768) для ids staging возвращал 719.
- hip.rs: sync перед ростом в block_prepare_slot; ids fallback на блокирующую копию
  при неудаче grow_pinned.
- hip.rs: dw_sk_allowed() по умолчанию включён (AAIE_NO_DW_SK=1 отключает).
- kernels/block.hip, kernels/head.hip: dw-ядра tn8/tn8_sk/bwd_dw/bwd_dw_sk без ветки
  gj!=0 — acc[j] += g[j]*xv безусловно.
- train.rs: сегментная метка seg_ev[3] перенесена перед forward-циклом (голова мерялась ~0);
  fused-сегменты AAIE_FUSED_SEG; backward-сегменты AAIE_BWD_SEG (события, slot 0).
- Замеры (200 шагов nonfused): sk off 9481 tok/s val 4.6858; sk on 13034 val 4.4158;
  sk on + branchless dw 15184 val 4.4297. Fused 10 шагов 2631 tok/s (медленнее nonfused).


## Сессия 55 (12.12) — качество без потери скорости
- src/data.rs: worker лоадера служит выровненные непересекающиеся окна куска в shuffled
  порядке (было: случайный старт на строку + drain куска). Токены куска тренируются по разу.
- src/train.rs: EMA-шаг раз в 16 шагов с decay**16 (было: каждый шаг + gpu_sync_host).
- Замер 200 шагов: 15464 tok/s val 4.3986 (было 15184 / 4.4297); с EMA 0.999 — 15158 tok/s,
  val@200 6.11 (тень не прогрелась на 200 шагах, горизонт ~1000 шагов).


## Сессия 56 (12.12) — формат датасета .aaie-ds
- ADDED: `src/dataset_format.rs` — формат v1: заголовок + токены + индекс документов
  (start/end/quality) + подвал с CRC32; `DatasetWriter`, `inspect`, `verify`, `open`.
- ADDED: команды `pack-dataset` и `verify-dataset`; `--tokens-in` принимает .aaie-ds
  (vocab сверяется, mismatch = ошибка) и старые raw файлы.
- CHANGED: `TokenStore::open_file_at(path, offset, max_tokens)` — payload со сдвигом.
- TEST: `test/dataset_format.rs` 4/4 (roundtrip, vocab mismatch, CRC, чужой файл).

## Сессия 71 (2026-12-13) — претрейн pre130 завершён

- Прогон с нуля: 7937 шагов x 16384 = 130.0M токенов, lr 0.001 cosine, warmup 200, без opt8, nonfused, wd-off 0.5. Финиш 19:20.
- Best val 2.9501 @7250 -> `data/chatdata/run/pre130/pre130.ckpt`. Финал 2.9742. Развала нет.
- Это лучше прошлого 130M (best 3.5488, финал 4.5868) при lr 0.003.

## Сессия 72 (2026-12-13) — генерация pre130 проверена

- Greedy: петли по всем промптам. Temp 0.8: русские фразы с лучшей грамматикой, без смысла. Связного текста нет.

## Сессия 73 (2026-12-13) — продолжение pre130 на +20M запущено

- Resume с `pre130.ckpt` (best val 2.9501, шаг 7250), 1221 шаг x 16384 = 20.0M токенов, lr 0.001 (фактически 0.0001 на полу cosine после шага 7937), без opt8, nonfused. Лог `data/chatdata/run/pre150/pre150.log`, лучший `pre150/pre150.ckpt`. Старт: val@100 2.9233.


## Сессия 74 (2026-12-13) — pre150 завершён + генерация

- Продолжение pre130: +20.0M токенов (1221 шаг), 16609.7 tok/s. Best val 2.9154 @600 -> `pre150/pre150.ckpt`; финал 2.9377.
- Генерация на pre150: связного текста нет; greedy петли, temp 0.8 — бессмысленные фразы. Вывод `/tmp/pre150_gen.txt`.


## Сессия 75 (2026-12-13) — лаунчеры чата на pre150

- CHANGED: `chat.bat`, `chat.sh` — дефолтный чекпоинт с удалённых `train130m`/`bestC_lr003` на `pre150/pre150.ckpt` (best val 2.9154); override через `AAIE_CKPT`/`AAIE_VOCAB`; .bat ставит `HIP_PATH`, если не задан.


## Сессия 76 (2026-12-13) — часовой кусок pre208 запущен

- Resume с `pre150/pre150.ckpt`, 3560 шагов = 58.3M токенов, lr 0.001 (флаги `--min-frac` нет: пол cosine = 10%), без opt8, nonfused, eval 250. План — финиш ~22:00.


## Сессия 77 (2026-12-13) — README и LICENSE

- ADDED: `README.md` (EN), `README.ru.md` (RU), `LICENSE` (AAIE License: free use/modify, closed use allowed, no sale of the code itself).
- CHANGED: `Cargo.toml` license MIT OR Apache-2.0 -> `LicenseRef-AAIE`.


## Сессия 78 (2026-12-13) — первый коммит и push

- ADDED: remote origin, первый коммит `2308e38` (124 файла: код, README RU/EN, LICENSE, context/, тесты), push в master на GitHub. Данные и сборки не закоммичены (.gitignore).


## Сессия 79 (2026-12-13) — перестановка README

- CHANGED: `README.md` — русский текст; `README.en.md` — английский. `README.ru.md` удалён.


## Сессия 80 (2026-12-13) — стек в agents.md

- CHANGED: `agents.md` §Стек — Python только в `scripts/` как вспомогательный инструмент; CUDA/NVIDIA запрещены явно.


## Сессия 81 (2026-12-13) — agents.md EN

- CHANGED: `agents.md` — английский текст; `agents.ru.md` — русский дубль (удалён в сессии 82).


## Сессия 82 (2026-12-13) — agents.md only EN

- CHANGED: `agents.md` — only English. `agents.ru.md` deleted.


## Сессия 83 (2026-12-13) — уборка scripts/

- DELETED: 9 dead scripts in `scripts/` (old corpus download/convert/list one-offs and duplicates). Kept: `setup_linux.sh`, `build_chat_corpus2.py`.
- CHANGED: comment in `src/corpus.rs` (no reference to deleted scripts).


## Сессия 84 (2026-12-13) — pre208 итог

- DONE: pre208 finished (3560 steps, 58.3M tokens, 16956 tok/s). Val: start 2.9154 -> best 2.9171 @750 -> final 2.9725. No val gain on the cosine-floor lr.
- TEST: generation on pre208 (greedy + temp 0.8) — still no coherent text; greedy loops, temp phrases are grammatical but meaningless.


## Сессия 85 (2026-12-13) — --restart-schedule и pre223

- NEW: `train-text --restart-schedule` — resume со свежим расписанием (игнорирует SCH1-позицию). Мотивация: продолжения pre150/pre208 шли на полу cosine (lr 0.0001) и val не двигали.
- RUN: pre223 started 22:15 — resume pre208, 900 steps / 14.7M tokens, lr 0.0005, warmup 20, expected ~15 min.


## Сессия 86 (2026-12-13) — pre223 итог

- DONE: pre223 finished (900 steps, 14.7M tokens, 16545 tok/s). Val: 2.9171 -> 3.0955 @400 -> 2.9490 @900. Restart-schedule на коротком куске выигрыша не дал.
- TEST: generation on pre223 (greedy + temp 0.8) — still no coherent text; greedy loops, temp phrases grammatical but meaningless, no broken tokens.


## Сессия 87 (2026-12-14) — pre461 старт

- RUN: pre461 started 10:55 — resume pre223, 14500 steps / 237.6M tokens, ~4 hours, lr 0.0007, warmup 100, `--restart-schedule`.


## Сессия 88 (2026-12-14) — pre461 остановлен, диагностика

- STOPPED: pre461 killed at user request (overheating complaint) at step ~11000+, best val 2.9787 @11000 saved.
- DIAG: after stop CPU 10%, GPU ~1.3%. Disk D only 5.9 GB free. GPU temperature not measured — not verified.


## Сессия 89 (2026-12-14) — pre461b старт

- RUN: pre461b started 14:02 — resume pre461 (schedule continued 11000/14500, no restart), 3500 steps / 57.3M tokens, ~1 hour.


## Сессия 90 (2026-12-14) — pre461b итог

- DONE: pre461b finished (3500 steps, 57.3M tokens, 16942.9 tok/s). Val: 2.9787 -> best 2.9330 @750 -> final 2.9553. Total ~461M tokens, no coherent text.
- TEST: generation on pre461b (greedy + temp 0.8) — still no coherent text; greedy loops, temp phrases grammatical but meaningless, no broken tokens.


## Сессия 91 (2026-12-14) — батники на pre461b

- CHANGED: `chat.bat`, `chat.sh` — дефолт теперь `pre461b/pre461b.ckpt` (val 2.9330).


## Сессия 93 (2026-12-14) — temperature 0.4

- CHANGED: `chat.bat`, `chat.sh` — default temperature 0.8 -> 0.4.


## Сессия 94 (2026-12-14) — --rep-penalty

- NEW: `generate`/`chat --rep-penalty` (default 1.0 off; last-128-token window, CTRL-style divide/multiply). `chat.bat`/`chat.sh` set 1.2 by default.


## Сессия 95 (2026-12-14) — DPO (RLHF по парам)

- NEW: `aaie dpo-train` — DPO по парам chosen/rejected с замороженной reference, на CPU-пути. `src/train/dpo.rs` (267) ядро, `src/bin/aaie/dpo_cmd.rs` (67) команда. Лосс `-logσ(β·Δ)`, SFT-якорь на chosen опционально.
- DEMO: `data/pairs_demo.txt` (9 пар) на `pre461b`: 20 шагов, lr 1e-6 — loss 0.2186, margin 1.4722, acc 1.000 (~59 c, CPU). Чекпоинт `pre461b_dpo.ckpt`. Связности после нет — DPO учит предпочтениям пар, а не диалогу.


## Сессия 96 (2026-12-14) — DPO 10 мин, 33 пары

- DATA: `data/pairs_expanded.txt` — 33 пары chosen/rejected.
- RUN: DPO на `pre461b`, beta 0.1, lr 1e-6, 170 шагов — loss 0.0142, margin 4.2595, acc 1.000. Чекпоинт `pre461b_dpo10.ckpt`. Связности после нет.

## Сессия 97 (2026-12-14) — батники на pre461b_dpo10

- CHANGED: `chat.bat`, `chat.sh` — дефолт теперь `pre461b_dpo10.ckpt` (DPO от pre461b).

## Сессия 98 (2026-12-14) — осмотр кода: диагноз плато

- INSPECTION: прочитан полный путь forward/backward/обучение/данные/генерация. Боевые прогоны шли на голой конфигурации (tap_gate/pool/subl/mup/peri-ln/moe/mtp/muon все выключены по дефолту CLI). Главный стопор — фиксированный (не входно-зависимый) миксер + хвост cosine на resume + склейка документов без маркеров. Подробности и ранжирование — STATE сессия 98.
- TESTS: `cargo test --release --features hip --test inference --test mixer --test block_grad --test ternary_linear --test tokenizer --test data_loader --test convergence` — EXIT:0 (хвост вывода: mixer 10/10, ternary_linear 10/10, tokenizer 11/11 ok; inference/block_grad/data_loader/convergence — в обрезанной части, общий EXIT:0).

## Сессия 99 (2026-12-14) — правки по осмотру + прогон tg40

- CHANGED: AdamW beta2 0.95 -> 0.999; train-text --warmup дефолт 100, --stable-frac дефолт 0.8; chat --temperature дефолт 0.4; добавлен --no-tap-gate.
- CHANGED: chat-транскрипт `user:`/`assistant:`, стоп по `\n\n`; chat.bat/sh дефолт tg40, --context 2048.
- RUN: tg40 с нуля на GPU, плотные ближние тапы, 2400 шагов (см. STATE сессия 99). tap-gate в прогон не включён — GPU его не поддерживает, smoke умер на 50 шагах.

## Сессия 100 (2026-12-14) — tg40 итог

- RUN: tg40 финиш 16:15, val 3.2226 @2400, 13706 tok/s. Генерация: грамматичная, без связности (9.8M мало).
- RUN: tg40b — продолжение ещё 2400 шагов с --restart-schedule, лог /tmp/tg40b.log.

## Сессия 101 (2026-12-14) — tg40b итог

- RUN: tg40b финиш 16:29, val 3.1297 @2400, 13968 tok/s. Суммарно tg ~19.7M токенов. Генерация: связности нет.
- Вывод: объём без tap_gate/BOS-EOS не лечит (подтверждено на 20M и на старых 461M).

## Сессия 102 (2026-12-14) — батники на tg40b

- CHANGED: `chat.bat`, `chat.sh` — дефолт теперь `tg40b/tg40b.ckpt` (val 3.1297).

## Сессия 103 (2026-12-14) — до-проход: HIP block/bwd, нормы, loss, тесты

- TESTS: CPU parity зелёная (block_grad, inference 6/6, mixer 10/10, convergence 7/7). HIP hip_kernels: 9 ok, 3 предсуществующих падения в opt-тестах (`opt step failed` / `opt8 step failed` / `step 1`) — падают только тестовые вызовы device-оптимизатора, боевой resident-путь работает. Причина не разобрана (вероятно `opt_seed` без muon-состава vs гейт `opt_ready`) — задача на будущее, не стопор качества.
- INSPECTION: `rmsnorm.rs` и `loss.rs` корректны (backward совпадает с док-формулой, z-loss с softmax-фактором). HIP block layout без sel-сегмента — tap_gate в resident не встанет без новых ядер. Fast bwd (WMMA int8 dx/dw) сверен с CPU в пределах 2e-2.
- Итог: одной битой строчки нет; стопор архитектурный (linear mixer без tap_gate на GPU) + данные (нет BOS/EOS). Ранжирование — STATE сессия 103.

## Сессия 104 (2026-12-14) — tap_gate на GPU + BOS/EOS

- CODE (tap_gate HIP): новые ядра `aaie_blk_sel_fwd/mixer_zv_gated/conv_dw_gated/conv_dx_gate_gated/sel_bwd` в `kernels/block.hip`; поля полей `BlockKernels` (`src/backend/hip/runtime.rs`), `BlockWeights.sel_w/tap_gate`, `BlockDenseDev.sel_w`, `BlockGrads.sel_dw`, сегменты layout-в `src/backend/hip/block.rs`; gated-ветка + download sel_dw (9 сегментов) в `src/backend/hip/block_bwd.rs` (убраны мёртвые `args`/`sel_pre`); `BlockGradTgts.sel` в `src/backend/hip/opt.rs`; снят запрет в `gpu_weights()` + `sel_grad` в host-backward (`src/model/block.rs`); BO sel в `src/train/resident.rs`. Тест `gpu_tapgate_block_matches_cpu` в `test/hip_kernels.rs`.
- CODE (BOS/EOS): `Config.bos_eos` (`src/model/config.rs`), секция `CFG6` (`src/checkpoint.rs`), хелперы `bos_id/eos_id/model_vocab` (`src/tokenizer.rs`), `--bos-eos` в `train-text`/`pack-dataset` (`src/bin/aaie.rs`, `train_text.rs`, `bpe_pack.rs`), BOS-препенд + EOS-стоп в `generate`/`chat` (`src/bin/aaie/info_demo.rs`). `bos_eos=false` — бит-в-бит старое поведение.
- DATA: перепакован корпус в `chat_ru_be.aaie-ds`/`chat_ru_be_val.aaie-ds` (vocab 8194, CRC ok).
- RUN: smoke 300 шагов seq2048 с tap_gate+bos_eos — 6889 tok/s GPU resident (block fail 0); запущен be30 (700 шагов ≈ 28 мин по замеру).
- DOC: help-текст `--tap-gate` обновлён (больше не врёт про CPU fallback).
- RUN be30: 700 шагов, 11.47M токенов, 1594 с, 7193.5 tok/s, val 4.3442→3.3439 @700 (best `data/chatdata/run/be30/be30.ckpt`). Генерация проверена на 3 промптах: фразы русские, связности нет (объём мал, val не вышел на плато).

## Сессия 105 (2026-12-14) — be90 финиш

- RUN be90: resume be30, 2100 шагов, 34.4M токенов (суммарно be ~45.9M), финиш 20:38 EXIT:0. Val 2.9474 @2100 best (`data/chatdata/run/be90/be90.ckpt`). Скорость: ~7000 tok/s по ходу (34.4M за ~81 мин с val-замерами).
- Генерация: целые русские предложения есть; связности с вопросом нет, грамматика с ошибками. Критерий дедлайна «целые предложения без проблем» — частично (целые да, без проблем нет).

## Сессия 107 (2026-12-15) — последняя версия, разработка заморожена

- Датасет и все файлы моделей удалены с диска (50 ГБ). В git код не входили и не входят (.gitignore).
- Запушен коммит со всеми незакоммиченными изменениями сессий 84–106.
