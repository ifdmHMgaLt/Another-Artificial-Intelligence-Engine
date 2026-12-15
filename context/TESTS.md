## Сессия 66 (2026-12-13) — генерация на C после 27.9M от A

Те же 4 фразы, greedy и temp 0.8, 80 токенов, GPU, `diag/C.ckpt` best val 3.3284 @1300:
- «Привет! Как дела?» greedy: петля «- Я не знаю.» x8. Temp: «- Не знаю. - Я не хочу... - Я и тебя люблю. - Маего, пожалуйста...»
- «Меня зовут Анна...» greedy: петля «Я не знаю.». Temp: «, в коммунистика. Я его тут работаю...»
- «Сегодня утром я пошла в магазин за» greedy: петля «- Я не знаю.». Temp: «- Не верится, что у тебя нет ни чего ты на самом деле...»
- «Вопрос: что такое солнце? Ответ:» greedy: «Я не знаю, что он не хочет с тобой поговорить.» + петли. Temp: «У коров от коларда, который обнаружил...»
Итог: связного текста нет. Лучше худшего чекпоинта 130M (петля «это это это»), хуже по смыслу не стало — русские фразы, но петли и бессмыслица. Вывод тот же: нужно ~500M токенов.

## Сессия 64 (2026-12-13) — A/B диагностика lr от чекпоинта шага 1750

500 шагов каждый, seq 2048, batch 8, eval каждые 100:
- A (lr 0.001): val 3.5488 -> 3.3624 @100 -> 3.3824 @500. Пик на шаге 300: 3.9735 (шум val +/-0.3).
- B (lr 0.003): val 3.5488 -> 3.8174/4.1432/3.8154/3.8714/3.8612. Всюду хуже базы.
Генерация обоих: связного текста нет. Файлы: `data/chatdata/run/diag/A.ckpt`, `B.ckpt`.

## Сессия 63 (2026-12-13) — генерация: лучший vs худший чекпоинт 130M

Оба чекпоинта, 4 русские фразы, greedy и temp 0.8, 80 токенов, GPU. Полный вывод: `D:\Trash	mp\ckpt_test_out.txt` (скрипт `/tmp/test_ckpts.sh`).
- BEST шаг 1750 val 3.5488 (`train130m.ckpt`): greedy почти везде `- Да.` петлёй; temp 0.8 даёт русские слова и короткие фразы, но смысл рвётся («Оставайся на меня», «ты была моей женой и примаску как они забрали брата»). Связного текста нет; на фразе про солнце greedy дал почти связные реплики («я не могу поверить, что ты меня не заметил»), но без ответа по сути.
- LAST шаг 7500 val 5.7186 (`train130m.ckpt.step`): хуже. Greedy — петля «это это это ... важно» на всех фразах; temp 0.8 — обрывки с повторами «это это это».
Вывод: связного текста нет ни в одном. Лучший ближе к языку (разнообразие слов), худший деградировал сильнее. Val тут совпал с качеством генерации.

## Сессия 62 (2026-12-13) — итог обучения 130M

- Процесс завершился штатно. Best val 3.5488 @1750. Финал val 4.5868 @7937.
- Генерация на чекпоинте НЕ проверена.

## Сессия 61 (2026-12-13) — старт обучения 130M

- Процесс жив (PID 18028), GPU путь выбран (RX 7600), первый best: val 4.0468 @ step 250. Длинный val ещё не проверен.

## Сессия 60 (2026-12-13) — seq 2048 A/B

- HIP `cargo check/build --release --features hip --all-targets` ok.
- A/B 200 шагов batch 8 × seq 2048 nonfused `.aaie-ds`: EXIT:0, 16670 tok/s, val@100 4.1956, val@200 4.0514, `loss first 9.2319`. База seq1024 (сессия 57): 15471 tok/s, val@200 4.1991. Скорость не упала; качество коротким прогоном не доказано (окна и число токенов другие).
- `hip_kernels`/mixer-тесты после смены dilations НЕ гонялись.

## Сессия 59 (2026-12-13) — разрез train/model/corpus/bin

- HIP `cargo check/build --release --features hip --all-targets` ok.
- Дым 10 шагов nonfused `.aaie-ds`: EXIT:0, `loss first 9.2150`, val loss first 9.2202. Биты те же.
- `hip_kernels` после разрезов НЕ гонялся (предсуществующие красные opt-тесты сессии не проверялись).

## Сессия 58 (2026-12-13) — разрез hip.rs

- HIP `cargo check/build --release --features hip --all-targets` ok.
- Дым 10 шагов (nonfused, `.aaie-ds`): EXIT:0, `loss first 9.2150`, val@10 5.4728. Битовой паритет с до-реза цел.
- `hip_kernels` после разреза НЕ гонялся.

## Сессия 57 (2026-12-13) — .aaie-ds загрузчик

- HIP-сборка ok. `data_loader` 9/9, `dataset_format` 4/4 (`--test-threads=1`).
- `verify-dataset` на упакованном корпусе: train crc 0x0e8d7ba8, val crc 0xdc217477, оба ok.
- Дым 200 шагов nonfused `.aaie-ds`: 15471.2 tok/s (база flat 15464), val@200 4.1991. Quality окон с границами не проверено длинным прогоном.


## Сессия 48 (2026-12-11) — reuse токенов + прогон C

- Batch-замеры на дыме (60 шагов): batch 8 = 7048, batch 16 = 7058, batch 32 = 6556 tok/s. Большой батч не ускоряет.
- `--tokens-in` reuse60: мгновенный старт, новых token-файлов не пишет, exit 0.
- Прогон C (1600 шагов, полный корпус, lr 0.003): val 3.5638 -> 3.3505 @1600 монотонно вниз после шага 400, развала нет. `inspect`: 59 тензоров конечны, embed absmax 14.13.
- `generate` C T=0.9 seed 42: русские слова без связности, не хуже B. Greedy: пустой new text.

## Сессия 47 (2026-12-11) — A/B lr resume с best@750 на sub600

- A lr 0.01, 2000 шагов cosine: val 4.9922 → 3.7746 @2000, без развала. B lr 0.003: → 3.6720 @1800 (финал 3.6807). Разница внутри шума ±0.1 — lr не выбран.
- `generate` обоих при T=0.9 seed 42: русские слова без связности (как у best@750 сессии 46).
- Развал сессии 46 (6000 шагов cosine) коротким прогоном не воспроизведён — причина по-прежнему не установлена.

## Сессия 46 (вечер) — тест лучшей модели 25.3M

- `inspect data/chatdata/run/best.ckpt` (шаг 750): 59 тензоров, все конечные, absmax embed 5.12 / head 5.46. `best.ckpt.step` (шаг 6000): absmax embed 28.1, mixer до 6.8 — веса разнесло, NaN нет.
- `generate` «Привет, как дела?» --d-model 512 --n-layers 8 --d-ff 2048: greedy — повтор «я не знаю»; T=0.9 seed 42 — русские слова без связности. CPU и GPU при seed 42 дали одинаковый текст (паритет).
- Причина роста val после 750 не установлена. Ускорение deferred-loss по-прежнему не заявлено (9207 -> 9213 tok/s на дыме — шум).

## Сессия 32 — мультиарх

- Компиляция всех 9 арх (gfx1100/1101/1102/1200/1201/942/950/90a/908): OK, HIP SDK 7.2.
  WMMA-интринсика не селектится на gfx1200/gfx1201 — там и на CDNA работают скаляры.
- HIP `hip_kernels` на RX 7600 (gfx1102), **мультитаргетная сборка**: 11/11, без SKIP.
- Детект устройства: оффсеты hipDeviceProp_t замерены пробой на живом драйвере
  (warpSize@276, gcnArchName@396) — хидерный расчёт (308/1160) врал. Валидация значений
  в коде обязательна: левые данные = «неизвестное устройство» = CPU-fallback.
- RDNA4/CDNA на железе: не проверено.

# TESTS
## Сессия 26 — новые/обновлённые тесты

- `test/block_grad.rs` (новый): FD-проверка градиента модели по embedding-строке через все
  блоки; ловил баг маршрутизации dh. 1/1 ok.
- `test/ternary_linear.rs`, `test/quant_activations.rs`: эталоны умножены на effective_scale()
  (γ-семантика). 10/10 и 9/9 ok.
- HIP `hip_kernels` 11/11 последовательно (`--test-threads=1` обязателен: тесты делят env).

# TESTS
## Сессия 27 — token_store
## Сессия 28
## Сессия 29
## Сессия 30
## Сессия 31 — resident-правки

CPU набор: все зелёные. HIP `hip_kernels`: 11/11 (`--test-threads=1`).
Дым GPU (d512 L8, 30 шагов, Lenta-префикс): loss 6.12, val 6.17, 3303 tok/s (без ускорения — загрузки не были главным тормозом).
Generate из нового чекпоинта без флагов размера: та же модель d512 L8 F2048, вывод совпал с явными флагами (CFG1 работает).
arch_bench 60 шагов: var-dist far 0.1099 / near 0.1970; multikey conv 3.4625 / attn 3.1936 (оба слабые); noisy d128 conv 1.7117 / attn 1.8709.

 — большая модель

Дым GPU 60 шагов d512 L8 F2048: loss 9.37→6.29 val, 3441 tok/s.
Resident-диагностика (`AAIE_RESIDENT_DEBUG`) добавлена в `gpu_resident_step`,
молчания на шагах 0–2 не было — откатов нет.

 — пробы архитектуры

`arch_bench` (не юнит-тест, бенчмарк): copy d=8..128 — обе раскладки 0.0000;
d=384 far 0.0150 против near 0.2776; induction conv/attn — 0.0000.
Случайный уровень 3.87. Вывод: дальние тапы работают; память не узкое место.

 — память и окно

- `test/mixer.rs`, `test/window_attn.rs`, `test/checkpoint_migration.rs` (обновлён под новые тапы),
  `test/inference.rs` — зелёные.
- HIP `gpu_fused_block_matches_cpu`: дальние тапы в тесте вынесены за окно 512,
  допуск 1e-4 сохранён. HIP 11/11.



- `test/token_store.rs` (новый, 5 тестов): RAM range reads; file range reads ==
  RAM data (100k токенов); auto small→RAM / big→file при бюджете 1 МиБ; RAM-режим
  не пишет файлов; open_file roundtrip + ошибка при размере не кратно 4.



- 2026-12-09 (сессия 24): `corpus` 12/12 ok (txt/gzip/jsonl/parquet plain+dict, snappy+gzip+uncompressed, шарды, бюджет). HIP build ok. Живьём: `bpe` и `train-text` по parquet-фикстуре и jsonl — ок.

- 2026-12-09 (сессия 20): `checkpoint_migration` 2/2 ok; `inference` 6/6 ok (фикс лит. окна под reach 256); `mixer` 10/10 ok; `convergence` ok.

Прогон: `cargo test` и `cargo test --features hip` (Windows, rustc 1.100.1, RX 7600 / HIP SDK 7.2.3).
Замеры скорости — только на `--release` (debug в 18 раз медленнее, см. STATE.md).

## Результат последнего прогона (сессия 23, 2026-12-09)

- `hip_kernels`: 11/11 passed (добавлены gpu_opt8_step_matches_cpu_quantized_reference
  и gpu_opt8_stable_over_steps; env AAIE_OPT8 чистится в f32-тесте).
- WMMA-формы (16,32,128) и (8,16,16) в gpu_ternary_gemm_matches_cpu — побитово.

## Результат последнего прогона (сессия 21, 2026-12-09)

- HIP build (`target-cpu`, `--features hip`): ок.
- `hip_kernels`: 9/9 passed.
- `convergence`, `inference` 6/6, `mixer` 10/10, `checkpoint_migration`: ok, `--test-threads=1`.
- Прогон 200 шагов: 32 028.6 tok/s; val 34.9637 -> 6.7275.
- GPU util в этой сессии отдельно не измеряли.

## Результат последнего прогона (сессия 14, 2026-12-09)

```
unittests src/lib.rs           2 passed   (rng)
unittests src/bin/aaie.rs      0 passed
test/convergence.rs            7 passed
test/data_loader.rs            9 passed
test/inference.rs              6 passed
test/interpretability.rs      13 passed
test/mixer.rs                 10 passed   (+3: входно-зависимый гейт тапов)
test/window_attn.rs            6 passed   (новый: память по окну)
test/quant_activations.rs      9 passed
test/speculative.rs            6 passed
test/ternary_linear.rs        10 passed
test/tensor_ops.rs             7 passed
test/tokenizer.rs             11 passed
------------------------------------------
cargo test                    96 passed, 0 failed

test/hip_kernels.rs            9 passed   (только с --features hip)
------------------------------------------
cargo test --features hip    103 passed, 0 failed
```

`cargo build --all-targets` — 0 предупреждений.

## Сессия 14: новые GPU-тесты

- `gpu_backward_input_matches_cpu` — `dx = dy·W_q` побитово равен CPU на 7×16×384, 64×256×128,
  512×256×128.
- `gpu_gemm_tn_matches_cpu` — `dW = dyᵀ·x` побитово равен CPU на 7×9×13, 64×256×128,
  **512×8192×128** (голова). Именно он поймал FMA-расхождение на 1.9e-6 (исправлено
  `-ffp-contract=off`).

## Сессия 14: проверки на железе (не тесты, а прогоны)

- Обучение CPU vs GPU с одним seed: loss и val **совпадают до последнего знака**
  (batch1/seq512: 2.7959; batch8/seq64: 2.8477).
- `chat --device cpu` и `chat --device gpu` с seed 5 дают одинаковый текст (путь без слитой головы).
- **Сессия 15:** `gpu_fused_head_matches_cpu_pipeline` — слитая голова против полного CPU-конвейера
  (quantize → logits → CE → dx, dW), допуск 1e-4 от масштаба, потому что softmax на карте свой.
  Сквозной прогон: loss на шаге 1 совпадает точно (38.6713), val после 300 шагов 2.7959 (CPU)
  против 2.8018 (GPU).
- 87% времени GPU-пути — `sync`; копии ~2 ГБ/с (см. STATE.md). Поэтому GPU ≈ CPU по скорости.

**Не проверено:** GPU на d256+ и на seq 1024+; нет device-резидентного шага, поэтому
утверждать что-то о пределе скорости на этой карте пока нельзя.

Сессия 11 распараллелила горячие циклы (ternary GEMM, backward через троичные веса, softmax,
AdamW, упаковка тритов). Отдельных тестов на параллельность нет — вместо них регрессия чисел:
прогон 600 шагов с `--eval-every 150` дал те же val 3.9903 / 3.8978 / 3.7912 / 3.6908, что и до
оптимизации, то есть порядок сумм не изменился. Все 96 тестов (100 с `hip`) зелёные.

Сессия 10 добавила `test/window_attn.rs`: пошаговый инференс побитово равен батчевому,
влияние за пределом окна отсутствует, `W = 1` сводится к `W_o·W_v·x`, `reset_state` очищает окно,
градиенты `W_q/W_k/W_v/W_o/b` сходятся с конечными разностями, `window = 0` отвергается.

Сессия 9 добавила в `test/mixer.rs` три теста гейта тапов: при `u = 0` выход побитово равен
обычной свёртке (`sel_w = 0` ⇒ `2σ(0) = 1.0`), пошаговый инференс побитово равен батчевому при
ненулевом `sel_w`, и градиент `sel_w` сходится с конечными разностями.

## Что проверяют файлы

**tokenizer** — lossless round-trip (ASCII, кириллица, эмодзи, невалидные границы, пустая строка);
`vocab_size == 256 + merges.len()`; обучение останавливается, когда нет повторяющихся пар;
сжатие >2x на обучающем корпусе (и при этом decode == исходные байты); детерминизм обучения;
`save`/`load` даёт те же кодировки; битый файл отвергается; `encode_batch` == одиночное кодирование;
пустой вход → пустой выход; `pretokenize` покрывает вход ровно (конкатенация чанков == вход, нет
пустых чанков); каждый id слияния соответствует конкатенации байтов своих частей.

**data_loader** — формы батча и сдвиг targets (`target[j] == input[j+1]` внутри окна, последний
target — следующий токен датасета); окно действительно непрерывно (поиск в исходном потоке);
одинаковый seed → одинаковые батчи; разные seed → разные; поток не иссякает на эпохах (20 батчей
при `batches_per_epoch = 4`); `Drop` завершает воркер; короткий датасет отвергается паникой;
`Dataset::from_text` == `bpe.encode`; `input_ids`/`target_ids` дают `usize`.

**mixer** (сессия 7) — Адамар самообратен с точностью до `d`; пошаговый forward побитово (`assert_eq!`)
== батчевый; токен дальше `o_max=16` не меняет выход, а соседний меняет; FD-проверка backward по
`gate_w`, `val_w`, `gain`; размер окна не зависит от длины (1 / 5 / 30 токенов); `reset_state` очищает
все тапы; `d_model=12` отвергается (нет степени двойки → нет Адамара).
**inference** — пошаговый forward == батчевый, генерация == argmax-цепочка, снапшоты, размер окна.
**speculative** — lossless при любом draft, полное принятие для draft=target, обрезка по max_new.
**convergence** — loss падает на toy-задаче, чекпоинт round-trip.
**interpretability** — статистика/JSONL/occlusion/HTML.
**quant_activations**, **ternary_linear**, **tensor_ops** — как в сессиях 1–2.

**hip_kernels** (сессия 4, только на железе) — GPU W1.58A8 GEMM против `cpu::ternary_gemm_int8` для
`4x8x64`, `1x3x128`, `7x16x384`: **побитовое** совпадение (worst |diff| = 0.0); GEMM честно
отказывается от `cols % 4 != 0` и отдаёт работу CPU; `dispatch::describe_ternary_gemm()` начинает
с `hip::`, `device_label() == "AMD RDNA3 (gfx1102)"`. Без устройства тесты печатают `SKIP` и выходят.

## Найденные тестами баги

Сессия 1 (исправлены): нет `Δ_j` в чанковом скане; неверное правило цепи для `a = exp(Δ·A)`;
`stats_json` усреднял по выжившим при NaN.
Сессии 2–3: багов не найдено — код писался вместе с тестами.

## Ручные прогоны (не тесты, но проверено)

```
aaie bpe D:/tpas/aaie-data/corpus.txt --vocab 512 --out ... --encode "троичные веса и селективный скан"
  -> 512 tokens, 41447 tokens на 88177 байт (2.13 bytes/token), train 1.207 s,
     encode 19 ids, decode вернул исходную строку.

aaie train-text ... --steps 20 --batch 4 --seq-len 48
  debug:   467.5 tokens/s, loss 20.1587 -> 9.0832
  release: 8534.6 tokens/s, loss тот же (детерминизм)
```

## Баги, найденные при первом запуске на GPU (сессия 4, исправлены)

1. **Ширина wavefront.** Ядра сводили суммы `__shfl_down(..., 64)`, а `hipInfo` показывает
   `warpSize: 32` — на RDNA3 по умолчанию wave32. Результат GEMM расходился с CPU на ~150.
   Ядра переведены на 32 дорожки (блок 32 потока) — во всех трёх `.hip`.
2. **Индексация троичных кодов.** Ядро читало `codes` как `u32` (16 тритов), а `TernaryWeights`
   пакует 4 трита в байт. Исправлено на `unsigned char*`, один байт ↔ один `int32` из 4 активаций.
3. **`-ffast-math`.** Деление `acc / scale` превращалось в умножение на обратное → расхождение
   в последнем бите с CPU. Флаг убран из `build.rs`, тест требует побитового равенства.
4. **Формат выхода `hipcc --genco` в HIP 7.2 на Windows** — это `__CLANG_OFFLOAD_BUNDLE__`, а не
   ELF; `hipModuleLoad` требует распакованный объект. `build.rs` теперь вызывает
   `clang-offload-bundler` при обнаружении магии бандла.
5. **STL/MSVC.** clang 21 из SDK 7.2 несовместим с STL MSVC 14.52 (`STL1000`, конфликт
   `isgreater`). Лечится `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH
   -Xclang -fno-cuda-host-device-constexpr` (только на Windows, отключается
   `AAIE_NO_HIP_WORKAROUNDS=1`).
6. **`sdot4` недоступен на gfx1102.** `__builtin_amdgcn_sdot4` закрыт фичей `dot1-insts`, а
   принудительное `+dot1-insts` заставляет clang выдать **пустой модуль** (`amdhsa.kernels: []`)
   без ошибки. GEMM переписан на переносимый int8-MAC.

## Сессия 8: что проверено после AVX2 и смены тапов

```
cargo test                    87 passed, 0 failed
cargo test --features hip     91 passed, 0 failed   (4 GPU, побитово)
оба билда — 0 предупреждений
```

- `fast_dot_matches_the_scalar_dot_exactly`: длины 1/7/31/32/33/64/100/512, случайные байты,
  плюс `[-128;1024]·[-1;1024] = 131072` и `[127;1024]·[1;1024] = 130048` (насыщения нет).
- f32-путь обучения после правки `backward_input` дал val 5.3408 — ровно как до правки, то есть
  порядок сложений действительно не изменился.
- Замеры CPU (release): `bench-gemm 512×512×1024` 49.90 → 10.05 ms/iter (×4.96);
  `train-text --a8` 16 503 → 20 627 tokens/s; `train-text` f32 10 394 → 10 686 tokens/s.
- A/B тапов (f32, 60 шагов): `1,2,4,8,16,32` → 5.3408; `1,2,3,4,6,8` → 5.3678; `1,2,4,8,16,24` → 5.4031.

## Сессия 7: что проверено после удаления SSM

```
cargo build --all-targets                0 предупреждений
cargo build --all-targets --features hip 0 предупреждений
cargo test                               86 passed, 0 failed
cargo test --features hip                90 passed, 0 failed   (4 GPU, побитово)
```

Обучение на реальном корпусе (release, тот же val-сплит):

```
CPU  --steps 60         : loss 20.7941 -> 5.0846, val 5.3013 @60, 10 394 tok/s, 100 288 параметров
GPU  --steps 8 --a8     : val 10.3805 @8, 8 714 tok/s, 560 HIP-вызовов, sync 94% времени
```

Старая Mamba-2 на том же прогоне давала val 5.0166 при 127 944 параметрах и 10 906 tok/s. Это
**один прогон**, не ablation: разница в val (≈6%) может быть внутри разброса конфигов.

Ручной прогон (тот же): `aaie info` печатает `architecture : causal dilated conv + Hadamard channel
mix (no attention, no SSM)`, `dilations=[1,2,4,8,16]`, `window / layer : 512 floats (16 tokens)`.

## Сессия 6: что проверено (A/B и ручные прогоны)

Побитовые тесты GPU не менялись и остались зелёными после перехода на async-транспорт —
это и есть доказательство, что новый путь не испортил результат:

```
cargo test                    89 passed, 0 failed
cargo test --features hip     93 passed, 0 failed   (4 GPU, побитово)
оба билда — 0 предупреждений
```

**A/B двух транспортов в одном бинаре** (`AAIE_HIP_SYNC=1` = старый синхронный путь):

```
bench 256×256×256         : async 0.416 ms/iter   sync 0.406 ms/iter
bench 512×512×1024        : async 1.380 ms/iter   sync 1.421 ms/iter
train-text --a8 (60 шагов) : async 3.19 s (9645 tok/s)   sync 3.23 s (9521 tok/s)
```

→ разница в пределах шума. Гипотеза «async ускорит» **опровергнута замером**, а не рассуждением.
Loss/val в обоих режимах совпадают до последнего знака.

**Точка перехода CPU↔GPU** (per-GEMM, release, один прогон на форму):

| форма | GPU ms | CPU ms | быстрее |
|---|---|---|---|
| 64×128×64 | 0.245 | 0.138 | CPU 1.8× |
| 64×64×128 | 0.242 | 0.118 | CPU 2.0× |
| 64×512×64 | 0.344 | 0.522 | GPU 1.5× |
| 128×256×256 | 0.331 | 1.704 | GPU 5.2× |
| 256×256×256 | 0.369 | 3.421 | GPU 9.3× |
| 512×512×1024 | 1.374 | 51.15 | GPU 37× |

**Best-чекпоинт (ручная проверка):** `--save-best` сохранил на step 40 (val 5.9647), перезаписал на
step 60 (val 5.0166); `aaie inspect` прочитал 25 тензоров и tag `best-val5.0166-step60`.

## Баги, найденные в сессии 5

1. **Подпись ядра врала.** `describe_ternary_gemm()` читала `device_ready()`, а не исполненные
   вызовы, поэтому `train-text` печатал `hip::…`, хотя обучение шло f32-`forward` и GPU не выполнил
   ни одного GEMM. Нашлось на замере: `hip gemm phases: no device active` рядом с `hip::…`.
2. **Порядок аргументов ядра** после упаковки трёх копий в одну: передал `codes` первым вместо
   `acts` (сигнатура `(acts, codes, scales, out, tokens, rows, cols)`); расхождение с CPU 83.59.
   Нашёл `gpu_ternary_gemm_matches_cpu` — единственная причина, почему это не уехало в отчёт
   как «оптимизация».
3. **Тест считал чужие вызовы.** `hip::stats()` процесс-глобальный, а тесты в одном бинаре идут
   параллельно (`calls` был 7 вместо 4) — тест переписан на дельту счётчиков.

## Сессия 5: что добавлено в тесты

- `gpu_reused_buffers_stay_exact`: четыре формы подряд (`7x16x384 → 1x3x128 → 5x9x64 → 2x16x384`),
  т.е. рост и переиспользование персистентных буферов; каждая сверяется с CPU **побитово**.
  Проверяет и то, что счётчики фаз тикают (`calls`, `kernel_ns`, байты H2D/D2H).
- `validation_loss_is_measured_on_held_out_batches`: val-замер на step 0, каждый `eval_every` и
  обязательно на последнем шаге; значения конечны и положительны.

## НЕ проверено (важно!)

- **Скан и RMSNorm на GPU**: ядра компилируются и грузятся, но из Rust не вызываются; поведение
  на железе не проверено ни разу.
- **Popcount-ядро** (`aaie_ternary_dot_popcount`) не вызывалось.
- **Профилировщика нет** (RGP не установлен, `rocprof` только Linux): все цифры — `Instant` вокруг
  вызовов, разброс между прогонами ~8%.
- **GPU всё ещё медленнее CPU** на модели 127k параметров: ~9.2–9.6 тыс. vs 10 906 tokens/s
  (`--a8`, release). Причина измерена: слои модели дают ~0.5 M trit-умножений на вызов, а переход
  CPU→GPU — около 1 M (см. таблицу выше). Не «ядро плохое»: на 512×512×1024 GPU в 37× быстрее.
- Качество на реальном тексте не оценивалось: 60 шагов на 127k-параметровой модели — проверка
  пайплайна, а не обучение. Val-loss теперь есть, но held-out данных всего 8.8 KB.
- Нет тестов подсистем, которых ещё нет: `lora`, `bench_custom`.

**hip_kernels::gpu_opt_step_matches_cpu_adamw_and_pack** (сессия 19) — device AdamW + pack
против CPU-референса на случайных данных: latents/m/v в допуске 1e-5..1e-6, коды/planes
совпадают, флипов тритов не было (допуск 0.2%). Запуск: `cargo test --release --features hip
--test hip_kernels gpu_opt_step -- --test-threads=1`.

## Сессия 22: `schedule` 3/3 ok (wd константен при off=0, резка ровно на шаге доли, lr не меняется). Плюс фикс предсуществующего бага: `gpu_resident_step` без `#[cfg(feature = "hip")]` не давала собраться CPU-сборке; теперь CPU-тесты собираются.

- Session 32: HIP 11/11 fast path (tol 2e-2) and AAIE_REF_BWD=1 bit-exact; CPU suite green.


## Session 33
- HIP hip_kernels 11/11 fast (tol 2e-2) and AAIE_REF_BWD=1 (bit-exact), --test-threads=1.
- CPU suite (target-test, no hip): all green.
- Smoke fused vs per-seq 30 steps on /tmp/lenta_small.txt (fast): fused val@30 5.8955,
  per-seq val@30 6.7208; hipEvent median ~525 ms fused vs ~550 ms per-seq (no speedup
  claimed at this scale). Grad accum smoke AAIE_GRAD_ACCUM=4 3 steps: val 8.30 (learns).
- Debug helpers added under AAIE_RESIDENT_DEBUG only: opt_grad_stats/opt_grad_stats_per,
  debug_dev_stats, block_seg_named (not on the hot path).

## Session 37, фазы 1–2

- CPU (release): `phase2` 7/7 (ортогонализация, маска Muon, HybridOpt той-сходимость,
  tied градиент, chunked CE == полный CE, µP-масштаб, OPT2 round-trip Muon-состояния
  + чтение OPT1-only файла как `muon_opt=None`). Старые suites после фазы 2 зелёные:
  act_relu2 4/4, schedule 3/3, subln 2/2, mixer 10/10, window_attn 6/6,
  checkpoint_migration 2/2, convergence 7/7.
- HIP (gfx1102, RX 7600): пересборка после фазы 2 ок; `hip_kernels` 11/11
  (`--features hip --test-threads=1`).
- Budget: `aaie budget --opt muon` на дефолтах — optimizer 129.3 MiB (adamw 193.3 MiB).
- A/B wall-clock Muon vs AdamW (CPU, дефолтная модель d512 L8 f2048, lenta 400 КБ,
  vocab 512, batch 4, seq 128, lr 3e-3, warmup 5, 30 шагов, чередование):
  adamw 31.72 с и 32.69 с; muon 129.18 с (вторая пара оборвана таймаутом).
  Loss: adamw 6.4639→4.6500, muon 6.4639→4.6634. Host-Muon ~4× медленнее по шагу
  на этом конфиге — NS (16 матриц/шаг) доминирует; один вызов orthogonalize
  512×2048 (5 ит.): 2.76 с до параллелизации → 0.183 с после. Качество не оценивается.

## Session 38 (Linux)

- `cargo check --target x86_64-unknown-linux-gnu --release --all-targets` — ok.
- `cargo check --target x86_64-unknown-linux-gnu --release --features hip` — ok
  (Rust-сторона; hipcc на этой машине нет, ядра не компилировались).
- `bash -n scripts/setup_linux.sh chat.sh` — ok; dry-run setup_linux.sh — ok.
- НЕ ПРОВЕРЕНО: HIP-сборка и hip_kernels на живом Linux/ROCm.

## Session 40 (pool memory)

- pool_mixer 4/4: zero-init == plain (побитово), каузальность, stepwise == batched,
  finite-difference по gate/val/dx.
- mixer 10/10; convergence, checkpoint_migration, phase2, window_attn, act_relu2,
  schedule, subln, block_grad — ok.
- inference::greedy_generation_matches_the_argmax_chain — FAILED и без правок
  (предсуществующий регресс, seed 202).
- hip_kernels 11/11 (gfx1102, --test-threads=1).

## Сессия 42 — ускорение обучения

- HIP `hip_kernels` 11/11 (gfx1102, --test-threads=1) после смены сигнатур головы на &[u32].
- CPU-наборы: pool_mixer 4/4, phase2 7/7, checkpoint_migration, convergence, mixer 10/10,
  window_attn, act_relu2, schedule, subln, block_grad — все зелёные.
- Замер GPU 30 шагов d256 L6 (20 МБ префикс): 23 169 -> 23 506 tok/s, val 5,3828 -> 5,3695 (шум).
- Замер токенизации 500 МБ: 4,2 с; токен-стор 403 644 692 + 47 495 152 байта — идентичен до/после.
- Предсуществующий FAILED inference::greedy_generation_matches_the_argmax_chain не трогался.

## Сессия 43 — opt-in фичи (8 пунктов)

- features8 7/7: z-loss FD (analytic vs центральная разность), hyperball norm, Peri-LN FD через embedding,
  loops=2 FD через embedding (стек BlockCache), MoE FD + router ненулевой, MTP aux конечен и двигает grads,
  CFG5 round-trip + restore.
- CPU-набор (19 test-файлов, без inference) — все зелёные. features8 зарегистрирован в Cargo.toml.
- HIP hip_kernels 11/11 (gfx1102, --test-threads=1) после HIP-правок.
- A/B CPU 60 шагов d128 L4: base 5.1483; z 5.154-5.158; lrmult 5.2338; hyperball 8.28/5.34/5.87 (хуже);
  peri 5.1762; loops2 5.1636; rloops 5.1808; moe 5.1496; mtp 5.1814. GPU-дым 40 шагов: muon 5.8575 vs adamw 6.1917.
- Не проверено: device-Muon оракул vs CPU orthogonalize; длинный A/B любой фичи; budget под новые параметры.

## Сессия 44 — чат-корпус (без обучения)

- Taiga archive sha256 = `aca224d549aba7eda101320f64e110509206fa7dccabbfc953a8cf61ef4be371` — совпал с прошлым заходом.
- `gzip -t` OK для OPUS v2024 (после перезакачки), v2018, v2016. Размеры = content-length сервера.
- Финальный файл: 10 016 943 698 байт; `grep` таймкодов в начале строки = 0; `grep '-->'` = 0.
- Сборка лога: FINAL bytes=10017012329 docs=3650407 lines=190477370 (до финальной чистки двух проходов).
- Не проверено: качество после обучения (обучение не запускалось); доля дублей между версиями OPUS не измерена.


## Сессия 45 — доработка

- CPU `cargo check --release --all-targets`: 0 warnings. HIP check (gfx1102): 0 warnings.
- `features8` 7/7; `inference` 6/6; `mixer` 10/10; `pool_mixer` 4/4; `phase2` 7/7.
- HIP `hip_kernels` 12/12 (`--test-threads=1`): новый `gpu_muon_matrix_matches_cpu_hybrid` —
  худшая разница латентов 4.8e-7 (13×41) и 2.4e-7 (41×13) при масштабе ~5.7; momentum-буфер ≤1e-6.
- `budget` без флагов: параметры 25289216 (как раньше); `--moe-experts 4 --mtp-heads 1 --peri-ln`: 79835648.
- Не проверено: длинный A/B фич сессии 43; loops=2 stateful-vs-batched на уровне теста (семантика правки — проход 0 один раз двигает историю, сделан по коду, отдельного теста нет).


## Сессии 49-51 — замеры простоев (тесты не запускались)
- bench50: fused60 2108 tok/s hipEvent median 1929 ms, loss 3.5088. nonfused60 7136.8 tok/s hipEvent ~73 ms, loss 4.7055 (не trusted).
- bench51: grad stats fused max 0.07 vs nonfused max 1.10 на шаге 0; val@3 одинаковый.
- bench58 (10 шагов, AAIE_STEP_TIMING): nonfused opt_wall ~1035 ms при hipEvent 73 ms, core ~3 ms, pack <2 ms итого, dl <1 ms. fused opt 2.9-4.1 с, hipEvent 0.77-2.1 с, 1931 tok/s.
- hip_kernels после правок НЕ запускался — не проверено.

### Сессия 52-D2H замеры (12.12, sub600 reuse, 3 шага, AAIE_RESIDENT_DEBUG=1)
- bench73b (до фикса гонки): step1 loop_wall 1185 мс при фазах ~12 мс — ложная готовность пробы.
- bench73c (после фикса): каждый вызов пробы — таймаут 5 с, pinned +1 только после fallback-sync; 508.6 tok/s (3 шага, 48.32 с). Проба отклонена.

### Bench76 queue30 (12.12, 25M nonfused, SYNC_EVERY=1000, 30 шагов)
- 245760 токенов за 33.34 с (7371.6 tok/s); шаги 1–23 submit ~4.5–6.6 мс, шаг 24 resident_wall 26035 мс (очередь), шаги 25–29 снова ~5 мс. Суммарно то же, что sync каждый шаг (bench72: 6758 tok/s на 10 шагов).

### Bench77/78 сегменты nonfused (12.12, 25M, 10 шагов / 2 шага HEAD_TRACE)
- bench77 (AAIE_SEGMENT_TIMING=1 + EVENT_TIMING): сегменты на шаг сходятся со стеной ~1030-1250 мс: upload_ids 0.65, gather 241-274, fwd_blocks 37-41, fnf+head+tloss 227-240, final_norm_bwd 2.2-3.2, bwd_blocks 541-614 мс. hipEvent step в том же логе ~1030-1250 мс (не 73 — прежний замер bench58c охватывал меньший участок).
- bench78 (AAIE_HEAD_TRACE=1, 2 шага): голова/seq quantize 0.8, logits 11-12, ce 12-13, bwd_dx ~2.4, bwd_dw ~16 мс при sync после каждого ядра.

## Сессия 53 (12.12)
- HIP hip_kernels: 9 passed, 3 failed (gpu_opt_step_matches_cpu_adamw_and_pack, gpu_opt8_stable_over_steps, gpu_opt8_step_matches_cpu_quantized_reference — panic opt step failed). Не связано с правками 53 (opt не трогался).
- Bench83 plain2 (10 шагов, sub600 reuse): loss first 3.5088, 8591.6 tok/s (ранее с тем же конфигом 4.7055, ~6700 tok/s).

- SCH1: round-trip и resume с позиции — не проверено отдельным тестом; проверено сборкой --features hip и тестами checkpoint_migration/phase2/features8/schedule. Convergence проверялся, хвост вывода не сохранился — перепроверить.

## 12.12 вечер — тестов не запускалось
- После остановки full25 тесты не запускались. SCH1: cargo check --features hip ok, checkpoint_migration/phase2/features8/schedule зелёные ранее (convergence итог не виден - перепроверить). Аудит скорости - только чтение кода и старых логов bench/plain2seg.log, bwd2.log, segsync.log; ускорение fused/dw-WMMA НЕ замерено.


## Сессия 54 (12.12) — hip_kernels и замеры обучения
- HIP hip_kernels (gfx1102, --test-threads=1) после правок split-K default, dw без
  ветвления и prepare_capped: 9 passed, 3 failed. Красные — те же предсуществующие
  gpu_opt_step_matches_cpu_adamw_and_pack, gpu_opt8_step_matches_cpu_quantized_reference,
  gpu_opt8_stable_over_steps (panic opt step failed). К правкам сессии 54 не относятся.
- Замеры обучения (25M, batch 8, seq 1024, nonfused, --tokens-in):
  200 шагов без split-K: 9481 tok/s, val@200 4.6858;
  200 шагов с split-K: 13034 tok/s, val@200 4.4158;
  200 шагов split-K + dw без ветвления: 15184 tok/s, val@200 4.4297, loss first 9.2209.
  Итог по обучению: 6763 tok/s в начале этапа -> 15184 tok/s (x2.2, расчёт плана
  500 млн токенов: ~9.1 ч). Длинный прогон (тысячи шагов) после правок не проверен.
- Fused после фикса pinned: 10 шагов чисто, loss first 9.2209, но 2631 tok/s —
  медленнее nonfused. Обучение до разбора fused: AAIE_NO_FUSED_BATCH=1.


## Сессия 55 (12.12) — лоадер и замеры качества
- data_loader 9/9 ok (HIP-сборка, --test-threads=1) после смены сэмплера worker.
- 200 шагов nonfused: новый загрузчик 15464 tok/s val@200 4.3986 против старых
  15184 / 4.4297 (сессия 54). С --ema-decay 0.999: 15158 tok/s (-2%), val@200 6.1119 —
  тень EMA на 200 шагах ещё не грелась, качество EMA не проверено (нужен длинный прогон).
- Качество нового загрузчика на длинном прогоне НЕ проверено.


## Сессия 56 (12.12) — формат .aaie-ds
- dataset_format 4/4 ok; token_store 5/5, data_loader 9/9 (HIP-сборка, target-cpu).
- Живой путь: pack-dataset на 3-докутовом тексте -> verify ok; train-text --tokens-in
  с .aaie-ds (cpu, 2 шага) прошёл, у маленького датасета val нет (как было у raw).
- Старые raw токены принимаются тем же --tokens-in (нет magic -> legacy путь).
- Аудит скорости (сессия 67): сегменты GPU на шаг ~990 мс = fwd 330 + bwd 590 + head 48; пузыри загрузки ids ~1 мс/строка; ожидание sync в конце шага — не простой, а работа последней строки.

## Сессия 71 (2026-12-13) — претрейн pre130 завершён, val 2.9501 без развала

- Прогон: с нуля, 7937 шагов x 16384 = 130.0M токенов, lr 0.001 cosine, warmup 200, `AAIE_NO_OPT8=1`, `AAIE_NO_FUSED_BATCH=1`, wd --wd-off-frac 0.5, eval каждые 250. Старт 17:11, финиш 19:20, ~2 ч 9 мин. Процесс завершён штатно.
- Вал-кривая (`pre130/pre130.log`): 9.2318 @0 -> 4.1264 @250 -> 3.8516 @500 -> 3.6204 @750 -> 3.4869 @1000 -> 3.3604 @1250 -> 3.3570 @1500 -> 3.3040 @1750 -> 3.2490 @2250 -> 3.2118 @2750 -> 3.1790 @3250 -> 3.1497 @3750 -> 3.1349 @4250 -> 3.1005 @4750 -> 3.0519 @5250 -> 3.0219 @5750 -> 3.0115 @6250 -> 3.0087 @6500, 2.9697 @6750, 2.9814 @7000, best 2.9501 @7250, 2.9507 @7500, 2.9523 @7750, финал 2.9742 @7937.
- Сравнение с прошлым 130M (lr 0.003, opt8 авто): best 3.5488 @1750 -> 2.9501 @7250 (-0.60); финал 4.5868 -> 2.9742 (-1.61). Развала после 1750 нет.
- HIP-фазы: 17441 вызов, 1056907.3 мс total (sync 97%, как обычно на WDDM — это не время ядер).
- Генерация НЕ проверена.

## Сессия 72 (2026-12-13) — генерация pre130: val лучше, текста связного нет

- Чекпоинт `pre130/pre130.ckpt` (best val 2.9501 @7250), 4 фразы x {greedy, temp 0.8, seed 1234}, 80 токенов, GPU. Вывод: `/tmp/pre130_gen.txt`.
- Greedy: петли везде — «- Да.» x16 на «Привет, как дела?»; «Я не хочу с тобой разговаривать.» на «Расскажи про кошку»; «Я не хочу умирать.» на «Сегодня хорошая погода»; «Я не хочу быть рядом с тобой.» на «Человек открыл дверь и». Первые слова иногда по теме («и за ним наблюдают за ним.»), дальше петля.
- Temp 0.8: русские фразы, грамматика заметно лучше прошлых моделей, но смысла нет: «А что? / Это все это для тебя?», «Ах, Боже. / Я тебя брошу.», «Не знаю, что у меня есть сила для этого дерьма у Микаэла.», «его глазам и сижу на похоронах». Есть битый токен «�» в одном месте.
- Сравнение с C.ckpt (сессия 66, val 3.3284): там greedy — «- Я не знаю.» на всех промптах, temp — «в коммунистика», «У коров от коларда». Здесь temp живее и грамматичнее, greedy всё равно петля. Итог: val 2.95 против 3.33 — прогресс есть, связного текста нет ни там, ни там.
- Вывод: модель видела 130M токенов из нужных ~500M. Следующее — продолжение от pre130 малым lr кусками до ~500M суммарно (по слову пользователя).

## Сессия 73 (2026-12-13) — продолжение pre130 на +20M, старт

- Прогон: resume с `pre130/pre130.ckpt` (best val 2.9501, SCH1 шаг 7250/7937), 1221 шаг = 20.0M токенов, lr 0.001, warmup 0, `AAIE_NO_OPT8=1`, `AAIE_NO_FUSED_BATCH=1`, wd-off-frac 0.5, eval каждые 100.
- Фактический lr на куске: после шага 7937 `scheduled_lr` на полу cosine = 0.1 * 0.001 = 0.0001 (progress clamped).
- Старт: val@100 2.9233 (ниже 2.9501). Финиш и генерация НЕ проверены.


## Сессия 74 (2026-12-13) — pre150 финиш и генерация

- Прогон: resume с `pre130/pre130.ckpt`, 1221 шаг = 20.0M токенов за 1204.41 с (16609.7 tok/s), lr фактически 0.0001 (пол cosine), `AAIE_NO_OPT8=1`, `AAIE_NO_FUSED_BATCH=1`, wd-off 0.5, eval каждые 100.
- Вал-кривая (`pre150/pre150.log`): 2.9501 @0 -> 2.9233 @100 -> 2.9237 @200 -> 2.9209 @300 -> 2.9305 @400 -> 2.9371 @500 -> best 2.9154 @600 -> 2.9155 @700 -> 2.9262 @800 -> 2.9334 @900 -> 2.9356 @1000 -> 2.9253 @1100 -> 2.9302 @1200 -> финал 2.9377 @1221.
- Генерация (`/tmp/pre150_gen.txt`, скрипт `D:/Trash/tmp/test_pre150.sh`, EXIT:0): greedy — «Я в порядке.» / «Я не хочу тебя видеть.» петли на всех промптах (первые фразы иногда по теме: «сказал мне правду», «Да, но я не знаю, что ты сделал с ним»). Temp 0.8: «друзья по-кислотой», «подарили мне подарок по делам и мне двоим будет в безопасности», «Доктор Скалли» — грамматика почти целая, смысла нет.
- Сравнение с pre130 (сессия 72): val 2.9501 -> 2.9154, текст чуть живее, связности по-прежнему нет. Видела ~150M из ~500M.


## Сессия 75 (2026-12-13) — smoke чата через обновлённые пути

- Команда `chat` (pre150, temp 0.8, new 40, context 512, GPU): старт ок, ответ получен («Она была замужем за мной.»), PIPE_EXIT:0.


## Сессия 76 (2026-12-13) — pre208 старт

- Старт чистый 21:01: `resume pre150/pre150.ckpt (tag best-val2.9154-step600, optimizer state t=7850, schedule step 7850/7937)`, GPU RX 7600 HIP, forward W1.58A8.
- Финиш и генерация НЕ проверены (прогон идёт).


## Сессия 77 (2026-12-13) — проверка файлов репозитория

- `cargo metadata --no-deps`: license = LicenseRef-AAIE, ok.
- `git status`: README.md, README.ru.md, LICENSE untracked, ничего не закоммичено. Прогон pre208 не затронут (шаг 1000 на 21:20).


## Сессия 78 (2026-12-13) — проверка перед push

- `git check-ignore`: data/.../pre208.log, pre150.ckpt, target-cpu/release/aaie.exe — все игнорируются.
- `git ls-remote origin` до и после: до — пуст, после — HEAD 2308e38cc6059affe8ac27929f036bb2289c92e0.


## Сессия 79 (2026-12-13) — проверка перестановки

- `head` обоих файлов: RU в README.md, EN в README.en.md; ссылки взаимные ок. Старый `README.ru.md` убран из STATE.md.


## Сессия 80 (2026-12-13) — проверка agents.md

- `sed -n '1,35p' agents.md`: новый текст на месте; `git diff --stat`: 1 файл, +10/-3.


## Сессия 81 (2026-12-13) — проверка agents EN/RU

- `grep -c '^## '`: agents.md 12 (agents.ru.md на тот момент 12, файл удалён в сессии 82). Заголовки и ссылки на месте.


## Сессия 82 (2026-12-13) — проверка agents

- `ls agents*.md`: только `agents.md`. Ссылок на `agents.ru.md` в agents.md/README нет.


## Сессия 83 (2026-12-13) — проверка после уборки scripts/

- `ls scripts/`: 2 файла. Grep по src/README/agents: живого кода на удалённые скрипты нет (один исторический комментарий в corpus.rs переписан). Прогон pre208 не затронут (21:29, шаг 1500).


## Сессия 84 (2026-12-13) — pre208 генерация

- Файл: `data/chatdata/run/pre208/pre208.ckpt` (best-val2.9171-step750). Тест: 4 промпта × (greedy, temp 0.8), 80 токенов, GPU — EXIT:0, вывод в `/tmp/pre208_gen.txt`.
- Результат: связности нет (см. STATE сессия 84). Val pre208: 2.9154 -> 2.9171 -> 2.9725, скорость 16956.3 tok/s.


## Сессия 85 (2026-12-13) — проверка флага и старт pre223

- HIP-сборка ок. `--help` показывает `--restart-schedule`. Старт pre223: лог подтверждает restart («schedule restarted at step 0 (saved 8600/7937 ignored)»), GPU RX 7600 HIP, forward W1.58A8, без ошибок.


## Сессия 86 (2026-12-13) — pre223 генерация

- Файл: `data/chatdata/run/pre223/pre223.ckpt` (best-val2.9490-step900). Тест: 4 промпта × (greedy, temp 0.8), 80 токенов, GPU — EXIT:0, вывод в `/tmp/pre223_gen.txt`.
- Результат: связности нет (см. STATE сессия 86). Val pre223: 2.9171 -> 3.0955 @400 -> 2.9490 @900, скорость 16545.4 tok/s.


## Сессия 87 (2026-12-14) — проверка старта pre461

- Лог подтверждает: resume `pre223/pre223.ckpt` (tag best-val2.9490-step900, optimizer t=9500, schedule restarted at step 0 (saved 900/900 ignored)), GPU RX 7600 gfx1102 HIP, forward W1.58A8, vocab saved, без ошибок.


## Сессия 88 (2026-12-14) — диагностика после остановки pre461

- Обучение остановлено вручную в 13:58, `pre461.ckpt` = val 2.9787 @11000.
- CPU total 10%, Ryzen 5 5500 31%, GPU ~1.3% после остановки. Тепло во время прогона — GPU под полной нагрузкой 3 часа.
- Диски: C 19.1 ГБ свободно, D 5.9 ГБ свободно (критично мало).
- Точная температура GPU/CPU не измерена (нет rocm-smi на Windows, LibreHardwareMonitor не установлен) — не проверено.


## Сессия 89 (2026-12-14) — проверка старта pre461b

- Лог подтверждает: resume `pre461/pre461.ckpt` (tag best-val2.9787-step11000, optimizer t=20500, schedule step 11000/14500 — без restart), GPU RX 7600 gfx1102 HIP, без ошибок.


## Сессия 90 (2026-12-14) — pre461b генерация

- Файл: `data/chatdata/run/pre461b/pre461b.ckpt` (best-val2.9330-step750). Тест: 4 промпта x (greedy, temp 0.8), 80 токенов, GPU — EXIT:0, вывод в `/tmp/pre461b_gen.txt`.
- Результат: связности нет (см. STATE сессия 90). Val pre461b: 2.9787 -> 2.9330 @750 -> 2.9553 @3500, скорость 16942.9 tok/s.


## Сессия 92 (2026-12-14) — чат с temperature 0.4

- Пользователь прогнал `chat` на `pre461b` с temperature 0.4 (5 реплик). Модель отвечает короткими грамматически целыми фразами без петель внутри ответа («Я не понимаю, о чем ты говоришь», «Ну, не знаю»), но по смыслу диалога не ведёт. Скорость чата 87-362 tok/s.


## Сессия 94 (2026-12-14) — штраф за повторы `--rep-penalty` работает

- Реализован `--rep-penalty` для `generate` и `chat` (дефолт 1.0 = выключен; в батниках 1.2): logit токена из последних 128 сгенерированных — положительный делится на коэффициент, отрицательный умножается. HIP-сборка ок (18 с).
- Тест на `pre461b`, 60 токенов, seed 42, `/tmp/rep_test.txt`, EXIT:0. Greedy без штрафа — петля «Я не знаю.» x8; greedy со штрафом 1.2 — петля сломана со второй фразы («Но я не могу быть с тобой...», «Да.», «Нет, нет, нет!»). Temp 0.4 со штрафом — фразы разнообразнее, бессвязность по смыслу осталась (модель не обучена до связности, штраф это не лечит).


## Сессия 95 (2026-12-14) — DPO сборка и демо-прогон

- HIP-сборка ок: `cargo build --release --features hip --bin aaie` 27.15 с, EXIT:0 (предсуществующие warning'и только).
- Демо `dpo-train` на `pre461b.ckpt`, `data/pairs_demo.txt` (9 пар из 10 триплетов — последняя тройка пустая-строка отброшена фильтром непустых строк... итого pairs=9): beta 0.1, lr 1e-6, steps 20, batch 4, sft 1.0 → EXIT:0, ~59-63 с CPU, last step loss 0.2186 / margin 1.4722 / acc 1.000. Чекпоинт записан (101142188 байт).
- Генерация до/после (`generate`, temp 0.4, rep 1.2, seed 42, 40 токенов, CPU): форма изменилась, связности нет. DPO-эффект на генерацию вне демо-пар не проверен и не заявляется.


## Сессия 96 (2026-12-14) — DPO 10 мин проверка

- Прогон EXIT:0, файл `/tmp/dpo10_run.txt`: pairs 33, last step loss 0.0142 / margin 4.2595 / acc 1.000.
- Генерация EXIT:0 на 4 промптах (temp 0.4, rep 1.2, seed 42, CPU, 40 токенов): связного текста нет, заученные chosen дословно не воспроизводятся.

## Сессия 98 (2026-12-14) — осмотр: тесты parity/grad-check

- Команда: `HIP_PATH='D:\tpas\AMD\ROCm' AAIE_GPU_ARCH=gfx1102 CARGO_TARGET_DIR=target-test cargo test --release --features hip --test inference --test mixer --test block_grad --test ternary_linear --test tokenizer --test data_loader --test convergence -- --test-threads=1`.
- EXIT:0. Видимая часть: mixer 10/10 ok (включая tap_gate grad-check и stepwise-vs-batched), ternary_linear 10/10 ok (STE-градиенты, A8 vs f32 agreement), tokenizer 11/11 ok (round-trip, обучение детерминировано).
- Не проверено в этой сессии: parity A8/fused-GPU decode против батчевого f32 на реальном чекпоинте (есть только toy CPU-тесты inference), фертильность BPE на русском, качество декодированных train-окон.

## Сессия 99 (2026-12-14) — сборка и smoke tap-gate

- HIP-сборка ок дважды (27.12 с и 18.28 с, EXIT:0).
- Smoke tap-gate (seq 2048, 50 шагов): НЕ уложился в 295 с, процесс жил дальше — tap-gate идёт CPU-путём. Прогон убит вручную (`Stop-Process`), папка smoke удалена.
- Основная проверка качества tg40 — после финиша: val из лога + генерация. До этого момента качество не заявляется.

## Сессия 100 (2026-12-14) — tg40 генерация

- Файл: `data/chatdata/run/tg40/tg40.ckpt` (best-val3.2226-step2400). Тесты: generate temp 0.4, generate greedy, chat one prompt, role-marked generate; `/tmp/tg40_gen.txt`, EXIT:0.
- Результат: связности нет (см. STATE сессия 100). Роль-маркеры в промпте форму ответа не улучшили — в обучении их не было.

## Сессия 101 (2026-12-14) — tg40b генерация

- Файл: `data/chatdata/run/tg40b/tg40b.ckpt` (best-val3.1297-step2400). Тест: generate temp 0.4 + chat; `/tmp/tg40b_gen.txt`, EXIT:0.
- Результат: связности нет; chat с ролевыми маркерами на модели без них в обучении даёт мусор в начале ответа.

## Сессия 103 (2026-12-14) — parity и opt-тесты

- Команда: `HIP_PATH='D:\tpas\AMD\ROCm' AAIE_GPU_ARCH=gfx1102 CARGO_TARGET_DIR=target-test cargo test --release --features hip --test block_grad --test inference --test mixer --test convergence -- --test-threads=1` — EXIT:0, все зелёные (block_grad 1/1, convergence 7/7, inference 6/6, mixer 10/10).
- Команда: тот же набор с `--test hip_kernels` — 9 passed, 3 FAILED предсуществующих: `gpu_opt_step_matches_cpu_adamw_and_pack` (строка 444, "opt step failed"), `gpu_opt8_step_matches_cpu_quantized_reference` (строка 639, "opt8 step failed"), `gpu_opt8_stable_over_steps` (строка 709, "step 1"). Прочие GPU parity-тесты (fused block/head, gemm, gemm_tn, backward_input, ternary_gemm, muon) — ok.

## Сессия 104 (2026-12-14) — tap_gate GPU parity + smoke скорость

- `gpu_tapgate_block_matches_cpu` (новый, рандомный sel_w, forward/sel_grad/gate/val grads против CPU, допуск 1e-3..2e-2): ok.
- `block_grad`: ok. `hip_kernels`: 9 passed + 3 предсуществующих FAILED (`gpu_opt_step_matches_cpu_adamw_and_pack`, `gpu_opt8_step_matches_cpu_quantized_reference`, `gpu_opt8_stable_over_steps`) — те же, что в сессии 103; не связаны с tap_gate.
- Smoke `train-text --tap-gate --bos-eos` 300 шагов, seq 2048, batch 8, GPU: 4915200 токенов за 713.39 с = **6889.9 tok/s**, EXIT:0, `block fail` 0 раз (resident ни разу не упал в CPU). Сравнение на том же железе: plain conv seq2048 ~16545 tok/s (сессии 60/84); CPU tap_gate ~330 tok/s (сессия 99). Вывод: gated-ядра на GPU работают, стоят ~2.4× к plain conv на seq2048.
- `pack-dataset --bos-eos` + `verify-dataset`: оба датасета CRC ok, vocab 8194.
- be30 полный прогон (700 шагов, seq 2048, batch 8, `--tap-gate --bos-eos`, GPU resident): EXIT:0, 7193.5 tok/s measured (включая val-замеры), val 3.3439 @700, падений в CPU fallback не было. Генерация `generate` temp 0.4 rep 1.2 на 3 промптах отработала (vocab 8194 из чекпоинта подхвачен).

## Сессия 105 (2026-12-14) — be90 генерация

- `chat` на be90.ckpt (temp 0.4, rep 1.2, seed 42, prompt «Привет, сегодня прекрасная погода, не правда ли?»): вывод целыми предложениями, 125 tok/s, RAM 532 MiB; GPU decode не сработал с tap_gate (CPU stateful путь) — как и ожидалось из кода.
- `generate` на be90.ckpt.step (CPU, 3 промпта): предложения целые, смысл не по запросу.

## Сессия 107 (2026-12-15)

- Проверка перед пушем: `git status` чист по data/ (датасета и чекпоинтов нет на диске). Тесты на замороженной версии не гонялись в этой сессии (состояние тестов — сессия 104: gpu_tapgate ок, 3 opt-теста красные предсуществующе).
