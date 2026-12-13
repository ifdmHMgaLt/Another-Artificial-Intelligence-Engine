# MAIN — оглавление `context/`

Читать в таком порядке: **STATE.md → TODO.md → ARCHITECTURE.md → остальное по необходимости.**

| Файл | Что внутри |
|---|---|
| `STATE.md` | Текущее состояние: что реализовано, что проверено, что сломано, что не начато. **Читать первым.** |
| `TODO.md` | Что осталось, в каком порядке, где именно остановились, какие блокеры. |
| `ARCHITECTURE.md` | Подсистемы, как связаны, какие решения приняты и **почему**. Схема потока данных. |
| `FILES.md` | Карта файлов: что за что отвечает, какие ключевые типы/функции. |
| `TESTS.md` | Все тесты, что они проверяют, что реально прогнано (с числами), что **не** проверено. |
| `INTERPRETABILITY.md` | Наблюдаемость: какие инструменты сделаны, какие цифры получены, чего они не показывают. |
| `DECISIONS.md` | Журнал решений (дата / решение / почему / что отвергли). |
| `CHANGELOG.md` | Что сделано по сессиям, включая найденные и исправленные баги. |

## Что за проект (в двух абзацах)

AAIE — собственный движок на Rust для гибрида **причинная свёртка + BitNet b1.58**. Никакого
attention, никакой SSM/рекуррентности (Mamba-2 удалена в сессии 7), никакого PyTorch/CUDA, никаких
фреймворков автодиффа. Целевое железо — RX 7600 (RDNA3, gfx1102), Ryzen 5 5500, 16–24 GB DDR4.
Тяжёлые вычисления должны идти через HIP-ядра, написанные вручную (`kernels/*.hip`), CPU-путь —
эталонная реализация.

На данный момент (сессия 7) готов и **проверен** весь базовый стек: тензоры и GEMM, троичные веса
b1.58 с STE, квантизация активаций W1.58A8 (точная в i32), миксер «причинная дилатационная свёртка
+ Адамар по каналам» с ручным backward, проверенным конечными разностями, мини-модель, AdamW,
чекпоинты, инференс по окну (пошаговый == батчевый побитово), спекулятивное декодирование (lossless),
свой байтовый BPE, DataLoader с префетчем, обучение на реальном тексте с **val-loss**, сплит
train / held-out, JSONL-наблюдаемость, CLI.

Сессия 12 — первое обучение на настоящем корпусе: TinyStoriesV2 (22.5 MB), отдельный held-out файл
(`--val-corpus`), модель 2.37M параметров, val 2.1844 (ppl 8.88) за 2000 шагов. Память по окну на
этих данных снова хуже свёртки (ppl 23.9).

Сессия 11 встроила таймеры по частям шага (`AAIE_TIMERS=1`) и распараллелила горячие циклы без
изменения порядка сумм: обучение 10.6 → **19.1 тыс. токенов/с** (×1.8), val — бит-в-бит прежний.
`--a8` (int8-активации) стал дефолтом, `--f32` возвращает старый путь.

Сессия 10 добавила второй миксер — память по окну (`--mixer attn`, `src/window_attn.rs`): q·k-softmax
по `W` прошлым токенам, `O(T·W)`, без матрицы `T×T`. Реализован, покрыт тестами, но на нашем корпусе
**хуже свёртки** (val 4.02 против 3.69) и на 15% медленнее; по умолчанию выключен.

Сессия 9 сняла блокер с данными (TinyShakespeare 1.1 MB, `curl --ssl-no-revoke`), добавила
входно-зависимый гейт тапов (`--tap-gate`, выключен: на этом корпусе эффекта нет), флаги размера
(`--d-model/--n-layers/--d-ff`) и ablation: ширина (d64→d128) даёт −1.7% val, лишние слои — нет;
`--a8` в 2× быстрее f32 и val не хуже.

Сессия 8 добавила быстрый путь на потребительском CPU: точный AVX2-int8-dot (`maddubs`) — CPU-GEMM
в 4.96× быстрее, обучение с `--a8` 20 627 tokens/s; и увеличила дальность свёртки до 32 токенов.
GPU-путь **работает на реальном железе** (RX 7600, HIP SDK 7.2.3): W1.58A8 GEMM на GPU побитово
равен CPU, включён по `AAIE_USE_HIP=1` и в обучении доступен через `train-text --a8`; фазы
(`alloc/h2d/kernel/sync/d2h`) измеряются и печатаются. GPU пока **медленнее** CPU на
127k-параметровой модели (~9.2–9.6 тыс. vs 10 906 tokens/s): точка перехода измерена — CPU выигрывает
до ~1 M trit-умножений на вызов, GPU выше (на 512×512×1024 — в 37×). Async+один sync эффекта
**не дал** (A/B в одном бинаре), поэтому следующий шаг — fusion слоёв. Скан и RMSNorm на GPU всё ещё
не диспатчатся; подробности — `STATE.md` / `TODO.md` п.1.

## Быстрые команды

```bash
cargo test                    # 96 тестов, CPU-бэкенд
cargo run -- info             # состояние бэкенда и модели
AAIE_USE_HIP=1 cargo run --release --features hip -- bench-gemm --tokens 512 --rows 512 --cols 1024
AAIE_USE_HIP=1 cargo run --release --features hip -- train-text D:/tpas/aaie-data/corpus.txt \
    --vocab-file D:/tpas/aaie-data/aaie.vocab --steps 60 --batch 8 --seq-len 64 \
    --val-fraction 0.1 --eval-every 20            # обучение через GPU (a8 теперь дефолт) + val-loss
AAIE_TIMERS=1 cargo run --release -- train-text <corpus> ... --steps 300   # профиль по частям шага
# --f32 — старый путь с дробными активациями; --mixer attn — память по окну
cargo run -- demo --steps 150 --trace t.jsonl --report r.html --checkpoint c.ckpt
# генерация из обученного чекпоинта (жадная / с температурой):
aaie generate --checkpoint tinystories.ckpt --vocab-file tinystories.vocab \\
    --prompt "Once upon a time" --new 80 --d-model 128 --n-layers 4 --d-ff 256
# то же с сэмплированием: --temperature 0.8 --seed 42
# Обучение на видеокарте (RX 7600): голова (логиты + loss + оба градиента) целиком на GPU.
# Замер: 300 шагов при batch 1 / seq 512 = 17 с на GPU против 34 с на CPU (~2×).
aaie train-text tinystories-train.txt --vocab-file tinystories.vocab --vocab 8192 \\
    --val-corpus tinystories-val.txt --steps 300 --batch 1 --seq-len 512 --lr 0.01 \\
    --eval-every 150 --val-batches 4 --d-model 128 --n-layers 4 --d-ff 256 --device gpu
# та же команда с --device cpu; цифры val обязаны совпасть до последнего знака
# AAIE_GPU_MIN_MAC=N меняет порог, с которого слой идёт на устройство (по умолчанию 134M)

# ЧАТ с моделью в консоли (одна команда, файлы по умолчанию tinystories.ckpt/.vocab):
aaie chat
# команды в чате: /reset /temp <x> /new <n> /help /exit
# один ответ без цикла: aaie chat --prompt "Once upon a time" --new 60
aaie inspect tinystories.ckpt        # тег, число тензоров, статистика
cargo run -- bpe D:/tpas/aaie-data/corpus.txt --vocab 512 --out D:/tpas/aaie-data/aaie.vocab
cargo run -- train-text D:/tpas/aaie-data/corpus.txt --vocab 512 --steps 20 --seq-len 48
# Shakespeare + ablation размера / входно-зависимых тапов (real corpus, vocab 2048):
cargo run --release -- train-text D:/tpas/aaie-data/shakespeare.txt \
    --vocab-file D:/tpas/aaie-data/shake2k.vocab --steps 600 --batch 8 --seq-len 64 \
    --val-fraction 0.05 --eval-every 150 --val-batches 8 --a8 \
    --d-model 128 --n-layers 2 --d-ff 256 [--tap-gate] [--dilations 1,2,4,8,16,32]
cargo run -- inspect c.ckpt
cargo test --features hip     # 100 тестов, включая 4 GPU (нужен HIP SDK, HIP_PATH)
```

Настоящий корпус: `C:\Users\Admin\Documents\AAIE\tinystories-train.txt` (21.4 MB),
`tinystories-val.txt` (1.13 MB), словарь `tinystories.vocab` (8192). Команда:
`aaie train-text tinystories-train.txt --vocab-file tinystories.vocab --vocab 8192
--val-corpus tinystories-val.txt --d-model 128 --n-layers 4 --d-ff 256 --steps 2000`.

Старые данные лежат в `D:\tpas\aaie-data\`: `corpus.txt` (88 KB, старые baseline) и `shakespeare.txt`
(1.1 MB) со словарями `aaie.vocab` (512), `shake.vocab` (512), `shake1k.vocab` (1024),
`shake2k.vocab` (2048, 2.06 байта/токен).
Скорость меряется только на `--release`: debug в ~18 раз медленнее.
