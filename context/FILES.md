# FILES — карта файлов

## Корень

| Файл | Что это |
|---|---|
| `Cargo.toml` | Манифест. Features: `cpu` (default), `hip`. Все `[[test]]` цели описаны здесь с `path = "test/..."`. |
| `build.rs` | Компилирует `kernels/*.hip` через `hipcc --genco --offload-arch=gfx1102` **только** при `--features hip`; на Windows добавляет обходы STL/clang 21 и распаковывает `__CLANG_OFFLOAD_BUNDLE__` в ELF. Без фичи молча выходит. С сессии 14 компилирует и `kernels/ternary_bwd.hip`; флаг `-ffp-contract=off` обязателен (иначе FMA ломает побитовое совпадение с CPU). |
| `kernels/ternary_bwd.hip` | Ручные ядра обратного прохода: `aaie_ternary_bwd_input` (`dx = dy·W_q`) и `aaie_gemm_tn` (`dW = dyᵀ·x`). Один поток на выходной элемент, суммирование в возрастающем порядке → побитово == CPU. |
| `agents.md` | Инструкции проекта (не трогать без причины). |
| `kernels/*.hip` | Ручные HIP-ядра: `ternary_gemm` (проверено на железе), `rmsnorm` (компилируется, но из Rust не вызывается). |

## `src/`

| Файл | Ключевые сущности |
|---|---|
| `lib.rs` | Корень крейта, список модулей, документация архитектуры. |
| `tokenizer.rs` | `Bpe` (train/encode/decode/encode_batch/measure/save/load, `merges`, `token_bytes`), `pretokenize`, `BASE_VOCAB = 256`, внутренний `Word` (arena linked list). Формат `AAIEBPE1`. |
| `data.rs` | `Dataset`, `LoaderConfig`, `Batch` (`input_slice`/`target_slice`/`input_ids`/`target_ids`), `DataLoader` (воркер-поток, ограниченная очередь, `next_batch`, `Drop`). |
| `tensor.rs` | `Tensor` (shape+Vec<f32>), `gemm`, `gemm_nt`, `gemm_tn`, `matmul_naive` (оракул для тестов), `to_bf16_roundtrip`. |
| `rng.rs` | `Rng` — xorshift64* + Box–Muller, `shuffle`, `below`. |
| `quant.rs` | `Int8Matrix`, `absmax_scale`, `quantize_row`, `quantize_tokens`, `dequantize_tokens`, `dot_i8_i8`, `dot_i8_i8_fast` (AVX2 `maddubs`, побитово равен скалярному), `simd_backend()` (строка для отчёта), `max_quant_error`. |
| `ternary.rs` | `Ternary`, `absmean`, `quantize_ternary`, `TernaryWeights` (packing/плоскости/`forward`/`backward_input` — триты в f32 один раз на строку/`forward_int8`), `pack_bitplanes`, `dot_popcount_planes`, `dot_ternary_popcount`, `decode_table`, `compression_ratio`. |
| `nn/mod.rs` | Трейт `Module` (`for_each_param`, `zero_grad`, `num_params`, `scale_grads`), тип `ParamVisitor`. |
| `nn/act.rs` | `sigmoid`, `silu`, `silu_grad`, `softplus` (стабильный), `softplus_grad`, `softmax_inplace`. |
| `nn/dense.rs` | `Linear` (без bias): forward `x·Wᵀ`, backward `dx=dy·W`, `dW += dyᵀx`. |
| `nn/rmsnorm.rs` | `RmsNorm` + analytic backward (`dz=dy·w`, `dx=(dz−z·mean(dz·z))/rms`). |
| `nn/ternary_linear.rs` | `TernaryLinear`: `latent`, `grad`, `wq`, `a8` (флаг W1.58A8-forward), `forward` (f32 или A8 — путь к GPU), `forward_quantized`, `backward` (STE), `refresh`, `sparsity`. |
| `nn/loss.rs` | `cross_entropy` (loss + `dlogits`), `cross_entropy_per_token`. |
| `mixer.rs` | `TAPS = 7`, `DEFAULT_DILATIONS = [1,2,4,8,16,32]`, `MixerConfig` (`offsets`, `reach`, `window_len`, `assert_valid`), `fwht_inplace` (Уолш–Адамар, самообратный с точностью до `d`), `CausalConvMixer`: `forward` (обучение, с кэшами), `backward` (руками: `dp=s·H(dy⊙γ)` → `dv`/`dz` → обратная свёртка), `forward_stateful` (окно инференса), `reset_state`/`snapshot_state`/`restore_state`, `state_len`, `current_token_share`, `TAPS = 7`; при `tap_gate` — поле `sel_w [TAPS, d]`, множитель `2·σ((u_j·x_t)/d)` и `gated_conv_backward` (свой backward по `sel_w`). |
| `profile.rs` | Свои таймеры по частям шага: `Part` (mixer fwd/bwd, mlp fwd/bwd, rmsnorm fwd/bwd, head fwd/bwd, loss, opt), `scope(part)` (RAII, ничего не делает без `AAIE_TIMERS`), `reset`, `report`. |
| `window_attn.rs` | `DEFAULT_WINDOW = 16`, `MemoryConfig` (`d_model`, `window`, `window_len`), `WindowMemory`: `wq/wk/wv/wo` (`[d,d]`), `rel_bias [window]`, `forward` (обучение), `backward` (softmax-якобиан, руками), `forward_stateful` (окно + счётчик заполнения, маска на padding), `reset_state`/`snapshot_state`/`restore_state`, `state_len`. |
| `model.rs` | `Config` (+`toy()`, `text(vocab)`, `mixer()`, `memory()`, поля `dilations`, `tap_gate`, `kind`, `attn_window`), `MixerKind {Conv, Memory}`, `TokenMixer` (enum над `CausalConvMixer`/`WindowMemory`), `Mlp`, `Block`, `MiniModel`: `forward`/`backward` (обучение), `set_a8_forward` (включает W1.58A8 в MLP и head — единственный путь, которым обучение достаёт HIP-ядро), `forward_continue`/`forward_step`/`generate_greedy` (инференс по окну), `snapshot_state`/`restore_state`, `reset_state`, `set_trace`, `last_trace`, `refresh_ternary`, `ternary_sparsity`; свободная `argmax_row`. |
| `speculative.rs` | `SpeculativeDecoder` (`decode`: draft предлагает K, target верифицирует одним forward), `SpeculativeStats` (+`acceptance_rate`, `tokens_per_target_forward`). |
| `train.rs` | `AdamW` (`apply`), `TrainConfig`, `toy_example`, `train_toy`, `evaluate`, `numeric_grad`, `evaluate_loader` (held-out без градиентов), `RunReport{history, val, best, final_val, best_val}`, `train_on_loaders` (val каждые N шагов + последний, `save_best: Option<&Path>` пишет чекпоинт при улучшении val-loss; `train_on_loader` = обёртка без val/чекпоинта). |
| `observe.rs` | `Stats`, `stats`, `json_escape`, `stats_json`, `ternary_json`, `Recorder<W>`, `occlusion_attribution`, `ternary_histogram_row`, `ternary_html_report`, `loss_history_jsonl`. |
| `checkpoint.rs` | `Checkpoint` (`capture`, `restore`, `write`, `read`, `describe`), магические байты `AAIECKP1`. |
| `backend/mod.rs` | `active_backend()`, `gpu_available()`, реэкспорт `hip` под фичей. |
| `backend/cpu.rs` | `ternary_gemm_int8` (W1.58A8, точное накопление в `i32`); с сессии 11 — параллельно по токенам с однократным декодированием тритов (порог `1<<18`). Скан удалён вместе с SSM в сессии 7. |
| `backend/dispatch.rs` | `ternary_gemm_int8` (GPU→CPU fallback), честные счётчики `ternary_gemm_counts()` (hip vs cpu), `describe_ternary_gemm()` — печатает реально исполненные вызовы, а не готовность устройства. С сессии 14: `ternary_backward_input`, `gemm_tn`, `describe_backward`, `backward_counts`, порог `MIN_GPU_MAC` (1<<27) и `min_gpu_mac()` с переопределением `AAIE_GPU_MIN_MAC`. |
| `backend/hip.rs` | **Проверено на RX 7600.** `device_ready`, `device_label`, `try_ternary_gemm_int8`, `Arena` (персистентные device-буферы + pinned staging, только рост), одна упакованная H2D-передача `[codes\|pad\|acts\|pad\|scales]` (выравнивание 256 B), один stream (`hipMemcpyAsync` H2D → ядро → D2H → один `hipStreamSynchronize`; `AAIE_HIP_SYNC=1` возвращает синхронный путь для A/B), `HipStats`/`stats()`/`reset_stats()` с фазами `alloc/h2d/kernel/sync/d2h`, загрузка `.hsaco`, вызовы HIP runtime. С сессии 14: второй модуль `ternary_bwd.hsaco`, `Stage` (device-буферы + pinned staging для обратных ядер), `stage_launch`, `try_ternary_backward_input`, `try_gemm_tn`, `set_device(Option<bool>)` для `--device` (перекрывает `AAIE_USE_HIP`). |
| `bin/aaie.rs` | CLI (с сессии 12: `train-text --val-corpus <file>` — отдельный held-out текст): `info`, `demo` (обучение + trace + HTML + чекпоинт), `generate` (текст из чекпоинта), `chat` (интерактивный диалог: `ChatSession`, `--prompt` для одного ответа, `/reset /temp /new /exit`), `bpe` (обучение словаря), `train-text` (обучение на корпусе через DataLoader; `--val-fraction/--eval-every/--val-batches` для held-out, `--a8` для W1.58A8-forward на GPU, `--save-best <path>` для чекпоинта по лучшему val; печатает фазы `HipStats`), `bench-gemm` (изолированный замер GEMM по фазам), `inspect`. Хелперы `split_corpus`, `print_hip_phases`, `reset_hip_stats`, `apply_device`/`device_label` (флаг `--device auto|cpu|gpu` у `train-text`, `generate`, `chat`). |

## `test/` (по файлу на подсистему)

| Файл | Покрытие |
|---|---|
| `tensor_ops.rs` | GEMM против наивного оракула, `_nt`/`_tn` варианты, transpose, BF16-погрешность, арифметика. |
| `tokenizer.rs` | lossless round-trip (ASCII/кириллица/эмодзи/пусто), размер словаря == 256+merges, остановка без повторяющихся пар, сжатие >2x, детерминизм, save/load, битый файл, encode_batch, partition-свойство `pretokenize`, соответствие id ↔ байты. |
| `data_loader.rs` | формы батча, `target[j]==input[j+1]`, непрерывность окна, детерминизм по seed, разные seed, поток через эпохи, `Drop`, короткий датасет, `Dataset::from_text`, конверсия id. |
| `ternary_linear.rs` | absmean (известные значения, порог 0.5γ), инвариантность к масштабу, упаковка/распаковка (33 колонки), popcount-точка (70 элементов), forward==dense, формулы STE-градиентов, `refresh`, W1.58A8 vs f32. |
| `quant_activations.rs` | absmax, граница ошибки 0.5/scale, нулевая строка, точные значения, независимость масштабов по строкам, **точность int8×trit в битах**, int8 vs f32 по величине выхода, **`dot_i8_i8_fast` == `dot_i8_i8` побитово (включая хвост и крайние значения)**. |
| `window_attn.rs` | Пошаговый forward **побитово** == батчевый (включая первые токены с padding в окне), токен за пределом окна не влияет, `W = 1` даёт `W_o·W_v·x` с точностью 1e-4, `reset_state` очищает окно, FD по `wq/wk/wv/wo/rel_bias`, отказ при `window = 0`. |
| `mixer.rs` | Адамар самообратен (`H² = d·I`), пошаговый forward **побитово** == батчевый, токен дальше `o_max` не влияет на выход (а соседний — влияет), FD-проверка backward по `gate_w`/`val_w`/`gain`, размер окна не зависит от длины, `reset_state` очищает все тапы, отказ при `d_model` не степени двойки; при `tap_gate` — при `u=0` выход **побитово** равен обычной свёртке, пошаговый == батчевый, FD по `sel_w`. |
| `inference.rs` | пошаговый forward == батчевый, генерация == argmax-цепочка, детерминизм, снапшоты окна, размер окна не растёт с историей (`o_max · d_model`), `reset_state`. |
| `speculative.rs` | draft==target ⇒ rate 1.0; слабый draft ⇒ lossless (выход == жадная генерация target); обрезка по `max_new`; `max_new=0`; самосогласованность статистики; повторный decode без утечки состояния. |
| `convergence.rs` | loss падает на toy-задаче, параметры остаются конечными и тернарными, held-out лучше uniform, детерминизм forward, round-trip чекпоинта, отказ при несовпадении конфигурации, **val-плумбинг `train_on_loaders` (замер на step 0, каждый `eval_every`, последний шаг)**. |
| `hip_kernels.rs` | только с `--features hip`: GPU W1.58A8 GEMM **побитово** == CPU на 4 формах, переиспользование персистентных буферов остаётся точным, отказ при `cols % 4 != 0`, честная подпись диспатча, счётчики фаз тикают. Без устройства печатает `SKIP`. |
| `interpretability.rs` | `stats` (пусто/нули/NaN), JSON-экранирование и сбалансированность кавычек, `null` для NaN, рекордер, гистограмма троичных, HTML на пустой модели, occlusion на модельном loss, трассировка слоёв. |
