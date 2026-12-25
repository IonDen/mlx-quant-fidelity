# How fidelity is measured

You have a drift number and you want to know exactly what was run to produce it.

`mlx-quant-fidelity` measures the gap between a quantized model and its reference by running both on the same tokens and comparing their next-token distributions position by position.

## Teacher-forced paired scoring, not generation

For each fixed-length corpus chunk the probe calls the model twice on identical input tokens — once with a full-precision cache, once with a quantized one — and compares the output distributions directly.

![Diagram of the paired teacher-forced scoring loop: a fixed corpus chunk feeds a reference run with a full-precision KV cache and a quantized run with a quantized KV cache; both produce vocabulary-wide fp32 logits that are reduced inside the loop to per-position scalars for KL divergence, top-token flip and target negative log-likelihood; the scalars are evaluated, the per-chunk caches are dropped and the cache pool cleared, and the loop advances, so no vocabulary-wide tensor outlives its chunk](https://raw.githubusercontent.com/IonDen/mlx-quant-fidelity/main/docs/papers/diagrams/paired-scoring-chunk-loop.svg)

`_score_chunk` in `probes/kv.py`:

```python
inp = ids[None, :-1]
targets = ids[1:]
ref_logits = model(inp, cache=ref_cache).squeeze(0).astype(mx.float32)
quant_logits = model(inp, cache=quant_cache).squeeze(0).astype(mx.float32)
```

Both passes receive the same `inp`. This is teacher-forced scoring: the corpus tokens drive both runs, so the two passes see the same context at every position. In the KV probe, the measured intervention also includes mlx-lm's different quantized-attention path; the section on limitations below describes that bundle.

Generation would break this. The moment quantization changes a sampled token, the next pass receives different input, and the divergence compounds. What you end up measuring is trajectory drift, not cache cost. The llama.cpp `--kl-divergence-base` flag works the same way: it scores a forward pass over fixed text, not a generation.

Logits are large. A single position over a 128k-token vocabulary is half a megabyte in fp32, and holding full next-token distributions for the whole corpus would require roughly 125 GB — four times the machine. The chunk loop collapses logits to per-position scalars (`kl_divergence`, `top_token_flips`, `token_nll`) and calls `mx.eval` before moving on, letting the vocab-wide tensors go out of scope, so memory stays flat across the corpus.

Two modes are available. Stress mode (`quantize_start=0`, the default): quantization begins at token 0 and both caches start empty, so the probe measures drift from the first position. Deployment mode (`quantize_start > 0`): the first N positions are computed with a full-precision cache, then the entire stored cache converts at position N. [Stress vs deployment](#stress-vs-deployment--what-each-number-measures) covers what each mode measures and where the numbers stop being comparable. Every report records which mode produced it.

![Diagram comparing the two measurement modes. In stress mode with quantize-start 0, the default, every position runs against a quantized cache from the very first token, and every position is scored. In deployment mode with quantize-start 5000, positions 0 through 4999 are computed against a full-precision cache; at position 5000 the entire stored cache converts to quantized and no full-precision prefix is kept; positions 5000 and beyond run against the quantized cache, and only the post-boundary positions are scored](https://raw.githubusercontent.com/IonDen/mlx-quant-fidelity/main/docs/assets/diagrams/stress-vs-deployment.svg)

The diagram uses 5,000, the default of mlx-lm's generate command; in this tool N can be at most the window length minus 2.

## Full-vocab KL divergence and the tail

The KLD at each position is `KL(P_full ‖ Q_quant)` — the reference distribution leads. This follows the llama.cpp convention. The implementation in `metrics/kl.py`:

```python
log_p = nn.log_softmax(ref_logits.astype(mx.float32), axis=-1)
log_q = nn.log_softmax(quant_logits.astype(mx.float32), axis=-1)
p = mx.exp(log_p)
terms = mx.where(p > 0, p * (log_p - log_q), mx.array(0.0, dtype=mx.float32))
return terms.sum(axis=-1)
```

The zero-probability policy is explicit: where `P = 0`, the term is zero (`0 · log 0 := 0` by convention). There is no epsilon smoothing. If `P > 0` and `Q` approaches zero, the term approaches positive infinity — the honest cost of the reference assigning probability to a token the quantized model nearly rules out. In practice, softmax over real logits is always strictly positive, so finite results are the norm.

KLD is computed over the full vocabulary, not truncated to the reference's top-k. Top-k storage is fine for flip rate and top-k overlap, but truncation does not preserve full-vocabulary `KL(P_ref || Q_quant)`. Truncating outright and renormalizing the retained probabilities are two different approximations, and neither has a guaranteed bias direction.

The report includes mean, median, p99, and max. The tail is where quantization tends to hurt quietly: a model with a healthy mean KLD can still have occasional positions where it is badly wrong. Ranking and domination in `compare` use mean KLD only; read the p99 column directly if the tail matters for your use case.

## Reproducibility controls

The probe is teacher-forced and never calls a sampler. Corpus tokens drive both forward passes, so sampler seeds and temperature do not control the measurement.

The metrics widen logits to fp32 before KL arithmetic and the argmax comparison (`metrics/flip.py`):

```python
ref_top = mx.argmax(ref_logits.astype(mx.float32), axis=-1)
quant_top = mx.argmax(quant_logits.astype(mx.float32), axis=-1)
```

Widening stabilizes metric arithmetic, but it cannot recover precision lost while the model computed the logits or make an existing finite-valued argmax more deterministic. The `mx.eval` call after each chunk bounds the lazy graph and materializes the reduced outputs before the per-chunk caches are dropped. That is a memory-lifetime boundary, not a cross-run determinism guarantee. Reports record the model revisions and software versions; bitwise reproducibility across releases or devices is not promised. The corpus provenance records the WikiText-2 dataset revision the text came from, and whether the tokenizer put a BOS token at the start of the first chunk (`bos_policy`: `first-chunk` or `none`).

## The exact-zero guard

A run that returns exactly zero KLD and exactly zero flip rate raises `ExactZeroError` rather than silently reporting perfect fidelity. The check is in `probes/_paired.py`:

```python
def _check_exact_zero(*, kl_mean: float, flip_rate: float, context: str) -> None:
    if kl_mean == 0.0 and flip_rate == 0.0:
        raise ExactZeroError(
            f"KLD and flip were exactly 0 — {context}. "
            "This is never a silent 'perfect fidelity'."
        )
```

The guard triggers when both metrics are exactly zero, not just near-zero. That outcome is indistinguishable from a bypass without further diagnosis — for example, a cache that was never quantized or a configuration dead-end. Reporting it as a valid fidelity score would therefore be unsafe.

## What the numbers don't say

KLD measures how much the quantized distribution differs from the reference on the evaluation corpus. It does not measure downstream task accuracy. *Accuracy Is Not All You Need* (arXiv:2407.09141) shows that aggregate benchmark accuracy can hide answer flips and reports worse MT-Bench results for compressed models on a free-form generative task. It does not evaluate long-context or code workloads, so the short WikiText-2 windows here provide no evidence about either domain. Every report records the corpus, token count, and mode so the number carries its own qualification.

Perplexity delta is a related but distinct signal: it scores the realized next corpus token (`token_nll = -log softmax(logits)[target]`), while mean KLD measures full-vocabulary drift. They correlate but can diverge when the reference distribution doesn't concentrate on the observed token. See [docs/ranking-principles.md](ranking-principles.md) for how perplexity delta interacts with ranking.

In the mlx-lm 0.31.x path used by the current reports, the quantized run composes attention from two `mx.quantized_matmul` calls against packed Keys and Values. The reference uses standard SDPA. The measured drift bundles the quantizer's numerical error with the different attention path's numerics. That is the real end-to-end cost of running the model, but the report says so rather than attributing everything to the quantizer alone. See [docs/ranking-principles.md](ranking-principles.md) for how this interacts with Pareto ranking.

## Reading these numbers next to llama.cpp's

If you have measured a GGUF with llama.cpp's `--kl-divergence`, you will want to know how this tool's numbers differ. At a 512-token window the setup matches in four ways: the KL runs from the reference to the quantized model, neither tool truncates the distribution to a top-k, chunks do not overlap, and a final partial chunk is dropped.

Three differences change the number.

llama.cpp scores only the second half of each chunk, starting at [`n_ctx/2`](https://github.com/ggml-org/llama.cpp/blob/df9beac7153166550571c70cc667f270b745da49/tools/perplexity/perplexity.cpp#L1771). That is 255 of the 511 predicted positions in a 512-token chunk. This tool scores all 511 in its default stress mode and in the weight probe, so the early positions stay in. The stress-mode depth buckets in "Drift by position depth" show that early regime. Deployment mode scores only the positions after the quantization boundary.

llama.cpp also [replaces the first token of every chunk with BOS](https://github.com/ggml-org/llama.cpp/blob/df9beac7153166550571c70cc667f270b745da49/tools/perplexity/perplexity.cpp#L1798-L1799) when the model's vocabulary adds one. This tool does not insert a BOS. It keeps the one the tokenizer adds, at the start of the first chunk only, and records which case applied as `bos_policy` (`first-chunk` or `none`).

Finally, llama.cpp's base file [stores each position's log-probabilities as 16-bit integers](https://github.com/ggml-org/llama.cpp/blob/df9beac7153166550571c70cc667f270b745da49/tools/perplexity/perplexity.cpp#L93-L100) with a per-row scale, and only entries with a base [log-probability above −16](https://github.com/ggml-org/llama.cpp/blob/df9beac7153166550571c70cc667f270b745da49/tools/perplexity/perplexity.cpp#L229) enter the sum. This tool keeps fp32 logits over the whole vocabulary and applies no cutoff.

None of these effects has been measured here, so this document gives no size for any of them.

Matching all three settings would still not make a GGUF number and an MLX number a pair. A GGUF and an MLX checkpoint are converted and quantized by different tools, and llama.cpp tokenizes with the vocabulary stored in the GGUF, so neither the reference weights, the quantized weights nor the token stream is guaranteed to be the same. The two numbers are not one experiment with a single thing changed. This tool compares MLX configurations with each other on one fixed chunking contract. It makes no claim across tools and has no mode that imitates llama.cpp.

Other tools have made other choices. [`sammcj/mlx-kld`](https://github.com/sammcj/mlx-kld/blob/3b84048a8f1b73c00e2de073127d4229c42ffa9f/mlx_kld/compare.py) copies the half-chunk skip in its long mode only (`score_start = n_ctx // 2` in `_prepare_streamed_chunks`).

## What the weight report can and cannot say about the method

A weight-fidelity report describes the geometry of the model it loaded, not the recipe that produced it. mlx-lm's quantizers all write the same kind of `quantization` block into `config.json`: a top-level `bits` and `group_size` (and sometimes `mode`), plus optional per-module entries — a dict of `bits`/`group_size` for a module quantized differently, `True` for a module quantized at the top-level defaults, `False` for one left alone. Repos written by the current `mlx_lm.convert` carry the block twice, under `quantization` and `quantization_config`; repos written by other mlx-lm tools or older conversions, including the ladder's `-4bit-AWQ` repo, carry only `quantization`, and the probe reads `quantization` first either way. Nothing in that block says whether the scales were learned (`mlx_lm.dwq`), the weights pre-scaled (`mlx_lm.awq`), or the per-layer bit widths chosen by sensitivity (`mlx_lm.dynamic_quant`): a repo published as DWQ has a config indistinguishable from a plain 4-bit one, and a repo published as AWQ simply lists every module with the geometry it ended up with. The report therefore never labels a method. The repo id may say `-DWQ`; the tool did not check that, and says so in a standing note.

What it does report is measured from the loaded model. `quant_geometry` lists each distinct (bits, group size) combination and how many modules use it; `quant_n_full_precision` counts modules that could have been quantized (linears, embeddings) but were not; `quant_precision` is `uniform` when at most one bit width is in use and `mixed` otherwise — a model quantized at 4 bits with a group-32 embedding is uniform, one with 4- and 5-bit layers is mixed. These are read from the modules themselves rather than from the config entries, because the entries describe how the converter wrote the file, not the model: a block written by `mlx_lm.awq` lists norms and rotary-embedding modules as `False` even though they hold nothing quantizable, and mlx-lm's converter silently skips any module whose width is not a multiple of the group size without recording it. `quant_bits` and `quant_group_size` stay as the declared top-level defaults.

`quant_bits_per_weight` is the effective precision: the loaded model's array bytes times eight, divided by its parameter count, using the same definition `mlx_lm.convert` prints — scale and bias storage included, unquantized parameters included. A uniform 4-bit, group-64 model comes out at 4.50 (4 bits plus two fp16 values per 64 weights). It is a per-parameter view of the model's size, not a second cost axis beside the on-disk bytes the ranking uses.

Unlike the KV probe, both runs use standard attention, so the drift is the deployed quantized model's weight-quant cost with no quantized-attention kernel folded in. It does still include the quantized-matmul kernel's numerics, which is exactly what you run when you load the model.

## Stress vs deployment — what each number measures

`--quantize-start N` computes the first N prediction positions while both runs use full-precision caches. At the boundary, the quantized run converts its entire stored cache, including the prefix, in one step. Later entries are quantized as they are written. The reported metrics exclude the first N positions because their logits were computed before conversion and match the reference.

Post-boundary positions therefore read through a quantized prefix as well as quantized new entries. That storage state resembles stress mode, but the computation history differs: deployment mode produced the prefix activations while attention still used a full-precision cache. The committed deployment sample and the stress samples run the same corpus geometry — 100 chunks of 512 tokens — but they do not score the same positions. At `quantize_start=256` the deployment run reports 25,500 positions, the tail of each window, while stress reports all 51,100. The deployment average is therefore taken over positions that sit deeper in the window than stress's, on top of the differing computation history above, so reading the two numbers side by side does not establish equal drift.

For the stock cache, deployment mode exercises the `to_quantized` conversion path that mlx-lm uses in practice; for a third-party cache the stored prefix is replayed into a fresh cache, which no shipped deployment does, so those deployment numbers describe a hypothetical deployment. Stress mode quantizes from an empty cache and never touches the path that converts existing full-precision entries. A quantizer that behaves differently on pre-filled data is therefore invisible to stress mode. Deployment mode also preserves the exact pre-boundary computation history, even though it does not preserve the prefix's storage type after conversion.

What these numbers do not cover: the probe's 512-token chunk window is not a long document. mlx-lm's own generate command delays conversion until token 5000, but it then quantizes those stored prefix entries too. The probe measures post-boundary cost one chunk at a time. Deployment numbers are a per-chunk proxy, not a real-deployment average over long-form generation.

## Partial coverage of hybrid models

Some models do not use one cache type for every layer. Gemma-3 interleaves full-attention layers with sliding-window layers; several recent models interleave attention layers with state-space (Mamba-style) layers. mlx-lm builds a per-layer cache list to match: a `KVCache` for a full-attention layer, a `RotatingKVCache` for a sliding-window layer, a state array for an SSM layer. Only the `KVCache` layers have a quantized form.

The `kv` probe quantizes the layers it can and leaves the rest at full precision. The reported drift is the cost of quantizing that subset. The report records the split — how many layers were quantized, and the type and count of the ones skipped — and refuses the model only when no layer can be quantized at all (a pure state-space model has no KV cache to measure). If the model's forward cannot run over a mixed quantized and full-precision cache, the probe flags it with a clear error before scoring any chunk, rather than failing part-way through a run.

This is a partial measurement, and what it corresponds to in mlx-lm depends on which layer type was skipped. For a sliding-window hybrid it is a configuration mlx-lm never reaches. In mlx-lm 0.31.3 a sliding-window layer's `RotatingKVCache` defines `to_quantized`, but the method raises `NotImplementedError`, and the conversion gate in `generate.py` checks only that the method exists and that the layer has reached the start offset, never whether the method works, so the run crashes at the conversion point instead of skipping the layer. The `mlx_lm.generate` command line starts conversion at token 5000 by default, prompt tokens included, so a long prompt trips the crash during prefill and a shorter one trips it once the cache reaches that length; the Python API defaults the start to 0 and crashes on the first prefill chunk. An attention plus state-space hybrid is different. Its state-space layers define no `to_quantized` at all, so the same gate passes over them without a message, and mlx-lm does generate with that mixed cache. The probe's partial number answers a narrower question in both cases: if only the quantizable layers were quantized, this is what it would cost. For a sliding-window hybrid that is a cost no shipped configuration pays; for a state-space hybrid it is the cost mlx-lm's own generate path pays once conversion starts. Read it as the quantizer's effect on the layers it reaches, not as the model's deployed KV-quant cost.

Partial coverage runs in stress mode only. Deployment mode converts the whole stored prefix at the boundary, which fails on a sliding-window layer, so a partial model is refused there rather than measured. The quantizer-only control lane is refused for the same reason. It runs in the `kv` command; `compare kv` does not rank a partial model, because a partial cache's cost is not comparable to a fully-quantized one on the same frontier.

MLA models (DeepSeek and similar) are not partial. What their cache stores, and what the probe can do with it, is covered in [the next section](#mla-models-and-what-their-cache-stores).

## MLA models and what their cache stores

Multi-head latent attention (MLA) models such as DeepSeek's do not cache per-head keys and values the way multi-head and grouped-query models do. They project the hidden state down to a compressed latent and rebuild keys and values from it. What ends up in the cache depends on how the model code is written, and mlx-lm 0.31.3 has two layouts.

`deepseek_v2` rebuilds the keys and values first and caches the expanded per-head tensors in a plain `KVCache`: K at 192 dimensions per head (128 plus 64 of rotary) and V at 128. To the cache these look like any other model's keys and values, so mlx-lm's quantized cache and `affine` run on them unchanged. Read from TurboQuant-MLX's kernel source rather than from a run, its kernels take a power-of-two width up to 256, and 192 is not a power of two. `turboquant` sends both K and V through those kernels, so the tool refuses it on `deepseek_v2`, naming the key width. `turboquant-vonly` sends only V through them and is allowed, because V is 128 wide and K stays in a plain 16-bit cache. `deepseek_v3`, and the model types that reuse its code, cache a pair instead, `(kv_latent, k_pe)`: the compressed latent and the rotary key.

For the expanded layout, on `mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx` (stress mode, 100 chunks of 512 tokens) the cost is an ordinary KV-quantization cost, measured the usual way:

| method | cost | KL mean | KL p99 | flip | bundled KL | verdict |
|---|---|---|---|---|---|---|
| `4:64` | 77.8 KB | 0.2760 | 2.4097 | 0.2237 | 0.2763 | bad |
| `affine:8:4` | 119.2 KB | 0.0199 | 0.2136 | 0.0606 | — | bad |
| `8:64` | 146.9 KB | 0.0055 | 0.0618 | 0.0304 | 0.0055 | marginal |

All three are on the frontier. The committed report is `_artifacts/samples/compare/kv-deepseek-v2-lite-methods.md`.

The cost column counts keys at 192 dimensions and values at 128, each at its own width. In all three rows it equals the bytes per token measured on the stored cache. The tool reads the two widths from the model type and config fields, and it knows them for `deepseek_v2` and `youtu_llm`. A model whose config has MLA fields under any other model type, such as DeepSeek-V3, Kimi or MiniCPM3, gets no cost, because the tool cannot state its widths from the config. A configuration scored on such a model is not ranked and is not on the frontier. The Markdown output lists it under "Excluded (not ranked)" with its KL mean, flip rate and verdict, in a line such as ``- `affine:8:4` — cost unavailable (KL mean 0.0812, flip 0.0050, verdict marginal)``. Its full report is in `--format json`, and its measured bytes per token is the stored figure. The rows above tell you what quantizing the expanded keys and values costs on this model and corpus. They say nothing about a model that caches a latent.

On `deepseek_v3` the stock quantized cache does not run. Its attention expects plain arrays back from the cache, and a quantized cache hands back tuples of packed arrays and scales instead. Attention fails on the first forward with an `AttributeError` in the `deepseek_v3` attention path of mlx-lm 0.31.3 (measured on `mlx-community/Moonlight-16B-A3B-Instruct-4-bit`; with transformers 5.22.0 or later, Moonlight's own tokenizer code needs `--allow-custom-code` before a run gets that far). The probe therefore refuses a model whose attention cannot run on the chosen cache before it scores anything. The message names the model type and suggests `affine:<k>:<v>`, which stores the latent quantized but hands attention full-precision arrays. TurboQuant is refused on a latent layout too: the tool does not model its widths, so it refuses rather than guess.

The `affine` method dequantizes on fetch, and it does run. On Moonlight (27 layers, `deepseek_v3`) it ran end to end on the latent cache. Over 64 synthetic tokens (`mx.arange(1, 65) % vocab`, batch 1, no tokenizer):

| method | KL mean | KL median | KL max |
|---|---|---|---|
| `affine:8:8` | 0.0020 | 0.0009 | 0.0127 |
| `affine:4:4` | 0.0985 | 0.0922 | 0.3507 |

Logits stayed finite, and the reference run used a plain `KVCache`. These numbers show that the cache runs and that the 4-bit setting drifts further than the 8-bit one. Sixty-four arbitrary token ids are not a corpus, so take no quality figure from them. The run is committed as `_artifacts/samples/mla/moonlight-latent-cache.json` (revision `8503ff1a`, mlx 0.31.2, mlx-lm 0.31.3). To repeat it, run `uv run --no-sync python scripts/spike_mla_latent_cache.py --out result.json`; the script loads only a locally cached snapshot and refuses repos that ship their own model code.

A latent-cache number needs careful reading. In MLA the latent is shared: the keys and the values are both rebuilt from it, so a quantization error in the latent reaches both. In a multi-head or grouped-query cache the errors in K and V enter attention separately, and the KV methods here treat them that way. A KL measured on a latent cache is therefore not comparable byte for byte with a KL measured on an MHA or GQA model's keys and values, even at the same bit width, and it is not comparable with the expanded-cache rows above either. The tool has not measured a latent cache on a corpus yet, so it makes no claim about what an MLA model's latent costs at 8 or 4 bits. What it covers today is expanded-cache MLA models (the table above) and a refusal, with a pointer to `affine:<k>:<v>`, for models whose cache cannot be quantized by mlx-lm's own cache.

## Measuring a third-party cache

The KV probe scores any cache implementation that satisfies its method protocol, not only mlx-lm's `QuantizedKVCache`. What differs between methods is the attention path each one rides, and that difference is exactly what the drift number bundles:

| method | attention path | what the drift measures |
|---|---|---|
| stock | two `mx.quantized_matmul` calls against the packed K/V, then a precise softmax | quantizer error plus the quantized-attention kernel's own numerics (see "What the numbers don't say" above) |
| turboquant | dequantizes the cache on fetch and runs standard SDPA, the same kernel the reference run uses | quantizer error alone |
| turboquant-vonly | K stays in a plain fp16 cache and rides standard SDPA untouched; only V dequantizes on fetch through the port's V-only cache, also onto standard SDPA | quantizer error alone, V-side only — K is never quantized |
| affine | dequantizes on fetch (`mx.quantize`/`mx.dequantize`, independent K and V bit widths) and rides standard SDPA — no shipped cache runs this layout | quantizer error alone, for a per-side K/V bit width that exists nowhere else in this table |

Dequantizing on fetch has a memory cost the stored-bytes column doesn't show. TurboQuant's working set is four step-256-padded buffers shaped `(n_layers, n_kv_heads, window, head_dim)`, not two: the prefill forward's transient full `all_k` and `all_v` dequantizations (freed once that forward returns) plus the two working copies (`_k_deq_buf`, `_v_deq_buf`) the port keeps resident after every `update_and_fetch`. Derived from those four buffers on Llama-3.2-1B geometry, that puts TurboQuant's resident memory at roughly 2.3× an fp16 cache. `turboquant-vonly` carries only the V-side half of that working set — K stays a plain fp16 cache riding standard SDPA untouched, so only V's prefill transient and its single retained `_v_deq_buf` count. `affine` carries none of it: its per-fetch dequantization covers the exact window rather than a step-256-padded buffer, and the transient is freed immediately after each fetch, so its working set scales with chunk length alone.

The chunk-length memory ceiling was originally validated on the stock cache alone. A method name outside `RECEIPTED_METHODS` in `probes/kv.py` still narrows that margin, and the report warns when it runs above the 512-token default; the next section records which method names now carry a measured long-window receipt of their own.

Deployment mode for a third-party cache can't reuse mlx-lm's in-place `to_quantized` conversion, since that method doesn't exist on a third-party cache. Instead, each layer's full-precision state is sliced to `offset` (the stored tokens, never the step-padded buffer mlx-lm allocates ahead of use), replayed through a fresh quantized cache with a single `update_and_fetch`, and then trimmed with `trim(0)` to drop the dequantized working buffers the port retains after that call.

Every report carries four fields identifying what produced it: `kv_method` (`"stock"`, `"turboquant"`, `"turboquant-vonly"`, or `"affine"`), `kv_method_params` (the method's own parameters — `bits`/`group_size` for stock, `bits`/`seed` for TurboQuant, `v_bits`/`seed` for TurboQuant V-only, `k_bits`/`v_bits`/`group_size` for affine), `kv_method_provenance` (package name, installed version, and, for a git-pinned port, the installed and pinned commit hashes), and `measured_kv_bytes_per_token` (the stored bytes per token actually measured at runtime, alongside the analytic cost `compare` ranks on). A method may also carry its own seeded rotation: TurboQuant seeds its Key rotation from `seed` and its Value rotation from `seed + 1`, both recorded in `kv_method_provenance`.

## Decomposing bundled and quantizer-only drift

Every method above dequantizes on fetch except stock, so its own reported number is already the quantizer's cost alone — there is nothing bundled to separate. Stock is different: its deployed path bundles quantizer error with the numerics of its own two-`mx.quantized_matmul` attention. `kv --control` runs a third forward per chunk to separate them: the same corpus tokens, through a cache that dequantizes on fetch and rides standard SDPA at the method's own bits and group size. That control cache is exactly `AffineKVMethod(k_bits=bits, v_bits=bits, group_size=group_size)` — the class `compare kv` ranks `affine:k:v` configurations with, called here with matching K and V bit widths. The report then carries two lanes: `kl` (the deployed path) and `control_kl` (the quantizer-only path), plus a `drift_footing` field that names which lane the report's own `verdict` grades — always `"bundled"` for a stock report, control lane or not.

`compare kv` ranks every target on the quantizer-only number. A method that already dequantizes on fetch ranks on its own `kl`; stock ranks on its control lane's `kl` instead of its bundled one. The comparison table still shows stock's bundled number in a separate `bundled KL` column, so the deployed-path cost isn't hidden — it's just not what decides the Pareto frontier or a `--max-kld`/`--min-tier` pick.

On the committed sample, stock `4:64` measures a quantizer-only mean KL of 0.1485 and a bundled mean KL of 0.1477 — the bundled path landing slightly *lower*. That is not evidence the quantized-attention kernel improves fidelity, and the gap is not a kernel-purity score in general. Both numbers are read off the model's final logits after all 16 of Llama-3.2-1B's layers, and each lane is an independent 16-layer forward: the bundled lane's every attention call ran the two-quantized-matmul composition, the control lane's every attention call ran standard SDPA on dequantized tensors. A per-layer numerical difference between the two paths does not survive to the final logits unchanged — softmax, residual adds, and RMSNorm at every later layer can amplify it, damp it, or flip its sign before it reaches a scored position. Subtracting the two end-to-end KL numbers mixes that compounding in with whatever the attention kernel itself contributed, so a small measured gap says the two paths land close together at this configuration and model scale — not that the kernel's own contribution is small, negative, or absent in general. A different model, bit width, or corpus could compound the same per-layer difference into a larger gap, or a reversed one.

## Drift by position depth

Every stress-mode report over a fixed-window corpus also buckets its per-position KLD by depth. The scored positions in each chunk split into eight equal-width ranges (`metrics/depth.py::bucket_by_depth`), and each range's mean and p99 KLD are pooled across every scored chunk. A model whose quantizer cost grows the further it reads into a window shows a rising KL mean from the first bucket to the last; a model whose cost doesn't depend on depth shows a flat table.

The table only appears in stress mode, and only when every scored chunk carries the same number of positions. Deployment mode's post-boundary region isn't a fixed width across configurations, and pooling an unequal-length corpus by position index would conflate depth with wherever a chunk happens to end. When the scored chunks don't match in length, the probe drops the table and adds a report warning that points back to this section instead of publishing a number that misrepresents depth.

A measured example, run with `--chunk-length 4096` to widen the window:

```bash
mlx-quant-fidelity kv mlx-community/Llama-3.2-1B-Instruct-4bit \
  --kv-bits 4 --chunk-length 4096 --max-chunks 12
```

This run was made with an earlier release, on mlx 0.31.2 and mlx-lm 0.31.3. The current [memory check](#memory-guards) refuses the command above; on a 32 GB M1 Max the longest window for this model is 2931 tokens (calculated).

Llama-3.2-1B at 4-bit KV, M1 Max, WikiText-2 test (12 chunks of 4096 tokens, the same ~50k-token corpus coverage as the 512-token samples):

| positions | KL mean | KL p99 |
|---|---|---|
| 0-510 | 0.1485 | 0.9470 |
| 511-1022 | 0.1455 | 0.8659 |
| 1023-1534 | 0.1534 | 0.9329 |
| 1535-2046 | 0.1479 | 0.9568 |
| 2047-2558 | 0.1439 | 0.9048 |
| 2559-3070 | 0.1572 | 0.9835 |
| 3071-3582 | 0.1537 | 0.9757 |
| 3583-4094 | 0.1554 | 1.0237 |

On this model and corpus, drift at position 4000 looks about the same as drift at position 60: quantization cost isn't building up across the window at these lengths. The full report, including the 8-bit KV counterpart, is under [`_artifacts/samples/`](../_artifacts/samples) (`llama-3.2-1b-4bit-kv4-cl4096.md`, `llama-3.2-1b-4bit-kv8-cl4096.md`).

Depth buckets get more informative as the window grows, so `kv` and `compare kv` take a `--chunk-length` option (default 512, capped at 4096). Paired fp32 logits for one chunk scale with window length times vocabulary size, so a longer window costs proportionally more memory — both runs hold a full logits tensor at once before it collapses to per-position scalars. Measured peaks on Llama-3.2-1B-4bit at kv4, group size 64 (Apple M1 Max, 32 GB, mlx 0.31.2; reproducer: `scripts/spike_long_window_memory.py`). They were measured with an earlier scoring step, which built the four per-position results together:

| chunk length | peak memory | source |
|---|---|---|
| 512 | 2.27 GiB | committed sample report |
| 1024 | 3.86 GiB | reproducer run, no committed artifact |
| 2048 | 7.09 GiB | reproducer run, no committed artifact |
| 4096 | 13.53 GiB | committed sample report |

The two confirmed rows are the `peak_memory_bytes` recorded in `_artifacts/samples/llama-3.2-1b-4bit-kv4.json` and `llama-3.2-1b-4bit-kv4-cl4096.json`. The 1024 and 2048 rows were measured by the reproducer above but its output directory is not committed, so they cannot be checked against the repository.

That table covered the stock cache only. The same spike script takes a `--method` flag (`stock`, `turboquant`, `turboquant-vonly`, `affine`, `stock-control` — stock run with the quantizer-only control forward), and each lane writes its own resumable artifacts under `_artifacts/spike_long_window/<lane>/`, keeping the `stock` lane's flat legacy path so the baseline record above stays valid. None of the following numbers is a committed sample; all four lanes are reproducer-only runs, on the same model, revision, and hardware as the table above (2026-08-26, mlx 0.31.2, the same earlier scoring step):

| lane (config) | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|
| turboquant (`turboquant:4`) | 2.27 GiB | 3.90 GiB | 7.15 GiB | 13.65 GiB |
| turboquant-vonly (`turboquant-vonly:4`) | 2.40 GiB | 3.91 GiB | 7.17 GiB | 13.70 GiB |
| affine (`affine:8:4`) | 2.27 GiB | 3.87 GiB | 7.09 GiB | 13.54 GiB |
| stock + `--control` (`4:64`) | 2.38 GiB | 3.86 GiB | 7.09 GiB | 13.53 GiB |

Every cell above finished at `rc=0`: no watchdog abort, no wall-clock timeout, and no refusal from the pre-flight check as it stood then. Each lane's 4096 peak also landed under that check's per-lane estimate: for turboquant it was about 13.67 GiB of paired logits plus roughly 0.25 GiB of method working set, against a measured 13.65 GiB. So 4096 tokens ran at this vocabulary for every method name in `RECEIPTED_METHODS` (`stock`, `turboquant`, `turboquant-vonly`, `affine`) and for `stock` with `--control`. That does not mean 4096 runs today: the current check counts more and refuses that window at this vocabulary. These peaks also scale with vocabulary, so a larger-vocabulary model needs its own measurement.

4096 is a hard ceiling — `chunk_length` above it raises before a model loads. It is not a promise that 4096 fits: that is decided per machine by the check below. When a window passes the check but its estimate is over 4 GiB, the report carries a memory warning.

The estimate counts ten arrays of fp32 values, each one window of positions by the vocabulary size, plus the method's and the control lane's own buffers. Ten is provisional. It sits above the highest peak seen on small stand-in models (8.5 arrays on mlx 0.32.5 and 0.33.0, 6.5 on 0.31.2) and has not yet been checked on a real model. To measure those peaks yourself, run `uv run --no-sync python scripts/measure_scoring_peak.py`. It uses small random stand-ins and downloads nothing. The records, from an M1 Max with 32 GB on macOS 27.3, are under [`_artifacts/samples/scoring_peak/`](../_artifacts/samples/scoring_peak). They were taken on this release's code shortly before it was committed; each record lists the files that were not committed yet.

For a vocabulary of 128,256, a 4096-token window counts 19.6 GiB and a 2048-token window 9.8 GiB (calculated).

The measured peaks in the tables above come from a model with a vocabulary of about 128,000 tokens, and because the footprint scales with vocabulary as well as window length, a model with twice that vocabulary needs roughly twice the memory at the same window. The 4096 ceiling on its own is therefore not a sufficient guard. Before scoring a window, the probe compares that estimate with the wired-memory cap it installs on the current device, at most 20 GiB, and refuses any window that would claim more than 70% of it, so never more than 14 GiB. That refusal can land on a window the tables above show as having run. The message names the longest `--chunk-length` that fits, or says that none does. The fraction is deliberately cautious, because a real run also holds the model weights and the cache beside the logits. A second check covers the weights directly; see [Memory guards](#memory-guards).

On a 32 GB M1 Max the longest `kv` window is 2931 tokens at a vocabulary of 128,256, 2474 at 151,936 (3534 in 0.12.2) and 1434 at 262,144 (2049 in 0.12.2). These lengths are calculated for the stock cache without `--control`; the model weights and the KV cache must also fit, which can shorten them.

A corpus passed from Python declares its own window in `provenance.chunk_length`, and the check counts that figure. A chunk to be scored that is longer than the declared length raises `CorpusError`.

On the models sampled so far, at windows up to 4096 tokens on WikiText-2, the depth curve is close to flat: 4-bit and 8-bit KV cost about the same near position 60 as near position 4000. That is not evidence that KV quantization is depth-insensitive in general. It's what these specific checkpoints show, on this corpus, at these window lengths — and short-prose windows this size are still well short of the context lengths where other work has found the effect. Depth sensitivity has been reported at longer context elsewhere: one study finds KV-quantization drift widening past roughly 4k tokens of context (arXiv:2607.05399), and another traces error accumulation over long reasoning-style generations (arXiv:2606.03458).

Neither external result is directly comparable to the table above. Both study generation over spans longer than this probe's 4096-token ceiling, and this probe's depth table comes from teacher-forced windows: it measures attention over a longer *quantized cache*, not the compounding error of a model sampling its own tokens over many steps. A flat curve at 4096 says the quantizer's cost doesn't grow with attention span in that range on these checkpoints — it says nothing about what happens once a model is generating against its own quantized history for tens of thousands of tokens.

## Reading the KV-cache and weight cost tables

The [README](../README.md) shows a chart and two tables of what KV-cache and weight quantization cost.

Bar length is mean KL divergence alone. Bar color is the overall verdict, which also weighs the p99 tail and the top-token flip rate, so a short bar can still be amber, and the 4-bit Llama-3.2-3B bar is red inside the amber band. [docs/threshold-policy.md](threshold-policy.md) lists the ceilings.

The weight rows come from WikiText-2 test, 100 chunks of 512 tokens, on an M1 Max with 32 GB; the committed reports are under [`_artifacts/samples/weights`](https://github.com/IonDen/mlx-quant-fidelity/blob/main/_artifacts/samples/weights).

8-bit weights are near-lossless: about 2% of top tokens flip and perplexity barely moves. Across the three 4-bit rows, 4-bit flips 15 to 21% of top tokens and perplexity climbs by 0.9 to 3.5 perplexity units, worst on Llama-3.2-1B. The Qwen2.5-7B row compares 4-bit against 8-bit rather than bf16, so its drift is relative to an already-quantized reference, not full precision. The verdict tiers are provisional, anchored to these q8 and q4 reference points on short prose rather than to downstream task accuracy.

## Memory guards

Unified memory is shared with the operating system, and a GPU allocation that doesn't fit pages instead of failing. A sustained paging storm can take the whole machine down, not just the process. The probes therefore refuse an oversized run before allocating anything, rather than reporting afterwards that it was too big.

The KV probe runs two checks before it builds a cache or runs a forward pass. The first is the logits check described above: the per-chunk estimate (ten logits-sized arrays plus the method's and the control lane's own buffers) may use at most 70% of the wired-memory cap the tool installs. The second adds the model's weights: weights plus that working set must fit in the device's recommended working set less 2 GiB. The model is loaded lazily, so its weights are sized from the parameters' metadata before they are materialized; the first forward pass is what reads them into memory. The second check also counts the KV caches the run holds: the reference run's fp16 cache (mlx-lm grows it in blocks of 256 tokens), the scored method's stored cache and, in deployment mode, the full-precision prefix held before conversion. The first check leaves them out; the 30% of the cap it does not use leaves room for them and for the weights. On a 32 GB M1 Max (working set 24.96 GiB), an 8B bf16 model (about 15 GiB of weights) at a 2048-token window and a vocabulary of 128,256 passes the first check with 9.8 GiB of logits (calculated) and fails the second, where 0.9.0 would have run it.

Both checks need the vocabulary size and layer geometry. Some mlx-lm architectures keep these under a nested `text_config`; the probe reads them from there. If the vocabulary still can't be derived, a window above 512 tokens is refused, and at 512 or below the report carries a warning that the budget was unchecked.

The weights probe holds two models at once, so its check runs before either loads. It reads both `config.json` files before either model loads and refuses a mismatched pair there (a different architecture or vocabulary, or a "quantized" repo whose config declares no quantization). It then sizes each repo from the local cache or, for a repo not downloaded yet, from its Hub file listing (the root `model*.safetensors` files mlx-lm loads), adds the per-chunk logits at the corpus window, counted as the same ten arrays, and refuses the pair if weights, logits and 2 GiB of headroom exceed the device working set. The refusal names the longest window that would fit, if there is one, for a corpus passed from Python. When neither source gives a size, the run proceeds and the report says the pre-flight was skipped.

Two backstops sit behind those checks. Every entry point, the Python API included, caps MLX's buffer cache at 4 GiB, since freed buffers stay resident in that cache until it is trimmed. The CLI also runs a watchdog thread that polls MLX's active plus cached memory every 50 ms and exits with code 3 once the total passes the device's memory size less 4 GiB. `compare weights` runs each target in its own process, with the same watchdog and a wall-clock limit (`--worker-timeout`).

Process isolation has a cost. Each `compare weights` target loads the reference again and recomputes its logits over the whole corpus, so a five-target comparison runs the reference forward five times. Sharing it would need both models of every pair, or the reference logits, to stay resident across targets. On a 32 GB machine that trade was made in favor of one pair per process.

## References

- `probes/kv.py`: `_score_chunk`, `score_kv_config` — teacher-forced paired KV scoring.
- `metrics/kl.py`: `kl_divergence` — full-vocab KLD, fp32, `log_softmax` + `mx.where` zero-guard.
- `metrics/flip.py`: `top_token_flips` — fp32 argmax disagreement.
- `metrics/perplexity.py`: `token_nll` — `-log softmax(logits)[target]`, fp32.
- `probes/_paired.py`: `_check_exact_zero` — `ExactZeroError` on exact-zero KLD and flip.
- `metrics/depth.py`: `bucket_by_depth` — equal-width depth buckets pooled across scored chunks.
- `probes/kv_methods.py`: `StockKVMethod`, `TurboQuantKVMethod`, `TurboQuantVOnlyKVMethod`, `AffineKVMethod` — the cache-method protocol, provenance, and prefix-replay logic behind "Measuring a third-party cache"; `StockKVMethod.control_method` — the quantizer-only control lane behind "Decomposing bundled and quantizer-only drift."
- `scripts/spike_long_window_memory.py` — the chunk-length memory measurement above, run per `--method` lane.
- llama.cpp `llama-perplexity --kl-divergence-base` — the KLD direction convention this tool follows.
- *Accuracy Is Not All You Need* — arXiv:2407.09141.
- KV-quantization drift at longer context — arXiv:2607.05399.
- Error accumulation over long reasoning generations — arXiv:2606.03458.
