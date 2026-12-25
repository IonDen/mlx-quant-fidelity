# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.12.3] - 2026-12-25

Upgrade if you run 0.12.2 and score windows longer than 512 tokens, whatever your mlx version: its memory check counts less than the scoring step needs, so a long window can pass the check and then use far more memory than the check allowed for. The gap is larger with mlx 0.32.1 or newer, where mlx changed `log_softmax` (0.32.0 does not have the change). On mlx 0.31.2, small stand-in models also went above the 7 arrays that 0.12.2 counts (one array is the model's full fp32 output for one window), while the one run on a real model there stayed under it.

Upgrade, too, if you use mlx-lm 0.32.2. With it, 0.12.2 stops with an error when `--quantize-start` is above 0 and you use `turboquant`, `turboquant-vonly`, `affine` or `--control`.

Run `pip install -U mlx-quant-fidelity`, or `uv pip install -U mlx-quant-fidelity` (`uv tool upgrade mlx-quant-fidelity` for a tool install). The check is stricter, so some runs that 0.12.2 accepts are now refused. A Python call also fails now if its corpus declares a chunk length shorter than a chunk to be scored.

Nothing in this release was run on a real model. The whole test suite that needs no model weights was run on mlx 0.33.0 and 0.32.5 with mlx-lm 0.32.2, and on mlx 0.31.2 with mlx-lm 0.31.3.

### Fixed

- The memory check counted too little. In 0.12.2 it counted 7 arrays. On small stand-in models, the 0.12.2 scoring step typically peaked at about 9 to 13.5 arrays for one chunk on mlx 0.32.5 and 0.33.0, and at about 7 to 9.5 on 0.31.2, depending on the mode and the size. With mlx 0.32.1 or newer, `log_softmax` needs one more such array per call. Single runs can go much higher. The four per-position results (KL, top-token flip and the two negative log-likelihoods) are now computed one after the other. They are the same bit for bit, and on the same stand-ins the new step never went above 8.5 arrays on mlx 0.32.5 and 0.33.0, or 6.5 on 0.31.2.
- The check now counts 10 arrays. That count was measured on small stand-in models on mlx 0.31.2, 0.32.5 and 0.33.0, and a run on real weights has not confirmed it yet. To measure the stand-in peaks yourself, run `uv run --no-sync python scripts/measure_scoring_peak.py`. It uses small random stand-ins and downloads nothing. The records are in `_artifacts/samples/scoring_peak/`, from an M1 Max with 32 GB on macOS 27.3. The one measurement on a real model (Llama-3.2-1B-4bit, mlx 0.31.2, with the earlier scoring step) came to about 6.6 arrays. That is lower than stand-ins reach with the same code, probably because mlx frees some buffers earlier when the arrays are large.
- On `minicpm3`, `deepseek_v2` and `youtu_llm`, the check now sizes the KV cache on the heads and widths the model really stores. MiniCPM3-4B at a 4096-token window was counted about 0.65 GB too low. On `deepseek_v2` and `youtu_llm`, the cost column changes too when the config has fewer KV heads than attention heads. `minicpm3` still gets no cost. The MiniCPM3 widths were not run on a real model.
- The mlx-lm 0.32.2 problem listed under 0.12.2 is fixed. `--quantize-start` above 0 works again for `turboquant`, `turboquant-vonly` and `affine` and for `--control`, and the measured bytes per token no longer counts unused buffer space. Not run on a real model.
- With mlx-lm 0.32.2, 0.12.2 did not hand `--allow-custom-code` (Python: `allow_custom_code=True`) on for a repo that names its own model file (`model_file` in its config), so mlx-lm refused to load it although the flag was given. The flag is handed on now, only when you pass it. Defaults do not change. Not run on a real model.

### Changed

- The memory check is stricter (figures calculated, not run). At a vocabulary of 128,256, a 4096-token window now counts 19.6 GiB, up from 13.7. The limit for this estimate is never above 14 GiB, so that window is now refused on every Mac. On a 32 GB M1 Max the longest `kv` window at that vocabulary is 2931 tokens, and on that Mac 4096 still passes up to a vocabulary of 91,772. Both are for the stock cache without `--control`; the model weights and the KV cache must also fit, which can shorten the window. Larger vocabularies are in [docs/measurement-principles.md](https://github.com/IonDen/mlx-quant-fidelity/blob/main/docs/measurement-principles.md#drift-by-position-depth).
- On an 8 GB Mac, assuming a working set of 5.3 GiB, the default window of 512 tokens at a vocabulary of 128,256 now counts 2.44 GiB (1.71 before) against a limit of 2.1 GiB and is refused; 440 passes. These are calculated, too.
- A vocabulary of 262,144 at the default window now counts 4.99 GiB (calculated). Where that passes, for example on a 32 GB M1 Max, the report now carries a memory warning.
- The memory check of the weight probe (`weights`, `compare weights`) uses the same count of 10 arrays.
- A refusal that depends on the window length now names the longest one that fits. In `kv` and `compare kv` it is the largest `--chunk-length` for the same model, method and mode. The weight probe names the longest window for a corpus passed from Python. If no length fits, the message of `kv` and `compare kv` says so.
- New refusal for Python callers: `measure_kv_fidelity` and `measure_weight_fidelity` raise `CorpusError` when a chunk to be scored is longer than the corpus's own `provenance.chunk_length`. Before, the call ran and the memory check used the shorter, wrong length. If your call fails now, declare the length of the longest chunk when you build the corpus (the provenance object is frozen; `dataclasses.replace` makes a corrected copy), or pass shorter chunks. The declared length must also be a whole number: a float is refused, a NumPy integer is converted, and a missing length now raises `CorpusError` instead of `TypeError`.
- An unfinished `compare kv` run from 0.12.2 starts over, because the format of saved partial results changed.

## [0.12.2] - 2026-12-13

A security release. If `pip show transformers` reports anything older than 5.17.0, upgrade: `pip install -U mlx-quant-fidelity`, or `uv pip install -U mlx-quant-fidelity` (`uv tool upgrade mlx-quant-fidelity` for a tool install). Two things may surprise you. The newest transformers moves huggingface-hub from 1.x to 2.x (transformers 5.17.0 itself still takes 1.x). And some models now need `--allow-custom-code` (see Changed). The release adds one exception class, `TransformersVersionError`, and changes no other API.

### Security

- The package now requires `transformers>=5.17.0`. Earlier releases named no minimum, although they load every model you name through mlx-lm, which uses transformers.
- Two published transformers advisories let a model repository's `config.json` run code while transformers loads it: [GHSA-fgcw-684q-jj6r](https://github.com/advisories/GHSA-fgcw-684q-jj6r) (releases before 5.5.0, even with `trust_remote_code=False`) and [GHSA-29pf-2h5f-8g72](https://github.com/advisories/GHSA-29pf-2h5f-8g72) (before 5.3.0). We have not traced whether either of these two can be reached through this package, and the minimum removes the question.
- 5.17.0 also brings the fixes for [GHSA-x9r9-c232-4q39](https://github.com/advisories/GHSA-x9r9-c232-4q39), [GHSA-xrqw-3rrv-vx5w](https://github.com/advisories/GHSA-xrqw-3rrv-vx5w) and [GHSA-69w3-r845-3855](https://github.com/advisories/GHSA-69w3-r845-3855). For GHSA-x9r9-c232-4q39 (CVE-2026-80047), GitHub lists versions up to 5.8.1 and names no fixed one, and [the NVD entry](https://nvd.nist.gov/vuln/detail/CVE-2026-80047) lists versions up to 5.16.1. The fix first shipped in 5.17.0, which is why the minimum is 5.17.0 and not an earlier release.
- Other transformers advisories exist. As of 2026-12-12 we know of two that 5.17.0 does not cover. Their fixes first shipped in transformers 5.25.0: [GHSA-p9cj-vqc4-6qf6](https://github.com/advisories/GHSA-p9cj-vqc4-6qf6) (the `transformers serve` command loads any model a client names, even when the server is pinned to one) and [GHSA-fv5v-hfxp-5379](https://github.com/advisories/GHSA-fv5v-hfxp-5379) (a checkpoint's index file can make transformers read files outside the model folder; the advisory names no fixed version).
- This release does not require 5.25.0, because transformers 5.25.0 needs huggingface-hub 2.4 or newer, and requiring it would shut out environments that hold huggingface-hub at an older version, such as 1.x. If nothing else you use needs an older huggingface-hub, move to 5.25.0 or newer: `pip install -U "transformers>=5.25.0"`, or `uv pip install -U "transformers>=5.25.0"`. A fresh install already gets a newer one (5.27.1 on 2026-12-12).
- If an older transformers is installed anyway, every command that would read or load a model now stops before any download, with or without `--allow-custom-code`. It exits with code 2, and the message names the installed version and the upgrade commands, for pip and for uv. The Python API raises the new `TransformersVersionError`, a `QuantFidelityError` in `mlx_quant_fidelity.errors`.

### Fixed

- With newer huggingface-hub releases (2.x and late 1.x), a cached model counted as incomplete when only files that mlx-lm does not download, such as the README, were missing. Offline, `weights` then skipped its memory check with a warning, the report had no model size, and `compare weights` could not rank that model. The size is read again.
- A partly downloaded model whose shard index is missing is no longer taken for a smaller one. Its size counts as unknown.

### Changed

- The package declares `packaging>=20.0`, which it uses to compare versions. transformers already installs it.
- Transformers 5.22.0 stopped using its own tokenizer for 13 model types, among them `deepseek_v2`, `deepseek_v3`, `deepseek_v32`, `janus` and `step3p5`. A repo of such a type whose tokenizer is code in the repo, Moonlight for example, is now refused before the download unless you pass `--allow-custom-code` (Python: `allow_custom_code=True`). Versions before 5.22.0 load it as before. Use the flag only for repos you trust.

### Known issue

- With mlx-lm 0.32.2, `--quantize-start` above 0 stops with an error for the `turboquant`, `turboquant-vonly` and `affine` methods and for `--control`. The report's measured bytes per token also counts unused buffer space, so it is too high. KL, flip rate, perplexity and the ranking cost are not affected. 0.12.1 has the same problem; mlx-lm 0.31.3 does not.

## [0.12.1] - 2026-11-13

A bug-fix release. Two refusals that used to come after the weights had downloaded and loaded now come before the download, so a run that cannot work no longer costs you the download. The tokenizer check makes at most one extra small request, for `tokenizer_config.json`, and `preload_check` gains one optional keyword, `check_tokenizer`. `youtu_llm` now gets its cost and memory check. Exit codes change in two cases: a connection that drops while `config.json` downloads, or a very deeply nested `config.json`, now end with the tool's own error and exit code 2, where they used to print "internal error" and exit 1. Existing Python calls, dependencies and every cost on other models do not change.

### Fixed

- `kv` and `compare kv` now refuse a TurboQuant method that does not fit the model's cache layout, after reading only `config.json` and before any weight download or model load. Examples are `turboquant` on `deepseek_v2` (key width 192; this saves about 9 GB of download on DeepSeek-V2-Lite 4-bit) and both TurboQuant methods on cache layouts the tool does not model (DeepSeek-V3, Moonlight, Kimi-K2, `deepseek_v32`, `glm4_moe_lite`). The error (`CacheNotQuantizableError`), its message and the exit code are the same as before, and `turboquant-vonly` on `deepseek_v2` still runs. Fields a config leaves out take mlx-lm's own defaults in this check, as they do at load. In `compare kv` a refused method gets the same failed row as before, and when every requested method is refused the model is neither downloaded nor loaded.
- Without `--allow-custom-code`, a repo whose tokenizer needs its own code is now refused (exit code 2, same message) after the tool reads `config.json` and `tokenizer_config.json`, before any weight download. On transformers older than 5.4.0 the refusal still comes at load. This covers `kv`, `weights`, `compare kv` and `compare weights`. In `compare weights`, a reference whose tokenizer needs custom code is refused up front instead of failing once per target. In `weights`, the refusal now comes before the comparability check and the memory pre-flight.
- A connection that drops while `config.json` downloads (on huggingface_hub 1.x and 2.x), or a `config.json` nested too deeply for the Python version's JSON parser, now end with the tool's own error and exit code 2. The messages are "could not read config.json ..." and "... is not a JSON object; it cannot be checked or loaded". Before, both printed "internal error: ..." and exited with code 1. A malformed `config.json` already ended with the tool's own error.

### Changed

- The tokenizer check makes at most one extra small request in every run without `--allow-custom-code`: `tokenizer_config.json` from the same commit as `config.json`. A local directory is read from disk and makes no request. The check uses whichever transformers is installed (it comes with mlx-lm), and it can classify tokenizers on transformers 5.4.0 or later. On an older version the file is still downloaded, but the refusal happens at load, after the weights download. The old refusal at load also still applies when the tokenizer cannot be classified, or when `tokenizer_config.json` is unreadable or over 64 MiB.
- After the load, the tool now reads the settings of `youtu_llm`, `baichuan_m1` and `plamo2`, because mlx-lm stores these models' settings where 0.12.0 did not look. In 0.12.0 it printed "unknown" for them in its messages, and `turboquant` on `youtu_llm` was refused with `head_dim=None`.
- `youtu_llm` now gets a cost (keys 192 wide, values 128) and a memory pre-flight that counts its KV cache. `turboquant` stays refused on it, and the message now names the key width, 192. `turboquant-vonly` (value width 128) is allowed. The widths come from mlx-lm 0.31.3's model source. No `youtu_llm` model was run, so these figures are not measured against real cache bytes.
- `baichuan_m1` and `plamo2` get no cost. Every method still refuses them, as in 0.12.0, because of the caches mlx-lm builds for them: `baichuan_m1`'s cache layers cannot be quantized at all, and `plamo2` mixes attention with Mamba state. Only the refusal messages change: none says "unknown" or `head_dim=None` any more, and the TurboQuant refusal now names the cache layer it cannot use.
- `preload_check` takes one new optional keyword-only argument, `check_tokenizer`, on by default. Existing calls keep working.

## [0.12.0] - 2026-11-13

The KV cost now counts keys and values at their own widths. On models whose keys and values are the same width, such as Llama, Qwen and Gemma, the costs do not change. On DeepSeek-V2-Lite the cost used to fall below what the cache stores, and it now equals it. A model whose cache layout the tool cannot state from its config gets no cost, because the tool cannot know its widths.

### Fixed

- The cost per token is `n_layers · n_kv_heads · (k_dim + v_dim) · (bits/8 + 4/group_size)`. `k_dim` and `v_dim` are the same `head_dim` except on a model whose cache stores expanded keys and values at different widths. For `deepseek_v2` and `youtu_llm` the tool reads them from the config: keys are `qk_nope_head_dim + qk_rope_head_dim`, values are `v_head_dim`, which is 192 and 128 on DeepSeek-V2-Lite. There the cost per token is now 77.8 KB for `4:64`, 119.2 KB for `affine:8:4` and 146.9 KB for `8:64`, equal to the bytes measured on the stored cache.
- `--max-kv-bytes-per-token` uses the same two widths, so the budget filter no longer keeps a configuration whose real cost is over the budget. The memory pre-flight uses them on `deepseek_v2`. On `youtu_llm` it cannot size the KV cache and leaves it out of the estimate, as 0.11.2 did. On a model the tool does not model, it still sizes the KV cache at hidden size divided by head count, as 0.11.2 did.

### Changed

- A model gets no cost when its config has multi-head latent attention (MLA) fields and its `model_type` is anything other than `deepseek_v2` or `youtu_llm`. Tested examples are `deepseek_v3`, `deepseek_v32`, `kimi_vl`, `kimi_k25`, `kimi_linear`, `kimi_k2`, `minicpm3` and `mimo_v2_flash`. The tool cannot state their widths from the config.
- On `youtu_llm`, only the paths that size from the config use the two widths: the `--sweep` grid and the `--max-kv-bytes-per-token` filter. After the load the tool cannot read a `youtu_llm` model's geometry, so `compare kv` shows its configurations as "cost unavailable", excluded and not ranked, as for the models above. No `youtu_llm` model was run; the widths come from mlx-lm 0.31.3's model source.
- In `compare kv`, a configuration that was scored on such a model but has no cost is listed in Markdown output under "Excluded (not ranked)", with its KL mean, flip rate and verdict, in a line such as ``- `affine:8:4` — cost unavailable (KL mean 0.0812, flip 0.0050, verdict marginal)``. It is not ranked and not on the frontier. Its full report is in `--format json`.
- `compare kv --sweep` on such a model exits with code 2 and says that the model type caches keys and values at widths the tool does not model.
- The report's measured bytes per token is the stored figure. For such a model the stock method and `affine` no longer check group size and bit width against hidden size divided by head count, which is not the width it caches. The report warns that head_dim and group-size compatibility is unverified for that model type, and MLX reports any mismatch at first use.
- The stock method now checks both widths for its packed storage. On DeepSeek-V2-Lite it refuses group size 128, which does not divide 192. It also refuses 3-bit and 6-bit: at a 192-wide head, mlx-lm's quantized cache sizes its packed storage differently from `mx.quantize`, so the first append would fail.
- `affine` checks only that the group size divides both widths, because it quantizes with `mx.quantize` directly.
- The `--sweep` grid leaves out group sizes that do not divide both widths and lists each skipped bit width with its reason.
- `check`, `bytes_per_token` and `working_set_bytes` on a third-party `KVCacheMethod` take an optional `v_dim` keyword, the value width; `None` means the same as `head_dim`. A method that does not accept it keeps working on every model whose key and value widths are equal, including a `deepseek_v2` config whose key and value widths happen to be equal. On a model where they differ, its row in `compare kv` is recorded as failed, with a message that names `v_dim`. Outside `compare kv`, `measure_kv_fidelity` raises `TypeError` for such a method on that model.
- The `KVCacheMethod` protocol now declares the `v_dim` keyword, so a static type checker reports a method class without it as not matching the protocol.
- Partial results saved by `compare kv` in earlier versions are scored again once, on the next run.

## [0.11.2] - 2026-11-08

A bug-fix release. On models with multi-head latent attention (MLA), the TurboQuant methods are now checked against the widths the model really caches. Models whose config has no MLA fields, such as Llama, Qwen and Gemma, behave as before. Costs and memory figures do not change.

### Fixed

- On MLA models, the TurboQuant width check looked at the hidden size divided by the head count, which is not the width these models put in the KV cache. TurboQuant-MLX's fused kernels need a power-of-two width up to 256, so the check could pass while the kernels received a width they do not handle. This comes from reading the kernel source; no wrong result was observed in a run.
- `turboquant` is now refused on `deepseek_v2` and `youtu_llm`, which cache keys of width qk_nope + qk_rope (192 on DeepSeek-V2-Lite; the `youtu_llm` widths come from mlx-lm 0.31.3's model source, and no `youtu_llm` model was run), and on any model whose config has MLA fields in a layout the tool does not model, such as the compressed-latent caches of DeepSeek-V3 and Kimi. `turboquant-vonly` checks the value width instead: it is allowed on `deepseek_v2` (128) and refused on an unmodelled layout. The refusal comes after the model loads and before any TurboQuant cache is built or any of its kernels runs. It is the same refusal error (`CacheNotQuantizableError`) that the other width checks raise. Its message names the width on `deepseek_v2`; on `youtu_llm` it reports `head_dim=None`, and on an unmodelled layout it says the widths cannot be read from the config.
- When a model's attention cannot run on the stock quantized cache, the refusal used to suggest `affine:<k>:<v>` or `turboquant`. It now suggests only `affine:<k>:<v>`, because the tool does not model TurboQuant's widths on those layouts.
- Partial results saved by `compare kv` in earlier versions are scored again on the next run instead of being reused, so an old TurboQuant row on an MLA model cannot reappear in a ranking. This costs one recomputation.

## [0.11.1] - 2026-11-05

A packaging release. Nothing in measurement, reports, the API or the `>=3.11` Python floor changes.

### Changed

- The README badge now states the floor, Python 3.11 or newer, instead of listing versions.
- CI and the package classifiers now cover Python 3.11 to 3.14.

## [0.11.0] - 2026-11-01

A coverage release. Two new committed comparisons extend the measured set: five Qwen3-4B-Instruct-2507 repos scored against their bf16 reference, and three KV methods on DeepSeek-V2-Lite-Chat. The methodology document gains a section on MLA models, and a model whose attention cannot run on the chosen KV cache is now refused before any scoring starts. Two other checks are new: a TurboQuant install that shadows the pinned port is refused before it is imported, and a tokenizer that needs custom code is refused unless you pass `--allow-custom-code`. The weight probe's memory pre-flight also sizes a model from its shard index.

### Added

- A committed Qwen3-4B-Instruct-2507 weight ladder, `_artifacts/samples/compare/weight-qwen3-4b-2507-ladder.{md,json}`: five repos against `mlx-community/Qwen3-4B-Instruct-2507-bf16`, 100 chunks of 512 tokens. Mean KL runs from 0.1106 for `-4bit` to 0.0017 for `-8bit`. The `-4bit-DWQ-2510` repo (0.0638) beats `-4bit` at the same 4.50 bits per weight and size, and `-5.0bpw-dynamic` (0.0478) is dominated by `-DDWQ` (0.0401). The two mixed-precision repos are reported by measured geometry.
- A committed DeepSeek-V2-Lite-Chat KV comparison, `_artifacts/samples/compare/kv-deepseek-v2-lite-methods.{md,json}`: `4:64` (mean KL 0.2760), `affine:8:4` (0.0199) and `8:64` (0.0055), all on the frontier.
- A section in `docs/measurement-principles.md` on MLA models: the two cache layouts in mlx-lm 0.31.3, what the DeepSeek-V2-Lite numbers mean, why a latent cache is not comparable to a keys-and-values cache, and what has and has not been measured. `scripts/spike_mla_latent_cache.py` reproduces the latent-cache check described there, and the Moonlight run is committed as `_artifacts/samples/mla/moonlight-latent-cache.json`.
- A section in `docs/measurement-principles.md` on reading these numbers next to llama.cpp's.
- Comparison reports can be read back from their JSON.
- The committed Qwen2.5-0.5B KV sample is re-measured: bundled KL is unchanged (2.0531, 1.0966 and 0.0336 for `4:64`, `4:32` and `8:64`), and the ranking now uses quantizer-only drift (2.0549, 1.0898, 0.0330), with the `bundled KL` and `resident +/token` columns the other KV samples carry.

### Changed

- A model whose attention cannot run on the chosen KV cache is refused before scoring, with a message that names the model type and points at a dequantize-on-fetch method. Before, mlx-lm's quantized cache on a `deepseek_v3` model failed on the first forward pass with an `AttributeError`.
- `--allow-custom-code` now also governs a tokenizer's own code. A repo whose tokenizer needs custom code is refused with exit code 2 unless you pass it. The refusal comes after the weights have downloaded and loaded, and before any of the repo's code runs.
- The weight probe's memory pre-flight sizes a model from its shard index. This only feeds the pre-flight: a partial snapshot that fits passes, and mlx-lm's load completes the download.
- A `turboquant_mlx` module that shadows the pinned port is refused before it is imported.
- The standing note on weight reports now says the recipe that produced a quantization is not recorded in a form the tool can check, and that the report describes the loaded geometry, not the method.
- CI also checks the built source distribution.

## [0.10.0] - 2026-09-29

A hardening release. The memory guards now account for everything a run holds, the tool refuses repos that would execute their own code, a NaN can no longer be ranked as a result, and the common mistakes (a mistyped repo, a missing extra, a bad group size) fail before a model loads, with a clear message. Measured numbers are unchanged: every committed sample renders the same report as before.

### Added

- `--allow-custom-code` on `kv`, `weights`, `compare kv` and `compare weights` (Python: `allow_custom_code=True`). mlx-lm executes the Python file a repo's `config.json` names under `model_file` when it loads the model. The tool now reads `config.json` first, refuses such a repo unless you opt in, and loads the model at exactly the commit whose config it checked.
- A memory watchdog in the CLI and in the `compare weights` worker. It polls MLX's active plus cached memory and exits with code 3 once the total crosses the device's memory size less 4 GiB. It is not started by the Python API.
- `compare weights --worker-timeout SECONDS` (default 21600, six hours; `0` turns it off). A worker that runs past it is recorded as a failed row instead of blocking the run.
- Progress lines on stderr: `kv` and `weights` print every tenth chunk of the corpus, and `compare` prints one line per target or config. Standard output still carries only the report. The Python functions take an optional `progress` callback and stay silent without one.
- `dataset_revision` in the corpus provenance. WikiText-2 is now fetched at a pinned dataset revision, the same file every earlier report was scored on.
- Help text for every CLI option.
- `pytest --emulate-small-device` runs the default suite as if on a device with a 4.7 GiB working set, the size CI's macOS runners report, so a test that only passes on a large machine fails locally too.

### Changed

- The KV memory gate counts the model's own weights and KV caches. A window is refused when the weights, the per-chunk working set and the caches would not fit in the device working set less 2 GiB, in addition to the existing logits check. The model is loaded lazily, so this check runs before its weights are read into memory. A large bf16 model at a long window used to pass the gate on the logits alone.
- Geometry for wrapper architectures (the ones that keep `vocab_size` and layer counts under `text_config`) is read from there, so the memory gate and the corpus vocabulary check apply to them. When the vocabulary cannot be derived at all, windows above 512 are refused instead of running unchecked.
- The weights probe reads both `config.json` files before loading either model. A mismatched pair is refused at that point, and the memory pre-flight sizes a repo that is not cached yet from Hub metadata and includes the per-chunk logits. If the sizes still cannot be determined, the report says the pre-flight was skipped. A window above 4096 is refused on the weights probe too.
- A NaN KL or a non-finite NLL raises `NonFiniteMetricError` instead of producing a report. Ranking ignores a NaN point, so it can no longer sit on the frontier or be picked by `--max-kld`. An infinite KL, the documented zero-probability case, stays legal, and its p99 now reads as infinite instead of NaN on a small corpus.
- Group sizes other than 32, 64 and 128 are refused when the method is built, and unsupported stock bit widths are refused before the model loads. Previously both failed after a full download. Method constructors raise `CompareConfigError`, which is still a `ValueError`.
- A missing or wrong TurboQuant install is detected before the model loads. An install that is not an https git install of the GitHub repository (a PyPI package of the same name, an editable or SSH clone, a fork) is refused, a commit other than the pinned one is measured with a note in the report, and the tool checks this before it imports the port anywhere, including when `compare kv` resumes saved results.
- A report measured on a subset of a hybrid model's layers says so in the badge (`partial 4/26 layers`), the Markdown title and the verdict line.
- A missing, gated or mistyped repo, no network, or a `config.json` that is not a JSON object is reported as a user error (exit code 2) naming the repo, instead of an internal error. In Python this is `ModelNotAccessibleError`. `compare` exits 1 when no row was measured. `compare weights` validates `--max-chunks` before starting any worker.
- `compare weights` measures a target again if its saved result is a failure, instead of replaying the failure on every rerun. Saved results also record the mlx and mlx-lm versions, so a result measured under another version is recomputed, and they are written atomically. Saved `compare weights` and `compare kv` results from 0.9.x are measured again once after upgrading.
- `compare kv --sweep` reads a local model directory's `config.json` and honors `--model-revision`.
- A `compare kv` refusal from the memory gate names the knob `compare kv` actually has (`--chunk-length`).
- Corpus provenance records `bos_policy: "first-chunk"` when the tokenizer adds a BOS token at the start, and counts only the chunks actually scored when `max_chunks` trims a supplied corpus. The KV probe refuses a chunk shorter than two tokens, as the weights probe already did.
- `pyarrow>=14.0.1`, excluding a release with a known unsafe-deserialization flaw in its Parquet reader.
- CI runs on Python 3.11, 3.12 and 3.13, installs from the lockfile, and pins every action to a commit.

### Notes

- The committed Llama samples record `bos_policy: "none"`, but their chunk 0 did start with the tokenizer's BOS token. The recorded field was wrong, not the measurement; the sample files are kept as published.
- Exit codes: 0 success, 1 a `compare` run with no measured row (or an unexpected internal error), 2 a user error, 3 the memory watchdog.

## [0.9.0] - 2026-09-06

The `kv` probe measures hybrid attention models — full-attention layers interleaved with sliding-window or state-space layers — on the layers whose cache can be quantized, instead of refusing the whole model.

### Added

- Per-layer partial coverage for the `kv` command. A model whose cache mixes quantizable layers (full attention) with layers that have no quantized form (sliding-window `RotatingKVCache`, state-space caches) is now measured on the layers that can be quantized. The report gains four fields: `kv_partial`, `kv_layers_total`, `kv_layers_quantized`, and `kv_layers_skipped` (the skipped cache types and how many of each). A model with no quantizable KV layer at all is still refused.
- A note on every partial report naming how many layers were quantized, which types were left full-precision, and that mlx-lm does not generate with this mixed cache, so the number is a partial measurement rather than a configuration mlx-lm ships.

### Changed

- `kv` no longer refuses a hybrid model on the first layer it cannot quantize. It refuses only when none of the model's KV layers can be quantized. Partial coverage runs in stress mode; deployment mode (`--quantize-start`) and `--control` reject a partial model with a clear message rather than measure it.
- A fully-quantizable model is unaffected: its report is not flagged partial, and its headline and JSON are unchanged from earlier versions.

### Notes

- Confirmed on `mlx-community/gemma-3-1b-it-4bit` (full attention interleaved with sliding-window layers): 4 of its 26 layers quantized at 4-bit, the rest measured full-precision.
- True sliding-window quantization is still not possible: `RotatingKVCache` has no quantized form in mlx-lm, so those layers are measured at full precision rather than quantized. MLA models are already measured through the standard cache path. See `docs/measurement-principles.md`.
- Partial coverage is a `kv`-command measurement. `compare kv` does not rank a partial (hybrid) model, since a partial cache's cost is not comparable to a fully-quantized one. A hybrid whose forward cannot run a mixed cache is flagged with a clear error rather than crashing mid-run.

## [0.8.0] - 2026-09-05

The weights probe reports the quantization geometry it measured on the loaded model, and repos published as DWQ and AWQ quantizations are ranked on one yardstick.

### Added

- Four `WeightFidelityReport` fields, read off the loaded model rather than its `config.json`: `quant_geometry` (each distinct bits/group-size combination and how many modules use it), `quant_n_full_precision` (quantizable modules left at full precision), `quant_bits_per_weight` (effective precision, using the definition `mlx_lm.convert` prints), and `quant_precision` (`uniform` or `mixed`).
- A `bits/wt` column in `compare weights`, and each target's own report notes under a weight comparison, where previously only a KV comparison carried them.
- `repo@revision` on `weights` and `compare weights`, pinning a Hub revision inline; an inline pin wins over the flag. `kv` and `compare kv` keep `--model-revision`.
- `--quant-revision` and `--reference-revision` on `weights`, matching what `compare weights` already accepted.
- A committed `compare weights` sample ranking five Qwen3-0.6B repos against the bf16 reference: two 4-bit repos of the same size, one published as a DWQ quantization and one plain, a third published as AWQ, and the 6-bit and 8-bit rungs (`_artifacts/samples/compare/weight-qwen3-0.6b-ladder.{json,md}`).
- `pytest --hide-port`: the default suite can now be run with the TurboQuant port masked, matching CI.

### Changed

- A weight report's headline carries the measured precision instead of the declared nominal: `@ 4-bit (group 64, 4.50 bits/weight)` for a uniform model, and a `mixed 4/5-bit` form when more than one bit width is in use. A report written before 0.8.0 keeps its original headline byte-for-byte.
- The weight badge labels a report spanning more than one bit width by the widths it found (`mixed 4/5-bit` for a model holding both) rather than by the declared nominal.
- Every new weight report carries a standing note that the method producing the quantization is not recorded anywhere the tool can read.
- The committed Qwen2.5-0.5B `compare weights` sample was regenerated with pinned revisions.

### Notes

- A repo published as a DWQ quantization is indistinguishable from a plain quantized repo by anything the tool can read. mlx-lm's DWQ, AWQ and dynamic quantizers all write a `quantization` block recording geometry alone — bits, group sizes, per-module overrides — and never the recipe, so a repo id ending in `-DWQ` is a claim the tool does not check. The comparison rows therefore carry repo ids (`docs/measurement-principles.md`).

## [0.7.0] - 2026-08-27

`compare kv` now ranks every method on the same footing — quantizer error alone — instead of whichever number a method happened to report natively. Two more KV methods join the comparison.

### Added

- `--kv-method affine:k_bits:v_bits[:group_size]`: an independent per-side K/V bit width, measured quantizer-only. No shipped cache runs this layout; the only known implementation is an idle mlx-lm fork.
- `--kv-method turboquant-vonly:v_bits[:seed]`: TurboQuant-MLX's V-only cache. K stays fp16; only V quantizes.
- `kv --control` (stock only): runs a third, quantizer-only forward — dequantize on fetch, standard SDPA, the method's own bits and group size — alongside the deployed path, so a stock report carries both numbers.
- `--model-revision` on `kv` and `compare kv`, pinning the HuggingFace revision the way `weights`/`compare weights` already did; part of `compare kv`'s resume identity.
- Four `FidelityReport` fields: `drift_footing`, `control_kl`, `control_flip_rate`, `working_set_bytes_per_token`. `compare kv`'s Markdown table gains a `bundled KL` column (stock's native deployed-path number, shown only where the control lane ran) and a `resident +/token` column (a method's fetch-path working-set overhead beyond its stored bytes).
- `AffineKVMethod` and `TurboQuantVOnlyKVMethod`, exported from the package root alongside `StockKVMethod` and `TurboQuantKVMethod`.
- Per-lane long-window memory receipts for `turboquant`, `turboquant-vonly`, `affine`, and stock run with `--control`, re-validating `MAX_CHUNK_LENGTH = 4096` for each at this vocabulary (`docs/measurement-principles.md`).

### Changed

- **`compare kv` ranks on quantizer-only drift for every target.** 0.6.0 ranked stock's bundled number against TurboQuant's already-quantizer-only one — different quantities compared on one Pareto axis. `compare kv` now runs stock's control lane automatically and ranks on it; the table still shows stock's bundled number in the `bundled KL` column rather than hiding it. On the committed Llama-3.2-1B sample, re-footing moved stock `4:64`'s ranked number by about half a percent (0.1477 bundled to 0.1485 quantizer-only) and left the ranking outcome unchanged — `4:64` is still dominated by `turboquant:4`. That gap is not a kernel-purity score: `docs/measurement-principles.md` explains why.
- The KV comparison partial schema is bumped to 4 (the ranking footing is now part of a partial's identity); partials from 0.6.x recompute. The weight comparison partial schema is bumped to 2 (the identity is now revision-aware); partials from 0.5.x recompute once.
- `badge_for_report`'s KV bit-width label now goes through `method_bits_text` instead of interpolating `kv_bits` directly, fixing a `None`-bit badge title for an adapter method (`k8v4-bit` for `affine`, `v3-bit` for `turboquant-vonly`).
- A new committed sample (`_artifacts/samples/compare/kv-llama-3.2-1b-methods.{json,md}`) replaces 0.6.0's: regenerated on the quantizer-only footing, with `affine:8:4`, `affine:8:2`, `turboquant-vonly:3`, and `turboquant-vonly:4` added to the ranked set.
- The chunk-length pre-flight gate now factors both the scored method's own working-set bytes and a running `--control` lane's working-set bytes into its estimate, and raises the more specific `LogitsBudgetError` (a `CorpusError` subclass) rather than a generic one.

### Notes

- The pinned TurboQuant-MLX port's V-only cache stores an unused fp16 copy of V in its inner cache alongside K, so its stored bytes exceed a plain fp16 cache's even though V itself compresses — the method's value at this commit is V-compression quality, not memory (`docs/ranking-principles.md` covers the stored-vs-resident distinction this surfaces).
- The gap between a stock report's bundled and quantizer-only numbers is not a kernel-purity score: both are read off the model's final logits after many layers of compounding, not one attributable difference (`docs/measurement-principles.md`).

## [0.6.0] - 2026-08-24

The KV probe measures any per-layer cache implementation, and the first third-party cache — TurboQuant-MLX — is ranked against mlx-lm's stock cache on one memory-normalized yardstick.

### Added

- `--kv-method turboquant` on `kv`, and `turboquant:<bits>[:<seed>]` entries in `compare kv --configs`, for the TurboQuant-MLX uniform-bit cache (git-pinned manual install; see the README).
- A committed `compare kv` sample ranking stock 8-bit and 4-bit against TurboQuant 4-bit and 3-bit on Llama-3.2-1B.
- Four report fields: `kv_method`, `kv_method_params`, `kv_method_provenance`, and `measured_kv_bytes_per_token` (stored bytes after the first scored window; tested to equal the analytic cost for every shipped method).
- A Python `KVCacheMethod` protocol with `StockKVMethod` and `TurboQuantKVMethod`, exported from the package root.
- The release build now runs on every pull request, so a distribution that would fail at tag time fails on the PR.

### Changed

- `kv_bits` and `kv_group_size` in `FidelityReport` are optional (a method without a group size reports `null`), and the report carries two dictionary fields, so report objects are no longer hashable. Stock reports keep every value and their Markdown unchanged; older sample JSON files predate the four new fields and load with defaults.
- `compare kv` partials carry the method in their identity (schema 3); partials from 0.5.x are recomputed.

### Notes

- Through a teacher-forced pass the TurboQuant cache dequantizes on fetch and runs standard attention, so its drift is the quantizer alone while stock's also includes the quantized attention path; every TurboQuant report says so. Only the uniform-bit cache is measured, and its resident memory in this path is roughly 2.3× an fp16 cache (derived from its retained dequantization buffers).

## [0.5.1] - 2026-08-18

Documentation release: a rewritten README, diagrams for the measurement model, and a fidelity chart rendered from the committed sample reports.

### Added

- Diagrams for where precision is lost, how stress and deployment measurement differ, and what it means for one configuration to dominate another.
- A fidelity chart rendered from the committed sample reports by `scripts/plot_fidelity_cliff.py`, so every plotted number is reproducible from committed data.

### Changed

- Rewrote the README around the three questions the tool answers: what a quantization you are about to run costs, which configuration fits a memory budget, and what to publish alongside a quantized model.
- Refreshed package metadata and promoted the development status to Beta.

No change to measurement behavior. Reports produced by 0.5.1 are identical to 0.5.0.

## [0.5.0] - 2026-08-10

Adds depth-resolved KV drift over a configurable window, an auto-generated `compare kv` sweep, and device provenance in every report.

### Added

- Stress-mode reports over a fixed-window corpus now carry a "Drift by position depth" table: per-position KLD pooled across chunks into eight equal-width depth buckets. The table is stress-only and requires every scored chunk to be the same length; an unequal-length corpus gets a report warning instead of a misleading number. On the sampled models, the curve is close to flat out to a 4096-token window — the KV quantizer's cost isn't building up across the window at these lengths, though that is narrower than "KV quantization is depth-insensitive": other work has found drift widening at longer context and over long reasoning-style generation (see the citations in `docs/measurement-principles.md`). That document also covers the buckets themselves and the measured memory cost of longer windows.
- `--chunk-length` on `kv` and `compare kv` (default 512, hard ceiling 4096) widens the scoring window so the depth table has more positions to work with. Paired fp32 logits scale with window length times vocabulary size, so the CLI warns once the estimated footprint for a chosen window passes 4 GiB, calibrated against measured peaks on Llama-3.2-1B-4bit (2.27 GiB at 512 tokens, up to 13.53 GiB at the 4096 ceiling; reproducer: `scripts/spike_long_window_memory.py`). Those peaks come from a 128k-token vocabulary and a larger-vocabulary model needs proportionally more at the same window, so a run whose estimated footprint would claim more than a conservative fraction of the installed memory cap is refused up front rather than warned about — lower `--chunk-length` until it fits.
- `compare kv --sweep` auto-generates the (bits × group-size) grid from the model's `config.json` alone, no weight download required. `--max-kv-bytes-per-token N` filters the grid to a memory budget. Configurations skipped for either reason are listed in the report rather than silently dropped.
- Reports now record the measuring device (for example "Apple M1 Max, 32 GB") in both the Markdown footer and the JSON output.

### Fixed

- `(head_dim, bits)` combinations that crash upstream mlx-lm's `QuantizedKVCache` on the very first cache append (bits=6 at head_dim 128 or 96, a packed-width pre-allocation bug) are now rejected up front with a clear, package-rooted error instead of a raw upstream crash. `compare kv --sweep` routes these combinations to its skipped-configuration list rather than emitting a failed row.
- A cached comparison partial whose top-level JSON is not an object is isolated instead of crashing a resumed run, extending the same isolation the 0.4.0 malformed-report fix added for structurally invalid report bodies.

### Changed

- The KV comparison partial's on-disk schema now records the scoring window. Partials written by 0.4.0 or earlier don't carry it and are treated as absent: a `compare kv` run resumed against them recomputes those configurations rather than reusing a partial from a different window. Weight-comparison partials are unaffected.

## [0.4.0]

Adds deployment-mode KV fidelity and a shareable fidelity badge, and isolates a malformed cached comparison partial.

### Added

- Deployment mode for the KV probe: `mlx-quant-fidelity kv <model> --quantize-start N` (and `compare kv ... --quantize-start N`) keeps the first N positions of each window full-precision and quantizes the rest, matching how mlx-lm's `--quantized-kv-start` runs. Reported metrics cover only the post-boundary region, so the number is the per-quantized-token cost — close to stress mode, because a post-boundary token attends to a fully quantized cache. `docs/measurement-principles.md` explains what deployment mode does and does not measure.
- Fidelity badge: `--format badge` on `kv` and `weights` emits a shields.io model-card badge whose message carries the verdict, bit-width, corpus, context length, and mode, so it cannot read as a bare "fidelity: 0.98". `badge_color`, `badge_for_report`, and `render_badge_markdown` are exported.
- `docs/threshold-policy.md` documents what good, marginal, and bad mean, why the mean, the tail, and the flip rate must all pass, and how the KV and provisional weight tiers were set.

### Fixed

- A cached comparison partial whose report body is structurally malformed — a missing or wrong-typed field — is isolated as `CorruptPartial` and skipped instead of aborting a resumed run with an uncaught error. This extends the 0.3.1 fix, which covered only an invalid stored verdict.

### Changed

- `fidelity_report_from_dict` and `weight_report_from_dict` raise a package-rooted `ReportSchemaError` on a malformed report dict instead of a bare `KeyError` or `AssertionError`.

## [0.3.1]

Hardens `compare` error handling, isolates cached partials with an invalid stored verdict, and adds a methodology document.

### Fixed

- `compare` now raises `CompareConfigError` (a package-rooted error, still catchable as `ValueError`) for invalid configurations such as fewer than two targets or duplicate repo IDs, instead of a bare `ValueError`. The CLI no longer catches unexpected errors as configuration mistakes.
- A persisted comparison partial whose stored verdict is invalid is isolated as `CorruptPartial` and skipped rather than aborting the rest of a resumed run.
- `docs/ranking-principles.md` now describes perplexity delta correctly: it is a related but distinct signal from mean KL divergence, not an algebraically identical restatement — it scores the realized next token and can diverge from mean KL when the reference does not concentrate on the observed token.

### Added

- `docs/measurement-principles.md` explains what the probe actually measures: teacher-forced paired scoring, why the corpus and chunk length matter, and what the numbers do and do not say about real-world inference quality.

## [0.3.0]

Adds a `compare` command that ranks a set of quantizations on a memory-normalized Pareto frontier — quality per byte, not a raw-metric sort.

### Added

- `compare weights <repos...> --reference <ref>` — scores N weight-quant repos against a shared reference, ranks them by quality per byte, and flags any configuration that is both worse quality and more expensive than another on the list.
- `compare kv <model> --configs b:g,b:g,...` — ranks N KV-cache `(bits, group_size)` configurations on one model, loading the model once, on quality per KV-byte-per-token.
- Budget filter `--max-kld X` returns the cheapest configuration whose mean KLD stays under threshold; `--min-tier good|marginal|bad` returns the cheapest that meets the verdict tier.
- Failed or unrankable configurations are reported in isolation rather than aborting the run.
- `compare_weight_fidelity`, `compare_kv_fidelity`, and `ComparisonReport` Python API.
- `docs/ranking-principles.md` explains how each axis is computed, what Pareto domination means in practice, and where the ranking has limits.

### Fixed

- KV probe applies `max_chunks` to a caller-provided corpus, matching the weight probe.

## [0.2.0]

Adds weight-quantization fidelity and hardens the KV probe.

### Added

- Weight-quantization fidelity probe: teacher-forced paired scoring of a quantized model repo against a higher-precision reference repo on the same corpus tokens. Both runs use standard attention, so the drift is the deployed quantized model's weight-quant cost with no quantized-attention kernel folded in.
- `mlx-quant-fidelity weights <quant> --reference <reference>` CLI and `measure_weight_fidelity(...)` Python API, with a weight report that records both repos, the declared quant bits and group size, whether the reference is itself quantized, and on-disk model bytes.
- Compatibility gate that rejects an incomparable pair — different architecture or vocabulary, or a quant repo that declares no quantization — before loading either model.
- Memory pre-flight that refuses a model pair too large for the device's working set rather than risking a kernel panic, since both full models stay resident for the whole run.
- Provisional weight verdict tiers, calibrated against 8-bit and 4-bit reference quants on WikiText-2.
- Committed weight sample reports for Llama-3.2-1B and Llama-3.2-3B (4-bit and 8-bit vs bf16) and Qwen2.5-7B (4-bit vs 8-bit).

### Fixed

- KV probe validates the cache group size against the model's head dimension after load, raising a clear error instead of a raw MLX failure mid-run.

### Changed

- Shared paired-scoring helpers moved to an internal module so the KV and weight probes reuse the same streaming reduction and exact-zero guard.

## [0.1.0]

First release. Measures how much quality a KV-cache quantization costs on MLX.

### Added

- KV-cache fidelity probe: teacher-forced paired scoring of a quantized KV cache against full precision on the same model, on identical corpus tokens. Per-chunk reduction to scalars keeps a long corpus from holding full distributions in memory.
- Metrics in fp32: full-vocab KL divergence (mean, median, p99, max), top-token flip rate, and perplexity delta.
- `mlx-quant-fidelity kv <model>` CLI and `measure_kv_fidelity(...)` Python API, with JSON and Markdown reports that record the corpus provenance, model revision, and quantize-start mode.
- Stress mode (quantize from token 0) with an exact-zero guard that refuses to report a silent "perfect fidelity" when quantization never engaged.
- Cache-capability gate that flags models whose KV cache cannot be quantized instead of crashing mid-run.
- WikiText-2 test-split loader with a pinned, reproducible chunking contract.
- Device-derived wired-memory cap installed before any model load, on both the CLI and test paths.
- Committed sample reports for Llama-3.2-1B, Llama-3.2-3B, and Qwen2.5-7B at 4-bit and 8-bit KV.
