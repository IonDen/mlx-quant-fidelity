# Command-line options

This page lists the options the `kv`, `weights` and `compare` commands share, the exit codes, and the checks that run before a model loads. The [README](../README.md) shows the commands in use.

## Common options

- `--kv-bits` / `--kv-group-size` — the KV configuration to score, default `4` / `64`. The `4:32,4:64` shorthand in `compare kv --configs` is `bits:group_size`.
- `--kv-method` — `stock` (default) reads `--kv-bits`/`--kv-group-size` directly. `turboquant`, `turboquant-vonly`, and `affine` also take a colon-delimited spec string in place of a bare name: `turboquant:bits[:seed]`, `turboquant-vonly:v_bits[:seed]` (K stays fp16; only V quantizes), and `affine:k_bits:v_bits[:group_size]` (an independent per-side K/V bit width no shipped cache runs — see [docs/measurement-principles.md](measurement-principles.md#measuring-a-third-party-cache)). `compare kv --configs` mixes any of these into one list, e.g. `8:64,turboquant:4,affine:8:4`. `--kv-seed` sets the TurboQuant rotation seed (default 42, must be ≥ 1) for the flag-based `--kv-method turboquant` and `--kv-method turboquant-vonly` forms.
- `--control` — stock only. Runs a third, quantizer-only forward (dequantize on fetch, standard SDPA, the same bits and group size) alongside the deployed path, so a stock report carries both numbers. `compare kv` always ranks every method on the quantizer-only number and runs this control lane for stock automatically — see [docs/ranking-principles.md](ranking-principles.md#ranking-footing-quantizer-only-every-method-always).
- `--max-chunks N` — score only the first N corpus chunks. The figures in the README use `--max-chunks 100`, except the 4096-token depth run (`--max-chunks 12`), described in [measurement-principles.md](measurement-principles.md#drift-by-position-depth); leave it off and the run covers the whole WikiText-2 test split.
- `--chunk-length N` — the scoring window, default 512. 4096 is the ceiling; what fits below it is decided per machine and model by the [memory check](measurement-principles.md#memory-guards), and a refusal for a window that is too long names the longest one that fits, or says that none does.
- `--quantize-start N` — `0` for stress mode, the default. For deployment mode, N runs from 1 to the window length minus 2 (510 at the default 512-token window).
- `--format json|md|badge` — `md` by default. `json` is the machine-readable form the reports under [`_artifacts/samples/`](../_artifacts/samples) are written in, and `badge` works on `weights` as well as `kv`. The two `compare` subcommands take `json` and `md` only.
- `repo@revision` on `weights` and `compare weights` pins a Hugging Face revision inline; an inline pin wins over `--quant-revision` / `--reference-revision`. `kv` and `compare kv` keep `--model-revision`.
- `--allow-custom-code` — let a repo whose `config.json` names a `model_file` run that file. Only use it for repos you trust; the refusal it lifts is described under [Checks before a model loads](#checks-before-a-model-loads).
- `--worker-timeout SECONDS` — `compare weights` only: the wall-clock limit for each target's worker, default 21600 (six hours; `0` turns it off). A worker that runs over it becomes a failed row; raise the limit for full-corpus runs on large models.

## Exit codes

| code | meaning |
|---|---|
| 0 | the report was printed |
| 1 | `compare` measured no row at all (the report is still printed), or an unexpected internal error |
| 2 | a user error: a bad option, a missing or gated repo, no network, a refused configuration, or a refused measurement (a NaN metric, an exact-zero result) |
| 3 | the memory watchdog stopped the run |

Long runs print progress to stderr; standard output carries only the report.

## Checks before a model loads

Every command reads the model's `config.json` before loading any weights. mlx-lm runs the Python file a repo names under `model_file` when it loads the model, so a repo whose config names one is refused unless you pass `--allow-custom-code`. Use the flag only for repos you trust. The model is then loaded at exactly the commit whose `config.json` was checked. Invalid method parameters, a missing TurboQuant install and a TurboQuant method that does not fit the model's cache layout are also caught here, before a download starts.

`compare` records a target it cannot read as a failed row and carries on with the rest. A shared reference it cannot read (`compare weights`), or an unreadable model (`compare kv`), is exit 2, since no row could be measured.

## Tokenizer code check

`--allow-custom-code` also decides whether a tokenizer's own code may run. That refusal (exit code 2) comes before any weight download: the tool reads `config.json` and `tokenizer_config.json` first. This costs at most one extra small request, unless you pass the flag or point at a local directory. The check asks the installed transformers whether the tokenizer needs the repo's code. The tool requires `transformers>=5.17.0` and refuses an older one before any download. Two cases are left to the model load, which still refuses before any code from the repo has run: a tokenizer the check cannot classify, and a `tokenizer_config.json` that is unreadable or over 64 MiB.
