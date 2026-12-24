"""The pre-load paths on odd or hostile input: they defer to the load or fail with a named error.

Covers the config fetch, the tokenizer-config fetch, the pre-load ModelArgs build, the
TurboQuant refusal text, and the ``check_tokenizer`` switch. No network: every Hub call is a stub.
"""

import copy
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import types
from collections.abc import Mapping
from pathlib import Path

import huggingface_hub
import huggingface_hub.errors
import mlx_lm.utils
import pytest
from tests._hub_http import hub_http_client

from mlx_quant_fidelity.costs import KVLayout
from mlx_quant_fidelity.errors import CacheNotQuantizableError, ModelNotAccessibleError
from mlx_quant_fidelity.probes import _preload
from mlx_quant_fidelity.probes import kv as kv_mod
from mlx_quant_fidelity.probes._preload import PreloadResult, preload_check
from mlx_quant_fidelity.probes.kv_methods import _gate_turboquant_layout, parse_method_spec

LLAMA_CONFIG = {"model_type": "llama", "hidden_size": 2048, "num_attention_heads": 32}
REMOTE_TOKENIZER = {"auto_map": {"AutoTokenizer": ["tok.RemoteTok", None]}}
DEEP = 100_000  # far past the interpreter's recursion limit
MIB = 1024 * 1024


def _model_dir(tmp_path: Path, *, config: object, tokenizer_text: str | None = None) -> Path:
    (tmp_path / "config.json").write_text(json.dumps(config))
    if tokenizer_text is not None:
        (tmp_path / "tokenizer_config.json").write_text(tokenizer_text)
    return tmp_path


def _padded_json(obj: object, size: int) -> str:
    text = json.dumps(obj)
    return text + " " * (size - len(text))


def _json_raising_recursion_error(monkeypatch) -> list[str]:
    """Replace the module's ``json`` with one whose ``loads`` raises RecursionError.

    Whether deep nesting raises depends on the interpreter (3.13 does, 3.14 parses it), so the
    error is injected. Returns the text of every injected raise.
    """
    raised: list[str] = []

    def _loads(text, *args, **kwargs):
        raised.append(text)
        raise RecursionError("maximum recursion depth exceeded while decoding a JSON array")

    fake = types.SimpleNamespace(loads=_loads, JSONDecodeError=json.JSONDecodeError)
    monkeypatch.setattr(_preload, "json", fake)
    return raised


# ── tokenizer_config.json: unreadable or oversized means defer to the load ──────────────────
def test_a_recursion_error_parsing_the_tokenizer_config_is_unreadable(monkeypatch, tmp_path):
    # bug caught: RecursionError (not a ValueError) escaping the tokenizer-config fetch
    model = _model_dir(tmp_path, config=LLAMA_CONFIG, tokenizer_text=json.dumps(REMOTE_TOKENIZER))
    raised = _json_raising_recursion_error(monkeypatch)
    assert _preload._fetch_tokenizer_config(str(model), None) is None
    assert raised == [json.dumps(REMOTE_TOKENIZER)]  # the parse reached the injected error


def test_deeply_nested_tokenizer_config_is_not_refused(tmp_path):
    # bug caught: an unreadable tokenizer config aborting the run instead of deferring to the load
    # (on any interpreter: deep nesting either raises RecursionError or parses to a list)
    model = _model_dir(tmp_path, config=LLAMA_CONFIG, tokenizer_text="[" * DEEP + "]" * DEEP)
    result = preload_check(str(model), None, allow_custom_code=False)
    assert result == PreloadResult(config=LLAMA_CONFIG, revision=None)


def test_transport_error_on_the_tokenizer_fetch_is_unreadable(monkeypatch):
    # bug caught: a transport error of the hub's HTTP client escaping the narrow except list
    def _download(repo_id, filename, *, revision=None):
        raise hub_http_client().ConnectError("connection reset")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _download)
    assert _preload._fetch_tokenizer_config("org/model", None) is None


def test_tokenizer_config_of_exactly_64_mib_is_read(tmp_path):
    # the boundary: a file of 64 MiB is still read (only a larger one is skipped)
    text = _padded_json(REMOTE_TOKENIZER, 64 * MIB)
    model = _model_dir(tmp_path, config=LLAMA_CONFIG, tokenizer_text=text)
    assert _preload._fetch_tokenizer_config(str(model), None) == REMOTE_TOKENIZER


def test_tokenizer_config_over_64_mib_is_not_read(tmp_path):
    # bug caught: no size cap, so a hostile repo makes the pre-load step parse any amount of JSON
    text = _padded_json(REMOTE_TOKENIZER, 64 * MIB + 1)
    model = _model_dir(tmp_path, config=LLAMA_CONFIG, tokenizer_text=text)
    assert _preload._fetch_tokenizer_config(str(model), None) is None


# ── config.json: a named error instead of a raw exception ────────────────────────────────────
def test_a_recursion_error_parsing_the_config_is_not_a_json_object(monkeypatch, tmp_path):
    # bug caught: RecursionError from json.loads escaping raw instead of the named error
    model = _model_dir(tmp_path, config=LLAMA_CONFIG)
    raised = _json_raising_recursion_error(monkeypatch)
    with pytest.raises(ModelNotAccessibleError) as info:
        preload_check(str(model), None, allow_custom_code=False)
    assert str(info.value) == (
        f"config.json for {str(model)!r} is not a JSON object; it cannot be checked or loaded."
    )
    assert raised == [json.dumps(LLAMA_CONFIG)]  # the parse reached the injected error


def test_deeply_nested_config_is_not_a_json_object(tmp_path):
    # bug caught: a deeply nested config.json escaping raw (as RecursionError) or passing as a
    # config; on any interpreter it is either unparsable or a list, and a list is not an object
    (tmp_path / "config.json").write_text("[" * DEEP + "]" * DEEP)
    with pytest.raises(ModelNotAccessibleError) as info:
        preload_check(str(tmp_path), None, allow_custom_code=False)
    assert str(info.value) == (
        f"config.json for {str(tmp_path)!r} is not a JSON object; it cannot be checked or loaded."
    )


def test_transport_error_on_the_config_fetch_is_not_accessible(monkeypatch):
    # bug caught: a transport error of the hub's HTTP client escaping as a raw traceback
    def _download(repo_id, filename, *, revision=None):
        raise hub_http_client().ConnectError("connection refused")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _download)
    with pytest.raises(ModelNotAccessibleError) as info:
        preload_check("org/model", None, allow_custom_code=False)
    assert str(info.value) == (
        "could not read config.json for 'org/model': connection refused "
        "(typo, gated repo, or offline?)"
    )


# ── check_tokenizer=False: config.json only ─────────────────────────────────────────────────
def _recording_download(monkeypatch, tmp_path):
    model = _model_dir(tmp_path, config=LLAMA_CONFIG, tokenizer_text=json.dumps({}))
    fetched: list[str] = []

    def _download(repo_id, filename, *, revision=None):
        fetched.append(filename)
        return str(model / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _download)
    return fetched


def test_check_tokenizer_false_fetches_only_config_json(monkeypatch, tmp_path):
    # bug caught: the keyword ignored, so a weights-only caller still fetches the tokenizer config
    fetched = _recording_download(monkeypatch, tmp_path)
    preload_check("org/model", None, allow_custom_code=False, check_tokenizer=False)
    assert fetched == ["config.json"]


def test_check_tokenizer_defaults_to_on(monkeypatch, tmp_path):
    # bug caught: the default flipped, so every measurement entry point skips the tokenizer check
    fetched = _recording_download(monkeypatch, tmp_path)
    preload_check("org/model", None, allow_custom_code=False)
    assert fetched == ["config.json", "tokenizer_config.json"]


# ── the pre-load ModelArgs build ─────────────────────────────────────────────────────────────
DSV2 = {
    "model_type": "deepseek_v2",
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "rope_scaling": {"type": "yarn", "factor": 40},
}


@pytest.mark.parametrize("spec", ["4:64", "stock:8:64", "affine:8:4"])
def test_methods_other_than_turboquant_build_no_args(monkeypatch, spec):
    # bug caught: the pre-load gate importing a model module for stock and affine runs, which
    # it can never refuse
    def _fail(config):
        raise AssertionError("_preload_model_args must not run for a non-TurboQuant method")

    monkeypatch.setattr(kv_mod, "_preload_model_args", _fail)
    kv_mod._gate_layout_before_load(parse_method_spec(spec), DSV2)


def test_system_exit_in_a_model_module_import_gives_none(monkeypatch):
    # bug caught: catching Exception only, so a model module calling sys.exit ends the run
    def _exit(config):
        raise SystemExit(3)

    monkeypatch.setattr(mlx_lm.utils, "_get_classes", _exit)
    assert kv_mod._preload_model_args(DSV2) is None


def test_the_callers_config_is_not_mutated(monkeypatch):
    # bug caught: a shallow copy, so a lookup or from_dict editing a nested dict changes the
    # config the caller goes on to use
    class _Args:
        @classmethod
        def from_dict(cls, params):
            params["rope_scaling"]["factor"] = 1
            return cls()

    def _lookup(config):
        config["rope_scaling"]["type"] = "linear"
        return object, _Args

    monkeypatch.setattr(mlx_lm.utils, "_get_classes", _lookup)
    # A private copy, so a regression mutates only this test's config, never the module's DSV2.
    config = copy.deepcopy(DSV2)
    pristine = copy.deepcopy(DSV2)
    kv_mod._preload_model_args(config)
    assert config == pristine


# ── TurboQuant refusal text ──────────────────────────────────────────────────────────────────
def _refusal(layout: KVLayout, model_type: str) -> str:
    with pytest.raises(CacheNotQuantizableError) as info:
        _gate_turboquant_layout(parse_method_spec("turboquant:4"), layout, model_type=model_type)
    return str(info.value)


def test_a_model_type_with_a_newline_cannot_break_the_message():
    # bug caught: the config's model_type printed raw, so a hostile name forges message lines
    message = _refusal(KVLayout(k_dim=192, v_dim=128, modelled=True), "x\nFAKE: ok")
    assert "\n" not in message
    assert "model 'x\\nFAKE: ok' has key width=192" in message


def test_unreadable_layout_message_for_a_plain_model_type():
    # the refusal text for a normal name, byte for byte as released
    assert _refusal(KVLayout(k_dim=None, v_dim=None, modelled=False), "minicpm3") == (
        "TurboQuant-MLX kernels require a known power-of-two head_dim <= 256; model 'minicpm3' "
        "has a KV cache whose widths cannot be read from its config. This is a limitation of the "
        "port's kernels, not of the model."
    )


def test_unreadable_layout_message_with_a_newline_in_the_model_type():
    # bug caught: the second refusal message still printing the name raw
    message = _refusal(KVLayout(k_dim=None, v_dim=None, modelled=False), "x\nFAKE: ok")
    assert "\n" not in message


# ── the scheduled newest-deps job that re-runs these decisions ──────────────────────────────
NEWEST_DEPS = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "newest-deps.yml"


CHECKOUT = "actions/checkout@11d5960a326750d5838078e36cf38b85af677262"
SETUP_UV = "astral-sh/setup-uv@36300bab3f61b84e19f32b6bd26b7897f3c7e951"


def _newest_deps() -> tuple[dict, dict, list[dict]]:
    """The parsed workflow: its document, its triggers, and every step of every job."""
    import yaml

    doc = yaml.safe_load(NEWEST_DEPS.read_text())
    triggers = doc.get("on", doc.get(True))  # YAML 1.1 reads a bare `on` key as True
    steps = [step for job in doc["jobs"].values() for step in job["steps"]]
    return doc, triggers, steps


def _step_using(steps: list[dict], action: str) -> dict:
    (step,) = [s for s in steps if s.get("uses") == action]
    return step


def test_newest_deps_job_runs_weekly_and_on_demand():
    # bugs caught: a job with no schedule never runs, so drift is still caught only at the lock;
    # losing the Thursday slot leaves the watch blind for a week after one missed Monday run
    _doc, triggers, _steps = _newest_deps()
    assert set(triggers) == {"schedule", "workflow_dispatch"}
    assert {entry["cron"] for entry in triggers["schedule"]} == {"23 5 * * 1", "47 2 * * 4"}


def test_newest_deps_job_upgrades_the_whole_lock_and_tests_offline():
    # bug caught: only named packages upgraded, so their locked dependencies hold them back;
    # the lock upgraded after the sync; a pre-load test file dropped; or testing against the Hub
    # (the offline switch only in a comment, or on another step)
    _doc, _triggers, steps = _newest_deps()
    runs = [s["run"] for s in steps if "run" in s]
    assert runs[:2] == ["uv lock --upgrade", "uv sync --locked --group dev"]
    (pytest_step,) = [s for s in steps if "pytest" in s.get("run", "")]
    assert pytest_step["run"] == (
        "uv run pytest -q tests/probes/test_preload_tokenizer.py "
        "tests/probes/test_kv_preload_layout.py tests/probes/test_loaded_args.py"
    )
    assert pytest_step["env"] == {"HF_HUB_OFFLINE": "1"}


def test_newest_deps_job_cannot_be_switched_off_or_made_non_blocking():
    # bug caught: `if: false` or `continue-on-error: true` on the job or on one of its steps, or
    # an added step that changes the environment, and drift goes unseen. Any key or step beyond
    # these fails here.
    doc, _triggers, steps = _newest_deps()
    (job,) = doc["jobs"].values()
    assert set(job) == {"runs-on", "timeout-minutes", "steps"}
    assert [set(step) for step in steps] == [
        {"uses", "with"},  # checkout
        {"uses", "with"},  # setup-uv
        {"run"},  # lock
        {"run"},  # sync
        {"run"},  # the printed versions
        {"run", "env"},  # pytest
        {"name", "run"},  # the newest-release check
    ]


def _run_newest_check(
    tmp_path: Path, installed: dict[str, str], newest: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    """Run the job's own newest-release step as the runner does, with `uv` and `curl` stand-ins.

    The stand-ins answer from ``installed`` and ``newest``; a package missing there fails the
    command, like a package that is not installed or an index that cannot be reached.
    """
    (step,) = [s for s in _newest_deps()[2] if "pypi.org" in s.get("run", "")]
    assert set(step) <= {"name", "run"}  # no `if`, `continue-on-error` or other shell
    bins = tmp_path / "bin"
    bins.mkdir()
    for kind, versions in (("uv", installed), ("curl", newest)):
        for package, version in versions.items():
            text = (
                f"Name: {package}\nVersion: {version}\nRequires: numpy\n"
                if kind == "uv"
                else json.dumps({"info": {"name": package, "version": version}})
            )
            (bins / f"{kind}-{package}").write_text(text)
    (bins / "uv").write_text(
        '#!/bin/sh\n[ "$1 $2" = "pip show" ] || exit 64\nexec cat "$(dirname "$0")/uv-$3"\n'
    )
    (bins / "curl").write_text(
        "#!/bin/sh\n"
        'for url in "$@"; do :; done\n'
        'name="${url#https://pypi.org/pypi/}"\n'
        'exec cat "$(dirname "$0")/curl-${name%/json}"\n'
    )
    for name in ("uv", "curl"):
        (bins / name).chmod(0o755)
    script = tmp_path / "step.sh"
    script.write_text(step["run"])
    return subprocess.run(
        ["bash", "-e", str(script)],
        env={**os.environ, "PATH": f"{bins}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )


NEWEST = {"transformers": "5.30.0", "mlx-lm": "0.40.1"}


def _skip_without_jq(jq: str | None, env: Mapping[str, str]) -> bool:
    """Skip on a developer's machine that lacks jq; in CI the tests run, and fail without it."""
    return jq is None and "CI" not in env


needs_jq = pytest.mark.skipif(
    _skip_without_jq(shutil.which("jq"), os.environ), reason="the job's step parses with jq"
)


@pytest.mark.parametrize(
    ("jq", "env", "skip"),
    [
        (None, {}, True),
        (None, {"CI": "true"}, False),
        ("/usr/bin/jq", {}, False),
        ("/usr/bin/jq", {"CI": "true"}, False),
    ],
)
def test_a_missing_jq_skips_the_newest_release_tests_only_outside_ci(jq, env, skip):
    # bug caught: a runner image without jq, and the tests of the weekly check skip in CI
    assert _skip_without_jq(jq, env) is skip


@needs_jq
def test_newest_deps_check_passes_on_the_newest_releases(tmp_path):
    # bug caught: a check that is red every week, so nobody reads it
    done = _run_newest_check(tmp_path, NEWEST, NEWEST)
    assert done.returncode == 0, done.stdout + done.stderr


@needs_jq
@pytest.mark.parametrize(
    "held_back",
    [
        {"transformers": "5.17.0"},
        {"mlx-lm": "0.31.3"},
        {"transformers": "5.17.0", "mlx-lm": "0.31.3"},
    ],
    ids=["transformers", "mlx-lm", "both"],
)
def test_newest_deps_check_fails_and_names_both_versions(tmp_path, held_back):
    # bug caught: a held-back package reported green (a `!` before the command, or only the last
    # package's result kept), or a failure that does not say which versions differ
    done = _run_newest_check(tmp_path, {**NEWEST, **held_back}, NEWEST)
    assert done.returncode != 0
    errors = [line for line in done.stdout.splitlines() if line.startswith("::error::")]
    assert len(errors) == len(held_back)
    for line, (package, version) in zip(errors, held_back.items(), strict=True):
        assert package in line
        assert version in line
        assert NEWEST[package] in line


@needs_jq
@pytest.mark.parametrize("gone", ["transformers", "mlx-lm"])
@pytest.mark.parametrize("side", ["not installed", "index unreachable", "both"])
def test_newest_deps_check_fails_when_a_version_cannot_be_read(tmp_path, gone, side):
    # bug caught: an empty answer read as "up to date", above all when both sides are empty
    rest = {name: version for name, version in NEWEST.items() if name != gone}
    installed = NEWEST if side == "index unreachable" else rest
    newest = NEWEST if side == "not installed" else rest
    assert _run_newest_check(tmp_path, installed, newest).returncode != 0


def test_newest_deps_checkout_keeps_no_credentials():
    # bug caught: the token left in .git/config for every later step that runs new package code
    assert _step_using(_newest_deps()[2], CHECKOUT)["with"]["persist-credentials"] is False


def test_newest_deps_does_not_share_the_uv_cache():
    # bug caught: a job that installs unreviewed newest packages saves the Actions cache that
    # the regular CI jobs restore
    assert _step_using(_newest_deps()[2], SETUP_UV)["with"]["enable-cache"] is False


def test_newest_deps_uses_only_the_two_pinned_actions():
    # bug caught: an added action (a push or release action) or an unpinned tag
    assert sorted(s["uses"] for s in _newest_deps()[2] if "uses" in s) == [CHECKOUT, SETUP_UV]


def test_newest_deps_job_never_writes_back():
    # bug caught: the upgraded lock committed or pushed from the job, or more than read access
    doc, _triggers, steps = _newest_deps()
    assert doc["permissions"] == {"contents": "read"}
    assert [name for name, job in doc["jobs"].items() if "permissions" in job] == []
    assert not [s for s in steps if "git push" in s.get("run", "") or "gh " in s.get("run", "")]


# ── the HTTP client: httpx2 on huggingface_hub 2.x, httpx on 1.x, neither on 0.x ─────────────
def _install_clients(monkeypatch, *installed: str) -> dict[str, type[Exception]]:
    """Make exactly ``installed`` importable out of httpx and httpx2; return each one's ReadError.

    Each is a stand-in, whichever package this environment has, and importing the other raises
    ImportError. The two HTTPErrors are unrelated to each other, as in the real packages, so only
    an except list that names a client's own base catches its errors.
    """
    read_errors: dict[str, type[Exception]] = {}
    for name in ("httpx", "httpx2"):
        if name not in installed:
            monkeypatch.setitem(sys.modules, name, None)  # makes the import raise ImportError
            continue
        base = type("HTTPError", (Exception,), {"__module__": name})
        module = types.ModuleType(name)
        module.HTTPError = base  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, name, module)
        read_errors[name] = type("ReadError", (base,), {"__module__": name})
    return read_errors


@pytest.mark.parametrize(
    "installed", [("httpx2",), ("httpx",), ()], ids=["httpx2-only", "httpx-only", "neither"]
)
def test_config_fetch_works_without_httpx_or_httpx2(monkeypatch, tmp_path, installed):
    # bug caught: an unguarded `import httpx` or `import httpx2` in the config fetch;
    # huggingface_hub brings at most one of them (2.x httpx2, 1.x httpx, the requests-based 0.x
    # neither), so every run without the named one would fail at the import
    model = _model_dir(tmp_path, config=LLAMA_CONFIG)
    _install_clients(monkeypatch, *installed)
    assert _preload._fetch_config(str(model), None) == (LLAMA_CONFIG, None)


@pytest.mark.parametrize(
    ("installed", "raised"),
    [
        pytest.param(("httpx", "httpx2"), "httpx2", id="httpx2-with-httpx"),
        pytest.param(("httpx2",), "httpx2", id="httpx2-only"),
        pytest.param(("httpx", "httpx2"), "httpx", id="httpx-with-httpx2"),
        pytest.param(("httpx",), "httpx", id="httpx-only"),
    ],
)
def test_a_transport_error_of_either_client_on_the_config_fetch_is_not_accessible(
    monkeypatch, installed, raised
):
    # bug caught: only one client's HTTPError in the except list (or the search ending at the
    # first client found, or at the first one missing), so on the other huggingface_hub major a
    # dropped read escapes preload_check as a raw traceback
    read_error = _install_clients(monkeypatch, *installed)[raised]

    def _download(repo_id, filename, *, revision=None):
        raise read_error("dropped read")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _download)
    with pytest.raises(ModelNotAccessibleError) as info:
        preload_check("org/model", None, allow_custom_code=False)
    assert str(info.value) == (
        "could not read config.json for 'org/model': dropped read (typo, gated repo, or offline?)"
    )


# ── the test helper that picks the hub's client ──────────────────────────────────────────────
@pytest.mark.parametrize("used", ["httpx", "httpx2"])
def test_the_client_helper_follows_the_hub_when_both_clients_are_installed(monkeypatch, used):
    # bug caught: the helper taking whichever client imports first, so the faked responses and
    # errors come from a package huggingface_hub does not use
    read_errors = _install_clients(monkeypatch, "httpx", "httpx2")
    hub_error = type("HfHubHTTPError", (read_errors[used].__base__,), {})
    assert hub_http_client(hub_error) is sys.modules[used]


def test_the_client_helper_fails_loudly_for_a_hub_that_uses_neither_client(monkeypatch):
    # bug caught: falling back to an installed client (or returning None) when the hub's errors
    # come from another package, as the requests-based 0.x ones do
    _install_clients(monkeypatch, "httpx", "httpx2")
    requests_error = type("HTTPError", (OSError,), {"__module__": "requests.exceptions"})
    hub_error = type("HfHubHTTPError", (requests_error,), {})
    with pytest.raises(RuntimeError, match="neither httpx2 nor httpx"):
        hub_http_client(hub_error)


def test_the_client_helper_returns_the_installed_hubs_own_client():
    # bug caught: the helper's default looking at something other than the installed hub, or a
    # hub major that moved to another client while these tests still fake the old one
    major = importlib.metadata.version("huggingface_hub").split(".")[0]
    client = hub_http_client()
    assert client.__name__ == {"1": "httpx", "2": "httpx2"}[major]
    assert issubclass(huggingface_hub.errors.HfHubHTTPError, client.HTTPError)


# ── the remaining raw model_type warnings ────────────────────────────────────────────────────
@pytest.mark.parametrize("spec", ["4:64", "affine:8:4"])
def test_unverified_head_dim_warning_cannot_be_broken_by_the_model_type(spec):
    # bug caught: the config's model_type printed raw in the "unverified" warning
    warnings = parse_method_spec(spec).check(head_dim=None, model_type="x\nFAKE: ok")
    assert warnings
    assert not [w for w in warnings if "\n" in w]
