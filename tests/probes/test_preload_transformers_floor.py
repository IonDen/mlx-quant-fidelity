"""An installed transformers older than the supported floor is refused before anything runs.

The version lookup is the only thing faked. No network: the Hub and the loader are recorders,
so a test also shows that neither was reached.
"""

import dataclasses
import importlib.metadata
import json
import sys
from pathlib import Path

import huggingface_hub
import mlx_lm
import pytest
from tests.factories import make_ranked_weight_report

from mlx_quant_fidelity import cli, errors
from mlx_quant_fidelity.probes import _preload
from mlx_quant_fidelity.runners import compare as cmp
from mlx_quant_fidelity.runners._identity import weight_run_identity

OLD = "5.16.9"
FLOOR = "5.17.0"


def _install(monkeypatch, version: str | None) -> None:
    """Make the metadata lookup answer ``version`` for transformers; ``None`` is not installed."""
    real = importlib.metadata.version

    def lookup(name: str) -> str:
        if name != "transformers":
            return real(name)
        if version is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return version

    monkeypatch.setattr(importlib.metadata, "version", lookup)


def _refusal(monkeypatch, version: str | None) -> str:
    _install(monkeypatch, version)
    with pytest.raises(errors.TransformersVersionError) as info:
        _preload.require_supported_transformers()
    return str(info.value)


# --- the version rule -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "version",
    [
        "4.57.6",
        "5.9.0",  # a string comparison puts it above 5.17.0
        "5.16.9",
        "5.17.0.dev0",
        "5.17.0rc1",
    ],
)
def test_an_older_transformers_is_refused(monkeypatch, version):
    """Bug: versions compared as strings, or on the release numbers only, so 5.9.0 or a
    pre-release of the floor passes."""
    assert version in _refusal(monkeypatch, version)


@pytest.mark.parametrize("version", ["5.17.0", "5.17.1", "5.18.0.dev0", "5.100.0", "6.0.0"])
def test_the_floor_and_anything_newer_pass(monkeypatch, version):
    """Bug: `<=` instead of `<` refuses the floor itself, or a pre-release past it is refused."""
    _install(monkeypatch, version)
    _preload.require_supported_transformers()


def test_a_missing_transformers_is_refused(monkeypatch):
    """Bug: PackageNotFoundError escapes as a traceback instead of the package's own error."""
    message = _refusal(monkeypatch, None)
    assert "transformers is not installed" in message
    assert 'pip install -U "transformers>=5.17.0"' in message


@pytest.mark.parametrize("version", ["", "unknown", "5.x", "5.18.0\nFAKE: ok"])
def test_an_unparsable_version_is_refused_in_one_line(monkeypatch, version):
    """Bug: InvalidVersion escapes or is read as "new enough", or the raw text forges a line."""
    message = _refusal(monkeypatch, version)
    assert repr(version) in message
    assert "\n" not in message


def test_an_old_version_with_stray_whitespace_is_refused_in_one_line(monkeypatch):
    """Bug: a version that parses is printed raw; parsing ignores whitespace around it, so a
    trailing newline breaks the message in two."""
    message = _refusal(monkeypatch, "5.16.0\n ")
    assert message.startswith("transformers 5.16.0 is installed, but")
    assert "\n" not in message


def _dist_info(root: Path, *lines: str) -> None:
    folder = root / "transformers-0.dist-info"
    folder.mkdir()
    (folder / "METADATA").write_text("\n".join(["Metadata-Version: 2.1", "Name: transformers"]))
    with (folder / "METADATA").open("a") as fh:
        fh.write("".join(f"\n{line}" for line in lines) + "\n")


def test_metadata_without_a_version_is_refused(monkeypatch, tmp_path):
    """Bug: a broken install, whose metadata states no version, ends in a TypeError."""
    _dist_info(tmp_path)
    monkeypatch.syspath_prepend(tmp_path)
    with pytest.raises(errors.TransformersVersionError):
        _preload.require_supported_transformers()


def test_the_version_comes_from_the_installed_metadata_without_an_import(monkeypatch, tmp_path):
    """Bug: the check imports transformers (slow, and it runs the release being refused)."""
    _dist_info(tmp_path, "Version: 5.17.0")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setitem(sys.modules, "transformers", None)  # makes the import raise
    _preload.require_supported_transformers()


def test_the_message_says_what_is_wrong_why_and_how_to_fix_it(monkeypatch):
    """Bug: the refusal leaves out the installed version, the reason or the command."""
    message = _refusal(monkeypatch, OLD)
    assert message == (
        "transformers 5.16.9 is installed, but mlx-quant-fidelity needs 5.17.0 or newer: older "
        "releases lack the fix for CVE-2026-80047, and releases before 5.5.0 can also let a model "
        'repo run its own code during load. Run: pip install -U "transformers>=5.17.0" '
        '(with uv: uv pip install -U "transformers>=5.17.0")'
    )


def test_the_message_follows_the_constant(monkeypatch):
    """Bug: the version typed into the text, so a raised floor tells users the old one."""
    monkeypatch.setattr(_preload, "MIN_TRANSFORMERS", "6.1.0")
    message = _refusal(monkeypatch, "6.0.0")
    assert message.endswith(
        'Run: pip install -U "transformers>=6.1.0" '
        '(with uv: uv pip install -U "transformers>=6.1.0")'
    )
    assert "5.17.0" not in message


# --- the two entry points ---------------------------------------------------------------------


@pytest.mark.parametrize("allow", [True, False])
def test_preload_check_refuses_before_any_fetch(monkeypatch, allow):
    """Bug: the check runs after the config fetch, or is skipped for allow_custom_code."""
    _install(monkeypatch, OLD)
    fetched: list[str] = []
    monkeypatch.setattr(
        _preload, "_fetch_config", lambda m, r=None: (fetched.append(m) or {}, None)
    )
    monkeypatch.setattr(_preload, "_fetch_tokenizer_config", lambda m, r=None: fetched.append(m))
    with pytest.raises(errors.TransformersVersionError):
        _preload.preload_check("org/m", None, allow_custom_code=allow)
    assert fetched == []


@pytest.mark.parametrize("allow", [True, False])
def test_load_checked_refuses_without_calling_load(monkeypatch, allow):
    """Bug: a caller that reaches load_checked on its own loads on the refused release."""
    _install(monkeypatch, OLD)
    loaded: list[str] = []
    with pytest.raises(errors.TransformersVersionError):
        _preload.load_checked(
            lambda repo, **_k: loaded.append(repo), "org/m", allow_custom_code=allow
        )
    assert loaded == []


def test_read_model_config_refuses_before_any_fetch(monkeypatch):
    """Bug: `compare kv --sweep` asks the Hub for the config before the run is refused."""
    _install(monkeypatch, OLD)
    fetched: list[str] = []
    monkeypatch.setattr(
        _preload, "_fetch_config", lambda m, r=None: (fetched.append(m) or {}, None)
    )
    with pytest.raises(errors.TransformersVersionError):
        _preload.read_model_config("org/m")
    assert fetched == []


# --- the command line -------------------------------------------------------------------------

COMMANDS = {
    "kv": ["kv", "org/m"],
    "weights": ["weights", "org/q", "--reference", "org/ref"],
    "compare-kv": ["compare", "kv", "org/m", "--configs", "4:64,8:64"],
    "compare-kv-sweep": ["compare", "kv", "org/m", "--sweep"],
    "compare-weights": ["compare", "weights", "org/q4", "org/q8", "--reference", "org/ref"],
}


def _record_side_effects(monkeypatch) -> list[str]:
    """Record every Hub request, model load and worker start; none of them succeeds."""
    seen: list[str] = []

    def recorder(kind: str):
        def record(*args: object, **_kwargs: object) -> None:
            seen.append(f"{kind} {args[0]}")
            raise huggingface_hub.errors.LocalEntryNotFoundError(f"{kind} reached")

        return record

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", recorder("request"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", recorder("request"))
    monkeypatch.setattr(mlx_lm, "load", recorder("load"))
    monkeypatch.setattr(cmp, "_run_weight_target", recorder("worker"))
    return seen


@pytest.mark.parametrize("flags", [[], ["--allow-custom-code"]], ids=["default", "allow-code"])
@pytest.mark.parametrize("command", COMMANDS)
def test_every_command_exits_2_with_no_request_and_no_load(
    monkeypatch, capsys, tmp_path, command, flags
):
    """Bug: a command reaches the Hub or the loader on the refused release, reports it as rows
    of failed targets (exit 1), or crashes with a traceback."""
    _install(monkeypatch, OLD)
    monkeypatch.chdir(tmp_path)
    seen = _record_side_effects(monkeypatch)
    code = cli.main([*COMMANDS[command], *flags])
    out, err = capsys.readouterr()
    assert seen == []
    assert code == 2
    assert out == ""
    assert err.startswith("error: transformers 5.16.9 is installed")
    assert err.count("\n") == 1


@pytest.mark.parametrize(("version", "code"), [(FLOOR, 0), (OLD, 2)])
def test_compare_weights_refuses_even_when_every_row_is_cached(
    monkeypatch, capsys, tmp_path, version, code
):
    """Bug: results cached on disk are reported without the version check. The floor case shows
    the cache is valid: the same files give a full report there."""
    _install(monkeypatch, version)
    monkeypatch.setattr(_preload, "_fetch_config", lambda m, r=None: ({}, None))
    monkeypatch.setattr(_preload, "_fetch_tokenizer_config", lambda m, r=None: {})
    monkeypatch.setattr(
        cmp, "_run_weight_target", lambda *a, **k: pytest.fail("the rows are cached")
    )
    cache = tmp_path / "_artifacts" / "compare" / "weight"
    cache.mkdir(parents=True)
    for repo, kl, cost in (("q8", 0.01, 8000), ("q4", 0.09, 4200)):
        identity = weight_run_identity(
            quant=repo,
            reference="ref",
            max_chunks=None,
            quant_revision=None,
            reference_revision=None,
        )
        report = dataclasses.asdict(make_ranked_weight_report(repo, kl, cost))
        envelope = {"status": "ok", "report": report, "run_identity": identity}
        (cache / f"{repo}.json").write_text(json.dumps(envelope))
    monkeypatch.chdir(tmp_path)
    assert cli.main(["compare", "weights", "q8", "q4", "--reference", "ref"]) == code
    out, _err = capsys.readouterr()
    assert ("q8" in out) is (code == 0)
    assert (out == "") is (code == 2)
