"""Packaging and CI-configuration guards (pure file parsing — no build, no network)."""

import itertools
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted(
    p for p in (ROOT / ".github" / "workflows").iterdir() if p.suffix in {".yml", ".yaml"}
)

# The one list of Pythons the package claims to support, lowest first. The classifiers, the
# CI test matrix, the `requires-python` floor and the README badge must all agree with it, so
# a widened or narrowed list cannot ship untested (the CI matrix entry is the test for a
# version) and the badge cannot drift from the floor.
SUPPORTED_PYTHONS = ("3.11", "3.12", "3.13", "3.14")


def _pyproject() -> dict[str, object]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())


def test_sdist_excludes_local_agent_files() -> None:
    # A local `uv build` reads .gitignore but not .git/info/exclude, so agent notes and
    # local settings would ship in the sdist unless excluded here explicitly.
    build = _pyproject()["tool"]["hatch"]["build"]["targets"]["sdist"]  # type: ignore[index]
    exclude = set(build["exclude"])
    for entry in (
        ".claude/",
        "AGENTS.md",
        "CLAUDE.md",
        "_spike/",
        "_artifacts/compare/",
        "_artifacts/spike_long_window/",
        "coverage.json",
    ):
        assert entry in exclude, entry


def test_workflows_exist() -> None:
    names = {p.name for p in WORKFLOWS}
    assert {"ci.yml", "release.yml"} <= names


def test_every_workflow_action_is_pinned_to_a_full_commit_sha() -> None:
    # A movable tag lets a retagged or compromised action run with the release job's
    # id-token / contents:write grants; a 40-hex commit SHA cannot move.
    uses = [
        (wf.name, m.group(1))
        for wf in WORKFLOWS
        for m in re.finditer(r"^\s*-?\s*uses:\s*(\S+)", wf.read_text(), re.MULTILINE)
    ]
    assert uses, "no `uses:` lines found"
    unpinned = [
        (wf, ref) for wf, ref in uses if not re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", ref)
    ]
    assert unpinned == []


def test_ci_installs_from_the_lockfile() -> None:
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    syncs = re.findall(r"uv sync[^\n]*", ci)
    assert syncs, "ci.yml runs no `uv sync`"
    assert all("--locked" in s for s in syncs), syncs


def _workflow_jobs() -> list[tuple[str, list[dict]]]:
    """Every job of every workflow file, as (file:job, its steps)."""
    import yaml

    return [
        (f"{wf.name}:{name}", job.get("steps", []))
        for wf in WORKFLOWS
        for name, job in yaml.safe_load(wf.read_text())["jobs"].items()
    ]


def _is_setup_uv(step: dict) -> bool:
    return "setup-uv" in step.get("uses", "").lower()


def test_every_setup_uv_step_installs_the_same_unaffected_uv() -> None:
    """Bug: one job keeps another setup-uv pin or uv version, drops `version` (setup-uv then
    picks the version itself), asks for a range, drops `checksum` (the pinned setup-uv bundles
    none for this uv, so the job stops), or drops `require-checksums` (a uv already in the
    runner's tool cache is then used unchecked, and without `checksum` the download is checked
    only against a list fetched at run time). Two advisories set the lowest uv:
    GHSA-hq85-5cpj-mr62 (before 0.13.4, uv trusts a certificate root whose intermediate keys were
    compromised) and GHSA-vjvj-3m3f-fgmm (before 0.13.10, uv can install other file contents from
    a crafted ZIP than pip does)."""
    from packaging.version import Version

    found = [
        (job, step["uses"], step.get("with", {}))
        for job, steps in _workflow_jobs()
        for step in steps
        if _is_setup_uv(step)
    ]
    versions = [(job, inputs.get("version")) for job, _, inputs in found]
    checksums = [(job, inputs.get("checksum")) for job, _, inputs in found]
    assert found, "no setup-uv step found"
    assert len({uses for _, uses, _ in found}) == 1, found
    assert [v for v in versions if not re.fullmatch(r"\d+\.\d+\.\d+", str(v[1]))] == []
    assert len({version for _, version in versions}) == 1, versions
    assert [v for v in versions if Version(v[1]) < Version("0.13.10")] == []
    assert [c for c in checksums if not re.fullmatch(r"[0-9a-f]{64}", str(c[1]))] == []
    assert len({checksum for _, checksum in checksums}) == 1, checksums
    assert [job for job, _, inputs in found if inputs.get("require-checksums") is not True] == []


def test_every_job_that_calls_uv_sets_it_up_first() -> None:
    """Bug: a job runs `uv` with no setup-uv step, with one only after the first call, or with one
    behind an `if`, so it uses whatever uv the runner has and the checks above never see it."""
    calls_uv = re.compile(r"(?<![\w.-])uvx?(?![\w.-])")
    callers, unprepared = [], []
    for job, steps in _workflow_jobs():
        calls = [i for i, step in enumerate(steps) if calls_uv.search(step.get("run", ""))]
        if calls:
            callers.append(job)
            if not any(_is_setup_uv(step) and "if" not in step for step in steps[: calls[0]]):
                unprepared.append(job)
    assert callers, "no job calls uv"
    assert unprepared == []


def test_workflows_default_to_read_only_token() -> None:
    for wf in WORKFLOWS:
        text = wf.read_text()
        assert re.search(r"^permissions:\s*\n\s+contents:\s*read", text, re.MULTILINE), wf.name


def test_classifiers_list_every_supported_python() -> None:
    """Bug: a `Programming Language :: Python :: 3.X` classifier is added or dropped without
    the supported list moving with it, so PyPI advertises a version nobody tests (or hides one
    that is tested)."""
    classifiers = _pyproject()["project"]["classifiers"]  # type: ignore[index]
    declared = {
        c.rsplit(":: ", 1)[1]
        for c in classifiers
        if re.fullmatch(r"Programming Language :: Python :: 3\.\d+", c)
    }
    assert declared == set(SUPPORTED_PYTHONS)


def test_ci_matrix_tests_every_supported_python() -> None:
    """Bug: a version is dropped from (or added to) any ci.yml `python-version` matrix, the
    first one or one in a later job, so a supported Python ships without a CI leg that runs
    that job on it."""
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    matrices = re.findall(r"python-version:\s*\[([^\]]*)\]", ci)
    assert matrices, "ci.yml has no python-version matrix"
    for matrix in matrices:
        tested = {v.strip().strip("\"'") for v in matrix.split(",")}
        assert tested == set(SUPPORTED_PYTHONS), matrix


def test_requires_python_floor_is_the_lowest_supported_python() -> None:
    """Bug: `requires-python` is lowered (say to `>=3.10`) or raised without the supported list,
    so pip installs the package on a Python CI never runs, or refuses one it does."""
    assert _pyproject()["project"]["requires-python"] == f">={SUPPORTED_PYTHONS[0]}"  # type: ignore[index]


def test_readme_python_badge_states_the_floor() -> None:
    """Bug: the hand-written README badge keeps an old floor (`python-3.10%2B`) after the floor
    moves, so the README advertises a Python the package does not install on."""
    readme = (ROOT / "README.md").read_text()
    assert f"badge/python-{SUPPORTED_PYTHONS[0]}%2B-" in readme


def test_readme_has_exactly_one_python_badge() -> None:
    """Bug: a new floor badge is added beside the old one instead of replacing it, so the
    README shows two floors and the presence check above stays green on the stale one."""
    readme = (ROOT / "README.md").read_text()
    assert readme.count("badge/python-") == 1


def test_readme_prose_states_the_floor() -> None:
    """Bug: the README's prose floor ("Apple Silicon, Python 3.11+.") keeps the old version
    after the floor moves. The badge's alt text also reads "Python 3.11+", so badges are cut
    out first; otherwise the badge alone would keep this green."""
    readme = (ROOT / "README.md").read_text()
    prose = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", readme)
    assert f"Python {SUPPORTED_PYTHONS[0]}+" in prose


def test_supported_pythons_are_strictly_ascending() -> None:
    """Bug: a version is added out of order or twice (say `("3.12", "3.11", ...)`), so
    `SUPPORTED_PYTHONS[0]` is no longer the floor and every floor check pins the wrong one.
    Compared as integer tuples: as strings, "3.10" sorts before "3.9"."""
    versions = [tuple(int(part) for part in v.split(".")) for v in SUPPORTED_PYTHONS]
    assert all(low < high for low, high in itertools.pairwise(versions)), SUPPORTED_PYTHONS


def test_ruff_targets_the_lowest_supported_python() -> None:
    """Bug: ruff's `target-version` stays on (or moves to) a Python other than the floor, so
    ruff accepts syntax the floor cannot parse, or keeps shims the floor no longer needs."""
    floor = SUPPORTED_PYTHONS[0].replace(".", "")
    assert _pyproject()["tool"]["ruff"]["target-version"] == f"py{floor}"  # type: ignore[index]


def test_mypy_targets_the_lowest_supported_python() -> None:
    """Bug: mypy's `python_version` is above the floor, so typing that only works on newer
    Pythons type-checks clean and then fails on the floor."""
    assert _pyproject()["tool"]["mypy"]["python_version"] == SUPPORTED_PYTHONS[0]  # type: ignore[index]


def test_readme_has_no_enumerating_pyversions_badge() -> None:
    """Bug: shields' `pypi/pyversions` badge comes back beside (or instead of) the floor badge;
    it lists whatever the last release's classifiers said, so it drifts from the floor."""
    readme = (ROOT / "README.md").read_text()
    assert "pypi/pyversions" not in readme


def test_pyarrow_floor_excludes_cve_2023_47248() -> None:
    # pyarrow 14.0.0 and older unpickle attacker-controlled data (CVE-2023-47248); the floor
    # must start at the first fixed release, 14.0.1.
    from packaging.requirements import Requirement

    deps = _pyproject()["project"]["dependencies"]  # type: ignore[index]
    (pyarrow,) = [Requirement(d) for d in deps if Requirement(d).name == "pyarrow"]
    assert "14.0.0" not in pyarrow.specifier
    assert "14.0.1" in pyarrow.specifier


# --- the transformers floor: pyproject, the runtime check and the CI job agree --------------


def _floor(name: str) -> str:
    """The one `>=` version pyproject.toml asks of the runtime dependency ``name``."""
    from packaging.requirements import Requirement

    deps = [Requirement(d) for d in _pyproject()["project"]["dependencies"]]  # type: ignore[index]
    (dep,) = [d for d in deps if d.name == name]
    (spec,) = list(dep.specifier)
    assert spec.operator == ">=", str(dep)
    return spec.version


def _ci_jobs() -> dict[str, dict]:
    import yaml

    return yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())["jobs"]


def _floor_job() -> dict:
    """The ci.yml job that re-resolves transformers before it syncs."""
    (job,) = [
        job
        for job in _ci_jobs().values()
        if any("uv lock" in step.get("run", "") for step in job["steps"])
    ]
    return job


def test_transformers_floor_is_the_one_the_runtime_check_refuses_below() -> None:
    """Bug: the floor moves in pyproject.toml or in the runtime check but not in both, so a
    fresh install is refused at once, or a downgraded one is let through."""
    from mlx_quant_fidelity.probes._preload import MIN_TRANSFORMERS

    assert _floor("transformers") == MIN_TRANSFORMERS


def test_packaging_is_a_declared_dependency() -> None:
    """Bug: the version check imports `packaging` without declaring it, so every command fails
    on import once no other dependency brings it in."""
    assert _floor("packaging") == "20.0"


def test_ci_floor_job_tests_the_floor_pyproject_declares() -> None:
    """Bug: the floor moves and the CI job stays on the old one (or the reverse), or the job
    syncs before it re-resolves, so the suite never runs on the release the package allows."""
    from packaging.version import Version

    runs = [step["run"] for step in _floor_job()["steps"] if "run" in step]
    floor = _floor("transformers")
    assert runs[:2] == [
        f'uv lock --upgrade-package "transformers=={floor}"',
        "uv sync --locked --group dev",
    ]
    assert runs[-1] == "uv run pytest"
    named = {Version(v) for run in runs for v in re.findall(r"\d+\.\d+(?:\.\d+)+", run)}
    assert named == {Version(floor)}


def test_ci_floor_job_runs_offline_on_the_lowest_python() -> None:
    """Bug: the suite reaches the Hub, or the floor is tested on a Python other than the lowest
    supported one."""
    steps = _floor_job()["steps"]
    assert steps[-1]["env"] == {"HF_HUB_OFFLINE": "1"}
    (setup,) = [s for s in steps if "setup-uv@" in s.get("uses", "")]
    assert setup["with"]["python-version"] == SUPPORTED_PYTHONS[0]


def test_ci_floor_job_is_set_up_like_the_test_job() -> None:
    """Bug: the floor job drifts to another runner, action pin or uv version, keeps the token in
    its checkout, or asks for more than the workflow's read-only token."""
    own = {"python-version", "enable-cache"}  # each pinned by a test of its own

    def setup(job: dict) -> list[dict]:
        steps = [step for step in job["steps"] if "uses" in step]
        return [{**s, "with": {k: v for k, v in s["with"].items() if k not in own}} for s in steps]

    floor, test = _floor_job(), _ci_jobs()["test"]
    assert setup(floor) == setup(test)
    assert floor["runs-on"] == test["runs-on"]
    assert "permissions" not in floor


def test_ci_floor_job_cannot_be_switched_off_or_made_non_blocking() -> None:
    """Bug: `if: false` or `continue-on-error: true` on the job or on one of its steps, or an
    added step that changes the environment, and the floor is untested while CI stays green.
    Any key or step beyond these fails here."""
    job = _floor_job()
    assert set(job) == {"runs-on", "steps"}
    assert [set(step) for step in job["steps"]] == [
        {"uses", "with"},  # checkout
        {"uses", "with"},  # setup-uv
        {"run"},  # lock
        {"run"},  # sync
        {"run"},  # the version assert
        {"run", "env"},  # pytest
    ]


def test_ci_floor_job_does_not_share_the_uv_cache() -> None:
    """Bug: a job that installs releases outside the committed lock saves the Actions cache the
    other jobs restore."""
    (setup,) = [s for s in _floor_job()["steps"] if "setup-uv@" in s.get("uses", "")]
    assert setup["with"].get("enable-cache") is False


@pytest.mark.parametrize(("offset", "passes"), [(0, True), (-1, False), (1, False)])
def test_ci_floor_job_stops_when_another_transformers_is_installed(
    tmp_path: Path, offset: int, passes: bool
) -> None:
    """Bug: the job only prints the version, so a lock that resolved elsewhere still reports the
    floor as tested. Runs the job's own step against made-up package metadata."""
    (step,) = [s["run"] for s in _floor_job()["steps"] if "importlib.metadata" in s.get("run", "")]
    major, minor, patch = (int(part) for part in _floor("transformers").split("."))
    installed = f"{major}.{minor + offset}.{patch}"
    info = tmp_path / "site" / "transformers-0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: transformers\nVersion: {installed}\n"
    )
    uv = tmp_path / "bin" / "uv"  # stands in for `uv run python ...`
    uv.parent.mkdir()
    uv.write_text(f'#!/bin/sh\nshift 2\nexec "{sys.executable}" "$@"\n')
    uv.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{uv.parent}:{os.environ['PATH']}",
        "PYTHONPATH": str(tmp_path / "site"),
    }
    done = subprocess.run(
        ["bash", "-e", "-c", step], env=env, capture_output=True, text=True, check=False
    )
    assert (done.returncode == 0) is passes, done.stderr
    assert installed in done.stdout


# --- the built-sdist check (scripts/check_sdist.py, run on the real tarball in CI) ----------


def _check_sdist():  # type: ignore[no-untyped-def]
    """Import the script by path; it is not an installed package."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "check_sdist", ROOT / "scripts" / "check_sdist.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tarball(path: Path, names: list[str]) -> Path:
    """A gzip tarball whose members carry exactly ``names`` (empty files)."""
    import io
    import tarfile

    with tarfile.open(path, "w:gz") as tar:
        for name in names:
            tar.addfile(tarfile.TarInfo(name), io.BytesIO(b""))
    return path


_CLEAN = [
    "pkg-0.0/PKG-INFO",
    "pkg-0.0/pyproject.toml",
    "pkg-0.0/src/pkg/__init__.py",
    "pkg-0.0/_artifacts/samples/kv.json",
    "pkg-0.0/docs/measurement-principles.md",
]


def test_check_sdist_fails_a_tarball_carrying_local_agent_settings(tmp_path: Path) -> None:
    """Bug: hatch ignores an exclude pattern and `.claude/settings.local.json` ships, yet the
    check exits 0."""
    tarball = _tarball(
        tmp_path / "pkg-0.0.tar.gz", [*_CLEAN, "pkg-0.0/.claude/settings.local.json"]
    )
    assert _check_sdist().main([str(tarball)]) != 0


def test_check_sdist_fails_a_tarball_carrying_working_state_docs(tmp_path: Path) -> None:
    """Bug: hatch ignores the `docs/backlog/` exclude and the backlog ships, yet the check
    exits 0."""
    tarball = _tarball(tmp_path / "pkg-0.0.tar.gz", [*_CLEAN, "pkg-0.0/docs/backlog/item.md"])
    assert _check_sdist().main([str(tarball)]) != 0


def test_check_sdist_passes_a_clean_tarball(tmp_path: Path) -> None:
    """Bug: the check flags ordinary sdist content (committed samples, docs), so CI is red on
    every PR and the step gets switched off."""
    assert _check_sdist().main([str(_tarball(tmp_path / "pkg-0.0.tar.gz", _CLEAN))]) == 0


@pytest.mark.parametrize(
    "member",
    [
        "pkg-0.0/.claude/settings.local.json",
        "pkg-0.0/CLAUDE.md",
        "pkg-0.0/AGENTS.md",
        "pkg-0.0/_spike/notes.md",
        "pkg-0.0/_artifacts/compare/kv/partial.json",
        "pkg-0.0/src/pkg/CLAUDE.md",
        "pkg-0.0/docs/superpowers/plans/plan.md",
        "pkg-0.0/docs/backlog/item.md",
        "pkg-0.0/.codegraph/codegraph.db",
        "pkg-0.0/src/pkg/.codegraph/codegraph.db",
    ],
)
def test_forbidden_members_names_each_local_only_path(member: str) -> None:
    """Bug: one of the excluded patterns is missing from the check (or is matched only at the
    sdist root), so that file could ship unnoticed."""
    assert _check_sdist().forbidden_members([*_CLEAN, member]) == [member]


@pytest.mark.parametrize(
    "member",
    [
        "pkg-0.0/_artifacts/compare.md",
        "pkg-0.0/docs/_artifacts/compare/x.json",
        "pkg-0.0/src/pkg/claude_md.py",
        "pkg-0.0/src/docs/backlog/x.md",
        "pkg-0.0/docs/backlog.md",
    ],
)
def test_forbidden_members_ignores_near_miss_names(member: str) -> None:
    """Bug: the match is a substring test, so a file that only resembles an excluded path (or
    `_artifacts/compare/` below the root, which the anchored exclude does not cover) is
    flagged."""
    assert _check_sdist().forbidden_members([*_CLEAN, member]) == []


def test_check_sdist_fails_when_no_tarball_is_found(tmp_path: Path) -> None:
    """Bug: an unmatched `dist/*.tar.gz` glob reaches the script as a literal path (or as no
    argument) and the check passes without reading any sdist."""
    module = _check_sdist()
    assert module.main([str(tmp_path / "dist" / "*.tar.gz")]) != 0
    assert module.main([]) != 0


def test_ci_build_job_runs_the_sdist_check_on_the_built_tarball() -> None:
    """Bug: the check exists but the CI build job never runs it, or runs it before the build."""
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    build = ci.split("\n  build:\n", 1)[1]
    build_step = build.index("hynek/build-and-inspect-python-package@")
    check_step = build.index("scripts/check_sdist.py")
    assert check_step > build_step
    assert re.search(r"scripts/check_sdist\.py \S*\*\.tar\.gz", build), "not run on the tarball"
