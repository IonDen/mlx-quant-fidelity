"""The stock method reproduces the committed 0.5.x samples: Markdown byte-identical, JSON gains
exactly the additive schema keys (see NEW_KEYS), each at a backward-compatible default. The
committed comparison samples re-render to their committed Markdown byte for byte."""

import json
import re
from pathlib import Path

import pytest

from mlx_quant_fidelity.badge import render_badge_markdown
from mlx_quant_fidelity.report import (
    comparison_report_from_dict,
    fidelity_report_from_dict,
    render_comparison_markdown,
    render_json,
    render_markdown,
    render_weight_markdown,
    weight_report_from_dict,
)

SAMPLES = Path(__file__).resolve().parents[1] / "_artifacts" / "samples"
KV_JSON = sorted(p for p in SAMPLES.glob("*.json") if p.name.startswith(("llama-", "qwen")))
NEW_KEYS = {
    "kv_method",
    "kv_method_params",
    "kv_method_provenance",
    "measured_kv_bytes_per_token",
    "drift_footing",
    "control_kl",
    "control_flip_rate",
    "working_set_bytes_per_token",
    # 0.9.0 per-layer partial coverage — default to full-coverage on these pre-0.9.0 samples.
    "kv_partial",
    "kv_layers_total",
    "kv_layers_quantized",
    "kv_layers_skipped",
}
# The nested corpus dict gains these additive keys, at their pre-existing-report default.
CORPUS_NEW_KEYS = {"dataset_revision"}


def _assert_unchanged_but_for_corpus_keys(legacy, now):
    """Every legacy value re-renders identically; the corpus dict only gains CORPUS_NEW_KEYS."""
    for key in legacy:
        if key == "corpus":
            assert set(now[key]) - set(legacy[key]) == CORPUS_NEW_KEYS
            assert all(now[key][k] is None for k in CORPUS_NEW_KEYS)
            assert {k: v for k, v in now[key].items() if k in legacy[key]} == legacy[key]
        else:
            assert now[key] == legacy[key], key


def test_the_glob_finds_the_committed_kv_samples():
    """Reds if the KV samples move or the glob stops matching, which would leave the
    parametrized re-render tests below with nothing to check."""
    assert len(KV_JSON) >= 6


@pytest.mark.parametrize("path", KV_JSON, ids=[p.stem for p in KV_JSON])
def test_markdown_rerender_matches_committed(path):
    """Reds if a renderer change alters a committed KV sample's Markdown (every committed .md is
    the render plus one trailing newline, verified against 0.5.1)."""
    report = fidelity_report_from_dict(json.loads(path.read_text()))
    assert render_markdown(report) + "\n" == path.with_suffix(".md").read_text()


@pytest.mark.parametrize("path", KV_JSON, ids=[p.stem for p in KV_JSON])
def test_json_rerender_adds_exactly_the_method_and_footing_keys(path):
    """Reds if a schema change adds an unlisted key, drops a legacy one, or gives a new key a
    default that changes what a pre-0.6.0 sample means."""
    legacy = json.loads(path.read_text())
    now = json.loads(render_json(fidelity_report_from_dict(legacy)))
    assert set(now) - set(legacy) == NEW_KEYS
    assert now["kv_method"] == "stock"
    assert now["drift_footing"] == "bundled"
    assert now["control_kl"] is None
    # 0.9.0: these full-quantizable samples are never partial, so the new keys take their
    # full-coverage defaults and the committed headline is unchanged.
    assert now["kv_partial"] is False
    assert now["kv_layers_total"] is None
    assert now["kv_layers_quantized"] is None
    assert now["kv_layers_skipped"] is None
    _assert_unchanged_but_for_corpus_keys(legacy, now)


def test_badge_sample_matches_committed():
    """Reds if the badge renderer drifts from the committed kv-badge.md, which was rendered from
    llama-3.2-1b-4bit-kv4.json (4-bit, window 512, stress, `bad`)."""
    src = json.loads((SAMPLES / "llama-3.2-1b-4bit-kv4.json").read_text())
    assert (
        render_badge_markdown(fidelity_report_from_dict(src)).strip()
        == (SAMPLES / "kv-badge.md").read_text().strip()
    )


REPO = SAMPLES.parents[1]
# The README is also the PyPI page, where a relative `docs/...` link does not resolve.
DOCS_URL = "https://github.com/IonDen/mlx-quant-fidelity/blob/main/docs/"


def _heading_slugs(markdown):
    """The anchors GitHub gives the page's headings (outside code fences): lowercased,
    punctuation other than `-` and `_` dropped, spaces turned into `-`. Not modelled, both
    failing closed (a valid anchor reads as missing; none occurs today): the `-1` suffix GitHub
    gives a repeated heading, and a heading holding a link, whose URL characters are kept."""
    slugs, fenced = set(), False
    for line in markdown.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced and (heading := re.match(r"#{1,6} +(.+?)\s*$", line)):
            slugs.add(re.sub(r"[^\w\- ]", "", heading.group(1).lower()).replace(" ", "-"))
    return slugs


@pytest.mark.parametrize(
    ("sample", "header", "page"),
    [
        ("compare/kv-llama-3.2-1b-methods.md", "| target |", "third-party-kv-cache.md"),
        ("compare/weight-qwen3-0.6b-ladder.md", "| target |", "weight-ladders.md"),
        ("compare/weight-qwen3-4b-2507-ladder.md", "| target |", "weight-ladders.md"),
        ("llama-3.2-1b-4bit-kv4-cl4096.md", "| positions |", "measurement-principles.md"),
    ],
    ids=[
        "kv-llama-3.2-1b-methods",
        "weight-qwen3-0.6b-ladder",
        "weight-qwen3-4b-2507-ladder",
        "llama-3.2-1b-4bit-kv4-cl4096",
    ],
)
def test_published_tables_match_committed_samples(sample, header, page):
    """The sample's table that starts with `header` (the comparison table; the depth table of
    the 4096-token report) is published verbatim on its docs page, and the README links that
    page. One bug per assertion:
    - the sample loses that table (fewer than three `|` rows), so the row loop asserts nothing;
    - the docs page is missing, so the published table is gone;
    - a published row drifts from the committed sample (a cell edited by hand, a row dropped,
      e.g. one of the eight depth rows);
    - the README stops linking the page, so a reader of the README never reaches the table;
    - a README link to the page is relative (`](docs/<page>`), which breaks on the PyPI page;
    - a link's `#anchor` names no heading on the page (a renamed or misspelt section)."""
    tables = [
        run for run in _table_runs((SAMPLES / sample).read_text()) if run[0].startswith(header)
    ]
    rows = tables[0] if len(tables) == 1 else []
    assert len(rows) >= 3  # header, separator, at least one target row
    page_path = REPO / "docs" / page
    assert page_path.is_file(), f"docs/{page} does not exist"
    published = page_path.read_text()
    for row in rows:
        assert row in published, row
    readme = (REPO / "README.md").read_text()
    targets = re.findall(rf"\]\(([^)\s]*docs/{re.escape(page)}[^)\s]*)\)", readme)
    assert targets, f"README.md has no Markdown link to docs/{page}"
    absolute = re.compile(rf"{re.escape(DOCS_URL + page)}(?:#([\w-]+))?")
    for target in targets:
        match = absolute.fullmatch(target)
        assert match, f"README link {target} is not the absolute form {DOCS_URL}{page}"
        anchor = match.group(1)
        assert anchor is None or anchor in _heading_slugs(published), f"no heading for {target}"


README_FIGURE = re.compile(r"\b\d\.\d{4}\b")


def test_every_readme_figure_occurs_in_a_committed_sample():
    """Every four-decimal figure the README states (the samples print four decimals) occurs in at
    least one committed rendered sample. Bug: a figure in README prose drifts from its record
    (e.g. 0.0825 -> 0.0625 for `turboquant:4`) and nothing goes red. Pooled over all samples, so a
    drift onto a figure some other sample prints (0.0040 -> 0.0004) is not caught."""
    stated = set(README_FIGURE.findall((REPO / "README.md").read_text()))
    assert len(stated) >= 10  # the scan reaches the README's prose figures
    recorded = {
        figure
        for path in SAMPLES.rglob("*.md")
        for figure in README_FIGURE.findall(path.read_text())
    }
    assert sorted(stated - recorded) == []


def _readme_units(markdown):
    """The README cut into the units a figure is bound in: each fenced code block whole, and
    every other non-blank line on its own (a README paragraph is one line; a table row is one)."""
    units, fence = [], None
    for line in markdown.splitlines():
        if fence is not None:
            fence.append(line)
            if line.startswith("```"):
                units.append("\n".join(fence))
                fence = None
        elif line.startswith("```"):
            fence = [line]
        elif line.strip():
            units.append(line)
    if fence is not None:
        units.append("\n".join(fence))
    return units


# README unit marker -> the committed sample whose figures that unit states. A link marker is
# the full link target, so a unit binds by the docs section it cites.
FIGURE_BINDINGS = {
    "# KV-fidelity: `mlx-community/Llama-3.2-3B-Instruct-4bit` @ 8-bit": "llama-3.2-3b-4bit-kv8.md",
    "| Llama-3.2-1B | 8 |": "llama-3.2-1b-4bit-kv8.md",
    "| Llama-3.2-3B | 8 |": "llama-3.2-3b-4bit-kv8.md",
    "| Llama-3.2-3B | 8-bit | bf16 |": "weights/llama-3.2-3b-8bit-vs-bf16.md",
    f"({DOCS_URL}weight-ladders.md#one-model-five-quantizations)": (
        "compare/weight-qwen3-0.6b-ladder.md"
    ),
    f"({DOCS_URL}weight-ladders.md#the-same-ladder-at-4b)": "compare/weight-qwen3-4b-2507-ladder.md",
    f"({DOCS_URL}third-party-kv-cache.md#measuring-a-third-party-kv-cache-turboquant-mlx)": (
        "compare/kv-llama-3.2-1b-methods.md"
    ),
}


@pytest.mark.parametrize(
    ("marker", "sample"), list(FIGURE_BINDINGS.items()), ids=list(FIGURE_BINDINGS)
)
def test_readme_figures_occur_in_their_own_sample(marker, sample):
    """The four-decimal figures of a bound README unit occur in the sample that unit cites, not
    just in some sample. One bug per assertion:
    - the unit loses its marker (a link removed or retargeted, e.g. the 4B ladder link dropped
      while the 0.6B link to the same page stays) or the marker turns up twice;
    - the unit states no four-decimal figure any more, so the binding checks nothing;
    - a figure drifts onto another sample's value (0.0040 -> 0.0004 in the 0.6B ladder
      paragraph; 0.0004 is printed by three other samples, so the pooled check stays green)."""
    units = [unit for unit in _readme_units((REPO / "README.md").read_text()) if marker in unit]
    assert len(units) == 1, f"{marker!r} is in {len(units)} README units, expected 1"
    stated = set(README_FIGURE.findall(units[0]))
    assert stated, f"the README unit bound to {sample} states no four-decimal figure"
    recorded = set(README_FIGURE.findall((SAMPLES / sample).read_text()))
    assert sorted(stated - recorded) == [], f"not in {sample}"


def test_readme_report_excerpt_quotes_its_sample_rows():
    """A bound README unit that is a fenced report excerpt (the Try-it output) quotes its
    sample's `|` rows verbatim, so each value sits in its own row. Bugs:
    - two values of the excerpt swapped (KL mean 0.0002 and KL median 0.0001), or a value moved
      onto another row's figure (KL mean 0.0002 -> 0.0015); both stay in the sample, so the
      figure check above stays green;
    - the excerpt's table stops being `|` rows (indented or re-shaped), so nothing is compared."""
    units = _readme_units((REPO / "README.md").read_text())
    excerpts = [
        (unit, sample)
        for marker, sample in FIGURE_BINDINGS.items()
        for unit in units
        if marker in unit and unit.startswith("```")
    ]
    assert len(excerpts) == 1, f"{len(excerpts)} fenced README units are bound, expected 1"
    unit, sample = excerpts[0]
    rows = [line for line in unit.splitlines() if line.startswith("|")]
    assert len(rows) >= 3, "the bound excerpt carries no `|` table"
    sample_lines = set((SAMPLES / sample).read_text().splitlines())
    assert [row for row in rows if row not in sample_lines] == [], f"not lines of {sample}"


def test_every_readme_figure_unit_is_bound():
    """Every README unit that states a four-decimal figure is listed in FIGURE_BINDINGS,
    whether or not it links a source. Bugs: a new figure paragraph ships unbound, or a row with
    no link is added to a figure table (`| Llama-3.2-1B | 4 | 0.0040 | ...`), so its figures get
    only the pooled any-sample check."""
    unbound = [
        unit
        for unit in _readme_units((REPO / "README.md").read_text())
        if README_FIGURE.search(unit) and not any(marker in unit for marker in FIGURE_BINDINGS)
    ]
    assert unbound == []


README_DOCS_LINK = re.compile(r"\]\(([^)\s]*docs/[^)\s#]*\.md(?:#[^)\s]*)?)\)")
ABSOLUTE_DOCS_LINK = re.compile(rf"{re.escape(DOCS_URL)}([\w./-]+\.md)(?:#([\w-]+))?")
# Any mention of a docs page, wherever it sits (a titled or reference-style link, an <a href>, a
# bare path); a link's visible text `[...](` is stripped first, so it does not count twice.
DOCS_PAGE_MENTION = re.compile(r"docs/[\w./-]*\.md")
LINK_TEXT = re.compile(r"\[[^\]]*\]\(")


def test_every_readme_docs_link_resolves_to_a_page_and_heading():
    """Every README link to a docs/*.md page is the absolute GitHub form, names a page that
    exists, and its #anchor names a heading on that page (fenced headings do not count). One bug
    per assertion:
    - a link is relative (`](docs/<page>`), which breaks on the PyPI page;
    - a link names a page that does not exist (a renamed or misspelt page);
    - an anchor names no heading (e.g. `cli-reference.md#exit-code` for `#exit-codes`);
    - the scan stops reaching the six linked pages (a narrowed regex checks nothing);
    - a docs page is named in a form the link scan does not match, so it is never checked: a
      link with a title (`](<url> "t")`), a reference-style definition (`[x]: <url>`), an
      `<a href>`, or a bare unlinked path."""
    readme = (REPO / "README.md").read_text()
    targets = README_DOCS_LINK.findall(readme)
    mentions = DOCS_PAGE_MENTION.findall(LINK_TEXT.sub("](", readme))
    assert len(mentions) == len(targets), (
        f"{len(mentions)} docs page mentions, {len(targets)} links"
    )
    broken, pages = [], set()
    for target in targets:
        match = ABSOLUTE_DOCS_LINK.fullmatch(target)
        if match is None:
            broken.append(f"{target}: not the absolute form {DOCS_URL}<page>")
            continue
        page, anchor = match.groups()
        pages.add(page)
        page_path = REPO / "docs" / page
        if not page_path.is_file():
            broken.append(f"{target}: docs/{page} does not exist")
        elif anchor is not None and anchor not in _heading_slugs(page_path.read_text()):
            broken.append(f"{target}: no heading #{anchor} on docs/{page}")
    assert broken == []
    assert pages >= {
        "cli-reference.md",
        "measurement-principles.md",
        "ranking-principles.md",
        "third-party-kv-cache.md",
        "threshold-policy.md",
        "weight-ladders.md",
    }


def _table_runs(markdown):
    """Each run of consecutive `|` lines (a Markdown table), fenced or not."""
    runs, run = [], []
    for line in [*markdown.splitlines(), ""]:
        if line.startswith("|"):
            run.append(line)
        elif run:
            runs.append(run)
            run = []
    return runs


@pytest.mark.parametrize(
    ("sample", "page"),
    [
        ("compare/kv-llama-3.2-1b-methods.md", "third-party-kv-cache.md"),
        ("compare/weight-qwen3-0.6b-ladder.md", "weight-ladders.md"),
        ("compare/weight-qwen3-4b-2507-ladder.md", "weight-ladders.md"),
        ("llama-3.2-1b-4bit-kv4-cl4096.md", "measurement-principles.md"),
    ],
    ids=[
        "kv-llama-3.2-1b-methods",
        "weight-qwen3-0.6b-ladder",
        "weight-qwen3-4b-2507-ladder",
        "llama-3.2-1b-4bit-kv4-cl4096",
    ],
)
def test_published_tables_carry_no_row_their_sample_lacks(sample, page):
    """The docs table that publishes a committed sample has no row the sample lacks. Bugs:
    - a fabricated or hand-edited row in the published table (e.g. an extra target on the 0.6B
      ladder, or a ninth depth bucket), which the row-presence check above cannot see;
    - the published table is gone or split in two, so there is no single table to check."""
    sample_runs = _table_runs((SAMPLES / sample).read_text())
    sample_rows = {row for run in sample_runs for row in run}
    data_rows = {row for run in sample_runs for row in run[2:]}
    published = [
        run
        for run in _table_runs((REPO / "docs" / page).read_text())
        if data_rows.intersection(run)
    ]
    assert len(published) == 1, f"{len(published)} tables on docs/{page} publish {sample}"
    assert [row for row in published[0] if row not in sample_rows] == []


def _cells(row):
    return [cell.strip() for cell in row.split("|")[1:-1]]


def _v2_lite_tables():
    """The V2-Lite table of docs/measurement-principles.md and the committed sample's table,
    both as lists of rows projected onto the page's columns, read by column name (the page's
    `method` is the sample's `target`; the page leaves out `resident +/token` and `frontier`)."""
    doc = (REPO / "docs" / "measurement-principles.md").read_text()
    sample = (SAMPLES / "compare" / "kv-deepseek-v2-lite-methods.md").read_text()
    tables = [run for run in _table_runs(doc) if run[0].startswith("| method | cost | KL mean |")]
    assert len(tables) == 1
    columns = ["target" if name == "method" else name for name in _cells(tables[0][0])]
    # every figure and the verdict are compared, not just the method and cost
    assert {"cost", "KL mean", "KL p99", "flip", "bundled KL", "verdict"} <= set(columns)
    (sample_table,) = (run for run in _table_runs(sample) if run[0].startswith("| target |"))
    sample_columns = _cells(sample_table[0])
    assert set(columns) <= set(sample_columns), "a page column the sample does not have"
    measured = [
        [dict(zip(sample_columns, _cells(row), strict=True))[name] for name in columns]
        for row in sample_table[2:]
    ]
    published = [_cells(row) for row in tables[0][2:]]
    return published, measured


def test_measurement_principles_v2_lite_table_has_no_extra_rows():
    """The V2-Lite table in docs/measurement-principles.md (a column subset of the sample) has
    no row the committed sample lacks, cell for cell. Bugs: a fabricated row (e.g. an
    `affine:8:2` target the run never measured); a figure or verdict edited by hand on that
    table (affine:8:4 KL mean 0.0199 -> 0.0919, 4:64 KL mean 0.2760 -> 9.9999)."""
    published, measured = _v2_lite_tables()
    assert len(published) >= 3
    assert [row for row in published if row not in measured] == []


WEIGHT_JSON = sorted((SAMPLES / "weights").glob("*.json"))
WEIGHT_NEW_KEYS = {
    "quant_geometry",
    "quant_n_full_precision",
    "quant_bits_per_weight",
    "quant_precision",
}


def test_the_glob_finds_the_committed_weight_samples():
    """Reds if the weight samples move or the glob stops matching (an empty parametrization)."""
    assert len(WEIGHT_JSON) >= 5


@pytest.mark.parametrize("path", WEIGHT_JSON, ids=[p.stem for p in WEIGHT_JSON])
def test_weight_markdown_rerender_matches_committed(path):
    """The five 0.5.0-era weight samples keep their captured headline byte-for-byte."""
    report = weight_report_from_dict(json.loads(path.read_text()))
    assert render_weight_markdown(report) + "\n" == path.with_suffix(".md").read_text()


@pytest.mark.parametrize("path", WEIGHT_JSON, ids=[p.stem for p in WEIGHT_JSON])
def test_weight_json_rerender_adds_exactly_the_geometry_keys(path):
    """Reds if a pre-0.8.0 weight sample gains an unlisted key or a non-null geometry field on
    re-render (a legacy report must stay legacy)."""
    legacy = json.loads(path.read_text())
    now = json.loads(render_json(weight_report_from_dict(legacy)))
    assert set(now) - set(legacy) == WEIGHT_NEW_KEYS
    assert all(now[k] is None for k in WEIGHT_NEW_KEYS)
    _assert_unchanged_but_for_corpus_keys(legacy, now)


COMPARE_JSON = sorted((SAMPLES / "compare").glob("*.json"))


def test_the_glob_finds_the_committed_comparison_samples():
    """Reds if the comparison samples move or the glob stops matching (an empty
    parametrization would let the re-render guard below pass on nothing)."""
    assert len(COMPARE_JSON) >= 4


@pytest.mark.parametrize("path", COMPARE_JSON, ids=[p.stem for p in COMPARE_JSON])
def test_comparison_markdown_rerender_matches_committed(path):
    """Reds if a renderer change (a separator row, a column, a footer note) ships without the
    committed comparison .md being regenerated: the committed JSON, rehydrated and rendered,
    must equal the committed Markdown plus one trailing newline, byte for byte.

    Only the Markdown is compared. The JSON is not expected to re-render byte-identically:
    older samples gain a `null` `corpus.dataset_revision` on re-render, which is expected."""
    report = comparison_report_from_dict(json.loads(path.read_text()))
    assert render_comparison_markdown(report) + "\n" == path.with_suffix(".md").read_text()


SAMPLE_FILES = sorted(p for p in SAMPLES.rglob("*") if p.is_file())
OLD_METHOD_SENTENCE = "Quantization method is not recorded in the repo config"


def test_no_committed_sample_carries_the_old_method_not_recorded_sentence():
    """Reds if a committed sample still carries the old method-not-recorded sentence. The weight
    rehydrator swaps that wording for the current one on read, so the re-render guards above
    would pass on a JSON that still holds it; this reads the files as text instead."""
    assert len(SAMPLE_FILES) >= 30  # the scan must actually reach the samples
    carriers = [
        str(p.relative_to(SAMPLES))
        for p in SAMPLE_FILES
        if OLD_METHOD_SENTENCE in p.read_text(encoding="utf-8")
    ]
    assert carriers == []


def _kv_rows(stem):
    """The measured rows of a committed comparison sample: (method, cost_bytes, measured bytes)."""
    from mlx_quant_fidelity.probes.kv_methods import parse_method_spec

    data = json.loads((SAMPLES / "compare" / f"{stem}.json").read_text())
    return [
        (
            parse_method_spec(row["label"]),
            row["point"]["cost_bytes"],
            row["report"]["measured_kv_bytes_per_token"],
        )
        for row in data["results"]
        if row["point"] is not None
    ]


def test_cost_formula_equals_committed_stored_bytes_on_v2_lite():
    """Reds unless each method's formula reproduces the bytes the real run stored. Checks offline
    that the analytic cost of each committed row equals its measured_kv_bytes_per_token (the
    stored bytes), not its cost_bytes (the formula's own output).
    Bug: K and V are costed at one shared width, hidden // heads = 128 (the old rule gave
    117504 / 62208 / 89856)."""
    rows = _kv_rows("kv-deepseek-v2-lite-methods")
    # DeepSeek-V2-Lite: 27 layers, 16 KV heads, K = 128 + 64 = 192, V = 128 (config.json a33a8ad)
    for method, _cost, measured in rows:
        cost = method.bytes_per_token(n_layers=27, n_kv_heads=16, head_dim=192, v_dim=128)
        assert cost == measured, method.label
    assert len(rows) == 3


@pytest.mark.parametrize(
    ("sample", "geo"),
    [
        ("kv-llama-3.2-1b-methods", {"n_layers": 16, "n_kv_heads": 8, "head_dim": 64}),
        ("kv-qwen2.5-0.5b", {"n_layers": 24, "n_kv_heads": 2, "head_dim": 64}),
    ],
)
def test_symmetric_samples_keep_their_cost(sample, geo):
    """The K == V proof. Reds if the split changes any symmetric number, for every shipped method
    (bug: a formula counts V twice or at another width, e.g. K + 2 * V in stock)."""
    rows = _kv_rows(sample)
    for method, cost_bytes, measured in rows:
        assert method.bytes_per_token(**geo) == cost_bytes == measured, method.label
    assert len(rows) >= 3


def test_v2_lite_sample_cost_equals_stored_bytes():
    """Reds on a stale or half-patched V2-Lite sample: a cost_bytes still counting K and V at one
    shared width, hidden // heads = 128 (the old sample had 117504 / 62208 / 89856), which
    undercounts the 192-wide keys, or the analytic-mismatch note surviving
    in the JSON warnings or as a Markdown note. The formula test above reads only the measured
    bytes, so it stays green when the committed cost column is stale."""
    stem = "kv-deepseek-v2-lite-methods"
    rows = _kv_rows(stem)
    for method, cost_bytes, measured in rows:
        assert cost_bytes == measured, method.label
    assert len(rows) == 3
    data = json.loads((SAMPLES / "compare" / f"{stem}.json").read_text())
    warnings = [w for row in data["results"] for w in (row.get("report") or {}).get("warnings", [])]
    stale = [w for w in warnings if "differs from the analytic" in w or "not covered" in w]
    assert stale == []
    md_lines = (SAMPLES / "compare" / f"{stem}.md").read_text().splitlines()
    assert [line for line in md_lines if line.startswith("> Note: measured KV bytes")] == []


def test_measurement_principles_table_matches_v2_lite_sample():
    """Reds if the V2-Lite table in docs/measurement-principles.md drifts from the committed
    sample: a measured row goes missing from it, or one of its cells differs from the sample's
    (the old 62.2 KB cost for 4:64, a KL figure, the verdict)."""
    published, measured = _v2_lite_tables()
    assert len(measured) >= 3
    assert [row for row in measured if row not in published] == []
