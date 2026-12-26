<p align="center">
  <img
    src="https://raw.githubusercontent.com/DOKOS-TAYOS/Tensor-Network-Editor/main/docs/images/Tensor_Network_Editor_logo.png"
    alt="Tensor Network Editor logo"
    width="880"
  />
</p>

# Tensor Network Editor

[![CI](https://img.shields.io/github/actions/workflow/status/DOKOS-TAYOS/Tensor-Network-Editor/ci.yml?branch=main&label=CI)](https://github.com/DOKOS-TAYOS/Tensor-Network-Editor/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://github.com/DOKOS-TAYOS/Tensor-Network-Editor)
[![Windows%20%7C%20Linux](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-0A7BBB)](https://github.com/DOKOS-TAYOS/Tensor-Network-Editor/actions/workflows/ci.yml)
[![MIT License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Stability](https://img.shields.io/badge/stability-production--ready-brightgreen)](https://pypi.org/project/tensor-network-editor/)

`tensor-network-editor` is a local Python package for describing complex tensor
networks once, saving them as versioned JSON, and generating readable Python
code for several backends.

The main goal is simple multi-framework code generation for tensor networks
that would otherwise be tedious to write by hand. The local editor is the
modeling surface that makes those networks easier to build and revise, while
static figure export is a secondary convenience when you need documentation or
paper-ready assets.

It is useful when you want a simple workflow for complex tensor-network code
without losing the things that make scientific Python workflows practical:
plain data objects, files you can version, offline use, and generated code you
can inspect.

## Screenshots

<p align="center">
  <img
    src="https://raw.githubusercontent.com/DOKOS-TAYOS/Tensor-Network-Editor/main/docs/images/editor-overview.png"
    alt="Tensor Network Editor overview with canvas, selection tools, and generated code preview"
    width="900"
  />
</p>

<p align="center">
  <img
    src="https://raw.githubusercontent.com/DOKOS-TAYOS/Tensor-Network-Editor/main/docs/images/hyperedges-metadata.png"
    alt="Hyperedge editing and metadata filter screenshot"
    width="900"
  />
</p>

<p align="center">
  <img
    src="https://raw.githubusercontent.com/DOKOS-TAYOS/Tensor-Network-Editor/main/docs/images/benchmark-periodic.png"
    alt="Modes menu and periodic editor screenshot"
    width="900"
  />
</p>

<p align="center">
  <img
    src="https://raw.githubusercontent.com/DOKOS-TAYOS/Tensor-Network-Editor/main/docs/images/templates-subnetworks.png"
    alt="Templates and reusable subnetwork library screenshot"
    width="900"
  />
</p>

<p align="center">
  <img
    src="https://raw.githubusercontent.com/DOKOS-TAYOS/Tensor-Network-Editor/main/docs/images/tensor-initializers.png"
    alt="Tensor initializer editing screenshot"
    width="900"
  />
</p>

<p align="center">
  <img
    src="https://raw.githubusercontent.com/DOKOS-TAYOS/Tensor-Network-Editor/main/docs/images/manual-planner.png"
    alt="Six-node manual contraction planner with the first step selected"
    width="900"
  />
</p>

<p align="center">
  <img
    src="https://raw.githubusercontent.com/DOKOS-TAYOS/Tensor-Network-Editor/main/docs/images/python-import-fallback.png"
    alt="File menu with load and export actions in the editor"
    width="900"
  />
</p>

<p align="center">
  <img
    src="https://raw.githubusercontent.com/DOKOS-TAYOS/Tensor-Network-Editor/main/docs/images/cli-validation-workflow.png"
    alt="Editor shortcuts dialog screenshot"
    width="900"
  />
</p>

## Why This Project

- Generate code for `tensornetwork`, `quimb`, `tensorkrowch`, `einsum_numpy`,
  and `einsum_torch`.
- Save and reload backend-independent JSON designs.
- Use a local browser or `pywebview` desktop session to build complex networks
  more simply than hand-writing backend code from scratch.
- Recover the previous local editor session from a project draft if the window
  or tab is closed before you save.
- Render designs to static SVG, TikZ/LaTeX, Graphviz/DOT, or Mermaid from Python, the
  CLI, or the editor File menu without needing LaTeX or Graphviz installed
  when you need figures or paper assets.
- Import supported Python network layouts from generated exports plus simple
  `quimb`, `tensornetwork`, and `einsum` / `opt_einsum` source files, or run
  explicit live imports for `quimb` and `tensornetwork` objects in a
  subprocess.
- Edit tensor initializers in the sidebar with zeros, ones, fill values,
  identity/delta, copy tensors, seeded random values, dtype choices, and
  explicit real or complex literals, or point a tensor at external `.npy` /
  `.npz` data that generated code loads with shape checks.
- Create first-class hyperedges in normal mode, reposition their virtual hubs
  in the editor, and let exports lower them automatically into copy tensors
  plus binary edges for backend code, analysis, and benchmarks.
- Use built-in templates for MPS, MPO, PEPS, MERA, TTN, PEPO, and TEBD
  gate-layer layouts, including configurable MPO boundary/coupling fields and
  TTN depth/leg options.
- Build normal-mode designs from Python with a small fluent builder API when
  direct scripting is faster than manual canvas editing.
- Save reusable subnetworks into project or shared catalogs and reinsert them
  later with fresh ids, tags, and quick previews.
- Annotate tensors and indices with tags, guided metadata, and free-form JSON,
  then use metadata filters to inspect larger designs.
- Edit dimensions for one index or a multi-index selection from the sidebar or
  compact context menus.
- Work with linear, grid, and tree periodic modes, including clickable virtual
  boundary operands for partial manual contractions, and export them with any
  bundled backend.
- Choose the editor color theme at startup with `dark`, `light`, `contrast`,
  `colorblind`, or `shiny`.
- Reflow the current selection or the whole graph with `Auto layout` when
  imported or irregular networks need a cleaner arrangement.
- Inspect manual contraction paths and automatic planner suggestions.
- Benchmark manual and automatic contraction variants from the editor or the
  CLI, with reproducible CSV/TXT/LaTeX-style tables.
- Use shortcut-driven editing for common actions such as adding tensors,
  adding indices, opening Reflow, moving between periodic cells, saving
  subnetworks, and confirming the session.
- Get structural analysis with FLOP and MAC cost summaries.
- Use the package from the CLI or directly from Python.

The editor server runs locally on your own machine. By default it opens in your
browser, and you can also ask for a native `pywebview` window with the optional
`desktop` extra. No Node runtime or cloud service is needed for normal use. The
browser-served editor remains the core interface and compatibility target.

## Minimal Installation

The PyPI package name is `tensor-network-editor`. The Python import package is
`tensor_network_editor`. Use Python 3.11 or newer. No Node.js or cloud service
is required for normal use. Python 3.14 is the maintained-runtime CI target;
3.11 and 3.12 remain compatibility targets. Backend extras use compatible
version ranges rather than Microsoft Store-specific pins.

**Commands:** [Install](#minimal-installation) · [First editor session](#basic-use) · [Save JSON and code from Python](#save-json-and-code-from-python) · [Documentation](#documentation).

From a new project directory, create a virtual environment and install the
published package. Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install tensor-network-editor
.\.venv\Scripts\tensor-network-editor.exe --help
```

Linux/Bash:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install tensor-network-editor
.venv/bin/tensor-network-editor --help
```

The last command lists the supported CLI commands. Stop if installation fails.
For backend extras, automatic planner support and development setup, see
[installation](docs/installation.md).

### Install from source (alternative)

Windows PowerShell:

```powershell
git clone https://github.com/DOKOS-TAYOS/Tensor-Network-Editor.git
cd Tensor-Network-Editor
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\tensor-network-editor.exe --help
```

Linux/Bash:

```bash
git clone https://github.com/DOKOS-TAYOS/Tensor-Network-Editor.git
cd Tensor-Network-Editor
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/tensor-network-editor --help
```

Use the source checkout for the repository's example files and developer
checks; see [development setup](docs/installation.md#development-setup).

## Basic Use

### First editor session

From the directory containing the prepared environment, launch the editor:

```powershell
.\.venv\Scripts\tensor-network-editor.exe edit
```

```bash
.venv/bin/tensor-network-editor edit
```

The command starts a local server, opens the browser and waits for `Done` or
`Cancel`. Keep the terminal open. For a first design:

1. Keep the default backend, add two tensors with N or the toolbar.
2. Select each tensor and add an index of dimension 3 using I or the sidebar.
3. Connect the matching indices; add one free index to each tensor if desired.
4. Save the JSON design using the File menu in a new destination, and review
   the generated Python code in the editor. Press Done to confirm or Cancel
   to end the session without confirming the result.
5. Reopen the saved JSON with the load command below. Choose a backend and
   save the generated code to a separate new file.

See the [first-use guide](docs/getting-started.md) and
[user guide](docs/user-guide.md). The output is a reusable design and
backend-specific Python code, not an automatically executed contraction.
Install the matching backend before running generated code.

For the remaining CLI examples in this README, activate the environment if
you use the bare command name (or replace it with its explicit executable):

```powershell
.\.venv\Scripts\Activate.ps1
```

```bash
source .venv/bin/activate
```

If PowerShell activation is restricted, use the explicit executable paths
above rather than changing execution policy.

Open the same local editor in a native `pywebview` window:

```bash
python -m pip install "tensor-network-editor[desktop]"
tensor-network-editor edit --ui pywebview
```

Start only the local server and open the printed URL yourself:

```bash
tensor-network-editor edit --ui server
```

Pick a color theme when you launch the editor:

```bash
tensor-network-editor edit --theme light
```

Open an existing design and save generated code when the session is confirmed:

```bash
tensor-network-editor edit --load my_network.json --engine quimb --save-code generated_network.py
```

Generate a reproducible benchmark table from one saved design:

```bash
tensor-network-editor benchmark my_network.json
tensor-network-editor benchmark my_network.json --dtype float32 --format csv --output benchmark.csv
```

Run a friendly local diagnostic that combines validation, lint, analysis,
benchmark, optional-backend checks, and practical suggestions:

```bash
tensor-network-editor doctor my_network.json
tensor-network-editor doctor my_network.json --format json
```

Render one saved design as SVG, PDF, TikZ/LaTeX, Graphviz/DOT, Mermaid, or PNG:

```bash
tensor-network-editor render my_network.json --format svg --output figure.svg
tensor-network-editor render my_network.json --format pdf --output figure.pdf
tensor-network-editor render my_network.json --format tikz --output figure.tex
tensor-network-editor render my_network.json --format dot --output graph.dot
tensor-network-editor render my_network.json --format mermaid --output graph.mmd
tensor-network-editor render my_network.json --format png --output figure.png
```

The editor File menu also offers direct academic `.svg`, `.png`, `.pdf`, `.tex`,
and `.dot` exports for the current canvas.

Use the editor from Python:

```python
from tensor_network_editor import open_editor
from tensor_network_editor.editor import EditorLaunchOptions


def main() -> None:
    result = open_editor(options=EditorLaunchOptions(theme="colorblind"))
    if result is None:
        print("Editor cancelled.")
        return

    print(f"Design name: {result.spec.name}")
    if result.codegen is not None:
        print(result.codegen.code)


if __name__ == "__main__":
    main()
```

### Save JSON and code from Python

Save this as `first_network.py` in the installed environment's project
directory. It uses a fresh subdirectory, creates a two-tensor design and
generates NumPy einsum code without launching the editor or executing the
generated program.

```python
from pathlib import Path
from tempfile import mkdtemp

from tensor_network_editor import (
    EngineName,
    NetworkBuilder,
    generate_code,
    load_spec,
    save_spec,
)

folder = Path(mkdtemp(prefix="tn-editor-", dir="."))
builder = NetworkBuilder("demo")
a = builder.tensor("A")
a.index("i", 2)
a.index("x", 3)
b = builder.tensor("B")
b.index("x", 3)
b.index("j", 4)
builder.connect(a["x"], b["x"], name="bond_x")
spec = builder.build()
design = folder / "network.json"
save_spec(spec, path=design)
result = generate_code(load_spec(design), engine=EngineName.EINSUM_NUMPY)
(folder / "generated_network.py").write_text(result.code, encoding="utf-8")
print(folder.resolve())
```

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe first_network.py
```

Linux/Bash:

```bash
.venv/bin/python first_network.py
```

The printed directory should contain `network.json` and `generated_network.py`.
Inspect the generated program; install the NumPy extra to execute NumPy code
if it is not already available. These examples describe the current API;
a fresh GUI session has not been independently executed for this README update.

Generate code without opening the editor:

```python
from tensor_network_editor import EngineName, generate_code, load_spec


spec = load_spec("my_network.json")
result = generate_code(spec, engine=EngineName.EINSUM_NUMPY)
print(result.code)
```

Render static figures from Python:

```python
from tensor_network_editor import (
    load_spec,
    render_spec_dot,
    render_spec_mermaid,
    render_spec_pdf,
    render_spec_png,
    render_spec_svg,
    render_spec_tikz,
)


spec = load_spec("my_network.json")
svg = render_spec_svg(spec, output_path="figure.svg")
tikz = render_spec_tikz(spec, output_path="figure.tex")
dot = render_spec_dot(spec, output_path="graph.dot")
mermaid = render_spec_mermaid(spec, output_path="graph.mmd")
png = render_spec_png(spec, output_path="figure.png")
pdf = render_spec_pdf(spec, output_path="figure.pdf")
```

Load a live `quimb` or `tensornetwork` object from Python source:

```python
from tensor_network_editor import PythonLoadOptions, load_python_spec


spec = load_python_spec(
    python_source,
    python=PythonLoadOptions(
        import_mode="live",
        object_name="network",
    ),
)
```

This live mode executes the source in a subprocess with the active Python
interpreter from your `.venv`, auto-detects one supported runtime object when
possible, and falls back to `python_object_name` when several compatible
globals exist.

Python imports also expose an explicit reconstruction contract through
`PythonLoadOptions(reconstruction_level="auto" | "simple" | "best_available")`:

- `auto` keeps the richest supported result for the selected profile
- `generated` resolves `auto` to `best_available`, which preserves supported
  manual contraction steps
- external static profiles and live imports resolve `auto` to `simple`, which
  rebuilds only the portable network structure

When `import_mode="live"` is requested for generated source but the generated
backend package is missing from the active `.venv`, the loader falls back to the
static parser and reports that fallback as a warning instead of failing the
whole load immediately.

## Documentation

- [Documentation index](docs/README.md): where to go for each topic.
- [Installation](docs/installation.md): full setup instructions.
- [Getting started](docs/getting-started.md): first useful workflow.
- [User guide](docs/user-guide.md): editor workflow, templates, reusable
  subnetworks, auto layout, planner, tips, benchmark mode, periodic modes, and
  limits.
- [Extended guide](docs/extended_guide.md): complete user manual with deeper
  workflows, CLI recipes, Python recipes, modes, exports, and practical
  guidance.
- [Python API](docs/api.md): public functions and practical examples.
- [Data models](docs/data-models.md): `NetworkSpec`, tensors, edges,
  hyperedges, groups, notes, contraction plans, and periodic-mode payloads.
- [CLI](docs/cli.md): terminal commands, subnetwork catalogs,
  benchmark/export workflows, and JSON output.
- [Troubleshooting](docs/troubleshooting.md): common problems and fixes.

## Current Limits

- Scope boundaries are intentional, not placeholders for a future rewrite:
  TenPy code generation is out of scope, symbolic tensor expressions stay
  limited to the current portable initializer/data model, and `tensorkrowch`
  support will remain within the current feasible subset.
- Hyperedges are supported only in normal mode. They are lowered to generated
  copy tensors for export, supported generated Python can reconstruct them as
  `HyperedgeSpec`, and planner/benchmark analysis handles them as internal copy
  tensors while keeping the visual model unchanged.
- Python import is intentionally conservative. It supports the package's own
  generated exports plus static AST patterns for simple `quimb`,
  `tensornetwork`, and `einsum` / `opt_einsum` sources. It also offers an
  explicit live-import mode for `quimb` and `tensornetwork` runtime objects,
  with static-parser fallback for generated sources when live imports fail
  because backend modules are unavailable. External and live imports still do
  not recover editor layout/groups/notes or rebuild manual contraction plans.
- `PythonLoadOptions(reconstruction_level="best_available")` is currently only supported
  for the package's own `generated` Python profile. External static profiles
  and live imports use the portable `simple` reconstruction contract instead.
- Browser-based live import from the editor works best for self-contained
  scripts or imports already resolvable from the active `.venv`. If a Python
  file depends on sibling modules or path-sensitive imports, prefer the Python
  API or CLI with the real file path.
- Only use live import with local Python files you trust. Live import executes
  the file in a subprocess with the active Python environment, so trusted code
  can still read or write local files.
- Tensor values in the visual editor support portable built-in initializers,
  dtype choices, JSON-friendly complex scalars, and external `.npy`, `.npz`,
  and `.pt` data references. Symbolic expressions are not supported yet.
- Linear, grid, and tree periodic code generation work with all bundled
  backends.
- Manual outer-product steps still cannot be exported safely to `tensorkrowch`,
  and that restriction is considered a stable project boundary.
- In `For bidimensional` and `For Tree`, virtual boundary operands represent
  payload/frontier interfaces for partial contractions rather than physical
  tensors you edit directly. Grid plans fold cells row-by-row from the
  upper-left corner; tree plans fold leaves into parents until the root is
  reached.

## Project Links

- Source code: [github.com/DOKOS-TAYOS/Tensor-Network-Editor](https://github.com/DOKOS-TAYOS/Tensor-Network-Editor)
- Changelog: [CHANGELOG.md](CHANGELOG.md)
- Citation: [CITATION.cff](CITATION.cff)
- Security policy: [SECURITY.md](SECURITY.md)
- Example script: [examples/basic_usage.py](examples/basic_usage.py)
- Issue tracker: [github.com/DOKOS-TAYOS/Tensor-Network-Editor/issues](https://github.com/DOKOS-TAYOS/Tensor-Network-Editor/issues)
- License: [LICENSE](LICENSE)
- Third-party notices: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)