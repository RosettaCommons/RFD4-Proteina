<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/RosettaCommons/RFD4-Proteina/main/docs/_static/wordmark-dark.webp">
    <img src="https://raw.githubusercontent.com/RosettaCommons/RFD4-Proteina/main/docs/_static/wordmark.webp" width="520" alt="RFD4-Proteina">
  </picture>
</p>

<p align="center"><em>A flow-matching foundation model for biomolecular design — Baker Lab × NVIDIA GenAIR</em></p>

<p align="center">
  <a href="https://www.biorxiv.org/content/10.64898/2026.11.12.766037v1"><img src="https://img.shields.io/badge/bioRxiv-preprint-b31b1b.svg" alt="RFD4-Proteina preprint on bioRxiv"></a>
  <a href="https://pypi.org/project/rfd4-proteina/"><img src="https://img.shields.io/pypi/v/rfd4-proteina.svg" alt="PyPI version"></a>
  <a href="https://github.com/RosettaCommons/RFD4-Proteina/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue.svg" alt="Python 3.12, 3.13, and 3.14 from source"></a>
  <a href="https://pepy.tech/projects/rfd4-proteina"><img src="https://static.pepy.tech/badge/rfd4-proteina" alt="PyPI downloads"></a>
  <a href="https://github.com/RosettaCommons/RFD4-Proteina/actions/workflows/ci.yaml?query=branch%3Amain+event%3Apush"><img src="https://github.com/RosettaCommons/RFD4-Proteina/actions/workflows/ci.yaml/badge.svg?branch=main&amp;event=push" alt="CI status on main"></a>
  <a href="https://rfd4-proteina.org/latest/"><img src="https://img.shields.io/github/actions/workflow/status/RosettaCommons/RFD4-Proteina/public-docs.yaml?branch=main&amp;label=docs" alt="Documentation build status"></a>
  <a href="https://github.com/RosettaCommons/RFD4-Proteina/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-BSD--3--Clause-blue.svg" alt="BSD 3-Clause License"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/nvidia/RFD4-Proteina"><img src="https://img.shields.io/badge/Hugging%20Face-model-ffce42?logo=huggingface" alt="Hugging Face model"></a>
  <a href="https://huggingface.co/datasets/nvidia/RFD4-Proteina"><img src="https://img.shields.io/badge/Hugging%20Face-dataset-ffce42?logo=huggingface" alt="Hugging Face dataset"></a>
  <a href="https://huggingface.co/nvidia/RFD4-Proteina-Diffusers"><img src="https://img.shields.io/badge/Diffusers-pipeline-orange?logo=huggingface" alt="Diffusers pipeline"></a>
  <a href="https://huggingface.co/spaces/nvidia/rfd4-proteina-zerogpu"><img src="https://img.shields.io/badge/Space-ZeroGPU-blue?logo=huggingface" alt="Run on Hugging Face ZeroGPU"></a>
  <a href="https://web.rfd4-proteina.org/"><img src="https://img.shields.io/badge/WebGPU-run%20locally-007f79?logo=webgpu&amp;logoColor=white" alt="Run locally in your browser with WebGPU"></a>
</p>

<p align="center">
  <a href="https://rfd4-proteina.org/">Project page</a> ·
  <a href="https://rfd4-proteina.org/leaderboard.html">Benchmarks</a> ·
  <a href="#try-it-now">Try it now</a> ·
  <a href="#install">Install</a> ·
  <a href="#run-the-model">Quick start</a> ·
  <a href="#more-workflows">Workflows</a> ·
  <a href="#tutorials">Tutorials</a> ·
  <a href="https://rfd4-proteina.org/latest/">Documentation</a> ·
  <a href="#citation">Citation</a>
</p>

RFD4-Proteina designs proteins and their complexes with DNA, RNA, glycans, and small molecules.
It can generate sequence and structure together, refine a structure, or redesign a sequence
on a fixed backbone.

<picture>
  <source media="(max-width: 600px)" srcset="https://raw.githubusercontent.com/RosettaCommons/RFD4-Proteina/main/assets/readme/design-gallery-mobile.webp">
  <img src="https://raw.githubusercontent.com/RosettaCommons/RFD4-Proteina/main/assets/readme/design-gallery.webp" width="1050" alt="Nanobody complex, protein–DNA binder, RNA pseudoknot, ligand pocket, glycan complex, and protein assembly.">
</picture>

## Try it now

Both demos work in your browser without installing Python.

- **[Hugging Face ZeroGPU](https://huggingface.co/spaces/nvidia/rfd4-proteina-zerogpu)**
  runs on a hosted GPU. Sign in with your Hugging Face account to use your ZeroGPU
  quota. The Space screens inputs and designs with SecureDNA.
- **[WebGPU](https://web.rfd4-proteina.org/)** runs locally on your GPU. Use Chrome
  or Edge with WebGPU enabled. The browser downloads about 330 MB of model weights
  on first use and caches them for later visits.

## System requirements

- **Platform** — The Python package and command-line tools require Linux x86_64 with
  `git` and `curl`. Native macOS and Windows installations are unsupported.
- **Python** — The [source package](https://github.com/RosettaCommons/RFD4-Proteina/blob/main/pyproject.toml)
  supports **3.12, 3.13, and 3.14**. `make setup` creates a Python 3.12 environment.
  The [0.0.3 release on PyPI](https://pypi.org/project/rfd4-proteina/0.0.3/) requires Python 3.12.
- **GPU** — Generation requires a [supported NVIDIA GPU](https://rfd4-proteina.org/latest/installation.html#supported-hardware)
  with a driver compatible with CUDA 13 (default) or CUDA 12. Check yours with `nvidia-smi`.
  CPU-only containers support preprocessing and scoring.

## Install

Clone the repository and run `make setup` on a [supported machine](#system-requirements).

```bash
git clone https://github.com/RosettaCommons/RFD4-Proteina.git
cd RFD4-Proteina
make setup
source .venv/bin/activate
```

Setup installs the environment, caches the released Hugging Face model bundle
(about 1.7 GB, including its autoencoder), and configures `DATA_PATH` for optional data.
The cache location follows `HF_HOME`. See the
[installation guide](https://rfd4-proteina.org/latest/installation.html)
for CUDA build prerequisites, optional metrics, and cluster setup.

For a smaller download, use `git clone --depth 1` for the latest snapshot or
`git clone --filter=blob:none` to fetch older file contents on demand.
If you contribute notebooks, run `pre-commit install` to strip outputs with `nbstripout`.

Setup also asks whether to add an AlphaFold 2 or AlphaFold 3 / OpenFold3 environment for
reward-guided search and refolding metrics (and, if so, your CPU architecture and CUDA version).
Skip that with `bash setup.sh --skip-search-envs`; run it later with `bash scripts/setup_search_envs.sh`.

Other options (CUDA 12, CPU-only, Docker, Apptainer, pip) are listed in the
[deployment options](https://rfd4-proteina.org/latest/installation.html#deployment-options).
For example, a container with CUDA 13 (use `RFD4_ACCELERATOR=cu12` or `cpu` for the others):

```bash
docker build -t rfd4-proteina:cu13 .
docker run --rm --gpus all rfd4-proteina:cu13 rfd4-generate --help
```

If access to the Hugging Face repositories is restricted, supply `HF_TOKEN` or use `hf auth login`
with an account that has access. For interactive login on a fresh checkout, run
`bash setup.sh --skip-weights`, activate `.venv`, log in, then run `bash setup.sh --native`.
Public repositories need no authentication.

### Quick start with pip

This example uses Python 3.12 on Linux x86_64. Older pip releases still
trust the compromised eMudhra/emSign CA (October 2026), so the first command installs pip 26.2.2 from a
hash-pinned URL before downloading `uv`.

```bash
pip install "pip @ https://files.pythonhosted.org/packages/3f/06/3e4420302363fbb71be3c7f35ce042f54bfca330e3e66b3a2e3c4cca579f/pip-26.2.2-py3-none-any.whl#sha256=fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70"
pip install "uv>=0.13.4"            # or: curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 && source .venv/bin/activate
```

Choose **one** command for your driver. The package extra selects the CUDA operators,
and `--torch-backend` selects the matching PyTorch build.

```bash
# CUDA 13
uv pip install --torch-backend cu132 "rfd4-proteina[all-cuda13]"
```

```bash
# CUDA 12
uv pip install --torch-backend cu126 "rfd4-proteina[all-cuda12]"
```

With the package installed, try the PD-L1 binder example.

```bash
curl -LO https://raw.githubusercontent.com/RosettaCommons/RFD4-Proteina/main/docs/examples/inputs/5o45_cropped.cif.zst
cat > binder.yaml <<'EOF'
binder:
  input: 5o45_cropped.cif.zst
  contig: "50-120, /0, A17-131"
  conditions: {C_CRDGRP: {1: [{select: "sel('A/*/*/[N,CA,C,O]')"}]},
               C_SEQ: {true: [{select: "sel('A')"}]}}
EOF
rfd4-generate inference_experiment=quickstart inputs=binder.yaml out_dir=./runs/first
```

The `quickstart` preset skips scoring and the `torch.compile` warm-up so a first run finishes quickly; drop it for larger runs.

The environment is about 7 GB, mostly PyTorch and the CUDA libraries. `uv` downloads in parallel and caches wheels, so it installs in
about two minutes on a fresh cluster node where plain `pip` takes about ten; `pip install` works too, only more slowly.

The model can also be run as a Hugging Face Diffusers pipeline. The [quickstart](https://rfd4-proteina.org/latest/quickstart.html) covers all three routes in order: GitHub clone, PyPI and Diffusers.

The CUDA extra also installs the fused cuEquivariance kernels the model loads, so use it even if you skip metrics. Add `inference_backend=bioir` to use the BioIR runtime (included in `all-cuda13`). `all-cuda12` and the plain package
use the native runtime. If `pip` cannot see a very recent release, retry with `--no-cache-dir`.

For the single-worker Docker/Kubernetes API, see the [deployment guide](https://github.com/RosettaCommons/RFD4-Proteina/blob/main/deploy/README.md).

## Run the model

After setup, describe a design in a small YAML [condition spec](https://rfd4-proteina.org/latest/how-to/input_prep/yaml-json.html).
This one asks for a 50-120 residue binder to PD-L1, using an input included in the repository.
Save it as `binder.yaml` in the repository root:

```yaml
binder:
  input: docs/examples/inputs/5o45_cropped.cif.zst
  contig: "50-120, /0, A17-131"
  conditions: {C_CRDGRP: {1: [{select: "sel('A/*/*/[N,CA,C,O]')"}]},
               C_SEQ: {true: [{select: "sel('A')"}]}}
```

and run it:

```bash
rfd4-generate inputs=binder.yaml num_replicates=2 out_dir=./runs/first '~metrics'
```

JSON with the same keys works too. Designs are written to `runs/first/inference_samples/`.
`'~metrics'` skips scoring, so no refolding environment is needed (quote it so zsh keeps the `~`).
Add `compile_lengths=null` to a first smoke test to skip the `torch.compile` warm-up.
Next: [design a binder in 10 lines](https://rfd4-proteina.org/latest/how-to/binder-in-10-lines.html),
the [cookbook](https://rfd4-proteina.org/latest/how-to/cookbook.html) with a recipe per task (monomers,
binders, enzymes, nanobodies, small molecules, partial diffusion), or your own
[annotated input](https://rfd4-proteina.org/latest/how-to/input_prep/index.html).

### Hugging Face and Python

To load the model from the Hugging Face Hub, with no local checkpoints and no `DATA_PATH`, pass
`hf_ckpt_path`; use a different Hub repo or a local exported bundle the same way:

```bash
rfd4-generate hf_ckpt_path=nvidia/RFD4-Proteina \
    inference_experiment=quickstart inputs=design.yaml out_dir=./runs/hf
```

The Python API is available in both the [PyPI install](#quick-start-with-pip)
and a development checkout set up with `make setup`.

```python
import rfd4_proteina as rfd4

model = rfd4.Proteina.from_pretrained("nvidia/RFD4-Proteina")
rfd4.generate(model, overrides=["inference_experiment=quickstart", "inputs=design.yaml", "out_dir=runs/hf"])
```

Use an annotated CIF or condition-spec YAML as `inputs`. Add `revision="<commit>"`
to `from_pretrained` (or `hf_ckpt_revision=<commit>` to the CLI) for reproducibility.
HF caches downloaded weights; `rfd4.generate` reuses the loaded model.
For a native local checkpoint, set `hf_ckpt_path=null`,
`ckpt_path=/path/to/checkpoints`, `ckpt_name=model.ckpt`, and
`autoencoder_ckpt_path=/path/to/ae.ckpt`.

## More workflows

| Guide | What it covers |
| --- | --- |
| [Input preparation](https://rfd4-proteina.org/latest/how-to/input_prep/index.html) | Motifs, hotspots, and other constraints in annotated CIF files or [YAML and JSON specifications](https://rfd4-proteina.org/latest/how-to/input_prep/yaml-json.html). |
| [Running the model](https://rfd4-proteina.org/latest/how-to/run-the-model.html) | Binder design, motif scaffolding, and [recycling schedules](https://rfd4-proteina.org/latest/how-to/run-the-model.html#recycling-schedules) for different compute budgets. |
| [Partial diffusion and inverse folding](https://rfd4-proteina.org/latest/how-to/partial-diffusion.html) | Refining an existing structure or redesigning its sequence while keeping the backbone fixed. |
| [Reward-guided search](https://rfd4-proteina.org/latest/how-to/search.html) | Beam search with structure prediction scores and custom metrics. |
| [Scoring and refolding](https://rfd4-proteina.org/latest/how-to/evaluate-with-metrics.html) | Evaluating generated structures with `rfd4-evaluate`. |
| [Inference backends](https://rfd4-proteina.org/latest/how-to/advanced/backends.html) | Native PyTorch with or without `torch.compile`, and the optional BioIR runtime for CUDA 13. |
| [Training and fine-tuning](https://rfd4-proteina.org/latest/contributing/developer-guide.html) | Training commands and datasets, which are downloaded separately from the model weights. |

## Tutorials

Browse the [tutorial gallery](https://rfd4-proteina.org/latest/examples/index.html)
or open a notebook on GitHub. All four include optional Colab setup for an A100 High RAM
runtime. Colab support varies by notebook and excludes oracle refolding.

| Notebook | Available in Colab |
| --- | --- |
| [Python API](https://github.com/RosettaCommons/RFD4-Proteina/blob/main/docs/examples/python_api_tutorial.ipynb) | Input preparation and validation |
| [Antibody design](https://github.com/RosettaCommons/RFD4-Proteina/blob/main/docs/examples/antibody_design_tutorial.ipynb) | Nanobody generation and refinement |
| [Enzyme design](https://github.com/RosettaCommons/RFD4-Proteina/blob/main/docs/examples/enzyme_design_tutorial.ipynb) | Input inspection only |
| [Protein–protein interaction specificity](https://github.com/RosettaCommons/RFD4-Proteina/blob/main/docs/examples/ppi_specificity_tutorial.ipynb) | Input inspection only |

See also the [antibody campaign examples](https://github.com/RosettaCommons/RFD4-Proteina/blob/main/examples/antibody_design/README.md)
and [agent skills](https://github.com/RosettaCommons/RFD4-Proteina/blob/main/skills/README.md)
for setup, generation, search, and evaluation.

## Citation

If you use RFD4-Proteina in your research, please cite
[*Biomolecular design through latent reasoning with RFD4-Proteina*](https://www.biorxiv.org/content/10.64898/2026.11.12.766037v1):

```bibtex
@article{corley2026rfd4proteina,
  title        = {Biomolecular design through latent reasoning with {RFD4-Proteina}},
  author       = {Corley, Nathaniel and Didi, Kieran and Kazman, Maxwell W. and Brent, Rafael I. and others},
  year         = {2026},
  journal      = {bioRxiv},
  doi          = {10.64898/2026.11.12.766037},
  url          = {https://www.biorxiv.org/content/10.64898/2026.11.12.766037v1}
}
```

See the [project page](https://rfd4-proteina.org/#citations) for citation updates.

[Documentation](https://rfd4-proteina.org/latest/) · [Contributing](https://rfd4-proteina.org/latest/contributing/index.html) · [BSD 3-Clause license](https://github.com/RosettaCommons/RFD4-Proteina/blob/main/LICENSE)

<p align="center">
  <img src="https://raw.githubusercontent.com/RosettaCommons/RFD4-Proteina/main/assets/readme/dna-binder-generation.webp" width="360" alt="Protein-binder generation conditioned on a DNA duplex.">
</p>
