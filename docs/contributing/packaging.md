# Releasing rfd4-proteina

The distribution is `rfd4-proteina`; the public import is:

```python
import rfd4_proteina as rfd4
```

`rfd4_proteina` exposes the implementation currently in `rfproteina`.
Packaging does not rename modules, checkpoint references or Hydra targets;
an internal rename is a separate change.
The source supports Python 3.12 through 3.14. The package uses AtomWorks 3.1.2
or newer and Biotite 2. The metrics and CUDA profiles require TMol 1.2 or newer.
Keep Git dependencies out of the published metadata. The
[installation guide](../installation.rst) lists the supported CUDA profiles.

## Validate

```bash
python -m pip install build twine packaging
python -m build
python -m twine check --strict dist/*
python scripts/check_distribution.py dist/*
```

The wheel is built from the sdist. Both contain model code, CLI entry points,
Hydra configs and the quickstart example input `data/benchmarks/monomer` (about
1 MB in total). Tests, docs, skills, the website, the repository scripts tree, all
other benchmark inputs and the CDR torsion reference data (the opt-in
`cdr_torsion_naturalness` metric downloads it on first use) are not packaged, so a pip install cannot run the
validation or benchmark configs; clone the repository for those and run `make setup`, which downloads the two large validation
benchmark sets (about 63 MB) from Hugging Face.
`scripts/check_distribution.py` enforces these rules and a 2 MB size ceiling.
The optional PyRosetta helper stays beside its runtime metric.

The commands above check archive contents, metadata and dependency URLs.
Before release, also install wheel and source distributions
with dependencies in a clean Linux/CUDA environment, run `pip check`, compose all
four CLI configs, generate a design and verify a short training/resume run.
Use the actual PyPI dependencies for this final qualification, check the public
import from outside the checkout, and verify that the project metadata URLs
resolve to the published repository and documentation.

## Publish

The [publishing workflow](https://github.com/RosettaCommons/RFD4-Proteina/blob/main/.github/workflows/publish-pypi.yml)
builds and checks both archives. A manual run publishes to TestPyPI.
A tag such as `vX.Y.Z` publishes to PyPI only if it matches the version in
`pyproject.toml`. Bump that version before tagging. Local builds do not publish anything.
