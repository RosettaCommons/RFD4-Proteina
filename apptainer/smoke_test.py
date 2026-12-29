"""Build-time smoke test: imports, TMol operators for the selected profile, Inductor."""

import os
from importlib.metadata import distributions, version

import atomworks  # noqa: F401
import tmol
import torch
from atomworks.io import CIFWriteConfig, atom_array_to_file

import rfproteina  # noqa: F401

accelerator = os.environ["RFD4_ACCELERATOR"]
assert torch.__version__.endswith("+" + {"cu13": "cu130", "cu12": "cu129", "cpu": "cpu"}[accelerator])
assert callable(atom_array_to_file) and CIFWriteConfig().save_standard_annotations
assert tmol.has_cuda() == (accelerator != "cpu")
if accelerator == "cu13":
    from bionemo_ir.models.rfproteina import RFProteina

    assert callable(RFProteina.from_reference_state_dicts)
names = {d.metadata["Name"].lower().replace("_", "-") for d in distributions()}
ops = {n for n in names if n.startswith(("tmol-ops-", "cuequivariance-ops-"))}
if accelerator == "cpu":
    assert not ops and "cuda-python" not in names, ops
else:
    assert version("cuda-python").split(".")[0] == torch.version.cuda.split(".")[0]
    assert ops == {
        f"{prefix}-{accelerator}" for prefix in ("tmol-ops", "cuequivariance-ops", "cuequivariance-ops-torch")
    }, ops
x = torch.ones(8)
torch.testing.assert_close(torch.compile(lambda t: t.sin() + 1, backend="inductor", fullgraph=True)(x), x.sin() + 1)
print("smoke test ok")
