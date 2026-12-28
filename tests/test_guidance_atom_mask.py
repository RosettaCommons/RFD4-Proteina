from types import SimpleNamespace

import torch

from rfproteina.proteina import Proteina


def test_decode_for_guidance_preserves_atom_mask():
    padding = torch.tensor([[True, True, False]])
    mask = torch.zeros(1, 3, 37, dtype=torch.bool)
    mask[0, :2, :4] = True
    mask[0, 1, 6] = True
    coords = torch.zeros(1, 3, 37, 3, requires_grad=True)

    def format_sample(*, x, ret_mode, batch):
        return {
            "coors": coords,
            "residue_type": torch.tensor([[0, 1, -1]]),
            "padding_mask": padding,
            "atom_mask": mask,
        }

    model = SimpleNamespace(_format_sample_local_latents=format_sample)
    decoded = Proteina.decode_for_guidance(model, {}, {"batch": {"padding_mask": padding}})
    torch.testing.assert_close(decoded["atom_mask"], mask)
    (decoded["atom37_coords"] * decoded["atom_mask"][..., None]).sum().backward()
    torch.testing.assert_close(coords.grad, mask[..., None].expand_as(coords).float())
