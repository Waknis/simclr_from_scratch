import torch
from simclr.model import SimCLR

def test_forward_shapes():
    model = SimCLR(backbone="resnet18", proj_hidden=256, proj_out=64)
    x = torch.randn(4, 3, 32, 32)
    h, z = model(x)
    assert h.shape == (4, 512)
    assert z.shape == (4, 64)
    assert torch.allclose(z.norm(dim=1), torch.ones(4), atol=1e-5), "z should be normalized"
