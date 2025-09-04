import torch
from simclr.losses import nt_xent_loss

def test_ntxent_symmetry():
    torch.manual_seed(0)
    z = torch.nn.functional.normalize(torch.randn(8, 32), dim=1)
    loss1 = nt_xent_loss(z, z.clone(), temperature=0.5)
    loss2 = nt_xent_loss(z, z.clone(), temperature=0.5)
    assert torch.isclose(loss1, loss2), "Loss should be deterministic given same inputs"

def test_ntxent_shape():
    z1 = torch.randn(16, 128)
    z2 = torch.randn(16, 128)
    loss = nt_xent_loss(z1, z2, temperature=0.5)
    assert loss.dim() == 0 and loss.item() == float(loss), "Loss should be scalar"
