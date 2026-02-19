"""
Reproducer for https://github.com/pytorch/pytorch/issues/175187

MPS sort/digamma produce wrong results on non-contiguous tensors.
Fixed by Apple in macOS 15. Broken on macOS 14.
"""
import pytest
import torch

requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS not available"
)

BASE_2D = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


def check(cpu, mps):
    torch.mps.synchronize()
    torch.testing.assert_close(mps.cpu(), cpu, atol=1e-2, rtol=1e-3)


@requires_mps
@pytest.mark.parametrize("dim", [0, 1])
def test_sort_transpose(dim):
    cv, ci = BASE_2D.t().sort(dim=dim)
    mv, mi = BASE_2D.to("mps").t().sort(dim=dim)
    check(cv, mv)
    check(ci, mi)


@requires_mps
@pytest.mark.parametrize("dim", [0, 1, 2])
def test_sort_permute_3d(dim):
    torch.manual_seed(42)
    b = torch.randn(3, 4, 5)
    cv, _ = b.permute(1, 0, 2).sort(dim=dim)
    mv, _ = b.to("mps").permute(1, 0, 2).sort(dim=dim)
    check(cv, mv)


@requires_mps
def test_argsort_transpose():
    check(BASE_2D.t().argsort(dim=0), BASE_2D.to("mps").t().argsort(dim=0))


@requires_mps
@pytest.mark.parametrize("op", [torch.digamma, torch.lgamma])
def test_gamma_transpose(op):
    check(op(BASE_2D.t()), op(BASE_2D.to("mps").t()))


@requires_mps
def test_digamma_permute_3d():
    torch.manual_seed(42)
    b = torch.randn(3, 4, 5).abs() + 0.5
    check(torch.digamma(b.permute(1, 0, 2)),
          torch.digamma(b.to("mps").permute(1, 0, 2)))
