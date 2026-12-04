"""Tests for finite differences."""

import numpy as np
import pytest

from yancc._finite_diff import fd2, fd_coeffs, fdbwd, fdfwd


@pytest.mark.parametrize("p", fd_coeffs[2].keys())
def test_fd2_periodic(p):
    """Validate centered finite differences w/ periodic bc."""
    Ns = (2 ** np.linspace(3, 6, 10)).astype(int)
    errs = []
    for N in Ns:
        x = np.linspace(0, 2 * np.pi, N, endpoint=False)
        f = np.sin(x)
        ddf = -np.sin(x)
        h = 2 * np.pi / N
        ddfi = fd2(f, p, h, bc="periodic")
        err = np.max(np.abs(ddfi - ddf))
        errs.append(err)

    order, _ = np.polyfit(np.log(Ns), -np.log(errs), deg=1)
    assert order > p - 0.1


@pytest.mark.parametrize("p", fd_coeffs[1].keys())
def test_fdfwd_periodic(p):
    """Validate forward finite differences w/ periodic bc."""
    Ns = (2 ** np.linspace(3, 6, 10)).astype(int)
    errs = []
    for N in Ns:
        x = np.linspace(0, 2 * np.pi, N, endpoint=False)
        f = np.sin(x)
        df = np.cos(x)
        h = 2 * np.pi / N
        dfi = fdfwd(f, p, h, bc="periodic")
        err = np.max(np.abs(dfi - df))
        errs.append(err)

    order, _ = np.polyfit(np.log(Ns), -np.log(errs), deg=1)
    assert order > int(p[0]) - 0.2


@pytest.mark.parametrize("p", fd_coeffs[1].keys())
def test_fdbwd_periodic(p):
    """Validate backward finite differences w/ periodic bc."""
    Ns = (2 ** np.linspace(3, 6, 10)).astype(int)
    errs = []
    for N in Ns:
        x = np.linspace(0, 2 * np.pi, N, endpoint=False)
        f = np.sin(x)
        df = np.cos(x)
        h = 2 * np.pi / N
        dfi = fdbwd(f, p, h, bc="periodic")
        err = np.max(np.abs(dfi - df))
        errs.append(err)

    order, _ = np.polyfit(np.log(Ns), -np.log(errs), deg=1)
    assert order > int(p[0]) - 0.2


@pytest.mark.parametrize("p", fd_coeffs[2].keys())
def test_fd2_symmetric(p):
    """Validate centered finite differences w/ symmetric bc."""
    Ns = (2 ** np.linspace(2, 5, 10)).astype(int)
    errs = []
    for N in Ns:
        x = np.linspace(0, np.pi, N, endpoint=False) + np.pi / 2 / N
        f = np.cos(x)
        ddf = -np.cos(x)
        h = np.pi / N
        ddfi = fd2(f, p, h, bc="symmetric")
        err = np.max(np.abs(ddfi - ddf))
        errs.append(err)

    order, _ = np.polyfit(np.log(Ns), -np.log(errs), deg=1)
    np.testing.assert_allclose(order, p, atol=0.1)


@pytest.mark.parametrize("p", fd_coeffs[1].keys())
def test_fdfwd_symmetric(p):
    """Validate forward finite differences w/ symmetric bc."""
    Ns = (2 ** np.linspace(3, 6, 10)).astype(int)
    errs = []
    for N in Ns:
        x = np.linspace(0, np.pi, N, endpoint=False) + np.pi / 2 / N
        f = np.cos(x)
        df = -np.sin(x)
        h = np.pi / N
        dfi = fdfwd(f, p, h, bc="symmetric")
        err = np.max(np.abs(dfi - df))
        errs.append(err)

    order, _ = np.polyfit(np.log(Ns), -np.log(errs), deg=1)
    assert order > int(p[0]) - 0.2


@pytest.mark.parametrize("p", fd_coeffs[1].keys())
def test_fdbwd_symmetric(p):
    """Validate backward finite differences w/ symmetric bc."""
    Ns = (2 ** np.linspace(3, 6, 10)).astype(int)
    errs = []
    for N in Ns:
        x = np.linspace(0, np.pi, N, endpoint=False) + np.pi / 2 / N
        f = np.cos(x)
        df = -np.sin(x)
        h = np.pi / N
        dfi = fdbwd(f, p, h, bc="symmetric")
        err = np.max(np.abs(dfi - df))
        errs.append(err)

    order, _ = np.polyfit(np.log(Ns), -np.log(errs), deg=1)
    assert order > int(p[0]) - 0.2


def test_blended_stencil_coefficients():
    """Stencils like "4z+0.25d" blend the centered and upwind stencils."""
    c = fd_coeffs[1]["4z+0.25d"]
    # the centered stencil is the narrower one, padded with zeros to the same width
    centered = np.pad(fd_coeffs[1]["4z"], 2)
    expected = 0.25 * fd_coeffs[1]["4d"] + 0.75 * centered
    np.testing.assert_allclose(c, expected, rtol=0, atol=1e-15)
    np.testing.assert_allclose(c.sum(), 0, atol=1e-15)
    # the limits are the two stencils themselves
    np.testing.assert_allclose(fd_coeffs[1]["4z+1d"], fd_coeffs[1]["4d"])
    np.testing.assert_allclose(fd_coeffs[1]["4z+0d"], centered, atol=1e-15)
    with pytest.raises(KeyError):
        fd_coeffs[1]["4q+0.25d"]
    with pytest.raises(KeyError):
        fd_coeffs[1]["4z+0.25"]
    with pytest.raises(KeyError):  # there is no upwind stencil "6d" to blend with
        fd_coeffs[1]["6z+0.25d"]
    with pytest.raises(ValueError):
        fd_coeffs[1]["4z+1.5d"]


@pytest.mark.parametrize("p", ["2z+0.5d", "4z+0.25d", "4z+0.1d"])
@pytest.mark.parametrize("fd", [fdfwd, fdbwd])
@pytest.mark.parametrize("bc", ["periodic", "symmetric"])
def test_blended_stencil_order(p, fd, bc):
    """Blended stencils keep the order of the stencils they are made of."""
    Ns = (2 ** np.linspace(3, 6, 10)).astype(int)
    errs = []
    for N in Ns:
        if bc == "periodic":
            x = np.linspace(0, 2 * np.pi, N, endpoint=False)
            h = 2 * np.pi / N
            f, df = np.sin(x), np.cos(x)
        else:
            h = np.pi / N
            x = np.linspace(0, np.pi, N, endpoint=False) + h / 2
            f, df = np.cos(x), -np.sin(x)
        errs.append(np.max(np.abs(fd(f, p, h, bc=bc) - df)))
    order, _ = np.polyfit(np.log(Ns), -np.log(errs), deg=1)
    assert order > int(p[0]) - 0.2
