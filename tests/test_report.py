import numpy as np
import pytest
from jinja2 import UndefinedError

from ldvol import report, smile


def show(template, **kw):
    return report.environment(tex=False).from_string(template).render(**kw)


def test_number_filters():
    assert show("<< x|p >>", x=0.1234) == "12.3"
    assert show("<< x|s(1) >>", x=3.0) == "+3.0"
    assert show("<< x|n >>", x=-0.2) == "0"  # no negative zero
    assert show("<< x|n(1) >>", x=float("nan")) == "--"
    tex = report.environment(tex=True).from_string("<< x|n(1) >>")
    assert tex.render(x=-4.8) == "\\ensuremath{-}4.8"
    assert tex.render(x=float("nan")) == "--"


def test_unknown_number_is_an_error():
    with pytest.raises(UndefinedError):
        show("<< missing.value|n >>")


def test_contiguous_stops_after_two_missing():
    valid = np.array([[1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1]], bool)
    out = smile.contiguous(valid, np.array([4]))[0]
    assert out.tolist() == [False, False, False, True, True, True, False, True, False, False, False]
