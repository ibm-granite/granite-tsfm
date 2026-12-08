# Copyright contributors to the TSFM project
#
"""Tests for TTMRegistry"""

import pytest

from tsfm_public.toolkit.ttm_registry import TTMRegistry


def test_release_paths():
    paths = TTMRegistry.release_paths()
    assert paths["r3"] == "ibm-granite/granite-timeseries-ttm-r3"
    assert {"r1", "r2", "r3"} <= set(paths)


def test_revision_paths():
    paths = TTMRegistry.revision_paths()
    assert paths["512-96-r2"] == "ibm-granite/granite-timeseries-ttm-r2"


def test_quantile_support():
    support = TTMRegistry.quantile_support()
    assert support["r3"] is True
    assert support["r1"] is False
    assert set(support) == set(TTMRegistry.release_paths())


def test_release_from():
    assert TTMRegistry.release_from("ibm-granite/granite-timeseries-ttm-r3") == "r3"
    assert TTMRegistry.release_from("156-16-dec-52-r3") == "r3"
    with pytest.raises(ValueError):
        TTMRegistry.release_from("not-a-release")


def test_revision():
    assert TTMRegistry.revision("512-96-r1") == "main"
    assert TTMRegistry.revision("1024-96-r1") == "1024_96_v1"
