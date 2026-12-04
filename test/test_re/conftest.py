"""Tests marked ``sharded`` (sharded Gaussian processes on a device mesh) run
only with ``--sharded``: every device graph build and sharded model compiles
its own shard_map programs, minutes in all on CPU. Run them on several
devices, e.g.
``XLA_FLAGS=--xla_force_host_platform_device_count=4 pytest --sharded test/test_re``."""

import pytest


def pytest_addoption(parser):
    parser.addoption("--sharded", action="store_true", help="also run the tests marked `sharded` (sharded GPs on a device mesh; slow on CPU)")


def pytest_configure(config):
    config.addinivalue_line("markers", "sharded: test of the sharded GPs on a device mesh; runs only with --sharded")


def pytest_collection_modifyitems(config, items):
    if config.getoption("sharded", default=False):
        return
    skip = pytest.mark.skip(reason="sharded GP test: run with --sharded (and XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    for item in items:
        if item.get_closest_marker("sharded"):
            item.add_marker(skip)
