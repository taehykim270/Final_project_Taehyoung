"""Smoke test: the package installs and imports."""

import emeans


def test_package_imports_with_version():
    assert isinstance(emeans.__version__, str)
