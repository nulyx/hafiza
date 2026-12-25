from importlib.metadata import version

import hafiza


def test_package_is_installed():
    assert hafiza.__doc__
    assert version("hafiza")
