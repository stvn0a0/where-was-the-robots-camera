"""Nothing is downloaded by surprise: tests that need a file from the internet are skipped, unless you run `pytest --download`."""
import urllib.request

import pytest

from armcam.models import ROOT


def pytest_addoption(parser):
    parser.addoption("--download", action="store_true", help="fetch the public recordings, joint logs and photos that some tests need")


def pytest_configure(config):
    if config.getoption("--download"):
        return

    def careful(url, *a, **k):
        pytest.skip("needs a file from the internet: run with --download", allow_module_level=True)
    urllib.request.urlopen = careful


@pytest.fixture
def photos(request):
    """For tests with helper processes, which the block above doesn't reach."""
    if not (ROOT / "data" / "coco" / "val2017.zip").exists() and not request.config.getoption("--download"):
        pytest.skip("needs 780 MB of photos: run with --download")
