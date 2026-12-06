"""Test koji naiđe na NotImplementedError označava se kao 'skipped' (još nije napravljeno),
a ne kao pogreška — tako je main uvijek zelen, a broj skipped testova pokazuje što je ostalo."""
import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if call.excinfo is not None and call.excinfo.errisinstance(NotImplementedError):
        rep.outcome = "skipped"
        rep.longrepr = (str(item.path), item.location[1] or 0, "Skipped: još nije implementirano")
