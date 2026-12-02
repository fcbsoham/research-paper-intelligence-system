"""Shared state so AppTest scripts (run in-process) can reach test services."""

SERVICES = None


def script():
    from rpis.ui import render
    from tests import ui_harness

    services = ui_harness.SERVICES
    if services is None:
        raise RuntimeError("UI test services have not been initialized")

    render(services)
