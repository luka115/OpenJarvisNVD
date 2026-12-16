import asyncio

import pytest

from openjarvis.resource_guard import Guard, Limits, Pressure


def point(t, ram=2500, full=0, free=4000, paging=0):
    return dict(t=t, ram=ram, full=full, free_vram=free, paging=paging, swap=4095)


def test_spike_and_recovery():
    guard = Guard()
    assert not guard.check(point(0), True)
    assert guard.check(point(1, full=12))
    assert not guard.check(point(2, free=None, full=None))
    assert guard.check(point(4, ram=900, paging=60))
    assert not guard.check(point(5, ram=900, paging=60))


@pytest.mark.parametrize(
    "s", [point(0, ram=None), point(0, ram=1000), point(0, free=300)]
)
def test_preflight(s):
    with pytest.raises(Pressure):
        Guard().check(s, True)


def test_cancel(monkeypatch):
    stopped = []

    async def request():
        try:
            await asyncio.sleep(10)
        finally:
            stopped.append(True)

    values = iter([point(0), point(1, ram=100), point(4, ram=100)])
    monkeypatch.setattr("openjarvis.resource_guard.sample", lambda: next(values))
    with pytest.raises(Pressure):
        asyncio.run(Guard(Limits(interval=0.001)).run(request))
    assert stopped
