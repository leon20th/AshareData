import pytest
from AshareData.datautils.regime_scripts import sina_month as sina


def sample(controller, size, errors=0, healthy=True):
    for i in range(size):
        controller.record(i < errors)
    return controller.finish_batch(healthy)


def test_recover_and_bound():
    limiter = sina.AdaptiveRate(4.75)
    assert sample(limiter, 300, 1)["next_limit"] == 4.75
    assert sample(limiter, 300)["next_limit"] == 5.75
    for _ in range(30):
        sample(limiter, 300)
    assert limiter.rate == 15
    for _ in range(20):
        sample(limiter, 300, 10)
    assert limiter.rate == 2


def test_listing_failure_resets_recovery_but_counts_pages():
    limiter = sina.AdaptiveRate(8)
    sample(limiter, 300)
    stats = sample(limiter, 400, 1, healthy=False)
    assert stats["stable_requests"] == 0 and stats["next_limit"] == 8
    assert sample(limiter, 300, 5)["next_limit"] == 8
    assert sample(limiter, 300, 10)["next_limit"] == 6


@pytest.mark.parametrize("status", [403, 429])
def test_refusal_stops_new_requests(monkeypatch, status):
    from threading import Event
    from unittest.mock import MagicMock
    session = MagicMock()
    session.get.return_value.__enter__.return_value.status_code = status
    monkeypatch.setattr(sina.tls, "s", session, raising=False)
    monkeypatch.setattr(sina, "pause", Event())
    monkeypatch.setattr(sina, "limiter", sina.AdaptiveRate())
    path = "/corp/view/vCB_AllBulletinDetail.php?stockid=000001"
    assert sina.fetch(path)[3] == str(status)
    assert sina.fetch(path)[3] == "paused"
    assert session.get.call_count == 1
    assert sina.limiter.requests == 1
