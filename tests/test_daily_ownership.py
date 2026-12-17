from AshareData.datautils import seat_aliases, update_all


def test_data_steps_do_not_require_ui():
    commands = str(update_all.plan_steps())
    assert "Guling" not in commands
    assert "daily_events" in commands and "seat_aliases" in commands


def test_seat_lookup_does_not_refresh(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("read triggered a refresh")

    monkeypatch.setattr(seat_aliases.requests, "post", unexpected)
    path = tmp_path / "missing.json"
    assert seat_aliases.seat_aliases(path) == {}
    assert not path.exists()
