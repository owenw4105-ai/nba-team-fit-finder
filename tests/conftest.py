"""Suite-wide guard: tests must never contact NBA.com (or anything else).

Any HTTP request made through ``requests`` (which nba_api uses) fails immediately.
"""
import pytest
import requests


class NetworkBlocked(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def _block_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise NetworkBlocked("Tests must not make network requests.")
    monkeypatch.setattr(requests.Session, "request", refuse)
    monkeypatch.setattr(requests, "request", refuse)
