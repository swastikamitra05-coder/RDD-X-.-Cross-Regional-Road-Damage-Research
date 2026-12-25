import pytest

from app import main


@pytest.fixture(autouse=True)
def fresh_rate_limit():
    """Each test starts with an unused request allowance."""
    main.rate_limiter.reset()
    yield
    main.rate_limiter.reset()
