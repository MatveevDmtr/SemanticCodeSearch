"""A small repository for the index → search → ask demonstration."""

from urllib.request import urlopen


def request_with_retry(url: str, timeout: float = 5.0, attempts: int = 3) -> bytes:
    """Retry a request on timeout and propagate the last timeout after three attempts."""
    if attempts < 1:
        raise ValueError("attempts must be positive")
    for attempt in range(attempts):
        try:
            with urlopen(url, timeout=timeout) as response:
                return response.read()
        except TimeoutError:
            if attempt + 1 == attempts:
                raise
    raise AssertionError("Unreachable retry state")


def format_status(status: int) -> str:
    """Format an HTTP status for display."""
    return f"HTTP {status}"
