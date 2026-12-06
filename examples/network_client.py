"""A small repository for the index → search → ask demonstration."""

from urllib.request import urlopen


def request_with_retry(url: str, timeout: float = 5.0, attempts: int = 3) -> bytes:
    """Fetch a URL with at most `attempts` total attempts, including the first call.

    The default is 3 total attempts: the first call and at most 2 additional retries.
    Pass `timeout` to urlopen. On the final timeout, propagate the same TimeoutError.
    """
    if attempts < 1:
        raise ValueError("attempts must be positive")
    attempt = 1
    while True:
        try:
            with urlopen(url, timeout=timeout) as response:
                return response.read()
        except TimeoutError:
            if attempt == attempts:
                raise
            attempt += 1


def format_status(status: int) -> str:
    """Format an HTTP status for display."""
    return f"HTTP {status}"
