"""Per-replay receipt verification for trusted, read-only consumers."""
from functools import lru_cache


def reader(verify):
    """Keep the four historical inputs and their routing receipt for one run.

    Every lookup includes the actual bytes. Equal pins with different bytes
    must go back through the strict parser. Callers must never mutate bodies.
    """
    cached = lru_cache(maxsize=5, typed=True)(verify)

    def read(raw, pin):
        if type(raw) is not bytes or type(pin) is not str or len(raw) > 4*1024*1024:
            raise ValueError("invalid replay input")
        return cached(raw, pin)

    return read
