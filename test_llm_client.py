"""Self-check for llm_client._with_retry on a stub clock (no API calls): python test_llm_client.py"""

import llm_client as L


def calls(*durations):
    """How many calls _with_retry makes when call i fails after durations[i] s (the last one repeats)."""
    now, n = [0.0], [0]

    class Clock:
        time = staticmethod(lambda: now[0])
        sleep = staticmethod(lambda s: now.__setitem__(0, now[0] + s))

    def fn():
        assert n[0] < 50, "retries without end"
        now[0] += durations[min(n[0], len(durations) - 1)]
        n[0] += 1
        raise TimeoutError

    real, L.time = L.time, Clock
    try:
        L._with_retry(fn, "test", TimeoutError)
    except TimeoutError:
        return n[0]
    finally:
        L.time = real


ordinary = len(L.RETRY_DELAYS) + 1
assert calls(1) == ordinary
assert calls(L._client.timeout * (L._client.max_retries + 1) + 2) == ordinary  # phase 62: every client try hung
assert calls(L.SUSPENDED_AFTER + 1, 1) == ordinary + 1  # one real suspension doesn't use up a retry
assert calls(L.SUSPENDED_AFTER + 1) == ordinary + L.MAX_SUSPENDED  # and a call that is always that slow still ends
print("ok")
