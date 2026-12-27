"""Calls a run can't go on without: tried again a few times, then the run stops (reverie.py goes back to the start of the step and saves)."""
from sim_logging import get_logger

TRIES = 3


class CallFailed(RuntimeError):
  pass


def answered(what, call, read=lambda answer: answer):
  """read(call(n)) for the first try n whose answer can be read (is not empty); CallFailed after TRIES."""
  for n in range(TRIES):
    try:
      found = read(call(n))
      if found:
        return found
      why = "the answer was empty or unreadable"
    except CallFailed:
      raise
    except Exception as error:
      why = f"{type(error).__name__}: {error}"
    get_logger("llm").warning("%s failed, try %s of %s: %s", what, n + 1, TRIES, why)
  raise CallFailed(f"{what} failed {TRIES} times: {why}")
