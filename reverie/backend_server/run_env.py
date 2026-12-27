"""
Staging vs production runs, chosen by run_env in utils.py. Staging is
the default; set run_env = "production" for real experiments.

staging: a run gets a spending cap of staging_budget_usd when none is set,
  and new run names start with "stg-".
production: run names start with "prod-".
Git tracks prod-* runs; stg-* runs stay local. Models come from
run_settings.py in both.
"""
import run_settings
import utils

RUN_ENV = getattr(utils, "run_env", "staging")
if RUN_ENV not in ("staging", "production"):
  raise ValueError(f'run_env in utils.py must be "staging" or "production", '
                   f'not {RUN_ENV!r}')
STAGING = RUN_ENV == "staging"
STAGING_BUDGET_USD = getattr(utils, "staging_budget_usd", 1.00)
STAGING_PREFIX = "stg-"
PRODUCTION_PREFIX = "prod-"


MEASURING = ("opinion_probe", "whisper_trace")
agent_models = {}


def chat_model(agent=None, source=None):
  """The model a chat call actually uses: the agent's own if this run gave it one, except when a judge measures it."""
  own = None if source in MEASURING else agent_models.get(agent)
  return own or run_settings.current["models"]["chat"]


def run_name(name):
  """stg-<name> in staging, prod-<name> in production. A prefix from the
  other mode (e.g. continuing a prod- run in staging) is replaced, not
  stacked."""
  for prefix in (STAGING_PREFIX, PRODUCTION_PREFIX):
    if name.startswith(prefix):
      name = name[len(prefix):]
      break
  return (STAGING_PREFIX if STAGING else PRODUCTION_PREFIX) + name
