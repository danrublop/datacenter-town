"""The one place a run's behaviour is set: research/town.toml, or the file given to reverie.py --settings.

Keys, addresses, paths and logging stay in utils.py. A run writes these settings into its run_manifest.json,
and a run that continues it uses that copy. chat.per_day = 0 means no cap; models.judge = "" means no judge.
"""
import hashlib
import json
import os
import tomllib

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DEFAULT = os.path.join(ROOT, "research", "town.toml")
STRENGTHS = (0, 1, 3)


class SettingsError(ValueError):
  pass


def _load(path):
  with open(path, "rb") as f:
    return tomllib.load(f)


def flat(values):
  return {f"{section}.{key}": value for section, rows in values.items() for key, value in rows.items()}


def read(path=DEFAULT):
  """A settings file, refused unless it has exactly the default file's settings, each of the same type."""
  values = _load(path)
  if any(not isinstance(rows, dict) for rows in values.values()):
    raise SettingsError(f"{path}: every setting belongs to a [section]")
  have, want = flat(values), flat(_load(DEFAULT))
  wrong = [f"{k} is missing" for k in want if k not in have] + [f"{k} is not a setting" for k in have if k not in want]
  wrong += [f"{k} must be {type(want[k]).__name__}, not {have[k]!r}" for k in want if k in have and type(have[k]) is not type(want[k])]
  if not wrong and have["mind.persona_strength"] not in STRENGTHS:
    wrong = [f"mind.persona_strength must be one of {STRENGTHS}"]
  if not wrong and values["run"]["news_file"] and not news_hash(values):
    wrong = [f"there is no news_file {values['run']['news_file']}"]
  if wrong:
    raise SettingsError(f"{path}: {'; '.join(wrong)}")
  return values


def news_path(values):
  return os.path.join(ROOT, values["run"]["news_file"]) if values["run"]["news_file"] else None


def news_hash(values):
  path = news_path(values)
  if not path or not os.path.exists(path):
    return None
  with open(path, "rb") as f:
    return hashlib.sha256(f.read()).hexdigest()


current = read()


def use(values):
  current.clear()
  current.update(values)


def _json(path):
  if not os.path.exists(path):
    return {}
  with open(path) as f:
    return json.load(f)


def for_run(fork_folder, path=None, agent_models=None):
  """The settings a run starts with: the file's, or the recorded ones when it continues a run; refused if the two differ."""
  meta, manifest = _json(os.path.join(fork_folder, "reverie", "meta.json")), _json(os.path.join(fork_folder, "experiment", "run_manifest.json"))
  recorded, name = manifest.get("settings"), os.path.basename(fork_folder)
  if recorded is None:
    if meta.get("step"):
      raise SettingsError(f"{name} was run before settings were recorded: it can be viewed but not continued.")
    return read(path or DEFAULT)
  asked = read(path) if path else recorded
  had, has = {**flat(recorded), "news": manifest.get("news_sha256")}, {**flat(asked), "news": news_hash(asked)}
  if agent_models is not None:
    had["agent models"], has["agent models"] = manifest.get("agent_models") or {}, agent_models
  differ = [f"{k} was {had.get(k)!r}, now {has.get(k)!r}" for k in sorted({*had, *has}) if had.get(k) != has.get(k)]
  differ += [f"{k} is not a setting both versions of the code have" for k in sorted({*flat(recorded)} ^ {*flat(_load(DEFAULT))})]
  if differ:
    raise SettingsError(f"{name} can't continue with other settings: {'; '.join(differ)}")
  return recorded
