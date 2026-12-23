"""Dev only (utils.dev_replay = True): replay routine answers instead of asking the model.

The original planner asks the model for the same routine things again and again: the hourly
schedule, breaking each activity into 5-minute tasks, which room and object, emoji, event
triples, how important an event is. In dev we only want to validate the minds (desk moments,
conversations, self-review), so routine answers are remembered per resident and replayed:
the same resident at the same hour does what it did last time ("yesterday's routine"), the
same activity breaks down the same way. Saved across runs, so a second run on the same base
makes almost no routine calls. The daily plan is replayed too (the same plan every day: it
took most of a sandbox's time), and re-planning around a chat uses the original's own
deterministic fallback (cut the activity, insert the chat) instead of the model. Desk moments,
conversations, self-review and reflection stay live.

Like Affordable Generative Agents' Lifestyle Policy (Yu et al. 2024), but exact-match.
ponytail: exact keys; an embedding-similarity match is the upgrade if replays are too rare.
Never on for research runs: replayed routines ignore what changed in the resident's day.
"""
import json
import os

# prompt function -> which of its arguments identify "the same routine" (persona is added).
ROUTINE = {
    "run_gpt_prompt_wake_up_hour": lambda p: (),
    # ponytail: yesterday's plan every day; key on the day's reflections if plans must change
    "run_gpt_prompt_daily_plan": lambda p, wake_up_hour, *a, **k: (wake_up_hour,),
    # the same hour of the same day plan: a new plan (its own morning plan included) asks again
    "run_gpt_prompt_generate_hourly_schedule": lambda p, hour, *a, **k: (hour, p.scratch.daily_req),
    "run_gpt_prompt_task_decomp": lambda p, task, duration, *a, **k: (task, duration),
    "run_gpt_prompt_action_sector": lambda act, p, maze, *a, **k: (act,),
    "run_gpt_prompt_action_arena": lambda act, p, maze, world, sector, *a, **k: (act, sector),
    "run_gpt_prompt_action_game_object": lambda act, p, maze, address, *a, **k: (act, address),
    "run_gpt_prompt_pronunciatio": lambda act, p, *a, **k: (act,),
    "run_gpt_prompt_event_triple": lambda act, p, *a, **k: (act,),
    "run_gpt_prompt_act_obj_desc": lambda obj, act, p, *a, **k: (obj, act),
    "run_gpt_prompt_act_obj_event_triple": lambda obj, desc, p, *a, **k: (obj, desc),
    "run_gpt_prompt_event_poignancy": lambda p, desc, *a, **k: (desc,),
    "run_gpt_prompt_thought_poignancy": lambda p, desc, *a, **k: (desc,),
    "run_gpt_prompt_chat_poignancy": lambda p, desc, *a, **k: (desc,),
}
PERSONA_ARG = {"run_gpt_prompt_action_sector": 1, "run_gpt_prompt_action_arena": 1,
               "run_gpt_prompt_action_game_object": 1, "run_gpt_prompt_pronunciatio": 1,
               "run_gpt_prompt_event_triple": 1, "run_gpt_prompt_act_obj_desc": 2,
               "run_gpt_prompt_act_obj_event_triple": 2}


def known(name, answer, persona, args):
    """A remembered place or room must still be one this resident knows (another run's map
    memory may have had more); otherwise ask again."""
    tree = next(iter(persona.s_mem.tree.values()), {}) if getattr(persona, "s_mem", None) else None
    if tree is None:
        return True
    if name == "run_gpt_prompt_action_sector":
        return answer in tree
    if name == "run_gpt_prompt_action_arena":
        return answer in tree.get(args[4], {})
    return True


def logged(name, answer):
    """A replayed answer is a row in llm_calls too (provider "dev_replay"), so a run shows every planning answer."""
    from experiment_logger import get_experiment_logger
    logger = get_experiment_logger()
    if logger:
        logger.log_llm([], json.dumps(answer, default=str), "dev_replay", None, None, None, None, None, 0,
                       operation=name)


class Replay:
    def __init__(self, path):
        self.path, self.hits, self.misses = path, 0, 0
        self.store = json.load(open(path)) if os.path.exists(path) else {}

    def wrap(self, name, fn):
        key_of, at = ROUTINE[name], PERSONA_ARG.get(name, 0)

        def replayed(*args, **kwargs):
            p = args[at]
            world = (p.scratch.living_area or "").split(":")[0]   # one store, several maps
            key = json.dumps([name, world, p.scratch.name, *key_of(*args, **kwargs)], default=str)
            if key in self.store and known(name, self.store[key], p, args):
                self.hits += 1
                logged(name, self.store[key])
                return [self.store[key], None, None, None, None]
            self.misses += 1
            from persona.prompt_template.gpt_structure import FALLBACKS
            fell = len(FALLBACKS)
            out = fn(*args, **kwargs)
            # A fallback is kept too: Qwen runs some breakdowns past their length cap, and asking again
            # each day only repeats five failing calls (about 7 minutes per task) for the same fallback.
            # Not a daily plan: Maya's fell back once and was GA's generic day ever after.
            if not (name == "run_gpt_prompt_daily_plan" and len(FALLBACKS) > fell):
                self.store[key] = out[0]
                self.save()
            return out
        return replayed

    def save(self):
        tmp = self.path + ".tmp"
        json.dump(self.store, open(tmp, "w"))
        os.replace(tmp, self.path)


def install(namespace, path):
    """Wrap the routine prompt functions in `namespace` (run_gpt_prompt's globals)."""
    r = Replay(path)
    for name in ROUTINE:
        namespace[name] = r.wrap(name, namespace[name])
    print(f"dev_replay: on, {len(r.store)} remembered routine answers in {path}")
    return r
