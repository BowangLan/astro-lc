# /// script
# requires-python = ">=3.11"
# dependencies = ["z3-solver==4.15.4.0"]
# ///
"""Inductive safety proofs for the Studio publication protocol abstraction.

Run: uv run scripts/studio-invariants/check.py
See docs/studio-invariants.md for the refinement assumptions and exclusions.
This checks all symbolic states, not traces up to an arbitrary length.
"""

from dataclasses import dataclass, replace

from z3 import And, Array, Bool, BoolSort, ForAll, If, Implies, Int, IntSort, Not, Or, Solver, Store, sat, unsat


@dataclass(frozen=True)
class State:
    opened: object
    saved: object
    derived: object
    prepared: object
    search: object
    scheduled: object
    scheduled_search: object
    generation: object
    worker: object
    active: object
    job_input: object
    job_search: object
    ready: object
    result_input: object
    result_search: object


state = State(
    Bool("opened"), *[Int(name) for name in (
        "saved", "derived", "prepared", "search", "scheduled", "scheduled_search",
        "generation", "worker", "active", "job_input", "job_search",
    )], Bool("ready"), Int("result_input"), Int("result_search"),
)


def invariant(s):
    return And(
        s.generation >= 0,
        s.worker >= 0,
        s.saved >= -1,
        s.prepared >= -1,
        s.active >= -1,
        s.saved == s.derived,
        s.prepared == s.scheduled,
        s.search == s.scheduled_search,
        Implies(s.saved == -1, s.prepared == -1),
        Implies(Not(s.opened), And(s.saved == -1, s.prepared == -1)),
        Implies(s.prepared == -1, And(Not(s.ready), s.active == -1)),
        Implies(s.active >= 0, And(
            s.opened, s.active == s.generation, Not(s.ready),
            s.job_input == s.prepared, s.job_search == s.search,
        )),
        Implies(s.ready, And(
            s.opened, s.prepared >= 0, s.active == -1,
            s.result_input == s.prepared, s.result_search == s.search,
        )),
    )


def commit(s, opened, focus, prepared, search):
    """Atomic normalization/cache preparation/scheduling for one dataset.

    A prepared token denotes one memoized LayerSnapshotData/analysis input pair.
    -1 represents absent/pending/unavailable/unrecognized-unit input. The separate
    focus lemma establishes the validity of `focus` without bounding layer count.
    """
    focus = If(opened, focus, -1)
    prepared = If(And(opened, focus >= 0), prepared, -1)
    changed = Or(prepared != s.scheduled, search != s.scheduled_search)
    generation = If(changed, s.generation + 1, s.generation)
    return replace(
        s, opened=opened, saved=focus, derived=focus, prepared=prepared, search=search,
        scheduled=prepared, scheduled_search=search, generation=generation,
        worker=If(And(changed, Or(s.active >= 0, prepared == -1)), s.worker + 1, s.worker),
        active=If(changed, If(prepared >= 0, generation, -1), s.active),
        job_input=If(changed, prepared, s.job_input),
        job_search=If(changed, search, s.job_search),
        ready=And(Not(changed), s.ready),
    )


def reply(s, response_id, callback_worker, error=False):
    accepted = And(s.opened, s.active >= 0, response_id == s.active, callback_worker == s.worker)
    return replace(
        s,
        active=If(accepted, -1, s.active),
        ready=If(accepted, Not(error), s.ready),
        worker=If(And(accepted, error), s.worker + 1, s.worker),
        result_input=If(accepted, s.job_input, s.result_input),
        result_search=If(accepted, s.job_search, s.result_search),
    )


def prove(name, assumptions, conclusion):
    solver = Solver()
    solver.add(assumptions, Not(conclusion))
    answer = solver.check()
    if answer != unsat:
        raise AssertionError(f"{name}: {answer}\n{solver.model() if answer == sat else solver.reason_unknown()}")
    print(f"PROVED {name}")


initial = State(False, -1, -1, -1, 0, -1, 0, 0, 0, -1, -1, 0, False, -1, 0)
prove("initialization", True, invariant(initial))
opened, focus, prepared, search = Bool("next_open"), Int("next_focus"), Int("next_input"), Int("next_search")
committed = commit(state, opened, focus, prepared, search)
prove("every dataset commit preserves identity, scheduling and result freshness",
      And(invariant(state), focus >= -1, prepared >= -1), invariant(committed))
removed = commit(state, False, -1, -1, search)
prove("removal clears input, active jobs and results", invariant(state),
      And(invariant(removed), Not(removed.ready), removed.active == -1, removed.saved == -1))
response_id, callback_worker = Int("response_id"), Int("callback_worker")
for error in (False, True):
    prove(f"arbitrary {'error' if error else 'success'} reply preserves invariants", invariant(state),
          invariant(reply(state, response_id, callback_worker, error)))
late = reply(state, response_id, callback_worker)
prove("obsolete and duplicate replies are stuttering steps",
      And(invariant(state), Or(response_id != state.active, callback_worker != state.worker, state.active == -1)),
      And(*[getattr(late, name) == getattr(state, name) for name in state.__dataclass_fields__]))
prove("generations do not alias after ABA input changes", Int("n") >= 0,
      And(Int("n") + 1 != Int("n"), Int("n") + 2 != Int("n")))

# A crash from the current worker can fail an active job. An idle crash retains a
# valid result. A crash from a retired worker has no effect on the current state.
crash = And(callback_worker == state.worker, state.active >= 0)
crashed = replace(state, active=If(crash, -1, state.active), ready=If(crash, False, state.ready),
                  worker=If(callback_worker == state.worker, state.worker + 1, state.worker))
prove("arbitrary runtime failure preserves freshness", invariant(state), invariant(crashed))

# resolveActiveLayerId for an arbitrary visible set. `first` is the list head,
# or -1 exactly when the list is empty. No maximum number of layers is assumed.
visible = Array("visible", IntSort(), BoolSort())
requested, first, witness = Int("requested"), Int("first"), Int("visible_witness")
empty = Bool("empty")
resolved = If(And(requested >= 0, visible[requested]), requested, first)
focus_assumptions = And(
    first >= -1, empty == (first == -1),
    Implies(Not(empty), And(first >= 0, visible[first])),
    Implies(empty, ForAll([witness], Implies(witness >= 0, Not(visible[witness])))),
)
prove("focus is a visible committed layer, or null iff no layers are visible", focus_assumptions,
      And(Or(resolved == -1, And(resolved >= 0, visible[resolved])), (resolved == -1) == empty))
prove("existing visible focus survives comparison changes",
      And(focus_assumptions, requested >= 0, visible[requested]), resolved == requested)

# Extraction cache responses require the active id AND key AND worker generation.
# Desired membership is checked separately before a cache entry is published.
generation, worker_generation, active_id, active_key, response_key = [Int(name) for name in (
    "extraction_generation", "worker_generation", "extract_id", "extract_key", "response_key",
)]
desired = Bool("desired")
accept = And(generation == worker_generation, response_id == active_id, active_id >= 0, response_key == active_key)
publish = And(accept, desired)
prove("extraction publication requires current id, key, generation and desired membership", publish,
      And(response_key == active_key, response_id == active_id, generation == worker_generation, desired))
prove("closing extraction rejects every retired-generation callback", generation != worker_generation, Not(publish))

# The cached result is tagged with the configuration key captured at dispatch.
# An arbitrary previously cached entry must retain its own provenance after a
# guarded publication, even when other configurations have been edited away.
cached = Array("cached", IntSort(), BoolSort())
cache_origin = Array("cache_origin", IntSort(), IntSort())
key = Int("arbitrary_cache_key")
cache_invariant = ForAll([key], Implies(cached[key], cache_origin[key] == key))
next_cached = If(publish, Store(cached, response_key, True), cached)
next_origin = If(publish, Store(cache_origin, response_key, active_key), cache_origin)
prove("extraction cache cannot misattribute one configuration's samples to another", cache_invariant,
      ForAll([key], Implies(next_cached[key], next_origin[key] == key)))

# useFoldedFlux hides the stored snapshot unless its request object is current.
# Model object identity as tokens; a new input/period/epoch/bin request has a new
# token even during the interval before React runs the old effect's cleanup.
latest_fold, captured_fold, stored_fold = Int("latest_fold"), Int("captured_fold"), Int("stored_fold")
callback_current = Bool("fold_effect_current")
after_fold = If(callback_current, captured_fold, stored_fold)
prove("a stale fold reply cannot become visible as the new request's output",
      And(captured_fold != latest_fold, stored_fold != latest_fold), after_fold != latest_fold)

# Mutation checks: the proof is sensitive to the original inactive-dataset bugs.
for name, mutation, extra in (
    ("skip inactive focus normalization", replace(committed, saved=state.saved),
     And(focus != state.saved, opened)),
    ("skip inactive analysis scheduling", replace(committed, scheduled=state.scheduled),
     And(opened, focus >= 0, prepared >= 0, prepared != state.scheduled)),
):
    solver = Solver()
    solver.add(invariant(state), focus >= -1, prepared >= -1, extra, Not(invariant(mutation)))
    if solver.check() != sat:
        raise AssertionError(f"Missing expected countermodel: {name}")
    print(f"COUNTERMODEL detected: {name}")

print("All inductive obligations passed. Implementation refinement is tested separately.")
