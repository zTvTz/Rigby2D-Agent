import asyncio

from test_execution_controller import (
    controller, run, make_plan, make_step, FakeLoop, FakeResult,
    _make_interrupted_resume_task, _authorize_resume, _resume_controller,
)

class SessionFactory:
    def __init__(self):
        self.sessions = []

    def create_escalation_session(self):
        session = object()
        self.sessions.append(session)
        return session

class Understanding:
    def __init__(self):
        self.seen = []

    async def understand(self, task, *, escalation_session=None, task_id=None):
        self.seen.append((escalation_session, task_id))
        from test_execution_controller import make_task
        return make_task(original_request=task)

class Planner:
    def __init__(self, replanned=None):
        self.seen_plan = []
        self.seen_replan = []
        self.replanned = replanned

    async def plan(self, task, *, escalation_session=None, task_id=None):
        self.seen_plan.append((escalation_session, task_id))
        return make_plan()

    async def replan(self, task, current_plan, feedback, *, current_state=None,
                     escalation_session=None, task_id=None):
        self.seen_replan.append((escalation_session, task_id))
        if self.replanned is None:
            raise RuntimeError("No replan result configured")
        return self.replanned

def attach(instance):
    factory = SessionFactory()
    instance.llm_client = factory
    return factory

def test_run_shares_one_session_across_phases():
    understanding = Understanding()
    planner = Planner()
    captured = []

    def factory(**options):
        captured.append(options)
        return FakeLoop(FakeResult())

    instance, _ = controller(
        understanding=understanding, planner=planner, factory=factory
    )
    sessions = attach(instance)
    report = run(instance.run("Inspect project", task_id="c3-run"))

    assert report.status == "needs_review"
    assert len(sessions.sessions) == 1
    session = sessions.sessions[0]
    assert understanding.seen == [(session, "c3-run")]
    assert planner.seen_plan == [(session, "c3-run")]
    assert captured[0]["escalation_session"] is session
    assert captured[0]["task_id"] == "c3-run"

def test_concurrent_runs_get_independent_sessions():
    understanding = Understanding()
    planner = Planner()
    captured = []

    def factory(**options):
        captured.append(options)
        return FakeLoop(FakeResult())

    instance, _ = controller(
        understanding=understanding, planner=planner, factory=factory
    )
    sessions = attach(instance)

    async def both():
        return await asyncio.gather(
            instance.run("Task A", task_id="c3-a"),
            instance.run("Task B", task_id="c3-b"),
        )

    reports = run(both())
    assert all(r.status == "needs_review" for r in reports)
    assert len(sessions.sessions) == 2
    assert sessions.sessions[0] is not sessions.sessions[1]
    assert {x[0] for x in understanding.seen} == set(sessions.sessions)
    assert {x["escalation_session"] for x in captured} == set(sessions.sessions)

def test_replan_reuses_the_same_session():
    revised = make_plan(
        [make_step("inspect", objective="Alternate inspection")], revision=2
    )
    understanding = Understanding()
    planner = Planner(replanned=revised)
    results = iter([
        FakeResult(status="incomplete", final_message="Incomplete"),
        FakeResult(),
    ])
    captured = []

    def factory(**options):
        captured.append(options)
        return FakeLoop(next(results))

    instance, _ = controller(
        understanding=understanding, planner=planner,
        factory=factory, max_replans=1
    )
    sessions = attach(instance)
    report = run(instance.run("Inspect project", task_id="c3-replan"))

    assert report.replans == 1
    assert report.status == "needs_review"
    session = sessions.sessions[0]
    assert planner.seen_plan == [(session, "c3-replan")]
    assert planner.seen_replan == [(session, "c3-replan")]
    assert all(x["escalation_session"] is session for x in captured)

def test_resume_uses_one_session_after_authorization(tmp_path):
    task, plan, store, task_id, state = _make_interrupted_resume_task(tmp_path)
    _authorize_resume(store, task_id, state)
    instance, loops = _resume_controller(store, FakeResult())
    sessions = attach(instance)

    report = run(instance.resume(task_id))
    assert report.status == "needs_review"
    assert len(sessions.sessions) == 1
    assert len(loops) == 1
    assert loops[0].options["escalation_session"] is sessions.sessions[0]
    assert loops[0].options["task_id"] == task_id
