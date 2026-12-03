"""The rollouts of ``train_async.py`` under --opd-cohort-overlap: the driver starts a rollout's students once the
previous rollout's students are done and its update is published, while the previous rollout's teacher work goes on;
the teacher work of a rollout starts only once the previous rollout's has ended."""

import asyncio
from contextvars import ContextVar


class Cohort:
    """One training rollout: each source it drew reports when it is back from its student, and its teacher work waits
    for ``teacher_gate``, the previous rollout's ``teacher_done``."""

    def __init__(self) -> None:
        loop = asyncio.get_running_loop()
        self.drawn, self.reported, self.teacher_gate = 0, 0, None
        self.students_back, self.students_done, self.teacher_done = (loop.create_future() for _ in range(3))

    def student_done(self) -> None:
        self.reported += 1
        if self.reported == self.drawn and not self.students_back.done():
            self.students_back.set_result(None)

    def end(self, error: BaseException | None = None) -> None:
        """Ends what the rollout left open: on its error, raised to whoever waits for it."""
        for future in (self.students_done, self.teacher_done):
            if future.done():
                continue
            if error is None:
                future.set_result(None)
            else:
                future.set_exception(error)


# the rollout whose generation runs in this context, set by the rollout executor
COHORT: ContextVar[Cohort | None] = ContextVar("cohort", default=None)
