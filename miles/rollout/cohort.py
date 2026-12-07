"""The rollouts of ``train_async.py`` under --opd-cohort-overlap: the driver starts a rollout's students once the
previous rollout's students are done and its update is published, while the previous rollout's teacher work goes on;
the teacher work of a rollout starts only once the previous rollout's has ended, or, on teachers that admit by tokens,
goes after the previous rollout's waiting teacher work."""

import asyncio
from contextvars import ContextVar


class Cohort:
    """Training rollout ``rollout_id``: each source it drew reports when it is back from its student, and its teacher
    work waits for ``teacher_gate``, the previous rollout's ``teacher_done``, or, with token budgets, ranks by
    ``rollout_id``."""

    def __init__(self, rollout_id: int, early_next: int = 0) -> None:
        loop = asyncio.get_running_loop()
        self.rollout_id, self.drawn, self.teacher_gate, self.early_next = rollout_id, 0, None, early_next
        # the sample indices back from their students
        self.reported: set[int] = set()
        self.students_back, self.students_done, self.teacher_done = (loop.create_future() for _ in range(3))

    def student_done(self, index: int) -> None:
        """Sample ``index`` is back from its student; once its generate function reported it, as when its agent
        ended, the report after it returns counts no more."""
        self.reported.add(index)
        if len(self.reported) == self.drawn and not self.students_back.done():
            self.students_back.set_result(None)
        if self.early_next and self.drawn - len(self.reported) <= self.early_next and not self.students_done.done():
            # --opd-early-next-cohort: the student phase ends without the abort, as the sources still at their students
            # go on on the next update and the rollout after it may start beside them
            self.students_done.set_result(None)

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
