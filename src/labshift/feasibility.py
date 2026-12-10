"""Sound structural pre-solve infeasibility screening for labshift instances.

Every flag returned by :func:`structural_infeasibilities` mirrors a constraint enforced by
:func:`labshift.checker.check_schedule` that *every* schedule of the instance must violate,
so the check never rejects an instance that admits a feasible schedule. An empty result does
not imply feasibility (resource contention is not analyzed).
"""

from __future__ import annotations

from labshift.checker import Violation
from labshift.models import Instance

STRUCTURAL_KINDS: tuple[str, ...] = (
    "max_wait_lt_transit",
    "zero_capacity_instrument",
    "deadline_lt_chain",
)


def structural_infeasibilities(instance: Instance) -> list[Violation]:
    """Return schedule-independent violations that make ``instance`` provably infeasible.

    Kinds:
      - ``max_wait_lt_transit``: ``max_wait < effective_transfer_time(prev, op)``.
      - ``zero_capacity_instrument``: an op runs on an instrument with capacity 0, or its
        inbound transfer uses ``robot_arm`` while ``robot_arm`` has capacity 0.
      - ``deadline_lt_chain``: ``release + sum(dur) + sum(max(min_wait, eff_transfer))``
        exceeds the job deadline (the chain formula of :mod:`labshift.bounds`).
    """
    violations: list[Violation] = []
    arm_cap = instance.capacities.get("robot_arm")

    for job in instance.jobs:
        chain_end = job.release
        for idx, op in enumerate(job.ops):
            cap = instance.capacities.get(op.instrument, 0)
            if cap <= 0:
                violations.append(
                    Violation(
                        kind="zero_capacity_instrument",
                        message=(
                            f"Job {job.job_id} op {idx} uses instrument '{op.instrument}' "
                            f"with capacity {cap}."
                        ),
                        job_id=job.job_id,
                        op_index=idx,
                        instrument=op.instrument,
                    )
                )

            if idx > 0:
                prev_inst = job.ops[idx - 1].instrument
                eff_t = instance.effective_transfer_time(prev_inst, op)
                if op.max_wait is not None and op.max_wait < eff_t:
                    violations.append(
                        Violation(
                            kind="max_wait_lt_transit",
                            message=(
                                f"Job {job.job_id} op {idx} max_wait {op.max_wait} < "
                                f"transfer time {eff_t} from '{prev_inst}'."
                            ),
                            job_id=job.job_id,
                            op_index=idx,
                            instrument=op.instrument,
                        )
                    )
                if arm_cap is not None and arm_cap <= 0 and instance.uses_robot_arm(prev_inst, op):
                    violations.append(
                        Violation(
                            kind="zero_capacity_instrument",
                            message=(
                                f"Job {job.job_id} op {idx} transfer from '{prev_inst}' needs "
                                f"robot_arm with capacity {arm_cap}."
                            ),
                            job_id=job.job_id,
                            op_index=idx,
                            instrument="robot_arm",
                        )
                    )
                chain_end += max(op.min_wait, eff_t)
            chain_end += op.duration

        if job.ops and job.deadline is not None and chain_end > job.deadline:
            violations.append(
                Violation(
                    kind="deadline_lt_chain",
                    message=(
                        f"Job {job.job_id} earliest possible completion {chain_end} > "
                        f"deadline {job.deadline}."
                    ),
                    job_id=job.job_id,
                    op_index=len(job.ops) - 1,
                    time=chain_end,
                )
            )

    return violations
