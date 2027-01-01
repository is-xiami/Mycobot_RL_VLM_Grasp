"""Drop-in curriculum environment with selectable arm servo for simulation."""

from .curriculum import CurriculumEnv
from ..control.torque import ArmServo


class ControlledEnv(CurriculumEnv):
    def __init__(self, cfg, *, servo, weights=None, course="place"):
        super().__init__(cfg, course=course)
        self.servo = ArmServo(self.mj, servo, weights)

    def reset(self, *, seed=None, options=None):
        # Always settle the identical scene with the original servo.
        self.servo.restore()
        obs, info = super().reset(seed=seed, options=options)
        self.servo.begin(self.physics_steps)
        return obs, info

    def _execute_segment(self, old_q, old_grip):
        if self.servo.mode == "pd":
            return super()._execute_segment(old_q, old_grip)
        self.servo.execute(self, old_q, old_grip)
