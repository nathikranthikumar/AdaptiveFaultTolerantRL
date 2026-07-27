from abc import ABC, abstractmethod


class BaseRobot(ABC):
    """
    Abstract base class for quadruped robots.
    """

    def __init__(self, model, data):
        self.model = model
        self.data = data

    @abstractmethod
    def reset(self):
        """Reset the robot to its initial state."""
        pass

    @abstractmethod
    def step(self):
        """Advance one simulation step."""
        pass

    @abstractmethod
    def apply_action(self, action):
        """Apply actuator commands."""
        pass

    @abstractmethod
    def get_observation(self):
        """Return the observation vector."""
        pass
