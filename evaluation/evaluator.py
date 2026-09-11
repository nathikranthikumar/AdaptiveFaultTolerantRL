import numpy as np

from stable_baselines3 import PPO

from environments.quadruped_env import QuadrupedEnv

from evaluation.paper_metrics import PaperMetrics

class Evaluator:

    def __init__(
        self,
        model_path,
        episodes=30,
    ):

        self.model_path = model_path

        self.episodes = episodes

        self.model = PPO.load(model_path)
        
        self.env = QuadrupedEnv(
            randomize_faults=False
        )
    def create_metrics(self):

        return PaperMetrics()
        
    def evaluate(
        self,
        scenario,
    ):
