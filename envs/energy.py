import gymnasium as gym
import numpy as np

class EnergyOptimizationWrapper(gym.Wrapper):
    """
    Wrapper for Challenge 3: Energy Optimization and Smoothness.
    Heavily penalizes jerky, sudden movements by tracking the difference 
    between consecutive actions, forcing the robot to move fluidly.
    """
    def __init__(self, env, smoothness_penalty_scale=2.5, energy_penalty_scale=0.5):
        super().__init__(env)
        # Scale for penalizing sudden changes in movement (jerkiness)
        self.smoothness_penalty_scale = smoothness_penalty_scale
        # Scale for penalizing the sheer amount of power used
        self.energy_penalty_scale = energy_penalty_scale
        # Variable to store the action taken in the previous step
        self.previous_action = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Initialize the previous action as an array of zeros at the start of an episode
        self.previous_action = np.zeros(self.env.action_space.shape)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # 1. Calculate smoothness penalty (difference between current and previous action)
        # Matches the formula: Sum of differences in consecutive steps
        action_diff = np.sum(np.abs(action - self.previous_action))
        smoothness_penalty = self.smoothness_penalty_scale * action_diff
        
        # 2. Calculate raw energy penalty (magnitude of the action itself)
        energy_penalty = self.energy_penalty_scale * np.sum(np.abs(action))
        
        # 3. Apply the combined penalties to the original reward
        modified_reward = reward - smoothness_penalty - energy_penalty
        
        # 4. Update the previous action for the next mathematical comparison
        self.previous_action = action.copy()
        
        return obs, modified_reward, terminated, truncated, info