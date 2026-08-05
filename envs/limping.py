import gymnasium as gym
import numpy as np

class DynamicLimpingWrapper(gym.ActionWrapper):
    """
    Advanced Wrapper for Challenge 1: Technical Defect (Limping).
    Reduces the action power of specified joints using a dynamic Gaussian function 
    where the mean slowly drifts between 20% and 70% to simulate a worsening/recovering injury.
    """
    def __init__(self, env, crippled_joints=[0, 1], std_dev=0.1):
        super().__init__(env)
        self.crippled_joints = crippled_joints
        self.std_dev = std_dev
        self.current_step = 0

    def action(self, action):
        self.current_step += 1
        
        # Calculate dynamic mean using sine wave (oscillates between 20% and 70%)
        mean_reduction = 0.45 + 0.25 * np.sin(self.current_step / 2000.0)
        
        # Apply Gaussian noise based on the calculated mean
        reduction_factor = np.random.normal(loc=mean_reduction, scale=self.std_dev)
        reduction_factor = np.clip(reduction_factor, 0.0, 1.0)
        
        # Modify the action array
        modified_action = action.copy()
        for joint in self.crippled_joints:
            modified_action[joint] = modified_action[joint] * (1.0 - reduction_factor)
            
        return modified_action