import os
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback

class DynamicLimpingWrapper(gym.ActionWrapper):
    """
    Advanced Wrapper for Challenge 1: Technical Defect (Limping).
    Reduces the action power of specified joints using a dynamic Gaussian function 
    where the mean slowly drifts between 20% and 70% to simulate a worsening/recovering injury.
    """
    def __init__(self, env, crippled_joints=[0, 1], std_dev=0.1):
        super().__init__(env)
        # Joints to cripple (0 and 1 are typically the hip and knee of the left/first leg)
        self.crippled_joints = crippled_joints
        # Standard deviation for the Gaussian noise
        self.std_dev = std_dev
        # Step counter to control the slow drift of the mean
        self.current_step = 0

    def action(self, action):
        self.current_step += 1
        
        # 1. Calculate the dynamic mean using a sine wave
        # Sine oscillates between -1 and 1. 
        # 0.45 + (0.25 * sin) smoothly oscillates the mean between 0.20 (20%) and 0.70 (70%)
        mean_reduction = 0.45 + 0.25 * np.sin(self.current_step / 2000.0)
        
        # 2. Apply Gaussian noise based on the calculated mean and fixed std deviation
        reduction_factor = np.random.normal(loc=mean_reduction, scale=self.std_dev)
        
        # Ensure the reduction factor doesn't exceed logical bounds [0, 1]
        reduction_factor = np.clip(reduction_factor, 0.0, 1.0)
        
        # 3. Modify the action array
        modified_action = action.copy()
        for joint in self.crippled_joints:
            # Reduce the selected joint's power
            modified_action[joint] = modified_action[joint] * (1.0 - reduction_factor)
            
        return modified_action

def main():
    # Function to build the dynamically crippled environment
    def make_dynamic_limp_env():
        base_env = gym.make("BipedalWalker-v3")
        # Cripple the left leg (joints 0, 1) with 10% standard deviation for Gaussian noise
        return DynamicLimpingWrapper(base_env, crippled_joints=[0, 1], std_dev=0.1)

    print("Creating dynamic limping environments...")
    # 4 parallel environments for faster training
    train_env = make_vec_env(make_dynamic_limp_env, n_envs=4)
    eval_env = make_vec_env(make_dynamic_limp_env, n_envs=1)
    
    # Callback to save the best performing model in this specific challenge
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path='./models/robust_limp_model/',
        n_eval_episodes=50,
        eval_freq=10000,
        verbose=1
    )

    # Load the baseline golden model
    baseline_model_path = "./models/best_baseline/best_model.zip"
    if os.path.exists(baseline_model_path):
        print(f"Loading baseline model from: {baseline_model_path}")
        model = PPO.load(baseline_model_path, env=train_env, device="cpu", tensorboard_log="./logs_limp/")
    else:
        print("Error: Baseline model not found!")
        return

    # Start Fine-Tuning for the limping challenge
    print("Starting fine-tuning for dynamic leg injury (Limping)...")
    model.learn(total_timesteps=1_000_000, callback=eval_callback)

    model.save("./models/robust_limp_model/final_limp_model")
    print("Limp-resistant model training completed successfully.")

if __name__ == '__main__':
    main()