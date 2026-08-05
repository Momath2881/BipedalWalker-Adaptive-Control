import os
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback

# Import the newly created Energy/Smoothness Wrapper
from envs.energy import EnergyOptimizationWrapper

def main():
    # Function to create the energy-sensitive environment
    def make_energy_env():
        base_env = gym.make("BipedalWalker-v3")
        # --- MODIFIED: Drastically reduced penalties to prevent "suicide" behavior ---
        # Smoothness penalty from 2.5 down to 0.3
        # Energy penalty from 0.5 down to 0.05
        return EnergyOptimizationWrapper(base_env, smoothness_penalty_scale=0.3, energy_penalty_scale=0.05)

    print("Creating balanced energy optimization environments...")
    # Create 4 parallel environments using CPU cores
    train_env = make_vec_env(make_energy_env, n_envs=4)
    eval_env = make_vec_env(make_energy_env, n_envs=1)
    
    # Setup evaluation callback to save the most fluid and efficient model
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path='./models/efficient_energy_model/',
        n_eval_episodes=50,
        eval_freq=10000,
        verbose=1
    )

    # Load the baseline model that already knows how to walk
    baseline_model_path = "./models/best_baseline/best_model.zip"
    if os.path.exists(baseline_model_path):
        print(f"Loading baseline model from: {baseline_model_path}")
        model = PPO.load(baseline_model_path, env=train_env, device="cpu", tensorboard_log="./logs_energy/")
    else:
        print("Error: Baseline model not found!")
        return

    # Fine-tune the model to learn smoother movements
    print("Starting fine-tuning for Energy and Smoothness Optimization with balanced parameters...")
    model.learn(total_timesteps=1_000_000, callback=eval_callback)

    model.save("./models/efficient_energy_model/final_energy_model")
    print("Energy-efficient model training completed successfully.")

if __name__ == '__main__':
    main()