import os
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback

# Import the custom wrapper designed to apply physical wind forces
from envs.wind import SuddenWindWrapper

def main():
    # 1. Define a function to create the environment matching the project specifications
    def make_wind_env():
        base_env = gym.make("BipedalWalker-v3")
        # Apply sudden wind: roughly every 100 steps (randomized between 80 and 120 steps)
        # Wind force: randomized between 50 and 150 Newtons, applied to the left or right
        return SuddenWindWrapper(base_env, min_interval=80, max_interval=120, min_force=50.0, max_force=150.0)

    print("Creating the stormy training environments...")
    # Use 4 parallel environments to speed up data collection and training
    train_env = make_vec_env(make_wind_env, n_envs=4)

    # Create a single environment for evaluating the agent's progress
    eval_env = make_vec_env(make_wind_env, n_envs=1)
    
    # Callback to periodically evaluate the model and save the best version
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path='./models/robust_wind_model/',
        n_eval_episodes=50,
        eval_freq=10000,
        verbose=1
    )

    # 2. Load the baseline model (the one that successfully solved the flat terrain)
    baseline_model_path = "./models/best_baseline/best_model.zip"
    if os.path.exists(baseline_model_path):
        print(f"Loading baseline model from: {baseline_model_path}")
        # Load the previous model and attach it to the new stormy environment
        model = PPO.load(baseline_model_path, env=train_env, device="cpu", tensorboard_log="./logs_wind/")
    else:
        print("Error: Baseline model not found! Please check the path.")
        return

    # 3. Fine-tuning the model for robustness
    # Usually, 500k to 1 million steps are sufficient to adapt to the new physics
    print("Starting fine-tuning to make the robot robust against the wind...")
    model.learn(total_timesteps=1_000_000, callback=eval_callback)

    # Save the final robust model after training finishes
    model.save("./models/robust_wind_model/final_wind_model")
    print("Wind-resistant model training completed successfully.")

if __name__ == '__main__':
    main()