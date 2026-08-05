import os
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback

# Import the newly created dynamic gravity wrapper
from envs.gravity import GravityModifierWrapper

def main():
    # Function to create the variable gravity environment
    def make_gravity_env():
        base_env = gym.make("BipedalWalker-v3")
        # Apply the sine wave mode for oscillating gravity (as requested in the challenge)
        return GravityModifierWrapper(base_env, mode="sine")

    print("Creating dynamic gravity environments...")
    # Use 4 parallel environments for faster data collection
    train_env = make_vec_env(make_gravity_env, n_envs=4)
    eval_env = make_vec_env(make_gravity_env, n_envs=1)
    
    # Callback to save the most gravity-resistant model
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path='./models/robust_gravity_model/',
        n_eval_episodes=50,
        eval_freq=10000,
        verbose=1
    )

    # Load the intelligent baseline model
    baseline_model_path = "./models/best_baseline/best_model.zip"
    if os.path.exists(baseline_model_path):
        print(f"Loading baseline model from: {baseline_model_path}")
        model = PPO.load(baseline_model_path, env=train_env, device="cpu", tensorboard_log="./logs_gravity/")
    else:
        print("Error: Baseline model not found!")
        return

    # Fine-tune the model to adapt to changing physics
    print("Starting fine-tuning for Variable Gravity (Sine Wave)...")
    model.learn(total_timesteps=1_000_000, callback=eval_callback)

    model.save("./models/robust_gravity_model/final_gravity_model")
    print("Gravity-resistant model training completed successfully.")

if __name__ == '__main__':
    main()