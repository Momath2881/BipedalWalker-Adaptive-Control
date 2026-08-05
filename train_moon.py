import os
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback

# Import the gravity modifier wrapper
from envs.gravity import GravityModifierWrapper

def main():
    # Define the environment with Lunar gravity
    def make_moon_env():
        base_env = gym.make("BipedalWalker-v3")
        # Apply the moon gravity mode (constant low gravity)
        return GravityModifierWrapper(base_env, mode="moon")

    print("Creating Lunar gravity environments...")
    # Use 4 parallel environments for faster data collection
    train_env = make_vec_env(make_moon_env, n_envs=4)
    eval_env = make_vec_env(make_moon_env, n_envs=1)
    
    # Setup evaluation to track how quickly the agent adapts to the Moon
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path='./models/moon_model/',
        n_eval_episodes=50,
        eval_freq=10000,
        verbose=1
    )

    # Load the baseline model (trained on Earth)
    baseline_model_path = "./models/best_baseline/best_model.zip"
    if os.path.exists(baseline_model_path):
        print(f"Loading Earth baseline model from: {baseline_model_path}")
        # Save TensorBoard logs to a new directory to analyze the adaptation speed
        model = PPO.load(baseline_model_path, env=train_env, device="cpu", tensorboard_log="./logs_moon/")
    else:
        print("Error: Baseline model not found!")
        return

    # Fine-tune the model to adapt to Moon gravity
    # 500,000 steps are usually more than enough for transfer learning
    print("Starting adaptation phase on the Moon...")
    model.learn(total_timesteps=500_000, callback=eval_callback)

    model.save("./models/moon_model/final_moon_model")
    print("Moon adaptation training completed successfully.")

if __name__ == '__main__':
    main()