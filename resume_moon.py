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
    
    # Setup evaluation to track the agent's final progression
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path='./models/moon_model/',
        n_eval_episodes=50,
        eval_freq=10000,
        verbose=1
    )

    # --- MODIFIED: Load the partially trained Moon model instead of the Earth model ---
    moon_model_path = "./models/moon_model/best_model.zip"
    if os.path.exists(moon_model_path):
        print(f"Loading partially trained Moon model from: {moon_model_path}")
        # Save TensorBoard logs to a new directory to monitor the continuation
        model = PPO.load(moon_model_path, env=train_env, device="cpu", tensorboard_log="./logs_moon_resume/")
    else:
        print("Error: Partially trained Moon model not found!")
        return

    # Continue fine-tuning the model for an additional 1.5 million steps
    print("Resuming adaptation phase on the Moon...")
    model.learn(total_timesteps=1_500_000, callback=eval_callback)

    model.save("./models/moon_model/final_moon_model")
    print("Moon adaptation training completed successfully.")

if __name__ == '__main__':
    main()