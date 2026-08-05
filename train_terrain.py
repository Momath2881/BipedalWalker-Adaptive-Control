import os
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback

# Import the uneven terrain wrapper
from envs.terrain import UnevenTerrainBipedalWalker

def main():
    def make_uneven_env():
        # --- FIX 1: Curriculum Learning ---
        # Reduced noise amplitude from 0.15 to 0.08 for the training phase.
        # This creates mild bumps so the agent learns to use LIDAR without instantly falling.
        return UnevenTerrainBipedalWalker(noise_amplitude=0.08)

    print("Building moderately uneven terrain for initial LIDAR adaptation...")
    train_env = make_vec_env(make_uneven_env, n_envs=4)
    eval_env = make_vec_env(make_uneven_env, n_envs=1)
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path='./models/robust_terrain_model/',
        n_eval_episodes=50,
        eval_freq=10000,
        verbose=1
    )

    baseline_model_path = "./models/best_baseline/best_model.zip"
    if os.path.exists(baseline_model_path):
        print(f"Loading baseline model from: {baseline_model_path}")
        
        # --- FIX 2: Hyperparameter Tuning for Exploration ---
        # ent_coef=0.01: Forces the robot to try new joint angles instead of repeating old habits.
        # learning_rate=0.0001: Slightly slower learning rate to prevent catastrophic unlearning.
        model = PPO.load(
            baseline_model_path, 
            env=train_env, 
            device="cpu", 
            tensorboard_log="./logs_terrain/",
            custom_objects={"ent_coef": 0.01, "learning_rate": 0.0001}
        )
    else:
        print("Error: Baseline model not found!")
        return

    # Increased timesteps to give the robot enough time to perfect the LIDAR-leg coordination
    print("Starting fine-tuning with forced exploration (Entropy)...")
    model.learn(total_timesteps=1_500_000, callback=eval_callback)

    model.save("./models/robust_terrain_model/final_terrain_model")
    print("Terrain adaptation training completed successfully.")

if __name__ == '__main__':
    main()