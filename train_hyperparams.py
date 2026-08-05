import os
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from envs.terrain import UnevenTerrainBipedalWalker

def main():
    def make_uneven_env():
        # Use mild noise amplitude to properly test convergence speed 
        # without making the environment impossibly hard at the start.
        return UnevenTerrainBipedalWalker(noise_amplitude=0.08)

    print("Building environment for Hyperparameter Sensitivity Analysis...")
    train_env = make_vec_env(make_uneven_env, n_envs=4)

    # Define 3 different scenarios to generate comparative learning curves
    scenarios = {
        "1_Default_Params": {"ent_coef": 0.0, "learning_rate": 0.0003},
        "2_High_Entropy": {"ent_coef": 0.01, "learning_rate": 0.0003},
        "3_Low_LearningRate": {"ent_coef": 0.0, "learning_rate": 0.00005}
    }

    baseline_model_path = "./models/best_baseline/best_model.zip"

    # Automatically execute all 3 scenarios sequentially
    for run_name, params in scenarios.items():
        print(f"\n==================================================")
        print(f" Starting Training for Scenario: {run_name}")
        print(f" Hyperparameters: {params}")
        print(f"==================================================")

        if os.path.exists(baseline_model_path):
            # Load the baseline model as a common starting point for fair comparison
            model = PPO.load(
                baseline_model_path, 
                env=train_env, 
                device="cpu", 
                tensorboard_log=f"./logs_hyperparams/{run_name}/", # Separate logs for clear TensorBoard graphs
                custom_objects=params
            )
            
            # Train for 500k timesteps (sufficient to show differences in convergence behavior)
            model.learn(total_timesteps=500_000)
            
            # Save the final model for each specific scenario
            model.save(f"./models/hyperparams_analysis/{run_name}_model")
            print(f" Finished training {run_name}")
        else:
            print("Error: Baseline model not found at", baseline_model_path)
            return

    print("\n All 3 scenarios completed successfully! Check TensorBoard.")

if __name__ == '__main__':
    main()