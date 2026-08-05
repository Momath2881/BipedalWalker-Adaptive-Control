import gymnasium as gym
import os
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold

def main():
    # Stopping condition: Stop training when reaching an average reward of 300
    callback_on_best = StopTrainingOnRewardThreshold(reward_threshold=300, verbose=1)

    # Evaluate the agent over 100 consecutive episodes
    eval_env = make_vec_env("BipedalWalker-v3", n_envs=1)
    eval_callback = EvalCallback(
        eval_env,
        callback_on_new_best=callback_on_best,
        n_eval_episodes=100,      
        eval_freq=10000,          
        best_model_save_path='./models/best_baseline/',
        verbose=1
    )

    # PPO algorithm hyperparameters tailored for continuous action spaces
    ppo_hyperparams = {
        "learning_rate": 3e-4,     
        "n_steps": 2048,           
        "batch_size": 64,          
        "n_epochs": 10,            
        "gamma": 0.99,             
        "gae_lambda": 0.95,        
        "clip_range": 0.2,         
        "ent_coef": 0.001,         
        "policy_kwargs": dict(net_arch=dict(pi=[256, 256], vf=[256, 256]))
    }

    # Create 4 parallel environments for faster data collection using CPU cores
    train_env = make_vec_env("BipedalWalker-v3", n_envs=4)
    
    # Path to the model saved automatically by EvalCallback
    model_path = "./models/best_baseline/best_model.zip"

    # --- Check if a previous model exists to resume training ---
    if os.path.exists(model_path):
        print("Saved model found! Resuming training from the last checkpoint...")
        # Load the previous model and attach the training environment to it
        model = PPO.load(model_path, env=train_env, device="cpu", tensorboard_log="./logs/")
    else:
        print("No saved model found. Starting training from scratch...")
        model = PPO("MlpPolicy", train_env, verbose=1, tensorboard_log="./logs/", device="cpu", **ppo_hyperparams)

    # reset_num_timesteps=False ensures TensorBoard logs continue smoothly from the previous step count
    model.learn(total_timesteps=3_000_000, callback=eval_callback, reset_num_timesteps=False)
    
    # Save the final model when training is completely finished
    model.save("./models/final_bipedal_model")
    print("Training completed successfully.")

if __name__ == '__main__':
    main()