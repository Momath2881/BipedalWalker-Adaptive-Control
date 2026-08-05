import argparse
import time
from stable_baselines3 import PPO
from envs.terrain import UnevenTerrainBipedalWalker

def main():
    # Set up CLI arguments for quick switching during the defense session
    parser = argparse.ArgumentParser(description="Evaluate Hyperparameter Sensitivity Models")
    parser.add_argument(
        '--type', 
        type=str, 
        choices=['default', 'entropy', 'low_lr'], 
        required=True,
        help="Choose which model to render: 'default', 'entropy', or 'low_lr'"
    )
    args = parser.parse_args()

    # Paths to the models generated during the hyperparameter training phase
    model_paths = {
        'default': "./models/hyperparams_analysis/1_Default_Params_model",
        'entropy': "./models/hyperparams_analysis/2_High_Entropy_model",
        'low_lr': "./models/hyperparams_analysis/3_Low_LearningRate_model"
    }

    selected_path = model_paths[args.type]
    print(f"\n==================================================")
    print(f" Rendering Model: {args.type.upper()}")
    print(f" Loading from: {selected_path}")
    print(f"==================================================\n")

    # Initialize the environment with human render mode for visual demonstration
    env = UnevenTerrainBipedalWalker(render_mode="human", noise_amplitude=0.15)
    
    try:
        # Load the specified model
        model = PPO.load(selected_path, device="cpu")
    except FileNotFoundError:
        print(f" Error: Model not found at {selected_path}. Did you run the training script?")
        return

    obs, info = env.reset()
    done = False
    truncated = False
    total_reward = 0

    # Execution loop for rendering the agent's behavior
    while not (done or truncated):
        # Predict the next action; deterministic=True ensures consistent evaluation performance
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        
        total_reward += reward
        
        # Add a slight delay to make the robot's movements visually trackable and analyzable
        time.sleep(0.02)  

    print(f" Episode Finished. Total Reward: {total_reward:.2f}")
    
    # Short pause at the end of the episode before closing the window
    time.sleep(1) 
    env.close()

if __name__ == "__main__":
    main()