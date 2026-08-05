import gymnasium as gym
import argparse
import numpy as np
import time
from stable_baselines3 import PPO

# Import your custom wrappers (ensure these paths match your project structure)
from envs.energy import EnergyOptimizationWrapper
from envs.wind import SuddenWindWrapper
from envs.gravity import GravityModifierWrapper
from envs.terrain import UnevenTerrainBipedalWalker
from envs.limping import DynamicLimpingWrapper 

def main():
    parser = argparse.ArgumentParser(description="Interactive BipedalWalker Testing")
    
    parser.add_argument('--challenge', type=str, required=True, 
                        choices=['baseline', 'energy', 'limp', 'wind', 'gravity', 'terrain'],
                        help="Choose the challenge to run")
    
    # Live adjustable parameters (with default values matching your training phase)
    parser.add_argument('--energy_pen', type=float, default=0.05, help="Energy penalty scale")
    parser.add_argument('--smooth_pen', type=float, default=0.3, help="Smoothness penalty scale")
    parser.add_argument('--wind_force', type=float, default=150.0, help="Maximum wind force in Newtons")
    # FIX: Replaced '%' with 'percent' to prevent argparse formatting errors
    parser.add_argument('--limp_reduction', type=float, default=None, help="Fixed percent reduction for limping (e.g. 0.8 for 80 percent)")
    parser.add_argument('--noise_amp', type=float, default=0.08, help="Terrain noise amplitude")
    parser.add_argument('--gravity_mode', type=str, default="moon", choices=['moon', 'sine'], help="Gravity mode")

    args = parser.parse_args()

    # Enable visual rendering to showcase the agent to the jury/professors
    base_env = gym.make("BipedalWalker-v3", render_mode="human")
    model_path = ""

    # 1. Apply real-time configurations based on terminal input
    if args.challenge == 'energy':
        env = EnergyOptimizationWrapper(base_env, 
                                        smoothness_penalty_scale=args.smooth_pen, 
                                        energy_penalty_scale=args.energy_pen)
        model_path = "./models/efficient_energy_model/final_energy_model.zip"
        print(f"[*] Running Energy Challenge | Energy Pen: {args.energy_pen} | Smooth Pen: {args.smooth_pen}")

    elif args.challenge == 'wind':
        env = SuddenWindWrapper(base_env, min_interval=80, max_interval=120, 
                                min_force=50.0, max_force=args.wind_force)
        model_path = "./models/robust_wind_model/final_wind_model.zip"
        print(f"[*] Running Wind Challenge | Max Force: {args.wind_force} N")

    elif args.challenge == 'limp':
        # If the professor requests a fixed reduction (e.g., exactly 80 percent weakness), this block handles it
        env = DynamicLimpingWrapper(base_env, crippled_joints=[0, 1], std_dev=0.0)
        
        # For live testing, if a fixed number is provided, we temporarily override the action method to disable oscillation
        if args.limp_reduction is not None:
            def static_action(action):
                modified_action = action.copy()
                modified_action[0] *= (1.0 - args.limp_reduction)
                modified_action[1] *= (1.0 - args.limp_reduction)
                return modified_action
            env.action = static_action
            print(f"[*] Running Limp Challenge | STATIC reduction: {args.limp_reduction * 100} percent")
        else:
            print("[*] Running Limp Challenge | DYNAMIC (Sine-Gaussian) reduction")
        model_path = "./models/robust_limp_model/final_limp_model.zip"

    elif args.challenge == 'gravity':
        env = GravityModifierWrapper(base_env, mode=args.gravity_mode)
        model_path = "./models/moon_model/final_moon_model.zip" # Or the model corresponding to sine wave gravity
        print(f"[*] Running Gravity Challenge | Mode: {args.gravity_mode}")

    elif args.challenge == 'terrain':
        # To change the terrain, we must instantiate the environment directly with the new noise amplitude
        env = UnevenTerrainBipedalWalker(noise_amplitude=args.noise_amp, render_mode="human")
        model_path = "./models/robust_terrain_model/final_terrain_model.zip"
        print(f"[*] Running Terrain Challenge | Noise Amplitude: {args.noise_amp}")

    else: # baseline
        env = base_env
        model_path = "./models/best_baseline/best_model.zip"
        print("[*] Running Baseline Model")

    # 2. Load the trained model
    print(f"[*] Loading model from: {model_path}")
    try:
        model = PPO.load(model_path, custom_objects={"render_mode": "human"})
    except Exception as e:
        print(f"[!] Error loading model: {e}")
        return

   # 3. Live Execution Loop (Inference)
    obs, info = env.reset()
    episode_reward = 0.0
    print("\n>>> Simulation Started. Close the window or press Ctrl+C in terminal to stop.")
    
    try:
        while True:
            # deterministic=True ensures the robot executes its best learned policy
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            
            # Adding a slight delay so the robot moves at a realistic speed
            time.sleep(0.01) 
            
            if terminated or truncated:
                print(f"Episode Finished! Total Cumulative Reward: {episode_reward:.2f}")
                obs, info = env.reset()
                episode_reward = 0.0
    except KeyboardInterrupt:
        print("\n[*] Evaluation stopped by user.")
    finally:
        env.close()

if __name__ == '__main__':
    main()