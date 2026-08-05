import argparse
import gymnasium as gym
from stable_baselines3 import PPO

# Import challenges from the separate files
from envs.limping import DynamicLimpingWrapper
from envs.wind import SuddenWindWrapper
from envs.energy import EnergyOptimizationWrapper
from envs.gravity import GravityModifierWrapper
from envs.terrain import UnevenTerrainBipedalWalker

def main():
    # Define the command-line argument parser
    parser = argparse.ArgumentParser(description="Defense Session Evaluator for BipedalWalker")
    
    # Select the type of challenge environment
    parser.add_argument("--challenge", type=str, choices=["baseline", "limp", "wind", "energy", "gravity", "terrain"], required=True, help="Select the challenge environment you want to test")
    
    # --- FIXED: Added 'terrain' to the choices for model_type ---
    parser.add_argument("--model_type", type=str, choices=["baseline", "wind", "limp", "energy", "gravity", "terrain"], default="baseline", help="Select which trained model to load")
    
    # Adjustable command-line parameters for various challenges
    parser.add_argument("--wind_force", type=float, default=100.0, help="Wind force (for the 'wind' challenge)")
    parser.add_argument("--gravity_mode", type=str, choices=["moon", "sine", "decreasing", "negative"], default="moon", help="Gravity mode (for the 'gravity' challenge)")
    parser.add_argument("--penalty", type=float, default=2.0, help="Energy consumption penalty multiplier (for the 'energy' challenge)")

    args = parser.parse_args()

    # Load the specific model based on your choice
    if args.model_type == "wind":
        model_path = "./models/robust_wind_model/best_model"
        print(f"\n--- Loading ROBUST WIND model to test challenge: {args.challenge.upper()} ---")
    elif args.model_type == "limp":
        model_path = "./models/robust_limp_model/best_model"
        print(f"\n--- Loading ROBUST LIMP model to test challenge: {args.challenge.upper()} ---")
    elif args.model_type == "energy":
        model_path = "./models/efficient_energy_model/best_model"
        print(f"\n--- Loading EFFICIENT ENERGY model to test challenge: {args.challenge.upper()} ---")
    elif args.model_type == "gravity":
        model_path = "./models/robust_gravity_model/best_model"
        print(f"\n--- Loading ROBUST GRAVITY model to test challenge: {args.challenge.upper()} ---")
    # --- FIXED: Added path to load the terrain model ---
    elif args.model_type == "terrain":
        model_path = "./models/robust_terrain_model/best_model"
        print(f"\n--- Loading ROBUST TERRAIN model to test challenge: {args.challenge.upper()} ---")
    else:
        model_path = "./models/best_baseline/best_model"
        print(f"\n--- Loading BASELINE model to test challenge: {args.challenge.upper()} ---")
        
    model = PPO.load(model_path)

    # Build the environment based on the received command-line argument
    if args.challenge == "terrain":
        print("Applying Uneven Terrain with random step noises.")
        env = UnevenTerrainBipedalWalker(render_mode="human", noise_amplitude=0.15)
    else:
        base_env = gym.make("BipedalWalker-v3", render_mode="human")
        
        if args.challenge == "baseline":
            env = base_env
        elif args.challenge == "limp":
            print("Applying Dynamic Limp mode (20%-70% power reduction with Gaussian noise).")
            env = DynamicLimpingWrapper(base_env, crippled_joints=[0, 1], std_dev=0.1)
        elif args.challenge == "wind":
            print(f"Applying Sudden Wind with base force of {args.wind_force} N.")
            env = SuddenWindWrapper(base_env, min_force=args.wind_force, max_force=args.wind_force + 50.0)
        elif args.challenge == "energy":
            print(f"Applying Energy Optimization with penalty scale {args.penalty}.")
            env = EnergyOptimizationWrapper(base_env, smoothness_penalty_scale=0.3, energy_penalty_scale=0.05)
        elif args.challenge == "gravity":
            print(f"Applying Gravity Modifier: {args.gravity_mode} mode.")
            env = GravityModifierWrapper(base_env, mode=args.gravity_mode)

    obs, info = env.reset()
    total_reward = 0
    
    for _ in range(1600):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        if terminated or truncated:
            print(f"\n[Result] Episode finished. Total Reward: {total_reward:.2f}")
            break
            
    env.close()

if __name__ == '__main__':
    main()