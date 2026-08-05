import gymnasium as gym
from stable_baselines3 import PPO
from envs.wrappers import DefenseBipedalWrapper

def main():
    print("Loading the best trained model...")
    # Load the model that successfully passed the 300 reward condition
    trained_model = PPO.load("./models/best_baseline/best_model")
    
    # Using render_mode="human" to see the robot walking in a graphical window
    base_env = gym.make("BipedalWalker-v3", render_mode="human")
    
    # --- Defense Day Settings ---
    # You can change the numbers here as requested by the professor
    wind = -5.0   # Headwind
    penalty = 1.5 # 50% more energy penalty
    print(f"Running environment with wind force: {wind} and energy penalty scale: {penalty}")
    
    defense_env = DefenseBipedalWrapper(base_env, wind_force=wind, energy_penalty_scale=penalty)
    
    obs, info = defense_env.reset()
    total_reward = 0
    
    # Run the test episode
    for _ in range(1600):
        action, _states = trained_model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = defense_env.step(action)
        total_reward += reward
        
        if terminated or truncated:
            print(f"Episode finished. Total reward under unstable conditions: {total_reward:.2f}")
            break
            
    defense_env.close()

if __name__ == '__main__':
    main()