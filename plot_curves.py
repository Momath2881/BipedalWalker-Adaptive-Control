import numpy as np
import matplotlib.pyplot as plt
import os

def plot_learning_curves():
    challenges = {
        "Baseline (Flat)": "./models/best_baseline/evaluations.npz",
        "Limping Joint": "./models/robust_limp_model/evaluations.npz",
        "Sudden Wind": "./models/robust_wind_model/evaluations.npz",
        "Energy Penalty": "./models/efficient_energy_model/evaluations.npz",
        "Modified Gravity": "./models/robust_gravity_model/evaluations.npz",
        "Uneven Terrain": "./models/robust_terrain_model/evaluations.npz"
    }

    plt.figure(figsize=(12, 7))
    
    colors = ['black', 'red', 'blue', 'green', 'purple', 'orange']

    for (name, path), color in zip(challenges.items(), colors):
        if os.path.exists(path):
            data = np.load(path)
            timesteps = data['timesteps']
            mean_rewards = np.mean(data['results'], axis=1)
            
            plt.plot(timesteps, mean_rewards, label=name, color=color, linewidth=2)
        else:
            print(f"Warning: File not found for {name} -> {path}")

    plt.title("Learning Curve Comparison: Standard vs. 5 Challenge Environments", fontsize=16, fontweight='bold')
    plt.xlabel("Training Timesteps", fontsize=14)
    plt.ylabel("Average Episodic Reward", fontsize=14)
    plt.axhline(y=300, color='gray', linestyle='--', alpha=0.7, label='Solved Threshold (300)')
    plt.legend(fontsize=12, loc='lower right')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    plt.savefig("learning_curves_comparison.png", dpi=300)
    print("Plot successfully saved as 'learning_curves_comparison.png'")
    plt.show()

if __name__ == '__main__':
    plot_learning_curves()