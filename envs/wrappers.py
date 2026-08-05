import gymnasium as gym

class DefenseBipedalWrapper(gym.Wrapper):
    """
    Wrapper for the defense session to manipulate the physical conditions of the robot's environment.
    """
    def __init__(self, env, wind_force=0.0, energy_penalty_scale=1.0):
        super().__init__(env)
        self.wind_force = wind_force
        self.energy_penalty_scale = energy_penalty_scale

    def step(self, action):
        # Apply wind force to the robot's body
        if self.wind_force != 0.0 and hasattr(self.unwrapped, 'hull'):
            self.unwrapped.hull.ApplyForceToCenter((self.wind_force, 0), True)

        obs, reward, terminated, truncated, info = self.env.step(action)

        # Increase energy consumption penalty to evaluate agent's adaptability
        extra_energy_cost = sum(abs(action)) * 0.00035 
        if self.energy_penalty_scale > 1.0:
            reward -= extra_energy_cost * (self.energy_penalty_scale - 1.0)

        return obs, reward, terminated, truncated, info