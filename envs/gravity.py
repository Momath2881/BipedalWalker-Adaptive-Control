import gymnasium as gym
import numpy as np

class GravityModifierWrapper(gym.Wrapper):
    """
    Advanced Wrapper for Challenge 4: Variable Gravity.
    Modifies the underlying Box2D physics engine's gravity dynamically during the episode.
    """
    def __init__(self, env, mode="sine"):
        super().__init__(env)
        self.mode = mode
        self.current_step = 0
        # Standard gravity in Box2D BipedalWalker is (0, -10) along the Y-axis
        self.base_gravity = -10.0

    def step(self, action):
        self.current_step += 1
        
        # Access the core Box2D world engine directly
        world = self.env.unwrapped.world
        
        if self.mode == "sine":
            # Oscillates smoothly between -20 (heavy) and 0 (weightless)
            # sin() function creates a perfect wave over time
            new_y_gravity = self.base_gravity + 10.0 * np.sin(self.current_step / 100.0)
            world.gravity = (0.0, new_y_gravity)
            
        elif self.mode == "decreasing":
            # Gravity gets weaker and weaker over time, approaching zero
            new_y_gravity = max(0.0, self.base_gravity * (1.0 - self.current_step / 1000.0))
            world.gravity = (0.0, new_y_gravity)
            
        elif self.mode == "moon":
            # Static low gravity (Lunar gravity is roughly 1/6th of Earth's)
            world.gravity = (0.0, -1.62)
            
        elif self.mode == "negative":
            # Mostly normal, but occasionally flips upwards (anti-gravity) for a brief burst
            if self.current_step % 400 > 350:
                world.gravity = (0.0, 3.0) # Robot will float up!
            else:
                world.gravity = (0.0, self.base_gravity)

        return self.env.step(action)
        
    def reset(self, **kwargs):
        self.current_step = 0
        obs, info = self.env.reset(**kwargs)
        # Always reset gravity back to standard Earth normal at the start of a new episode
        self.env.unwrapped.world.gravity = (0.0, self.base_gravity)
        return obs, info