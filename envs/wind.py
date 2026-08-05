import gymnasium as gym
import numpy as np

class SuddenWindWrapper(gym.Wrapper):
    """
    Wrapper to simulate sudden horizontal wind gusts (Challenge 2).
    It applies a strong horizontal force to the robot's main hull at random intervals.
    """
    def __init__(self, env, min_interval=50, max_interval=150, min_force=50.0, max_force=150.0):
        """
        Initialize the SuddenWindWrapper.
        
        Args:
            env: The standard Gymnasium environment.
            min_interval: Minimum timesteps between wind gusts.
            max_interval: Maximum timesteps between wind gusts.
            min_force: Minimum absolute force of the wind in Newtons.
            max_force: Maximum absolute force of the wind in Newtons.
        """
        super().__init__(env)
        self.min_interval = min_interval
        self.max_interval = max_interval
        self.min_force = min_force
        self.max_force = max_force
        
        # Initialize the counter for the first wind gust
        self.steps_until_wind = self._sample_interval()

    def _sample_interval(self):
        """Returns a random number of steps to wait before the next gust."""
        return np.random.randint(self.min_interval, self.max_interval + 1)

    def _apply_sudden_wind(self):
        """Applies a random horizontal force to the robot's central hull using Box2D."""
        # Ensure the environment has a 'hull' attribute (the main body of the BipedalWalker)
        if hasattr(self.unwrapped, 'hull'):
            # Randomly choose wind direction: -1.0 (push to the left) or 1.0 (push to the right)
            direction = np.random.choice([-1.0, 1.0])
            
            # Sample the magnitude of the force
            force_magnitude = np.random.uniform(self.min_force, self.max_force)
            
            # Calculate final horizontal force vector (X-axis only)
            wind_force_x = direction * force_magnitude
            
            # Apply the force to the center of the robot's hull
            # The second argument 'True' wakes up the body if Box2D has put it to sleep
            self.unwrapped.hull.ApplyForceToCenter((wind_force_x, 0.0), True)
            
            # Optional: You can uncomment the line below to print a log in the terminal during defense
            # print(f"[WIND GUST] Applied {wind_force_x:.2f} N horizontal force!")

    def step(self, action):
        """
        Advance the environment by one step and apply wind if the countdown reaches zero.
        """
        self.steps_until_wind -= 1
        
        # Check if it's time to apply the sudden wind
        if self.steps_until_wind <= 0:
            self._apply_sudden_wind()
            # Reset the counter for the next random gust
            self.steps_until_wind = self._sample_interval()

        # Execute the standard step function
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        """
        Reset the environment and the wind countdown timer.
        """
        self.steps_until_wind = self._sample_interval()
        return self.env.reset(**kwargs)