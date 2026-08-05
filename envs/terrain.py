import gymnasium as gym
import numpy as np
from Box2D.b2 import polygonShape, fixtureDef

class UnevenTerrainBipedalWalker(gym.Wrapper):
    """
    Challenge 5: Uneven Terrain without Hardcore mode.
    Destroys the default flat terrain and rebuilds it with randomized 
    step noises to force the agent to constantly use LIDAR.
    """
    def __init__(self, render_mode=None, noise_amplitude=0.15):
        base_env = gym.make("BipedalWalker-v3", render_mode=render_mode)
        super().__init__(base_env)
        # Determines how bumpy the terrain will be
        self.noise_amplitude = noise_amplitude

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        unwrapped = self.env.unwrapped
        world = unwrapped.world
        
        # 1. Destroy the default flat terrain bodies from Box2D world
        for body in unwrapped.terrain:
            world.DestroyBody(body)
        unwrapped.terrain = []
        
        # 2. Inject noise into the terrain's Y coordinates
        # We leave the first 3 meters flat so the robot spawns safely
        for i in range(len(unwrapped.terrain_x)):
            if unwrapped.terrain_x[i] > 3.0:
                # Turn smooth hills into random small steps/bumps
                unwrapped.terrain_y[i] += np.random.uniform(-self.noise_amplitude, self.noise_amplitude)
        
        # 3. Rebuild the terrain polygons with the noisy coordinates
        terrain_fixture = fixtureDef(
            shape=polygonShape(),
            density=0.0,
            friction=0.8,
            categoryBits=0x0001,
            maskBits=0xFFFF  # Ensure LIDAR rays hit the ground
        )
        
        for i in range(len(unwrapped.terrain_x) - 1):
            poly = [
                (unwrapped.terrain_x[i], unwrapped.terrain_y[i]),
                (unwrapped.terrain_x[i + 1], unwrapped.terrain_y[i + 1]),
                (unwrapped.terrain_x[i + 1], 0.0),
                (unwrapped.terrain_x[i], 0.0),
            ]
            terrain_fixture.shape.vertices = poly
            t = world.CreateStaticBody(fixtures=terrain_fixture)
            
            # Apply a distinct green/brown color pattern for the bumpy road
            color = (0.5, 0.4, 0.3) if i % 2 == 0 else (0.4, 0.5, 0.3)
            t.color1 = color
            t.color2 = color
            unwrapped.terrain.append(t)
        
        # 4. Force a LIDAR update step before returning observation
        obs, reward, terminated, truncated, info = self.env.step(np.zeros(4))
        
        return obs, info