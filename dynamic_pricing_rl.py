'''
This single script:
Defines the environment
Trains an RL agent
Prints learning results
'''

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3 import DQN
import matplotlib.pyplot as plt

# -----------------------------
# Custom Pricing Environment
# -----------------------------
class DynamicPricingEnv(gym.Env):
    def __init__(self):
        super().__init__()

        # Price range
        self.min_price = 5
        self.max_price = 15

        # Initial price
        self.price = 13

        # Actions: decrease, keep same, increase
        self.action_space = spaces.Discrete(3) #keep same , decrease , increase

        # Observation: current price (normalized)
        #The agent only observes current price, normalized between 0 and 1.
        self.observation_space = spaces.Box(
            low=np.array([0.0]),
            high=np.array([1.0]),
            dtype=np.float32
        )

        #Each episode lasts for 50 steps.
        self.step_count = 0
        self.max_steps = 50

    #Called when a new episode begins.
    def reset(self, seed=None, options=None):
        #Called when a new episode begins.
        self.price = 10
        self.step_count = 0
        #Resets price and step counter.
        return self._get_obs(), {}

    #Runs one step of the environment based on the agent’s action.
    def step(self, action):
        # Adjust price
        if action == 0:
            self.price -= 1
        elif action == 2:
            self.price += 1

        # Keep price in bounds
        self.price = np.clip(self.price, self.min_price, self.max_price)

        # Demand model (simple & intuitive)
        # Higher price → lower demand
        # Simple and intuitive relationship.
        base_demand = 20
        demand = max(0, base_demand - self.price)

        #Adds randomness to simulate real customer behavior.
        demand += np.random.randint(-2, 3)  # noise

        # Revenue
        # Reward = money earned
        # This is what the agent tries to maximize.
        revenue = self.price * demand
        reward = revenue

        # Ends the episode after 50 steps.
        self.step_count += 1
        done = self.step_count >= self.max_steps

        '''
        Standard Gym return:
        next state
        reward
        episode finished?
        truncated? (not used)
        info (empty)
        '''
        return self._get_obs(), reward, done, False, {}

    #Builds the observation sent to the agent.
    def _get_obs(self):
        # Normalize price. Normalizes price into [0, 1] so learning is stable.
        return np.array(
            [(self.price - self.min_price) / (self.max_price - self.min_price)],
            dtype=np.float32
        )

# -----------------------------
# Train the RL Agent
# -----------------------------
env = DynamicPricingEnv() #Creates the environment instance.

'''
What this means (simply):
Uses a small neural network (MlpPolicy)
Learns from past experiences (replay buffer)
Discounts future rewards slightly (gamma)
'''
model = DQN(
    "MlpPolicy",
    env,
    learning_rate=0.001,
    buffer_size=5000,
    learning_starts=100,
    batch_size=32,
    gamma=0.95,
    verbose=1,
)

#The agent interacts with the environment 10,000 times and learns pricing behavior.
model.learn(total_timesteps=10000)

# -----------------------------
# Test the Trained Agent
# -----------------------------
# obs, _ = env.reset() #Start a fresh episode and track revenue.
# total_reward = 0
#
# for _ in range(50):
#     action, _ = model.predict(obs, deterministic=True) #Agent chooses the best learned action.
#     obs, reward, done, _, _ = env.step(action)
#     total_reward += reward
#
# print("Total revenue after training:", total_reward) #Applies action and accumulates revenue.

# -----------------------------
# Test and Plot
# -----------------------------

# -----------------------------
# Test the Trained Agent + Plot
# -----------------------------
obs, _ = env.reset()

prices = []
revenues = []

for _ in range(50):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, _, _ = env.step(action)

    prices.append(env.price)
    revenues.append(reward)

    if done:
        break

# -----------------------------
# Plot Price Over Time
# -----------------------------
plt.figure()
plt.plot(prices)
plt.xlabel("Time Step")
plt.ylabel("Price")
plt.title("Price Adjustment Over Time")
plt.show()

# -----------------------------
# Plot Revenue Over Time
# -----------------------------
plt.figure()
plt.plot(revenues)
plt.xlabel("Time Step")
plt.ylabel("Revenue")
plt.title("Revenue Over Time")
plt.show()
