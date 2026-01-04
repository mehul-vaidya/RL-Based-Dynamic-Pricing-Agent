## An RL agent learns to adjust product prices to maximize revenue based on demand response.
### “I built a reinforcement learning agent that dynamically adjusts product prices based on observed demand.
### The environment simulates customer response to price changes, and the agent learns to maximize revenue over time. 
### I compared it against a static pricing strategy and showed improved revenue.”

### “Implemented a reinforcement learning–based dynamic pricing agent using a custom Gym environment and DQN.”

#### RL Formulation (Simple)
- State [current_price, recent_sales]

#### Actions
- Decrease price
- Keep price same
- Increase price

#### Reward
- reward = price × units_sold

####  Environment Logic (Plain English)
- Agent sets a price
- Demand responds (higher price → lower demand)
- Revenue is calculated
- Agent learns which price adjustments work best
- That’s it.


#### Plots 
![img.png](img.png)
![img_1.png](img_1.png)

- explaination: 👉 The agent learned that price = 10 is already optimal, so it stopped changing it.
![img_2.png](img_2.png)

- Why is Revenue jumping up and down?
- Because of this line (intentional):
- demand += np.random.randint(-2, 3)