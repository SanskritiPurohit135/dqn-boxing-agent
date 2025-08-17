import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import matplotlib.pyplot as plt
from collections import deque
import ale_py.env

# Deep Q-Network (the brain of our agent)
class DQN(nn.Module):
    def __init__(self, input_size, output_size):
        super(DQN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, output_size)
        )
    
    def forward(self, x):
        return self.network(x)

# Deep Q-Learning Agent
class DQNAgent:
    def __init__(self, state_size, action_size, learning_rate=0.001):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=10000)
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = learning_rate
        
        self.q_network = DQN(state_size, action_size)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
    
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state):
        if np.random.random() <= self.epsilon:
            return random.randrange(self.action_size)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        q_values = self.q_network(state_tensor)
        return np.argmax(q_values.cpu().data.numpy())

    def replay(self, batch_size=32):
        if len(self.memory) < batch_size:
            return
        
        batch = random.sample(self.memory, batch_size)
        states = torch.FloatTensor([e[0] for e in batch])
        actions = torch.LongTensor([e[1] for e in batch])
        rewards = torch.FloatTensor([e[2] for e in batch])
        next_states = torch.FloatTensor([e[3] for e in batch])
        dones = torch.BoolTensor([e[4] for e in batch])
        
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        next_q_values = self.q_network(next_states).max(1)[0].detach()
        target_q_values = rewards + (0.99 * next_q_values * (~dones))
        
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

def create_environment(render_mode='rgb_array'):
    env = gym.make('ALE/Boxing-v5', render_mode=render_mode)
    return env

def preprocess_state(state):
    gray = np.dot(state[...,:3], [0.2989, 0.5870, 0.1140])
    import cv2
    resized = cv2.resize(gray, (84, 84))
    return resized.flatten()

# Training function
def train_dqn_agent():
    env = create_environment()
    state_size = 84 * 84
    action_size = env.action_space.n
    agent = DQNAgent(state_size, action_size)
    
    episodes = 100
    scores = []
    
    print(f"Starting training for {episodes} episodes...")
    
    for episode in range(episodes):
        state = env.reset()[0]
        state = preprocess_state(state)
        total_reward = 0
        
        for step in range(500):
            action = agent.act(state)
            next_state, reward, done, truncated, info = env.step(action)
            next_state = preprocess_state(next_state)
            
            agent.remember(state, action, reward, next_state, done or truncated)
            state = next_state
            total_reward += reward
            
            if len(agent.memory) > 32:
                agent.replay()
            
            if done or truncated:
                break
        
        scores.append(total_reward)
        print(f"Episode {episode + 1}/{episodes}, Score: {total_reward}, Epsilon: {agent.epsilon:.3f}")
    
    env.close()
    return agent, scores

# Demo function to watch the agent play
def watch_agent_play():
    env = create_environment(render_mode='human')
    state_size = 84 * 84
    action_size = env.action_space.n
    agent = DQNAgent(state_size, action_size)
    
    print("Watching agent play Boxing...")
    print("Close the game window to stop.")
    
    for episode in range(3):
        state = env.reset()[0]
        state = preprocess_state(state)
        total_reward = 0
        
        for step in range(500):
            action = agent.act(state)
            next_state, reward, done, truncated, info = env.step(action)
            next_state = preprocess_state(next_state)
            
            state = next_state
            total_reward += reward
            
            # Add small delay so you can see what's happening
            import time
            time.sleep(0.1)
            
            if done or truncated:
                break
        
        print(f"Episode {episode + 1} finished with score: {total_reward}")
    
    env.close()
    print("Demo completed!")

# Main execution
if __name__ == "__main__":
    print("Complete DQN Agent with learning created successfully!")
    print("Testing Boxing environment...")
    
    # Test environment creation
    test_env = create_environment()
    state = test_env.reset()
    print(f"Environment created! State shape: {state[0].shape}")
    print(f"Action space: {test_env.action_space.n} actions")
    test_env.close()
    print("Environment setup complete!")
    
    print("Training function added! Ready to train the agent!")
    
    # Uncomment the line below to run training
    # trained_agent, training_scores = train_dqn_agent()
    
    # Uncomment the line below to watch the agent play
    # watch_agent_play()