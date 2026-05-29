import torch 
import torch.nn as nn 
import torch.nn.functional as F 

import torch 
import torch.nn as nn 
import torch.nn.functional as F 
import torch.autograd as autograd 

import gymnasium as gym 
import numpy as np 
import random 
from collections import deque

from ReplayBuffer import ReplayBuffer 
from DDQN import DDQNAgent 

def training(env: gym.Env, agent: DDQNAgent, max_eps: int, batch_size: int):
    episode_rewards = [] 
    for eps in range(max_eps): 
        state, info = env.reset()
        eps_reward = 0 
        
        while True: 
            action = agent.get_action(state)
            
            next_state, reward, terminated, truncated, _ = env.step(action) 
            done = terminated or truncated 
            
            agent.buffer.push(state, action, reward, next_state, done) 
            eps_reward += reward 
            
            if len(agent.buffer) > batch_size:
                agent.updates(batch_size) 
            
            if done:
                episode_rewards.append(eps_reward) 
                print(f"Episode {eps} - Reward {eps_reward}")
                break 
        
            state = next_state
    return episode_rewards
    
env_id = "CartPole-v1"
MAX_EPISODES = 1000
BATCH_SIZE = 32

env = gym.make(env_id)
agent = DDQNAgent(env)
episode_rewards = training(env, agent, MAX_EPISODES, BATCH_SIZE)