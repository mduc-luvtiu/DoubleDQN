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
import matplotlib.pyplot as plt 
import time 

from ReplayBuffer import ReplayBuffer 
from DDQN import DDQNAgent 

def minibatch_train(env: gym.Env, agent: DDQNAgent, max_eps: int, batch_size: int, verbose_every: int = 50):
    print(f"Bắt đầu training với các chỉ số: Max Episode: {max_eps} - Batch Size: {batch_size}" )
    episode_rewards = [] 
    episode_lengths = []
    
    start_time = time.time()
    for eps in range(max_eps): 
        state, _ = env.reset()
        eps_reward = 0 
        eps_length = 0
        
        while True: 
            action = agent.get_action(state)
            
            next_state, reward, terminated, truncated, _ = env.step(action) 
            done = terminated or truncated 
            
            agent.buffer.push(state, action, reward, next_state, done) 
            
            if len(agent.buffer) > batch_size:
                agent.updates(batch_size) 
            
            if done:
                episode_rewards.append(eps_reward) 
                # print(f"Episode {eps} - Reward {eps_reward}")
                break 
        
            eps_reward += reward 
            eps_length += 1
            state = next_state
        
        episode_rewards.append(eps_reward)
        episode_lengths.append(eps_length) 
        if (eps + 1) % verbose_every == 0: 
            avg_reward = np.mean(episode_rewards[-verbose_every:])
            print(f"Episode {eps+1:4d} | "
                  f"Avg Reward: {avg_reward:6.1f} | "
                  f"ε: {agent.epsilon:.3f} | "
                  f"Buffer: {len(agent.buffer):6d}")
    
    env.close()
    elapsed = time.time() - start_time
    print("Thời gian training:", elapsed)
    return {
        "Episode Reward": episode_rewards, 
        "Episode Lengths": episode_lengths, 
        "Losses": agent.losses, 
        "Epsilons": agent.epsilons, 
        "Elapsed": elapsed
    }
    
# env_id = "CartPole-v1"
# MAX_EPISODES = 1000
# BATCH_SIZE = 32
# VERBOSE_EVERY = 50 

# env = gym.make(env_id)
# agent = DDQNAgent(env)
# results = training(env, agent, MAX_EPISODES, BATCH_SIZE, VERBOSE_EVERY)