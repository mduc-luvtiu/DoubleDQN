import torch 
import torch.nn as nn 
import torch.nn.functional as F 
import torch.autograd as autograd 

import numpy as np 
import gymnasium as gym 
import random 
from collections import deque 

class ReplayBuffer: 
    def __init__(self, max_size:int = 10000):
        self.max_size = max_size 
        self.replay_buffer = deque(maxlen=max_size) 
        
    def __len__(self):
        return len(self.replay_buffer) 
    
    def push(self, state, action, reward, next_state, done): 
        # state, next_state: (4, ): list, action: int, reward: float, done: bool 
        experience = (state, action, reward, next_state, done)
        self.replay_buffer.append(experience) 
        
    def sample(self, batch_size): 
        state_batch = []
        action_batch = []
        reward_batch = []
        next_state_batch = []
        done_batch = []
        
        batch = random.sample(self.replay_buffer, batch_size) 
        
        for experience in batch:
            state, action, reward, next_state, done = experience
            state_batch.append(state)
            action_batch.append(action)
            reward_batch.append(reward)
            next_state_batch.append(next_state)
            done_batch.append(done)
            
        return (state_batch, action_batch, reward_batch, next_state_batch, done_batch) 
    
