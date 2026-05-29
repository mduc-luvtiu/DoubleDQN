import torch 
import torch.nn as nn 
import torch.nn.functional as F 
import torch.autograd as autograd 

import gymnasium as gym 
import numpy as np 
import random 
from collections import deque

from ReplayBuffer import ReplayBuffer

class QNet(nn.Module): 
    def __init__(self, input_dims:int, output_dims:int):
        super(QNet, self).__init__()
        self.input_dims = input_dims 
        self.output_dims = output_dims 
        
        self.fc = nn.Sequential(
            nn.Linear(self.input_dims, 128),
            nn.ReLU(), 
            nn.Linear(128, 256), 
            nn.ReLU(), 
            nn.Linear(256, self.output_dims)
        )
        
    def forward(self, state): 
        return self.fc(state) 
    
class DDQNAgent:
    def __init__(
        self, 
        env: gym.Env, 
        learning_rate: float = 3e-4, 
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01, 
        epsilon_decay: float = 0.9999,
        gamma: float = 0.99, 
        tau: float = 0.01, # Use for Polyak Averaging
        buffer_size: int = 10000 
    ):
        self.env = env 
        
        # Epsilon decay 
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end 
        self.epsilon_decay = epsilon_decay
        
         
        self.learning_rate = learning_rate 
        self.gamma = gamma 
        self.tau = tau 
        self.buffer = ReplayBuffer(max_size=buffer_size) 
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 
        
        self.model = QNet(env.observation_space.shape[0], env.action_space.n).to(self.device)
        self.target_model = QNet(env.observation_space.shape[0], env.action_space.n).to(self.device) 
        # Hard copy:
        for target_param, param in zip(self.target_model.parameters(), self.model.parameters()):
            target_param.data.copy_(param) 
        
        self.optimizer = torch.optim.Adam(self.model.parameters())
        
        self.losses = [] 
        self.epsilons = [] 
        
    def get_action(self, state: list) -> int: # State là list có shape: (4, 1) 
        # Chuyển về tensor với shape: (4, 1)
        state = torch.FloatTensor(state).to(self.device) 
        q_values = self.model.forward(state) 
        
        action = torch.argmax(q_values).item() 
        
        # Trả về giá trị int 
        if random.random() < self.epsilon:
            return self.env.action_space.sample()
        
        return action 
    
    def compute_loss(self, batch):
        states, actions, rewards, next_states, dones = batch 
        
        # Chuyển về dạng Tensor
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(np.array(actions)).to(self.device)
        rewards = torch.FloatTensor(np.array(rewards)).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(np.array(dones)).to(self.device) 
        
        # Resize:
        actions = actions.view(actions.size(0), 1) 
        rewards = rewards.view(rewards.size(0), 1) 
        dones = dones.view(dones.size(0), 1) 
        
        # Qua forward trả về shape: (batch_size, n_action)
        q_cur = self.model.forward(states).gather(dim=1, index=actions)
        
        
        with torch.no_grad(): # Không backprop vào q_target
            # Action selection  
            q_next = self.model.forward(next_states) 
            best_actions = torch.argmax(q_next, dim=1, keepdim=True)
            
            # Action evaluation 
            q_target_next = self.target_model.forward(next_states).gather(dim=1, index=best_actions) 
            
            # r + gamma * Q'(next_state, argmaxQ(state, action))
            q_expected = rewards + (1 - dones) * self.gamma * q_target_next
        
        # Loss
        loss = F.mse_loss(q_cur, q_expected) 
        return loss
         
    def updates(self, batch_size):
        if len(self.buffer) < batch_size:
            return None  
        
        batch = self.buffer.sample(batch_size) 
        loss = self.compute_loss(batch) 
        
        self.optimizer.zero_grad() 
        loss.backward() 
        
        # Tránh explore gradient
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10)
        
        self.optimizer.step() 
        
        # Epsilon decay 
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        
        # Target net update: 
        for target_param, param in zip(self.target_model.parameters(), self.model.parameters()): 
            # Polyak Averagin: variance-reduction technique: soft update, thay vì qua T step update đột ngột, thì sẽ update từ từ từng step 
            target_param.data.copy_(self.tau * param + (1 - self.tau) * target_param)

        loss_val = loss.item() 
        self.losses.append(loss_val)
        self.epsilons.append(self.epsilon)
