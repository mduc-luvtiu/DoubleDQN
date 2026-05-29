import gymnasium as gym 
import random 
import torch 

from DDQN import QNet 
from ReplayBuffer import ReplayBuffer 



# gym.pprint_registry()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
env = gym.make("CartPole-v1")

# print(env.observation_space.shape[0], env.action_space.n)

state, info = env.reset()
# states = []
# states.append(state) 
# states.append(state)
# # state = torch.FloatTensor(state).unsqueeze(0).to(device)

# states = torch.FloatTensor(states).to(device)

# model = QNet(4, 2) 
# outputs = model.forward(states) 
# print(outputs.shape)

exp = env.step(1)
print(exp)

# state = torch.FloatTensor(state).unsqueeze(0).to(device)

# print(env.action_space.sample())
# print(exp)

# print(state, info)

# print(torch.argmax(state))

# print(random.sample(env.observation_space, ))