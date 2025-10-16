from rocket_env import SimpleRocketEnv
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import matplotlib.pyplot as plt

# === Hyperparameters ===
LR = 1e-4
GAMMA = 0.99
BATCH_SIZE = 64
MEMORY_SIZE = 20000
EPISODES = 3000
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 0.998
TARGET_UPDATE = 100
RENDER = False  # ❌ jangan render biar cepat

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === Q-Network ===
class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.out = nn.Linear(128, action_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.out(x)

# === Replay Buffer ===
class ReplayBuffer:
    def __init__(self, capacity=MEMORY_SIZE):
        self.buffer = deque(maxlen=capacity)

    def push(self, s, a, r, s2, d):
        self.buffer.append((s, a, r, s2, d))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s2, d = map(np.array, zip(*batch))
        return (
            torch.FloatTensor(s).to(device),
            torch.LongTensor(a).to(device),
            torch.FloatTensor(r).to(device),
            torch.FloatTensor(s2).to(device),
            torch.FloatTensor(d).to(device)
        )

    def __len__(self):
        return len(self.buffer)

# === Setup Environment ===
env = SimpleRocketEnv(render_mode="human" if RENDER else None)
state_dim = len(env._normalizer())
action_dim = env.action_space.n

policy_net = QNetwork(state_dim, action_dim).to(device)
target_net = QNetwork(state_dim, action_dim).to(device)
target_net.load_state_dict(policy_net.state_dict())
optimizer = optim.Adam(policy_net.parameters(), lr=LR)
memory = ReplayBuffer()

epsilon = EPS_START
rewards_history = []

# === Training Loop ===
for ep in range(EPISODES):
    state, _ = env.reset()
    state = torch.FloatTensor(state).to(device)
    total_reward = 0
    done = False

    while not done:
        if random.random() < epsilon:
            action = random.randrange(action_dim)
        else:
            with torch.no_grad():
                q_values = policy_net(state)
                action = q_values.argmax().item()

        next_state, reward, done, truncated, _ = env.step(action)
        next_state_tensor = torch.FloatTensor(next_state).to(device)
        memory.push(state.cpu().numpy(), action, reward, next_state, done)
        state = next_state_tensor
        total_reward += reward

        # Train network
        if len(memory) > BATCH_SIZE:
            s, a, r, s2, d = memory.sample(BATCH_SIZE)
            q_vals = policy_net(s).gather(1, a.unsqueeze(1)).squeeze(1)
            next_q = target_net(s2).max(1)[0].detach()
            expected = r + GAMMA * next_q * (1 - d)
            loss = nn.SmoothL1Loss()(q_vals, expected)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # Soft update target network
    for target_param, local_param in zip(target_net.parameters(), policy_net.parameters()):
        target_param.data.copy_(0.995 * target_param.data + 0.005 * local_param.data)

    epsilon = max(EPS_END, epsilon * EPS_DECAY)
    rewards_history.append(total_reward)

    print(f"Episode {ep:4d} | Reward: {total_reward:8.2f} | Epsilon: {epsilon:.3f}")

env.close()

# === Save model ===
torch.save(policy_net.state_dict(), "trained_dqn.pth")

# === Plot reward progress ===
plt.plot(rewards_history)
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("Rocket DQN Training Progress")
plt.show()
