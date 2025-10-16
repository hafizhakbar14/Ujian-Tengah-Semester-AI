import torch
import numpy as np
import pygame
from rocket_env import SimpleRocketEnv

# === DQN Model (harus sama dengan model waktu training) ===
class QNetwork(torch.nn.Module):
    def __init__(self, state_dim, action_dim):
        super(QNetwork, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, 256)
        self.fc2 = torch.nn.Linear(256, 128)
        self.out = torch.nn.Linear(128, action_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.out(x)

# === Load trained model ===
def load_model(path, state_dim, action_dim, device):
    model = QNetwork(state_dim, action_dim).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model

# === Run trained agent visually ===
def watch_agent(model_path="trained_dqn.pth", episodes=5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = SimpleRocketEnv(render_mode="human")
    state_dim = len(env._normalizer())
    action_dim = env.action_space.n

    model = load_model(model_path, state_dim, action_dim, device)
    print("🎥 Watching trained rocket agent... (press X on window to exit)")

    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0
        steps = 0

        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    env.close()
                    print("❌ Window closed by user.")
                    return

            state_tensor = torch.FloatTensor(state).to(device)
            with torch.no_grad():
                q_vals = model(state_tensor)
                action = q_vals.argmax().item()

            next_state, reward, done, truncated, _ = env.step(action)
            state = next_state
            total_reward += reward
            steps += 1
            env.render()

        print(f"Episode {ep+1}: Reward = {total_reward:.2f}, Steps = {steps}")

    env.close()
    print("✅ Simulation finished!")

if __name__ == "__main__":
    watch_agent()
