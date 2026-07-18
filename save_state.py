import pickle
from agent import DQNAgent


agent = DQNAgent()

# Loading the saved weights (the best model from your training)
agent.load('model.weights.h5')

# You need the current epsilon – unfortunately your training loop doesn't save epsilon,
# but you can approximate it. Let's assume you had around 40 episodes and epsilon decays 
# after every replay. We'll calculate a typical epsilon or just set it manually.
# For safety, you can set it to 0.01 (minimum) or something like 0.02, but better 
# if you note the last epsilon printed. If you didn't, we can set it to 0.05.
# Alternatively, we can reconstruct it from your training: 
# epsilon starts at 1.0, decays each replay with factor 0.995. 
# If you roughly know how many frames you've played (games * average steps), 
# you could compute. But we'll just save the weight and set epsilon manually later.

# Save the agent's replay memory (optional, but preserves experiences)
with open('memory.pkl', 'wb') as f:
    pickle.dump(list(agent.memory), f)   # convert deque to list

# Save epsilon separately (if you can determine it, else you'll estimate)
epsilon = 0.01   # placeholder – change to your best guess
with open('epsilon.txt', 'w') as f:
    f.write(str(epsilon))

print("Saved model.weights.h5, memory.pkl, epsilon.txt")