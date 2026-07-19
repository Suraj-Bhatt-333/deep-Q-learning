# Deep Q-Learning Snake AI

### CODTECH Internship - Machine Learning Project

**Company** : CODTECH IT SOLUTIONS

**Name** : Suraj Bhatt

**Intern ID** : CITS6462

**Domain** : Machine Learning

**Duration** : 4 Weeks

**Mentor** : Neela Santhosh Kumar


This repository implements a Deep Q-Network (DQN) agent that learns to play the classic Snake game using reinforcement learning.

The project includes a simple Snake environment built with `pygame`, a TensorFlow neural network policy, experience replay, and a target network for more stable training.

## Repository Structure

- `train.py` - Main training loop. Runs episodes of the Snake game, collects experience, updates the DQN agent, and saves weights.
- `agent.py` - DQN agent implementation with replay memory, epsilon-greedy action selection, and target network updates.
- `model.py` - TensorFlow model definition used by the DQN agent.
- `game.py` - Snake game environment and game logic built with `pygame`.
- `helper.py` - Training plot helper to visualize score and mean score during training.
- `save_state.py` - Example script showing how to load weights and save a model state / memory snapshot.
- `requirement.txt` - Python package dependencies.
- `model.weights.h5` and `model_final.weights.h5` - Saved model weights generated during training.

## Requirements

Install the required Python packages:

```powershell
python -m pip install -r requirement.txt
```

Minimum dependencies:

- `pygame>=2.1.0`
- `tensorflow>=2.8.0`
- `matplotlib>=3.5.0`
- `numpy>=1.21.0`

## Running Training

Start training with:

```powershell
python train.py
```

During training, the agent will:

- play Snake episodes
- build state vectors from the game environment
- select actions with an epsilon-greedy policy
- remember experiences in replay memory
- train on mini-batches with the DQN algorithm
- update a target network periodically
- save weights when a new record score is reached

The script also plots episode scores and mean scores as training progresses.

## Headless / No-GUI Mode

If you need to train on a machine without a display, you can run in headless mode by changing the `SnakeGameAI` initializer in `train.py` to:

```python
game = SnakeGameAI(headless=True)
```

This disables the `pygame` display while still running the game logic.

## Model Weights

The repo includes saved weight files:

- `model.weights.h5`
- `model_final.weights.h5`

These can be loaded into a `DQNAgent` instance with:

```python
from agent import DQNAgent
agent = DQNAgent()
agent.load('model.weights.h5')
```

## Customization

The agent uses an 11-dimensional state representation consisting of:

- danger straight, right, left
- current movement direction
- food location relative to the snake head

The action space is encoded as three possible moves:

- straight
- right
- left

Adjust the network architecture in `model.py`, replay parameters in `agent.py`, or game settings in `game.py` to experiment with different training behavior.

## Notes

- `save_state.py` is provided as an example of loading saved weights and writing a replay memory snapshot.
- The training loop currently saves the best model during training and also saves a final weights file at the end.
- If you want to use this project for evaluation only, load saved weights and implement a separate inference loop that calls `agent.act()`.

## License

This repository does not contain an explicit license file. Use and modify the code according to your own needs and local policies.
