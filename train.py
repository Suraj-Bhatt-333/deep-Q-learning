import os
# Set headless mode before importing pygame to avoid needing a display
#os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np
from game import SnakeGameAI, Direction, Point
from agent import DQNAgent
from helper import plot

def get_state(game):
    head = game.snake[0]
    point_l = Point(head.x - 20, head.y)
    point_r = Point(head.x + 20, head.y)
    point_u = Point(head.x, head.y - 20)
    point_d = Point(head.x, head.y + 20)

    dir_l = game.direction == Direction.LEFT
    dir_r = game.direction == Direction.RIGHT
    dir_u = game.direction == Direction.UP
    dir_d = game.direction == Direction.DOWN

    state = [
        # Danger straight
        (dir_r and game.is_collision(point_r)) or
        (dir_l and game.is_collision(point_l)) or
        (dir_u and game.is_collision(point_u)) or
        (dir_d and game.is_collision(point_d)),

        # Danger right
        (dir_u and game.is_collision(point_r)) or
        (dir_d and game.is_collision(point_l)) or
        (dir_l and game.is_collision(point_u)) or
        (dir_r and game.is_collision(point_d)),

        # Danger left
        (dir_d and game.is_collision(point_r)) or
        (dir_u and game.is_collision(point_l)) or
        (dir_r and game.is_collision(point_u)) or
        (dir_l and game.is_collision(point_d)),

        # Move direction
        dir_l,
        dir_r,
        dir_u,
        dir_d,

        # Food location
        game.food.x < game.head.x,  # food left
        game.food.x > game.head.x,  # food right
        game.food.y < game.head.y,  # food up
        game.food.y > game.head.y   # food down
    ]
    return np.array(state, dtype=int)

def train(episodes=200):
    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record = 0
    agent = DQNAgent()
    game = SnakeGameAI(headless=False)

    for episode in range(episodes):
        # get old state
        game.reset()
        state_old = get_state(game)

        while True:
            # get move
            action_index = agent.act(state_old.reshape(1, -1))
            # action one-hot encoding [straight, right, left]
            if action_index == 0:
                action = [1, 0, 0]
            elif action_index == 1:
                action = [0, 1, 0]
            else:
                action = [0, 0, 1]

            # perform move and get new state
            reward, done, score = game.play_step(action)
            state_new = get_state(game)

            # train short memory
            agent.remember(state_old, action_index, reward, state_new, done)

            state_old = state_new

            if done:
                game.reset()
                agent.update_target_model()  # update target network at end of episode

                if score > record:
                    record = score
                    agent.save('model.weights.h5')
                print('Episode', episode, 'Score', score, 'Record:', record)

                plot_scores.append(score)
                total_score += score
                mean_score = total_score / (episode + 1)
                plot_mean_scores.append(mean_score)
                plot(plot_scores, plot_mean_scores)
                break

            # train long memory (experience replay)
            agent.replay(batch_size=32)

    # final save
    agent.save('model.weights.h5')
    agent.save('model_final.weights.h5')
    agent.load('model.weights.h5')

if __name__ == '__main__':
    train()