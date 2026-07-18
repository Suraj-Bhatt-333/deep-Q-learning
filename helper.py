import os

os.environ.setdefault('MPLBACKEND', 'Agg')

import matplotlib
matplotlib.use(os.environ['MPLBACKEND'], force=True)
import matplotlib.pyplot as plt

plt.ion()


def plot(scores, mean_scores):
    if not scores:
        return

    plt.clf()
    plt.title('Training...')
    plt.xlabel('Number of Games')
    plt.ylabel('Score')
    plt.plot(scores)
    plt.plot(mean_scores)
    plt.ylim(ymin=0)
    plt.text(len(scores) - 1, scores[-1], str(scores[-1]))
    plt.text(len(mean_scores) - 1, mean_scores[-1], str(mean_scores[-1]))

    backend = plt.get_backend().lower()
    if 'agg' not in backend:
        plt.pause(0.1)  # allows plot to update in most backends
    else:
        plt.draw()