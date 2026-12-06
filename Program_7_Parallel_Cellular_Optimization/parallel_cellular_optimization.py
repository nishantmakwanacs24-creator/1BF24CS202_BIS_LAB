import numpy as np
import matplotlib.pyplot as plt
import random
size = 20
forest = np.zeros((size, size), dtype=int)
forest[10, 10] = 1
iterations = 15
fire_probability = 0.7
def update_forest(forest):
    new_forest = forest.copy()
    for i in range(size):
        for j in range(size):
            if forest[i, j] == 1:
                new_forest[i, j] = 2
                for dx, dy in [(-1,0), (1,0), (0,-1), (0,1)]:
                    x = i + dx
                    y = j + dy
                    if 0 <= x < size and 0 <= y < size:
                        if forest[x, y] == 0:
                            if random.random() < fire_probability:
                                new_forest[x, y] = 1
    return new_forest
for t in range(iterations):
    forest = update_forest(forest)
    plt.imshow(forest, cmap='hot')
    plt.title("Wildfire Spread - Iteration " + str(t + 1))
    plt.pause(0.3)
plt.show()
print("Wildfire simulation completed")
print("Burned cells:", np.sum(forest == 2))
print("Currently burning cells:", np.sum(forest == 1))
