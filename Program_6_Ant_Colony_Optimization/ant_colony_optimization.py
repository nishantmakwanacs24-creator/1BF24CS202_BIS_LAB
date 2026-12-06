import numpy as np
import random
import matplotlib.pyplot as plt
grid = np.zeros((10,10))
grid[2:6,3] = 1
grid[5,3:7] = 1
grid[2:5,7] = 1
start = (0,0)
goal = (9,9)
ants = 20
iterations = 50
alpha = 1
beta = 2
rho = 0.5
Q = 100
pheromone = np.ones((10,10,4))
moves = [(-1,0),(1,0),(0,-1),(0,1)]
def get_neighbors(pos):
    neighbors = []
    for i,move in enumerate(moves):
        x = pos[0]+move[0]
        y = pos[1]+move[1]
        if 0 <= x < 10 and 0 <= y < 10:
            if grid[x,y] == 0 or (x,y) == goal:
                neighbors.append((x,y,i))
    return neighbors
def create_path():
    path = [start]
    current = start
    visited = {start}
    while current != goal and len(path) < 100:
        neighbors = [n for n in get_neighbors(current) if (n[0],n[1]) not in visited]
        if not neighbors:
            return None
        probabilities = []
        for x,y,direction in neighbors:
            distance = abs(goal[0]-x)+abs(goal[1]-y)
            heuristic = 1/(distance+1)
            value = (pheromone[current[0],current[1],direction]**alpha)*(heuristic**beta)
            probabilities.append(value)
        probabilities = np.array(probabilities)
        probabilities = probabilities/probabilities.sum()
        choice = np.random.choice(len(neighbors),p=probabilities)
        next_pos = neighbors[choice][:2]
        path.append(next_pos)
        visited.add(next_pos)
        current = next_pos
    if current == goal:
        return path
    return None
def path_length(path):
    return sum(np.linalg.norm(np.array(path[i])-np.array(path[i+1])) for i in range(len(path)-1))
best_path = None
best_distance = float('inf')
for iteration in range(iterations):
    all_paths = []
    for ant in range(ants):
        path = create_path()
        if path is not None:
            distance = path_length(path)
            all_paths.append((path,distance))
            if distance < best_distance:
                best_distance = distance
                best_path = path
    pheromone *= (1-rho)
    for path,distance in all_paths:
        for i in range(len(path)-1):
            x,y = path[i]
            nx,ny = path[i+1]
            direction = moves.index((nx-x,ny-y))
            pheromone[x,y,direction] += Q/distance
print("Best Path:",best_path)
print("Path Distance:",best_distance)
plt.imshow(grid,cmap='gray_r')
if best_path:
    px,py = zip(*best_path)
    plt.plot(py,px,'r-o',label='AUV Path')
plt.scatter(start[1],start[0],color='green',label='Start')
plt.scatter(goal[1],goal[0],color='blue',label='Goal')
plt.title("AUV Path Planning using ACO")
plt.legend()
plt.grid()
plt.show()
