import numpy as np
import random
import matplotlib.pyplot as plt
locations = np.array([[0,0],[2,5],[5,2],[6,6],[8,3],[3,8]])
n = len(locations)
particles = 30
iterations = 100
w = 0.7
c1 = 1.5
c2 = 1.5
def fitness(route):
    distance = 0
    for i in range(n-1):
        distance += np.linalg.norm(locations[route[i]]-locations[route[i+1]])
    distance += np.linalg.norm(locations[route[-1]]-locations[route[0]])
    return distance
positions = []
for i in range(particles):
    route = list(range(1,n))
    random.shuffle(route)
    positions.append([0]+route)
pbest = positions.copy()
pbest_value = [fitness(p) for p in positions]
gbest_index = np.argmin(pbest_value)
gbest = pbest[gbest_index].copy()
for t in range(iterations):
    for i in range(particles):
        if random.random() < 0.5:
            random.shuffle(positions[i][1:])
        current = fitness(positions[i])
        if current < pbest_value[i]:
            pbest[i] = positions[i].copy()
            pbest_value[i] = current
        if current < fitness(gbest):
            gbest = positions[i].copy()
print("Best Delivery Route:",gbest)
print("Minimum Distance:",fitness(gbest))
route_points = locations[gbest]
route_points = np.vstack([route_points,route_points[0]])
plt.plot(route_points[:,0],route_points[:,1],'o-')
for i,point in enumerate(locations):
    plt.text(point[0],point[1],str(i))
plt.title("Optimized Delivery Route using PSO")
plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")
plt.grid()
plt.show()
