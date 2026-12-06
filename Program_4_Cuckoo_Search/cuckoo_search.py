import numpy as np
import random
import matplotlib.pyplot as plt
import math
n = 3
E = 200e9
rho = 7850
load = 100000
max_stress = 150e6
max_disp = 0.02
lb = 0.0001
ub = 0.01
nests = 25
iterations = 100
pa = 0.25
nodes = np.array([[0,0],[4,0],[2,3]])
members = [(0,1),(0,2),(1,2)]
def analyze(A):
    K = np.zeros((6,6))
    for k,(i,j) in enumerate(members):
        dx = nodes[j,0]-nodes[i,0]
        dy = nodes[j,1]-nodes[i,1]
        L = np.sqrt(dx**2+dy**2)
        c = dx/L
        s = dy/L
        ke = E*A[k]/L*np.array([[c*c,c*s,-c*c,-c*s],[c*s,s*s,-c*s,-s*s],[-c*c,-c*s,c*c,c*s],[-c*s,-s*s,c*s,s*s]])
        dof = [2*i,2*i+1,2*j,2*j+1]
        K[np.ix_(dof,dof)] += ke
    F = np.zeros(6)
    F[5] = -load
    free = [2,4,5]
    u = np.zeros(6)
    u[free] = np.linalg.solve(K[np.ix_(free,free)],F[free])
    stress = []
    for i,j in members:
        dx = nodes[j,0]-nodes[i,0]
        dy = nodes[j,1]-nodes[i,1]
        L = np.sqrt(dx**2+dy**2)
        c = dx/L
        s = dy/L
        dof = [2*i,2*i+1,2*j,2*j+1]
        strain = np.dot([-c,-s,c,s],u[dof])/L
        stress.append(E*strain)
    return np.array(stress),np.max(np.abs(u))
def fitness(A):
    stress,disp = analyze(A)
    weight = rho*np.sum(A*np.array([4,np.sqrt(13),np.sqrt(13)]))
    penalty = np.sum(np.maximum(0,np.abs(stress)/max_stress-1)**2)
    penalty += max(0,disp/max_disp-1)**2
    return weight+1e6*penalty
def levy():
    beta = 1.5
    sigma = (math.gamma(1+beta)*np.sin(np.pi*beta/2)/(math.gamma((1+beta)/2)*beta*2**((beta-1)/2)))**(1/beta)
    u = np.random.normal(0,sigma,3)
    v = np.random.normal(0,1,3)
    return u/(np.abs(v)**(1/beta))
population = np.random.uniform(lb,ub,(nests,n))
scores = np.array([fitness(x) for x in population])
best = population[np.argmin(scores)].copy()
best_score = min(scores)
history = []
for t in range(iterations):
    for i in range(nests):
        new = population[i]+0.01*levy()*(ub-lb)
        new = np.clip(new,lb,ub)
        score = fitness(new)
        if score < scores[i]:
            population[i] = new
            scores[i] = score
    for i in range(nests):
        if random.random() < pa:
            population[i] = np.random.uniform(lb,ub,n)
            scores[i] = fitness(population[i])
    idx = np.argmin(scores)
    if scores[idx] < best_score:
        best = population[idx].copy()
        best_score = scores[idx]
    history.append(best_score)
stress,disp = analyze(best)
weight = rho*np.sum(best*np.array([4,np.sqrt(13),np.sqrt(13)]))
print("Optimal Cross-sectional Areas:",best)
print("Minimum Weight:",weight,"kg")
print("Stress in Members:",stress/1e6,"MPa")
print("Maximum Displacement:",disp,"m")
plt.plot(history)
plt.xlabel("Iterations")
plt.ylabel("Best Fitness")
plt.title("Cuckoo Search - Truss Optimization")
plt.grid()
plt.show()
