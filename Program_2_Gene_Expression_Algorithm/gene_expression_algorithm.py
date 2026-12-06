import random
import numpy as np
import warnings

# Step 1: Define the dataset
x = np.array([1, 2, 3, 4, 5])
y = np.array([4, 9, 16, 25, 36])

# Step 2: Initialize parameters
population_size = 100
generations = 200
mutation_rate = 0.2
crossover_rate = 0.7

# Gene symbols
operators = ['+', '-', '*']
terminals = ['x', '1', '2', '3']

# Step 3: Generate random genes with a max_depth limit to prevent RecursionError
def generate_gene(depth=0, max_depth=3):
    if depth >= max_depth or random.random() < 0.4:
        return random.choice(terminals)
    return "(" + generate_gene(depth + 1, max_depth) + random.choice(operators) + generate_gene(depth + 1, max_depth) + ")"

# Step 4: Gene expression evaluation (with warnings suppressed)
def expression(gene, x_value):
    # Suppress SyntaxWarning raised by malformed eval strings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            # Secure eval with replacement of variable x
            return eval(gene.replace('x', f"({x_value})"))
        except Exception:
            return 999999

# Step 5: Calculate fitness
def fitness(gene):
    error = 0
    for i in range(len(x)):
        try:
            predicted = expression(gene, x[i])
            # Limit prediction values to prevent overflow warnings
            if abs(predicted) > 1e6:
                return float('inf')
            error += (y[i] - predicted) ** 2
        except Exception:
            return float('inf')
    return error

# Step 6: Initialize population
population = [generate_gene() for _ in range(population_size)]

# Step 7: Genetic algorithm
for generation in range(generations):
    # Sort population by fitness
    population.sort(key=fitness)
    
    # Elitism
    new_population = population[:10]
    
    while len(new_population) < population_size:
        parent1 = random.choice(population[:20])
        parent2 = random.choice(population[:20])
        
        child = parent1
        
        # Crossover
        if random.random() < crossover_rate:
            # Try a simple node crossover (swapping from parenthesis boundaries)
            p1_parts = parent1.replace('(', ' ( ').replace(')', ' ) ').split()
            p2_parts = parent2.replace('(', ' ( ').replace(')', ' ) ').split()
            if len(p1_parts) > 1 and len(p2_parts) > 1:
                split1 = random.randint(1, len(p1_parts) - 1)
                split2 = random.randint(1, len(p2_parts) - 1)
                child = "".join(p1_parts[:split1] + p2_parts[split2:])
        
        # Mutation
        if random.random() < mutation_rate:
            child = generate_gene()
            
        new_population.append(child)
        
    population = new_population

# Step 8: Output best solution
best = min(population, key=fitness)

print("Best Equation:", best)
print("Fitness Error:", fitness(best))
