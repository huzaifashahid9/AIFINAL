# AI-2002 FINAL LAB EXAM - GENERAL CODES (Labs 06-12)
# Every "# %%" block is one topic and runs on its own (VS Code / Jupyter: "Run Cell").
# "# params:" lines list the important arguments of a function and their options.
# Install everything once:
#   pip install numpy pandas matplotlib seaborn scikit-learn ortools pgmpy
# Colab / Jupyter:  !pip install ortools pgmpy


# %% ===================== 1.1 GA - PERMUTATION CHROMOSOME (N-QUEENS) =====================
# pip install: nothing (built-in random)
import random

n = 8
population_size = 100
mutation_rate = 0.1
max_generations = 1000

def fitness(board):                                   # ratio of non-attacking pairs, 1.0 = solved
    non_attacking = 0
    for i in range(n):
        for j in range(i + 1, n):
            if board[i] != board[j] and abs(board[i] - board[j]) != abs(i - j):
                non_attacking += 1
    return non_attacking / (n * (n - 1) / 2)

def random_board():                                   # board[row] = column of queen
    return random.sample(range(n), n)                 # params: random.sample(sequence, k) -> k unique items

def select_parents(population, scores):               # top 50% (higher fitness better -> reverse=True)
    ranked = [b for _, b in sorted(zip(scores, population), key=lambda t: t[0], reverse=True)]
    return ranked[:len(population) // 2]

def crossover(p1, p2):                                # order crossover: slice from p1, rest in p2's order
    start, end = sorted(random.sample(range(n), 2))
    child = [None] * n
    child[start:end] = p1[start:end]
    rest = [g for g in p2 if g not in child]
    return [g if g is not None else rest.pop(0) for g in child]

def mutate(board):                                    # swap two queens (keeps it a permutation)
    i, j = random.sample(range(n), 2)
    board[i], board[j] = board[j], board[i]
    return board

population = [random_board() for _ in range(population_size)]
for generation in range(max_generations):            # stop 1: max generations
    scores = [fitness(b) for b in population]
    print(f"Generation {generation}  Best Fitness: {max(scores):.4f}")
    if max(scores) == 1.0:                            # stop 2: fitness threshold / target found
        break
    parents = select_parents(population, scores)
    population = [crossover(*random.sample(parents, 2)) for _ in range(population_size)]
    population = [mutate(b) if random.random() < mutation_rate else b for b in population]

solution = max(population, key=fitness)
print("Best Solution:", solution, " Fitness:", fitness(solution))
for r in range(n):
    print(" ".join("Q" if solution[r] == c else "." for c in range(n)))


# %% ============ 1.2 GA - 2-D BINARY CHROMOSOME + PENALTY / MINIMIZE (DUTY SCHEDULING) ============
# pip install: nothing (built-in random)
import random

num_staff = 5
num_shifts = 21                        # 7 days x 3 shifts
max_shifts_per_staff = 7
required_staff_per_shift = 2
population_size = 10
mutation_rate = 0.1
max_generations = 1000

def evaluate_fitness(schedule):        # penalty: lower is better, 0 = perfect
    penalty = 0
    for shift in range(num_shifts):    # under-staffed shift: +10 per missing staff
        assigned = sum(schedule[s][shift] for s in range(num_staff))
        if assigned < required_staff_per_shift:
            penalty += (required_staff_per_shift - assigned) * 10
    for s in range(num_staff):         # back-to-back shifts: +5
        for shift in range(num_shifts - 1):
            if schedule[s][shift] == 1 and schedule[s][shift + 1] == 1:
                penalty += 5
    return penalty

def create_random_schedule():          # rows = staff, cols = shifts, 1 = assigned
    schedule = [[0] * num_shifts for _ in range(num_staff)]
    for s in range(num_staff):
        for shift in random.sample(range(num_shifts), random.randint(3, max_shifts_per_staff)):
            schedule[s][shift] = 1
    return schedule

def select_parents(population, scores):   # ascending: lowest penalty first
    ranked = [x for _, x in sorted(zip(scores, population), key=lambda t: t[0])]
    return ranked[:len(population) // 2]

def crossover(p1, p2):                 # single point over shifts
    point = random.randint(0, num_shifts - 1)
    return [p1[i][:point] + p2[i][point:] for i in range(num_staff)]

def mutate(schedule):                  # swap two shifts of one staff member
    s = random.randint(0, num_staff - 1)
    a, b = random.sample(range(num_shifts), 2)
    schedule[s][a], schedule[s][b] = schedule[s][b], schedule[s][a]
    return schedule

population = [create_random_schedule() for _ in range(population_size)]
for generation in range(max_generations):
    scores = [evaluate_fitness(s) for s in population]
    best = population[scores.index(min(scores))]
    if generation % 100 == 0:
        print(f"Generation {generation}, Best Fitness: {min(scores)}")
    if min(scores) == 0:
        break
    parents = select_parents(population, scores)
    new_population = [best]                                  # elitism: keep the best
    while len(new_population) < population_size:
        child = crossover(*random.sample(parents, 2))
        if random.random() < mutation_rate:
            child = mutate(child)
        new_population.append(child)
    population = new_population

print("Best penalty:", evaluate_fitness(best))
for s in range(num_staff):
    print(f"Staff {s + 1}: {best[s]}")


# %% ============ 1.3 GA - BINARY CHROMOSOME (MAXIMIZE f(x), TOURNAMENT SELECTION) ============
# pip install: nothing (built-in random, math)
import math
import random

BITS, POP, GENS, PM = 12, 40, 100, 0.03
LO, HI = 0, 10

def decode(ind):                                      # bits -> real number in [LO, HI]
    return LO + int("".join(map(str, ind)), 2) * (HI - LO) / (2 ** BITS - 1)

def fitness(ind):
    x = decode(ind)
    return x * math.sin(x)                            # function to maximize

def tournament(pop, k=3):                             # best of k random individuals
    return max(random.sample(pop, k), key=fitness)

def crossover(a, b):                                  # single point -> two children
    p = random.randint(1, BITS - 1)
    return a[:p] + b[p:], b[:p] + a[p:]

def mutate(ind):                                      # bit flip with probability PM per gene
    return [1 - g if random.random() < PM else g for g in ind]

pop = [[random.randint(0, 1) for _ in range(BITS)] for _ in range(POP)]
for gen in range(GENS):
    best = max(pop, key=fitness)
    new = [best]                                      # elitism
    while len(new) < POP:
        c1, c2 = crossover(tournament(pop), tournament(pop))
        new += [mutate(c1), mutate(c2)]
    pop = new[:POP]

best = max(pop, key=fitness)
print(f"best x = {decode(best):.4f}  f(x) = {fitness(best):.4f}")   # max ~7.92 at x ~7.98


# %% ============ 1.4 GA - OPERATOR VARIATIONS (SELECTION / CROSSOVER / MUTATION / STOPPING) ============
# pip install: nothing (built-in random)
import random

# ---------- SELECTION ----------
def truncation(pop, fit, fraction=0.5):              # top x% (used in the lab)
    ranked = [p for _, p in sorted(zip(fit, pop), key=lambda t: t[0], reverse=True)]
    return ranked[:int(len(ranked) * fraction)]

def roulette_wheel(pop, fit):                        # chance proportional to fitness
    r, running = random.uniform(0, sum(fit)), 0
    for ind, f in zip(pop, fit):
        running += f
        if running >= r:
            return ind
    return pop[-1]

def tournament(pop, fit, k=3):                       # best of k random
    return max(random.sample(list(zip(pop, fit)), k), key=lambda t: t[1])[0]

def rank_selection(pop, fit):                        # chance by rank, not raw fitness
    order = sorted(range(len(pop)), key=lambda i: fit[i])
    ranks = [0] * len(pop)
    for r, i in enumerate(order, 1):
        ranks[i] = r
    return roulette_wheel(pop, ranks)

# ---------- CROSSOVER ----------
def single_point(a, b):
    p = random.randint(1, len(a) - 1)
    return a[:p] + b[p:]

def two_point(a, b):
    i, j = sorted(random.sample(range(len(a)), 2))
    return a[:i] + b[i:j] + a[j:]

def uniform(a, b):                                   # each gene from a or b (50/50)
    return [x if random.random() < 0.5 else y for x, y in zip(a, b)]

def order_crossover(a, b):                           # permutations (N-Queens, TSP)
    i, j = sorted(random.sample(range(len(a)), 2))
    child = [None] * len(a)
    child[i:j] = a[i:j]
    rest = [x for x in b if x not in child]
    return [x if x is not None else rest.pop(0) for x in child]

# ---------- MUTATION ----------
def bit_flip(ind, pm=0.1):                           # binary
    return [1 - g if random.random() < pm else g for g in ind]

def swap_mutation(ind):                              # permutation
    ind = ind[:]
    i, j = random.sample(range(len(ind)), 2)
    ind[i], ind[j] = ind[j], ind[i]
    return ind

def inversion(ind):                                  # reverse a slice
    ind = ind[:]
    i, j = sorted(random.sample(range(len(ind)), 2))
    ind[i:j + 1] = reversed(ind[i:j + 1])
    return ind

def random_reset(ind, genes, pm=0.1):                # characters / integers
    return [random.choice(genes) if random.random() < pm else g for g in ind]

a, b = [1, 0, 1, 1, 0, 0, 1, 0], [0, 1, 0, 0, 1, 1, 0, 1]
print("single:", single_point(a, b), " two:", two_point(a, b), " uniform:", uniform(a, b))
print("bit flip:", bit_flip(a, 0.3))
pa, pb = [0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]
print("order:", order_crossover(pa, pb), " swap:", swap_mutation(pa), " inversion:", inversion(pa))
pop = [[random.randint(0, 1) for _ in range(6)] for _ in range(6)]
fit = [sum(p) + 1 for p in pop]
print("roulette:", roulette_wheel(pop, fit), " tournament:", tournament(pop, fit), " rank:", rank_selection(pop, fit))
print("truncation:", truncation(pop, fit))

# ---------- STOPPING (CONVERGENCE) CRITERIA ----------
# 1) max generations   : for gen in range(MAX_GEN)
# 2) fitness threshold : if best_fitness >= 0.95: break        (or == 1.0, or penalty == 0)
# 3) stagnation        : if no improvement for 50 generations: break
# 4) diversity         : if len(set(map(tuple, pop))) < 0.1 * len(pop): break
# 5) target found      : if individual == TARGET: break
best, stale = -1, 0
for gen in range(1000):
    cur = min(gen // 7, 10)                          # pretend best fitness stalls at 10
    best, stale = (cur, 0) if cur > best else (best, stale + 1)
    if stale >= 50:
        print("stagnation stop at generation", gen)
        break


# %% ================== 2.1 CSP - BASIC MODEL + ALL SOLUTIONS ==================
# pip install ortools
from ortools.sat.python import cp_model

model = cp_model.CpModel()
a = model.NewIntVar(1, 3, 'a')               # params: NewIntVar(lower_bound, upper_bound, name)  (both ends included)
b = model.NewIntVar(1, 3, 'b')
c = model.NewIntVar(1, 3, 'c')
model.Add(a != b)                            # params: Add(linear expression with == != < <= > >=)
model.Add(b != c)
model.Add(a != c)

solver = cp_model.CpSolver()
solution_printer = cp_model.VarArraySolutionPrinter([a, b, c])     # params: list of variables to print
solver.parameters.enumerate_all_solutions = True                    # without this -> only ONE solution
status = solver.Solve(model, solution_printer)                      # params: Solve(model, callback=None)
print("status:", solver.StatusName(status))
print("optimal", cp_model.OPTIMAL, "Feasible", cp_model.FEASIBLE,
      "InFeasible", cp_model.INFEASIBLE, "UNKNOWN", cp_model.UNKNOWN)


# %% ================== 2.2 CSP - ONE SOLUTION + STATUS CHECK ==================
# pip install ortools
from ortools.sat.python import cp_model

model = cp_model.CpModel()
num_vals = 3
x = model.NewIntVar(0, num_vals - 1, "x")
y = model.NewIntVar(0, num_vals - 1, "y")
z = model.NewIntVar(0, num_vals - 1, "z")
model.Add(x != y)

solver = cp_model.CpSolver()
status = solver.Solve(model)
status_mapping = {cp_model.OPTIMAL: "OPTIMAL", cp_model.FEASIBLE: "FEASIBLE",
                  cp_model.INFEASIBLE: "INFEASIBLE", cp_model.UNKNOWN: "UNKNOWN"}
print("Solver Status:", status_mapping.get(status))
if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
    print("x =", solver.Value(x), " y =", solver.Value(y), " z =", solver.Value(z))   # solver.Value(var) -> its value
else:
    print("No feasible solution found.")


# %% ================== 2.3 CSP - GRID PATH (UNIFORM COST SEARCH + PYTHAGORAS) ==================
# pip install: nothing (built-in heapq, math)
import heapq
import math

class DronePathPlanner:
    def __init__(self, grid, start, goal):
        self.grid, self.start, self.goal = grid, start, goal     # grid: 1 = open, 0 = obstacle
        self.rows, self.cols = len(grid), len(grid[0])
        self.directions = [(-1, 0), (1, 0), (0, -1), (0, 1),
                           (-1, -1), (-1, 1), (1, -1), (1, 1)]
        self.cost = math.sqrt(2)                                 # sqrt(1^2 + 1^2)

    def is_valid(self, x, y):
        return 0 <= x < self.rows and 0 <= y < self.cols and self.grid[x][y] == 1

    def ucs(self):
        pq = [(0, self.start)]                                   # (cost, cell) -> heapq pops lowest cost
        visited = set()
        parent = {self.start: None}
        while pq:
            cost, (x, y) = heapq.heappop(pq)
            if (x, y) in visited:
                continue
            visited.add((x, y))
            if (x, y) == self.goal:
                return self.reconstruct_path(parent), cost
            for dx, dy in self.directions:
                nx, ny = x + dx, y + dy
                if self.is_valid(nx, ny) and (nx, ny) not in visited and (nx, ny) not in parent:
                    heapq.heappush(pq, (cost + self.cost, (nx, ny)))
                    parent[(nx, ny)] = (x, y)
        return None, None

    def reconstruct_path(self, parent):
        path, node = [], self.goal
        while node:
            path.append(node)
            node = parent[node]
        return path[::-1]

grid = [[1, 1, 1, 1, 1],
        [1, 0, 1, 0, 1],
        [1, 1, 1, 1, 1],
        [1, 0, 1, 0, 1],
        [1, 1, 1, 1, 1]]
path, cost = DronePathPlanner(grid, (0, 0), (4, 4)).ucs()
print("Shortest Path:", path, " Cost:", round(cost, 3)) if path else print("No valid path found!")


# %% ================== 2.4 CSP - N-QUEENS + CUSTOM SOLUTION CALLBACK ==================
# pip install ortools
from ortools.sat.python import cp_model

board_size = 8
model = cp_model.CpModel()
queens = [model.NewIntVar(0, board_size - 1, f"x_{i}") for i in range(board_size)]   # value = row in column i
model.AddAllDifferent(queens)                                            # different rows
model.AddAllDifferent([queens[i] + i for i in range(board_size)])        # diagonal /
model.AddAllDifferent([queens[i] - i for i in range(board_size)])        # diagonal \

class NQueenSolutionPrinter(cp_model.CpSolverSolutionCallback):
    def __init__(self, queens):
        cp_model.CpSolverSolutionCallback.__init__(self)
        self._queens = queens
        self._solution_count = 0

    def solution_count(self):
        return self._solution_count

    def on_solution_callback(self):                                      # runs for EVERY solution
        if self._solution_count < 2:                                     # print first 2 boards
            for i in range(board_size):
                print(" ".join("Q" if self.Value(self._queens[j]) == i else "_" for j in range(board_size)))
            print()
        self._solution_count += 1

solver = cp_model.CpSolver()
printer = NQueenSolutionPrinter(queens)
solver.parameters.enumerate_all_solutions = True
solver.Solve(model, printer)
print("Number of solutions:", printer.solution_count())                 # 92


# %% ================== 2.5 CSP - VARIABLE TYPES ==================
# pip install ortools
from ortools.sat.python import cp_model

model = cp_model.CpModel()
x = model.NewIntVar(0, 10, 'x')                                  # NewIntVar(lb, ub, name)
b = model.NewBoolVar('b')                                        # NewBoolVar(name) -> 0 / 1
start = model.NewIntVar(0, 10, 'start')
size = model.NewIntVar(2, 5, 'size')
end = model.NewIntVar(0, 15, 'end')
interval = model.NewIntervalVar(start, size, end, 'task')        # NewIntervalVar(start, size, end, name)
fixed = model.NewFixedSizeIntervalVar(start, 5, 'fixed')         # NewFixedSizeIntervalVar(start, size, name)
optional = model.NewOptionalFixedSizeIntervalVar(start, 5, b, 'opt')   # (start, size, is_present_literal, name)
five = model.NewConstant(5)                                      # NewConstant(value)
even = model.NewIntVarFromDomain(cp_model.Domain.FromValues([0, 2, 4, 6]), 'even')   # only listed values
print(x, b, interval, fixed, optional, five, even)


# %% ================== 2.6 CSP - CONSTRAINT TYPES ==================
# pip install ortools
from ortools.sat.python import cp_model

model = cp_model.CpModel()
x = model.NewIntVar(0, 10, "x")
y = model.NewIntVar(0, 10, "y")
z = model.NewIntVar(0, 10, "z")

model.Add(x + y <= 10)                                         # Add(expr)              linear
model.AddAllDifferent([x, y, z])                               # AddAllDifferent(vars)  all unique
model.AddAllowedAssignments([x, y], [(1, 2), (3, 4)])          # (vars, list_of_tuples) only these
model.AddForbiddenAssignments([x, y], [(1, 1), (2, 2)])        # (vars, list_of_tuples) never these

min_t = model.NewIntVar(0, 10, "min_t")
max_t = model.NewIntVar(0, 10, "max_t")
model.AddMinEquality(min_t, [x, y, z])                         # (target, vars) target = min
model.AddMaxEquality(max_t, [x, y, z])                         # (target, vars) target = max

num = model.NewIntVar(1, 10, "num")
den = model.NewIntVar(1, 5, "den")
div_t = model.NewIntVar(0, 10, "div_t")
model.AddDivisionEquality(div_t, num, den)                     # (target, numerator, denominator)  //
prod_t = model.NewIntVar(0, 100, "prod_t")
model.AddMultiplicationEquality(prod_t, [x, y])                # (target, [factors])
abs_t = model.NewIntVar(0, 10, "abs_t")
model.AddAbsEquality(abs_t, x - y)                             # (target, expr)  |x - y|
mod_t = model.NewIntVar(0, 4, "mod_t")
model.AddModuloEquality(mod_t, num, 5)                         # (target, var, modulo)  num % 5
idx = model.NewIntVar(0, 3, "idx")
val = model.NewIntVar(0, 100, "val")
model.AddElement(idx, [10, 20, 30, 40], val)                   # (index, array, target)  array[index] == target

solver = cp_model.CpSolver()
status = solver.Solve(model)
if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
    for v in [x, y, z, min_t, max_t, num, den, div_t, prod_t, abs_t, mod_t, idx, val]:
        print(v.Name(), "=", solver.Value(v))
else:
    print("No feasible solution found.")


# %% ================== 2.7 CSP - BOOLEAN / CONDITIONAL CONSTRAINTS ==================
# pip install ortools
from ortools.sat.python import cp_model

model = cp_model.CpModel()
a = model.NewBoolVar('a')
b = model.NewBoolVar('b')
c = model.NewBoolVar('c')
x = model.NewIntVar(0, 10, 'x')

model.AddImplication(a, b)                   # a -> b  (if a then b)
model.AddBoolOr([b, c])                      # at least one true
model.AddAtMostOne([a, c])                   # zero or one true
model.Add(a + b + c >= 2)                    # counting with booleans
model.Add(x == 7).OnlyEnforceIf(a)           # constraint active only when a == 1
model.Add(x == 0).OnlyEnforceIf(a.Not())     # .Not() = negation
# also: AddBoolAnd([..]) all true | AddBoolXOr([..]) odd number true | AddExactlyOne([..]) exactly one true

solver = cp_model.CpSolver()
solver.parameters.enumerate_all_solutions = True
solver.Solve(model, cp_model.VarArraySolutionPrinter([a, b, c, x]))


# %% ================== 2.8 CSP - COMMON PATTERNS (MAP COLOURING, SUDOKU, CRYPTARITHM) ==================
# pip install ortools
from ortools.sat.python import cp_model

# ---- map colouring: neighbours get different values ----
regions = ['WA', 'NT', 'SA', 'Q', 'NSW', 'V', 'T']
borders = [('WA', 'NT'), ('WA', 'SA'), ('NT', 'SA'), ('NT', 'Q'), ('SA', 'Q'),
           ('SA', 'NSW'), ('SA', 'V'), ('Q', 'NSW'), ('NSW', 'V')]
colours = ['Red', 'Green', 'Blue']
model = cp_model.CpModel()
colour = {r: model.NewIntVar(0, len(colours) - 1, r) for r in regions}
for r1, r2 in borders:
    model.Add(colour[r1] != colour[r2])
solver = cp_model.CpSolver()
if solver.Solve(model) in (cp_model.OPTIMAL, cp_model.FEASIBLE):
    print({r: colours[solver.Value(colour[r])] for r in regions})

# ---- sudoku 4x4: rows, columns, boxes all different + given clues ----
grid = [[1, 0, 0, 2],
        [0, 3, 4, 0],
        [0, 2, 1, 0],
        [4, 0, 0, 3]]                                       # 0 = empty
N, B = 4, 2                                                 # 9x9 -> N = 9, B = 3
model = cp_model.CpModel()
cell = [[model.NewIntVar(1, N, f"c{r}{c}") for c in range(N)] for r in range(N)]
for r in range(N):
    for c in range(N):
        if grid[r][c]:
            model.Add(cell[r][c] == grid[r][c])
for i in range(N):
    model.AddAllDifferent(cell[i])                                   # row
    model.AddAllDifferent([cell[r][i] for r in range(N)])            # column
for br in range(0, N, B):
    for bc in range(0, N, B):
        model.AddAllDifferent([cell[br + i][bc + j] for i in range(B) for j in range(B)])   # box
solver = cp_model.CpSolver()
if solver.Solve(model) in (cp_model.OPTIMAL, cp_model.FEASIBLE):
    for r in range(N):
        print([solver.Value(cell[r][c]) for c in range(N)])

# ---- cryptarithm SEND + MORE = MONEY: letters = different digits ----
model = cp_model.CpModel()
L = {ch: model.NewIntVar(1 if ch in 'SM' else 0, 9, ch) for ch in 'SENDMORY'}   # leading digits not 0
model.AddAllDifferent(list(L.values()))
S, E, N_, D, M, O, R, Y = (L[ch] for ch in 'SENDMORY')
model.Add(1000*S + 100*E + 10*N_ + D + 1000*M + 100*O + 10*R + E
          == 10000*M + 1000*O + 100*N_ + 10*E + Y)
solver = cp_model.CpSolver()
if solver.Solve(model) in (cp_model.OPTIMAL, cp_model.FEASIBLE):
    print({ch: solver.Value(v) for ch, v in L.items()})


# %% ================== 2.9 CSP - OPTIMISATION (MAXIMIZE / MINIMIZE) ==================
# pip install ortools
from ortools.sat.python import cp_model

model = cp_model.CpModel()
x = model.NewIntVar(0, 20, 'x')
y = model.NewIntVar(0, 20, 'y')
model.Add(x + y <= 10)
model.Add(x - y >= 2)
model.Maximize(3 * x + 2 * y)                 # Maximize(expr)  /  Minimize(expr)

solver = cp_model.CpSolver()
status = solver.Solve(model)
print("Status:", solver.StatusName(status))   # OPTIMAL = proven best
print("x =", solver.Value(x), " y =", solver.Value(y), " objective =", solver.ObjectiveValue())

# 0/1 knapsack with booleans
weights, values, capacity = [12, 7, 11, 8, 9], [24, 13, 23, 15, 16], 26
m = cp_model.CpModel()
take = [m.NewBoolVar(f"t{i}") for i in range(len(weights))]
m.Add(sum(w * t for w, t in zip(weights, take)) <= capacity)
m.Maximize(sum(v * t for v, t in zip(values, take)))
s = cp_model.CpSolver()
s.Solve(m)
print("items:", [i for i, t in enumerate(take) if s.Value(t)], " value:", s.ObjectiveValue())


# %% ================== 2.10 CSP - SCHEDULING (INTERVALS + NO OVERLAP) ==================
# pip install ortools
from ortools.sat.python import cp_model

durations = {'A': 3, 'B': 2, 'C': 4, 'D': 2}
horizon = sum(durations.values())
model = cp_model.CpModel()
starts, intervals = {}, []
for t, d in durations.items():
    starts[t] = model.NewIntVar(0, horizon, f"start_{t}")
    intervals.append(model.NewFixedSizeIntervalVar(starts[t], d, f"task_{t}"))
model.AddNoOverlap(intervals)                                 # AddNoOverlap(intervals): one machine
model.Add(starts['B'] >= starts['A'] + durations['A'])        # precedence: B after A
makespan = model.NewIntVar(0, horizon, 'makespan')
model.AddMaxEquality(makespan, [starts[t] + d for t, d in durations.items()])
model.Minimize(makespan)

solver = cp_model.CpSolver()
solver.Solve(model)
print("makespan =", solver.Value(makespan))
for t in sorted(starts, key=lambda k: solver.Value(starts[k])):
    print(f"task {t}: start {solver.Value(starts[t])}, end {solver.Value(starts[t]) + durations[t]}")


# %% ================== 2.11 CSP - SOLVER PARAMETERS + STOP AFTER N SOLUTIONS ==================
# pip install ortools
from ortools.sat.python import cp_model

model = cp_model.CpModel()
x = model.NewIntVar(0, 5, 'x')
model.Add(x > 7)                                              # impossible
solver = cp_model.CpSolver()
print("status:", solver.StatusName(solver.Solve(model)))      # INFEASIBLE

solver = cp_model.CpSolver()
solver.parameters.max_time_in_seconds = 10.0                  # time limit
solver.parameters.num_workers = 4                             # parallel search
solver.parameters.enumerate_all_solutions = True
solver.parameters.log_search_progress = False                 # True -> solver log

class LimitSolutions(cp_model.CpSolverSolutionCallback):
    def __init__(self, variables, limit):
        cp_model.CpSolverSolutionCallback.__init__(self)
        self._vars, self._limit, self._count = variables, limit, 0
    def on_solution_callback(self):
        self._count += 1
        print("solution", self._count, [self.Value(v) for v in self._vars])
        if self._count >= self._limit:
            self.StopSearch()                                 # stop early

m = cp_model.CpModel()
p, q = m.NewIntVar(0, 9, 'p'), m.NewIntVar(0, 9, 'q')
m.Add(p != q)
solver.Solve(m, LimitSolutions([p, q], 3))
print("wall time:", solver.WallTime(), " conflicts:", solver.NumConflicts(), " branches:", solver.NumBranches())


# %% ================== 3.1 ADVERSARIAL - MINIMAX (AGENT + ENVIRONMENT) ==================
# pip install: nothing (built-in math)
import math

class Node:
    def __init__(self, value=None):
        self.value = value
        self.children = []
        self.minmax_value = None

class MinimaxAgent:
    def __init__(self, depth):
        self.depth = depth

    def formulate_goal(self, node):
        return "Goal reached" if node.minmax_value is not None else "Searching"

    def act(self, node, environment):
        if self.formulate_goal(node) == "Goal reached":
            return f"Minimax value for root node: {node.minmax_value}"
        return environment.compute_minimax(node, self.depth)

class Environment:
    def __init__(self, tree):
        self.tree = tree
        self.computed_nodes = []

    def get_percept(self, node):
        return node

    def compute_minimax(self, node, depth, maximizing_player=True):
        if depth == 0 or not node.children:                    # leaf
            self.computed_nodes.append(node.value)
            return node.value
        if maximizing_player:
            value = -math.inf
            for child in node.children:
                value = max(value, self.compute_minimax(child, depth - 1, False))
        else:
            value = math.inf
            for child in node.children:
                value = min(value, self.compute_minimax(child, depth - 1, True))
        node.minmax_value = value
        self.computed_nodes.append(node.value)
        return value

def run_agent(agent, environment, start_node):
    agent.act(environment.get_percept(start_node), environment)

#            A(Max)
#        B(Min)    C(Min)
#      D    E      F    G   (Max)
#     2 3  5 9    0 1  7 5
root = Node('A')
B, C = Node('B'), Node('C')
D, E, F, G = Node('D'), Node('E'), Node('F'), Node('G')
root.children = [B, C]
B.children, C.children = [D, E], [F, G]
D.children, E.children = [Node(2), Node(3)], [Node(5), Node(9)]
F.children, G.children = [Node(0), Node(1)], [Node(7), Node(5)]

environment = Environment(root)
run_agent(MinimaxAgent(depth=3), environment, root)
print("Computed Nodes:", environment.computed_nodes)
for name, nd in zip("ABCDEFG", [root, B, C, D, E, F, G]):
    print(f"{name}: {nd.minmax_value}")                        # A = 3


# %% ================== 3.2 ADVERSARIAL - ALPHA-BETA PRUNING (AGENT + ENVIRONMENT) ==================
# pip install: nothing (built-in math)
import math

class Node:
    def __init__(self, value=None):
        self.value = value
        self.children = []
        self.minmax_value = None

class MinimaxAgent:
    def __init__(self, depth):
        self.depth = depth

    def formulate_goal(self, node):
        return "Goal reached" if node.minmax_value is not None else "Searching"

    def act(self, node, environment):
        if self.formulate_goal(node) == "Goal reached":
            return f"Minimax value for root node: {node.minmax_value}"
        return environment.alpha_beta_search(node, self.depth, -math.inf, math.inf, True)

class Environment:
    def __init__(self, tree):
        self.tree = tree
        self.computed_nodes = []

    def get_percept(self, node):
        return node

    def alpha_beta_search(self, node, depth, alpha, beta, maximizing_player=True):
        self.computed_nodes.append(node.value)
        if depth == 0 or not node.children:
            return node.value
        if maximizing_player:
            value = -math.inf
            for child in node.children:
                value = max(value, self.alpha_beta_search(child, depth - 1, alpha, beta, False))
                alpha = max(alpha, value)                       # alpha = best for Max so far
                if beta <= alpha:                               # prune
                    print("Pruned after node:", child.value)
                    break
        else:
            value = math.inf
            for child in node.children:
                value = min(value, self.alpha_beta_search(child, depth - 1, alpha, beta, True))
                beta = min(beta, value)                         # beta = best for Min so far
                if beta <= alpha:                               # prune
                    print("Pruned after node:", child.value)
                    break
        node.minmax_value = value
        return value

def run_agent(agent, environment, start_node):
    agent.act(environment.get_percept(start_node), environment)

root = Node('A')
B, C = Node('B'), Node('C')
D, E, F, G = Node('D'), Node('E'), Node('F'), Node('G')
root.children = [B, C]
B.children, C.children = [D, E], [F, G]
D.children, E.children = [Node(2), Node(3)], [Node(5), Node(9)]
F.children, G.children = [Node(0), Node(1)], [Node(7), Node(5)]

environment = Environment(root)
run_agent(MinimaxAgent(depth=3), environment, root)
print("Computed Nodes:", environment.computed_nodes)          # 9, 7, 5 never visited
for name, nd in zip("ABCDEFG", [root, B, C, D, E, F, G]):
    print(f"{name}: {nd.minmax_value}")                        # G = None (pruned)


# %% ================== 3.3 ADVERSARIAL - MINIMAX + ALPHA-BETA ON A LIST / DICT TREE ==================
# pip install: nothing (built-in math)
import math

# ---- perfect binary tree stored as a list of leaf scores ----
scores = [3, 5, 6, 9, 1, 2, 0, -1]
height = int(math.log2(len(scores)))                 # 8 leaves -> height 3
count = {"mm": 0, "ab": 0}

def minimax(depth, index, is_max):
    count["mm"] += 1
    if depth == height:
        return scores[index]
    left = minimax(depth + 1, index * 2, not is_max)
    right = minimax(depth + 1, index * 2 + 1, not is_max)
    return max(left, right) if is_max else min(left, right)

def alphabeta(depth, index, is_max, alpha, beta):
    count["ab"] += 1
    if depth == height:
        return scores[index]
    best = -math.inf if is_max else math.inf
    for child in (index * 2, index * 2 + 1):
        v = alphabeta(depth + 1, child, not is_max, alpha, beta)
        if is_max:
            best, alpha = max(best, v), max(alpha, v)
        else:
            best, beta = min(best, v), min(beta, v)
        if beta <= alpha:
            break
    return best

print("Minimax  :", minimax(0, 0, True), " nodes visited:", count["mm"])
print("AlphaBeta:", alphabeta(0, 0, True, -math.inf, math.inf), " nodes visited:", count["ab"])

# ---- tree as a dictionary (any branching) + best move for Max ----
tree = {'A': ['B', 'C', 'D'], 'B': [3, 12, 8], 'C': [2, 4, 6], 'D': [14, 5, 2]}

def value(node, is_max):
    if not isinstance(node, str):                    # number = leaf
        return node
    vals = [value(ch, not is_max) for ch in tree[node]]
    return max(vals) if is_max else min(vals)

child_values = {c: value(c, False) for c in tree['A']}
print("children of A:", child_values, " best move:", max(child_values, key=child_values.get))   # B, 3


# %% ================== 3.4 ADVERSARIAL - TIC-TAC-TOE (MINIMAX + ALPHA-BETA + BEST MOVE) ==================
# pip install: nothing (built-in math)
import math

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]

def winner(b):
    for i, j, k in LINES:
        if b[i] != ' ' and b[i] == b[j] == b[k]:
            return b[i]
    return None

def utility(b):                                       # X = Max (+1), O = Min (-1), draw 0
    w = winner(b)
    return 1 if w == 'X' else -1 if w == 'O' else 0

def minimax(b, is_max):
    if winner(b) or ' ' not in b:                     # terminal test
        return utility(b)
    vals = []
    for i in range(9):
        if b[i] == ' ':                               # actions
            b[i] = 'X' if is_max else 'O'             # result
            vals.append(minimax(b, not is_max))
            b[i] = ' '                                # undo
    return max(vals) if is_max else min(vals)

def alphabeta(b, is_max, alpha, beta):
    if winner(b) or ' ' not in b:
        return utility(b)
    best = -math.inf if is_max else math.inf
    for i in range(9):
        if b[i] == ' ':
            b[i] = 'X' if is_max else 'O'
            v = alphabeta(b, not is_max, alpha, beta)
            b[i] = ' '
            if is_max:
                best, alpha = max(best, v), max(alpha, v)
            else:
                best, beta = min(best, v), min(beta, v)
            if beta <= alpha:
                break
    return best

def best_move(b, player):
    moves = {}
    for i in range(9):
        if b[i] == ' ':
            b[i] = player
            moves[i] = alphabeta(b, player == 'O', -math.inf, math.inf)
            b[i] = ' '
    return max(moves, key=moves.get) if player == 'X' else min(moves, key=moves.get)

board = ['X', 'O', ' ',
         'X', 'O', ' ',
         ' ', ' ', ' ']
print("minimax value:", minimax(board, True), " best move for X:", best_move(board, 'X'))   # 1, 6

board = [' '] * 9                                     # AI vs AI -> always a draw
player = 'X'
while not winner(board) and ' ' in board:
    board[best_move(board, player)] = player
    player = 'O' if player == 'X' else 'X'
print("AI vs AI:", winner(board) or "Draw")


# %% ================== 3.5 ADVERSARIAL - DEPTH-LIMITED MINIMAX WITH HEURISTIC ==================
# pip install: nothing (built-in math)
import math

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]

def winner(b):
    for i, j, k in LINES:
        if b[i] != ' ' and b[i] == b[j] == b[k]:
            return b[i]

def evaluate(b):                                      # heuristic at the depth limit
    w = winner(b)
    if w:
        return 100 if w == 'X' else -100
    x_open = sum(all(b[i] != 'O' for i in l) for l in LINES)   # lines X can still win
    o_open = sum(all(b[i] != 'X' for i in l) for l in LINES)
    return x_open - o_open

def minimax(b, depth, is_max):
    if depth == 0 or winner(b) or ' ' not in b:
        return evaluate(b)
    best = -math.inf if is_max else math.inf
    for i in range(9):
        if b[i] == ' ':
            b[i] = 'X' if is_max else 'O'
            v = minimax(b, depth - 1, not is_max)
            b[i] = ' '
            best = max(best, v) if is_max else min(best, v)
    return best

board = [' '] * 9
vals = {}
for i in range(9):
    board[i] = 'X'
    vals[i] = minimax(board, 2, False)                # look 2 moves ahead
    board[i] = ' '
print("values:", vals, " best first move:", max(vals, key=vals.get))   # 4 (centre)


# %% ================== 4.1 BAYESIAN NETWORK - BUILD, CHECK, QUERY (pgmpy) ==================
# pip install pgmpy
from pgmpy.models import DiscreteBayesianNetwork      # older pgmpy: from pgmpy.models import BayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

model = DiscreteBayesianNetwork([('Burglary', 'Alarm'), ('Earthquake', 'Alarm'),     # (parent, child) edges
                                 ('Alarm', 'JohnCalls'), ('Alarm', 'MaryCalls')])

# params: TabularCPD(variable, variable_card, values, evidence=[parents], evidence_card=[parent cards])
# values: variable_card rows x (product of evidence_card) columns ; row 0 = False, row 1 = True
# columns: LAST parent changes fastest -> (B,E) = 00, 01, 10, 11 ; every column sums to 1
cpd_burglary = TabularCPD(variable='Burglary', variable_card=2, values=[[0.999], [0.001]])
cpd_earthquake = TabularCPD(variable='Earthquake', variable_card=2, values=[[0.998], [0.002]])
cpd_alarm = TabularCPD(variable='Alarm', variable_card=2,
                       values=[[0.999, 0.71, 0.06, 0.05],
                               [0.001, 0.29, 0.94, 0.95]],
                       evidence=['Burglary', 'Earthquake'], evidence_card=[2, 2])
cpd_john = TabularCPD('JohnCalls', 2, [[0.3, 0.9], [0.7, 0.1]], evidence=['Alarm'], evidence_card=[2])
cpd_mary = TabularCPD('MaryCalls', 2, [[0.2, 0.99], [0.8, 0.01]], evidence=['Alarm'], evidence_card=[2])

model.add_cpds(cpd_burglary, cpd_earthquake, cpd_alarm, cpd_john, cpd_mary)
assert model.check_model()                            # shapes + columns sum to 1

inference = VariableElimination(model)
# params: query(variables=[...], evidence={var: state}, joint=True)
print(inference.query(variables=['Burglary'], evidence={'JohnCalls': 1, 'MaryCalls': 1}))   # with evidence
print(inference.query(variables=['Alarm']))                                                 # no evidence (marginal)
print(inference.query(variables=['Burglary', 'Earthquake'], evidence={'Alarm': 1}))         # two query variables
print(inference.map_query(variables=['Burglary', 'Earthquake'], evidence={'Alarm': 1}, show_progress=False))   # most likely states

print("parents of Alarm :", model.get_parents('Alarm'))
print("children of Alarm:", model.get_children('Alarm'))
print("roots:", [n for n in model.nodes() if not model.get_parents(n)],
      " leaves:", [n for n in model.nodes() if not model.get_children(n)])
print(cpd_alarm)                                      # print a CPT


# %% ================== 4.2 BAYESIAN NETWORK - NAMED STATES + MORE THAN 2 STATES ==================
# pip install pgmpy
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

model = DiscreteBayesianNetwork([('Weather', 'Traffic'), ('Traffic', 'Late')])
sn = {'Weather': ['Sunny', 'Rainy', 'Snowy'], 'Traffic': ['Low', 'High'], 'Late': ['Yes', 'No']}

cpd_w = TabularCPD('Weather', 3, [[0.6], [0.3], [0.1]], state_names={'Weather': sn['Weather']})
cpd_t = TabularCPD('Traffic', 2, [[0.8, 0.4, 0.2],          # Low  | Sunny, Rainy, Snowy
                                  [0.2, 0.6, 0.8]],         # High
                   evidence=['Weather'], evidence_card=[3],
                   state_names={'Traffic': sn['Traffic'], 'Weather': sn['Weather']})
cpd_l = TabularCPD('Late', 2, [[0.1, 0.7],                  # Yes | Low, High
                               [0.9, 0.3]],
                   evidence=['Traffic'], evidence_card=[2],
                   state_names={'Late': sn['Late'], 'Traffic': sn['Traffic']})

model.add_cpds(cpd_w, cpd_t, cpd_l)
assert model.check_model()
infer = VariableElimination(model)
print(infer.query(['Late'], evidence={'Weather': 'Rainy'}))        # prediction (cause -> effect)
print(infer.query(['Weather'], evidence={'Late': 'Yes'}))          # diagnosis (effect -> cause)


# %% ================== 4.3 BAYESIAN NETWORK - INFERENCE BY HAND (ENUMERATION) ==================
# pip install: nothing (built-in itertools)
from itertools import product

P_B = {True: 0.001, False: 0.999}
P_E = {True: 0.002, False: 0.998}
P_A = {(True, True): 0.95, (True, False): 0.94, (False, True): 0.29, (False, False): 0.001}  # P(A=T | B,E)
P_J = {True: 0.90, False: 0.05}                       # P(J=T | A)
P_M = {True: 0.70, False: 0.01}                       # P(M=T | A)

def joint(b, e, a, j, m):                             # P(B,E,A,J,M) = product of P(node | parents)
    pa = P_A[(b, e)] if a else 1 - P_A[(b, e)]
    pj = P_J[a] if j else 1 - P_J[a]
    pm = P_M[a] if m else 1 - P_M[a]
    return P_B[b] * P_E[e] * pa * pj * pm

# P(B=T | J=T, M=T) = sum over hidden (E, A) / sum over everything not given
num = sum(joint(True, e, a, True, True) for e, a in product([True, False], repeat=2))
den = sum(joint(b, e, a, True, True) for b, e, a in product([True, False], repeat=3))
print("P(Burglary | J, M) =", round(num / den, 4))                        # 0.2842
print("P(~B, ~E, A, J, M) =", joint(False, False, True, True, True))     # one joint entry


# %% ================== 4.4 MARKOV CHAIN - SIMULATE, N-STEP, STATIONARY, SEQUENCE PROBABILITY ==================
# pip install numpy
import numpy as np

# ---- simulate (lab marble bag) ----
states = ["Red", "Blue"]
transition_matrix = np.array([[0.5, 0.5],             # from Red  -> Red, Blue
                              [0.5, 0.5]])            # from Blue -> Red, Blue

def simulate_markov_process(initial_state, num_steps):
    current = initial_state
    sequence = [current]
    for _ in range(num_steps):
        current = str(np.random.choice(states, p=transition_matrix[states.index(current)]))   # choice(a, p=probs)
        sequence.append(current)
    return sequence

print(" -> ".join(simulate_markov_process("Red", 10)))

# ---- 3-state chain ----
names = ["Sunny", "Cloudy", "Rainy"]
P = np.array([[0.6, 0.3, 0.1],                        # row = today, column = tomorrow, rows sum to 1
              [0.3, 0.4, 0.3],
              [0.2, 0.3, 0.5]])
start = np.array([1, 0, 0])                           # today Sunny
print("after 1 day :", start @ P)
print("after 5 days:", start @ np.linalg.matrix_power(P, 5))      # n-step = P^n

vals, vecs = np.linalg.eig(P.T)                       # stationary: pi P = pi
pi = np.real(vecs[:, np.argmin(abs(vals - 1))])
print("stationary  :", (pi / pi.sum()).round(4))

seq = [0, 0, 1, 2]                                    # P(Sunny, Sunny, Cloudy, Rainy | start Sunny)
print("P(sequence) :", np.prod([P[a, b] for a, b in zip(seq, seq[1:])]))

count = 0                                             # Monte Carlo: P(>= 3 rainy in 10 days)
for _ in range(2000):
    s, rainy = 0, 0
    for _ in range(10):
        s = np.random.choice(3, p=P[s])
        rainy += s == 2
    count += rainy >= 3
print("P(>= 3 rainy days in 10) ~", count / 2000)


# %% ================== 4.5 DBN BY HAND - FILTERING + PREDICTION (numpy) ==================
# pip install numpy
import numpy as np

prior = np.array([0.5, 0.5])                          # P(Rain_0)  [False, True]
T = np.array([[0.7, 0.3],                             # transition P(R_t+1 | R_t): row = R_t
              [0.3, 0.7]])
sensor = {True: np.array([0.2, 0.9]),                 # P(Umbrella=True  | R = F, T)
          False: np.array([0.8, 0.1])}                # P(Umbrella=False | R = F, T)

belief = prior.copy()
for day, umbrella in enumerate([True, True, False, True], 1):
    belief = belief @ T                               # 1) predict
    belief = belief * sensor[umbrella]                # 2) update with evidence
    belief = belief / belief.sum()                    # 3) normalise
    print(f"day {day} umbrella={umbrella}: P(Rain) = {belief[1]:.4f}")   # day1 0.8182, day2 0.8834

for k in range(1, 4):                                 # prediction: no new evidence
    belief = belief @ T
    print(f"+{k} day: P(Rain) = {belief[1]:.4f}")


# %% ================== 4.6 DYNAMIC BAYESIAN NETWORK (pgmpy) ==================
# pip install pgmpy
from pgmpy.models import DynamicBayesianNetwork as DBN
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import DBNInference

dbn = DBN()                                           # nodes are (name, time_slice)
dbn.add_edges_from([(('Rain', 0), ('Umbrella', 0)),   # intra-slice edge (sensor model)
                    (('Rain', 0), ('Rain', 1))])      # inter-slice edge (transition model)

cpd_rain0 = TabularCPD(('Rain', 0), 2, [[0.5], [0.5]])
cpd_umb = TabularCPD(('Umbrella', 0), 2, [[0.8, 0.1], [0.2, 0.9]],
                     evidence=[('Rain', 0)], evidence_card=[2])
cpd_trans = TabularCPD(('Rain', 1), 2, [[0.7, 0.3], [0.3, 0.7]],
                       evidence=[('Rain', 0)], evidence_card=[2])
dbn.add_cpds(cpd_rain0, cpd_umb, cpd_trans)
dbn.initialize_initial_state()                        # builds slice-1 CPDs from slice-0
print("check_model:", dbn.check_model())

infer = DBNInference(dbn)
# params: forward_inference(variables=[(name, t)], evidence={(name, t): state})
res = infer.forward_inference([('Rain', 1)], {('Umbrella', 0): 1})
print("P(Rain_1 | Umbrella_0 = True):", res[('Rain', 1)].values)


# %% ================== 4.7 DBN AS AN UNROLLED BN - FILTERING / SMOOTHING / PREDICTION ==================
# pip install pgmpy
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

model = DiscreteBayesianNetwork([('R0', 'R1'), ('R1', 'R2'), ('R0', 'U0'), ('R1', 'U1'), ('R2', 'U2')])
trans = [[0.7, 0.3], [0.3, 0.7]]                      # same CPT copied for every slice
sens = [[0.8, 0.1], [0.2, 0.9]]
model.add_cpds(TabularCPD('R0', 2, [[0.5], [0.5]]),
               TabularCPD('R1', 2, trans, evidence=['R0'], evidence_card=[2]),
               TabularCPD('R2', 2, trans, evidence=['R1'], evidence_card=[2]),
               TabularCPD('U0', 2, sens, evidence=['R0'], evidence_card=[2]),
               TabularCPD('U1', 2, sens, evidence=['R1'], evidence_card=[2]),
               TabularCPD('U2', 2, sens, evidence=['R2'], evidence_card=[2]))
assert model.check_model()
infer = VariableElimination(model)
ev = {'U0': 1, 'U1': 1, 'U2': 1}
print("FILTERING  P(R2 | U0..U2):", infer.query(['R2'], evidence=ev).values)
print("SMOOTHING  P(R0 | U0..U2):", infer.query(['R0'], evidence=ev).values)
print("PREDICTION P(R2 | U0)    :", infer.query(['R2'], evidence={'U0': 1}).values)
print("MOST LIKELY R0,R1,R2     :", infer.map_query(['R0', 'R1', 'R2'], evidence=ev, show_progress=False))


# %% ================== 5.1 EDA - LOAD + INSPECT ==================
# pip install pandas seaborn
import pandas as pd
import seaborn as sns

df = sns.load_dataset('titanic')          # or: df = pd.read_csv('file.csv')  params: sep=',', header=0, usecols=[...]
print(df.shape)                           # rows, columns
print(df.columns.tolist(), df.dtypes)
print(df.head(), df.tail(3))              # head(n=5)
df.info()                                 # dtypes + non-null counts
print(df.describe())                      # numeric summary ; describe(include='all') -> categorical too
print(df.isnull().sum())                  # missing per column
print(df.duplicated().sum())              # duplicate rows
print(df['sex'].value_counts())           # value_counts(normalize=True) -> proportions
print(df['embarked'].unique(), df.nunique())
print(df.groupby('sex')['survived'].mean())
print(df.groupby(['pclass', 'sex'])['survived'].agg(['mean', 'count']))
print(pd.crosstab(df['pclass'], df['survived']))
print(df.corr(numeric_only=True)['survived'].sort_values())
print(df[df['age'] > 60][['sex', 'age']].head())          # filter rows
print(df.loc[0:2, ['sex', 'age']], df.iloc[0:3, 0:3])     # loc = labels, iloc = positions
print(df.sort_values('fare', ascending=False).head(3))
df['family_size'] = df['sibsp'] + df['parch'] + 1          # new column
df = df.rename(columns={'sex': 'gender'}).drop(columns=['alive'])


# %% ================== 5.2 EDA - MISSING VALUES (ALL WAYS) ==================
# pip install pandas seaborn scikit-learn
import seaborn as sns
from sklearn.impute import SimpleImputer

df = sns.load_dataset('titanic')
print(df.isnull().sum())

print(df.dropna().shape)                                              # drop rows with ANY NaN
print(df.dropna(subset=['age']).shape)                                # drop rows where age is NaN
print(df.drop(columns=['deck']).shape)                                # drop a mostly-empty column

df['age'] = df['age'].fillna(df['age'].mean())                        # numeric -> mean
df['fare'] = df['fare'].fillna(df['fare'].median())                   # numeric -> median (outliers)
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])      # categorical -> mode
df['deck'] = df['deck'].astype(str).fillna('Unknown')                 # constant
df['embark_town'] = df['embark_town'].ffill()                         # forward fill

d = sns.load_dataset('titanic')
d['age'] = d['age'].fillna(d.groupby('pclass')['age'].transform('median'))   # group-wise fill
imp = SimpleImputer(strategy='median')            # params: strategy='mean'|'median'|'most_frequent'|'constant', fill_value=
d[['fare']] = imp.fit_transform(d[['fare']])
print(df.isnull().sum().sum(), d['age'].isnull().sum())


# %% ================== 5.3 EDA - ENCODING (LABEL, MAP, ONE-HOT, ORDINAL) ==================
# pip install pandas seaborn scikit-learn
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder

df = sns.load_dataset('titanic')
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])

le = LabelEncoder()                                                   # binary / target labels (alphabetical)
df['sex_le'] = le.fit_transform(df['sex'])
print(le.classes_)                                                    # ['female' 'male'] -> 0, 1

df['sex_map'] = df['sex'].map({'male': 0, 'female': 1})               # manual mapping

dummies = pd.get_dummies(df, columns=['embarked'], drop_first=True, dtype=int)   # params: columns=[..], drop_first, dtype=int, prefix=
print(dummies.filter(like='embarked').head(3))

ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')     # params: drop='first', handle_unknown, sparse_output
print(ohe.fit_transform(df[['embarked']])[:3], ohe.get_feature_names_out())

oe = OrdinalEncoder(categories=[['Third', 'Second', 'First']])        # order matters -> 0 < 1 < 2
df['class_ord'] = oe.fit_transform(df[['class']].astype(str))
print(df[['class', 'class_ord']].drop_duplicates())


# %% ================== 5.4 EDA - SCALING (STANDARD, MINMAX, ROBUST) ==================
# pip install pandas seaborn scikit-learn
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

df = sns.load_dataset('titanic')[['age', 'fare', 'pclass', 'survived']].dropna()
X, y = df[['age', 'fare']], df['survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()                         # z = (x - mean) / std -> mean 0, std 1
X_train_s = scaler.fit_transform(X_train)         # fit on TRAIN only
X_test_s = scaler.transform(X_test)               # transform test (never fit_transform on test)
print(scaler.mean_, scaler.scale_)
print(scaler.inverse_transform(X_test_s[:2]))     # back to original units

print(MinMaxScaler().fit_transform(X)[:3])        # (x - min) / (max - min) -> 0..1   params: feature_range=(0, 1)
print(RobustScaler().fit_transform(X)[:3])        # (x - median) / IQR -> resistant to outliers

d = df.copy()
cols = ['fare', 'pclass']                         # scale only some columns
d[cols] = StandardScaler().fit_transform(d[cols])
print(d.head(3))


# %% ================== 5.5 EDA - OUTLIERS (IQR + Z-SCORE) + DUPLICATES ==================
# pip install numpy pandas seaborn
import numpy as np
import seaborn as sns

df = sns.load_dataset('titanic')
df = df.drop_duplicates()                                             # params: subset=[..], keep='first'

q1, q3 = df['fare'].quantile(0.25), df['fare'].quantile(0.75)
iqr = q3 - q1
low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print("IQR outliers:", ((df['fare'] < low) | (df['fare'] > high)).sum())
df_removed = df[(df['fare'] >= low) & (df['fare'] <= high)]           # remove
df['fare_capped'] = df['fare'].clip(lower=low, upper=high)           # or cap

z = (df['fare'] - df['fare'].mean()) / df['fare'].std()
print("Z-score outliers (|z| > 3):", (np.abs(z) > 3).sum())
print(df.shape, df_removed.shape)


# %% ================== 5.6 EDA - VISUALIZATION ==================
# pip install pandas matplotlib seaborn
import matplotlib.pyplot as plt
import seaborn as sns

df = sns.load_dataset('titanic')

df[['age', 'fare']].hist(bins=20, figsize=(8, 4)); plt.show()                       # histograms
sns.histplot(data=df, x='age', bins=20, kde=True); plt.title("Age"); plt.show()       # + density curve
sns.countplot(x='survived', hue='sex', data=df); plt.title("Survival Count"); plt.show()
sns.barplot(x='sex', y='survived', data=df); plt.title("Survival Rate"); plt.show()   # mean per category
sns.boxplot(x='pclass', y='age', data=df); plt.title("Age by Class"); plt.show()
sns.scatterplot(x='age', y='fare', hue='survived', data=df); plt.show()
plt.plot([1, 2, 3, 4], [10, 20, 15, 30], marker='o', linestyle='--', color='r', label='line')
plt.xlabel('x'); plt.ylabel('y'); plt.legend(); plt.grid(True); plt.show()
df['sex'].value_counts().plot.pie(autopct='%1.1f%%'); plt.ylabel(''); plt.show()
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt='.2f')     # params: annot, cmap, fmt
plt.title("Correlation Heatmap"); plt.show()
sns.pairplot(df[['survived', 'age', 'fare', 'pclass']].dropna(), hue='survived'); plt.show()

fig, axes = plt.subplots(1, 3, figsize=(12, 3))                                     # several plots in one figure
sns.histplot(df['age'], ax=axes[0])
sns.countplot(x='sex', data=df, ax=axes[1])
sns.boxplot(x='pclass', y='fare', data=df, ax=axes[2])
plt.tight_layout(); plt.savefig("eda.png"); plt.show()


# %% ================== 5.7 TRAIN-TEST SPLIT VARIANTS + CROSS VALIDATION ==================
# pip install numpy pandas seaborn scikit-learn
import numpy as np
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import (KFold, LeaveOneOut, StratifiedKFold,
                                     cross_val_score, train_test_split)

df = sns.load_dataset('titanic')
X = df[['age', 'fare']].fillna(df[['age', 'fare']].mean())
y = df['survived']

# params: train_test_split(X, y, test_size=0.2, train_size=None, random_state=42, shuffle=True, stratify=None)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)              # 80/20
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)  # 70/30, same class ratio
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)                # 60/20/20:
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)     # 0.25 x 0.8 = 0.2
print(len(X_train), len(X_val), len(X_test))

kf = KFold(n_splits=5, shuffle=True, random_state=42)            # params: n_splits, shuffle, random_state
model = LogisticRegression()
scores = []
for train_idx, test_idx in kf.split(X):
    model.fit(X.iloc[train_idx], y.iloc[train_idx])
    scores.append(accuracy_score(y.iloc[test_idx], model.predict(X.iloc[test_idx])))
print("K-Fold Average Accuracy:", np.mean(scores))

Xs, ys = X.iloc[:100], y.iloc[:100]                              # LOOCV: K = number of rows (slow -> 100 rows)
loo = []
for train_idx, test_idx in LeaveOneOut().split(Xs):
    model.fit(Xs.iloc[train_idx], ys.iloc[train_idx])
    loo.append(accuracy_score(ys.iloc[test_idx], model.predict(Xs.iloc[test_idx])))
print("LOOCV Average Accuracy:", np.mean(loo))

# params: cross_val_score(model, X, y, cv=5, scoring='accuracy'|'f1'|'r2'|'neg_mean_squared_error')
print("cross_val_score:", cross_val_score(LogisticRegression(), X, y, cv=5, scoring='accuracy').mean())
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)  # keeps class ratio in every fold
print("StratifiedKFold:", cross_val_score(LogisticRegression(), X, y, cv=skf).mean())


# %% ================== 5.8 CLASSIFICATION METRICS - CONFUSION MATRIX, REPORT, ROC/AUC ==================
# pip install pandas matplotlib seaborn scikit-learn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

df = sns.load_dataset('titanic')[['pclass', 'sex', 'age', 'fare', 'survived']].dropna()
df['sex'] = df['sex'].map({'male': 0, 'female': 1})
X, y = df.drop(columns='survived'), df['survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_train, y_train)
y_pred = model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)                 # rows = actual, cols = predicted -> [[TN FP], [FN TP]]
tn, fp, fn, tp = cm.ravel()
print(cm)
print("Accuracy :", accuracy_score(y_test, y_pred), "= (TP+TN)/all")
print("Precision:", precision_score(y_test, y_pred), "= TP/(TP+FP)")    # params: average='binary'|'macro'|'weighted'
print("Recall   :", recall_score(y_test, y_pred), "= TP/(TP+FN)")
print("F1       :", f1_score(y_test, y_pred), "= 2PR/(P+R)")
print("Specificity:", tn / (tn + fp))
print(classification_report(y_test, y_pred, target_names=['Died', 'Survived']))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion Matrix"); plt.show()
ConfusionMatrixDisplay.from_predictions(y_test, y_pred); plt.show()      # one-line version

probabilities = model.predict_proba(X_test)[:, 1]     # ROC needs probability of class 1
fpr, tpr, thresholds = roc_curve(y_test, probabilities)
roc_auc = roc_auc_score(y_test, probabilities)        # 1.0 perfect, 0.5 random
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.2f})')
plt.fill_between(fpr, tpr, alpha=0.3)
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate'); plt.title('ROC Curve')
plt.legend(loc='lower right'); plt.show()


# %% ================== 5.9 REGRESSION METRICS - MAE, MSE, RMSE, R2 ==================
# pip install numpy scikit-learn
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

y_true = np.array([3.0, 5.0, 2.5, 7.0, 4.5])
y_pred = np.array([2.8, 5.4, 2.9, 6.5, 4.0])

mse = mean_squared_error(y_true, y_pred)              # params: (y_true, y_pred)
print("MAE :", mean_absolute_error(y_true, y_pred))   # mean |y - y_hat|
print("MSE :", mse)                                   # mean (y - y_hat)^2
print("RMSE:", np.sqrt(mse))                          # same units as y
print("R2  :", r2_score(y_true, y_pred))              # 1 perfect, 0 = predicting the mean

res = y_true - y_pred                                 # residuals
print("manual R2:", 1 - (res ** 2).sum() / ((y_true - y_true.mean()) ** 2).sum())


# %% ================== 6.1 LINEAR REGRESSION - SIMPLE (ONE FEATURE) ==================
# pip install numpy matplotlib scikit-learn
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
x = rng.uniform(1, 10, 60)                            # hours studied
y = 3.5 * x + 10 + rng.normal(0, 2, 60)               # marks
X = x.reshape(-1, 1)                                  # sklearn needs 2-D X: (n_samples, n_features)

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
LR = LinearRegression()                               # params: fit_intercept=True
ModelLR = LR.fit(x_train, y_train)
PredictionLR = ModelLR.predict(x_test)

print("slope b1:", LR.coef_[0], " intercept b0:", LR.intercept_)
print("RMSE:", np.sqrt(mean_squared_error(y_test, PredictionLR)))
print("===LR Testing Accuracy===", r2_score(y_test, PredictionLR) * 100)
print("predict for 8 hours:", LR.predict([[8]]))

xm, ym = x_train.mean(), y_train.mean()               # manual least squares
b1 = ((x_train.ravel() - xm) * (y_train - ym)).sum() / ((x_train.ravel() - xm) ** 2).sum()
print("manual b1, b0:", b1, ym - b1 * xm)

plt.scatter(x_test, y_test, label='actual')
plt.plot(x_test, PredictionLR, 'r-', label='regression line')
plt.xlabel('Hours'); plt.ylabel('Marks'); plt.legend(); plt.title('Simple Linear Regression'); plt.show()


# %% ================== 6.2 LINEAR REGRESSION - MULTIPLE FEATURES ==================
# pip install numpy pandas matplotlib scikit-learn
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = fetch_california_housing(as_frame=True).frame    # target = MedHouseVal
x = df.drop(columns='MedHouseVal')
y = df['MedHouseVal']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

scaler = StandardScaler()                             # optional for LR, makes coefficients comparable
x_train_s = scaler.fit_transform(x_train)
x_test_s = scaler.transform(x_test)

LR = LinearRegression().fit(x_train_s, y_train)
pred = LR.predict(x_test_s)
print(pd.Series(LR.coef_, index=x.columns).sort_values())     # feature impact
print("MSE:", mean_squared_error(y_test, pred), " RMSE:", np.sqrt(mean_squared_error(y_test, pred)))
print("R2 :", r2_score(y_test, pred), "  LR.score():", LR.score(x_test_s, y_test))   # score() = R2

new = pd.DataFrame([x.iloc[0].values], columns=x.columns)      # new row: same columns & order
print("prediction for new row:", LR.predict(scaler.transform(new)))

plt.scatter(y_test, pred, alpha=0.3)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')       # perfect-prediction line
plt.xlabel('Actual'); plt.ylabel('Predicted'); plt.title('Actual vs Predicted'); plt.show()


# %% ================== 6.3 LOGISTIC REGRESSION - BINARY, PROBABILITY, THRESHOLD, MULTI-CLASS ==================
# pip install numpy pandas seaborn scikit-learn
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = sns.load_dataset('titanic')[['survived', 'pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked']]
df['age'] = df['age'].fillna(df['age'].median())
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
df['sex'] = df['sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['embarked'], drop_first=True, dtype=int)

X, y = df.drop(columns='survived'), df['survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# params: LogisticRegression(C=1.0 (smaller = stronger regularisation), penalty='l2', solver='lbfgs', max_iter=100)
LogR = LogisticRegression(max_iter=1000)
LogR.fit(X_train, y_train)
y_pred = LogR.predict(X_test)                                     # threshold 0.5
print("Accuracy:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
proba = LogR.predict_proba(X_test)                                # [P(class 0), P(class 1)]
print(proba[:3])
print("threshold 0.7:", (proba[:, 1] >= 0.7).astype(int)[:10])  # custom threshold
print("coef:", LogR.coef_, " intercept:", LogR.intercept_)

sigmoid = lambda z: 1 / (1 + np.exp(-z))                          # p = sigmoid(w.x + b)
print("manual p:", sigmoid(X_test[0] @ LogR.coef_[0] + LogR.intercept_[0]), " sklearn:", proba[0, 1])

Xi, yi = load_iris(return_X_y=True)                               # multi-class (3 classes)
Xtr, Xte, ytr, yte = train_test_split(Xi, yi, test_size=0.2, random_state=42)
multi = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
print("multi-class accuracy:", multi.score(Xte, yte), " classes:", multi.classes_)


# %% ================== 6.4 KNN - CLASSIFIER, BEST K, OPTIONS, GRID SEARCH, REGRESSOR ==================
# pip install numpy matplotlib scikit-learn
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
scaler = StandardScaler()                                   # KNN is distance based -> ALWAYS scale
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# params: KNeighborsClassifier(n_neighbors=5, weights='uniform'|'distance', metric='minkowski'|'euclidean'|'manhattan', p=2)
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)
print("Accuracy (k=5):", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

ks = range(1, 26, 2)                                        # odd k avoids ties
accs = [KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train).score(X_test, y_test) for k in ks]
print("Best k:", list(ks)[int(np.argmax(accs))])
plt.plot(list(ks), accs, marker='o'); plt.xlabel('k'); plt.ylabel('Accuracy'); plt.title('Choosing k'); plt.show()

knn2 = KNeighborsClassifier(n_neighbors=5, weights='distance', metric='manhattan').fit(X_train, y_train)
print("distance-weighted manhattan:", knn2.score(X_test, y_test))
print("neighbours of 1st test row:", knn.kneighbors(X_test[:1]))   # (distances, indices)

grid = GridSearchCV(KNeighborsClassifier(), {'n_neighbors': range(1, 21), 'weights': ['uniform', 'distance']}, cv=5)
grid.fit(X_train, y_train)                                  # params: GridSearchCV(model, param_grid, cv=5, scoring=None)
print("GridSearch:", grid.best_params_, grid.best_score_)

def knn_predict(Xtr, ytr, x, k=5):                          # from scratch: distance + majority vote
    dist = np.sqrt(((Xtr - x) ** 2).sum(axis=1))
    return np.bincount(ytr[np.argsort(dist)[:k]]).argmax()
print("manual accuracy:", np.mean([knn_predict(X_train, y_train, x) == t for x, t in zip(X_test, y_test)]))

xr = np.linspace(0, 6, 80).reshape(-1, 1)                   # KNN regressor = average of neighbours
yr = np.sin(xr).ravel()
print("KNN regressor predict(3.0):", KNeighborsRegressor(n_neighbors=5).fit(xr, yr).predict([[3.0]]))


# %% ================== 6.5 DECISION TREE - CLASSIFIER, DEPTH, RULES, PLOT, REGRESSOR, GINI/ENTROPY ==================
# pip install numpy pandas matplotlib seaborn scikit-learn
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text, plot_tree

df = sns.load_dataset('titanic')[['survived', 'pclass', 'sex', 'age', 'fare']].dropna()
df['sex'] = df['sex'].map({'male': 0, 'female': 1})
x, y = df.drop(columns='survived'), df['survived']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

DT = DecisionTreeClassifier()                                     # lab code (no limit -> overfits)
ModelDT = DT.fit(x_train, y_train)
PredictionDT = DT.predict(x_test)
print("===DT Training Accuracy===", f"{DT.score(x_train, y_train) * 100:.2f}%")
print("===DT Testing Accuracy===", f"{accuracy_score(y_test, PredictionDT) * 100:.2f}%")

for d in (1, 2, 3, 5, None):                                      # control overfitting with depth
    m = DecisionTreeClassifier(max_depth=d, random_state=42).fit(x_train, y_train)
    print(f"max_depth={d}: train={m.score(x_train, y_train):.3f} test={m.score(x_test, y_test):.3f}")

# params: DecisionTreeClassifier(criterion='gini'|'entropy', max_depth=None, min_samples_split=2,
#                                min_samples_leaf=1, ccp_alpha=0.0, random_state=None)
best = DecisionTreeClassifier(criterion='entropy', max_depth=3, min_samples_split=10, random_state=42)
best.fit(x_train, y_train)
print("test acc:", best.score(x_test, y_test), " depth:", best.get_depth(), " leaves:", best.get_n_leaves())
print("importance:", dict(zip(x.columns, best.feature_importances_.round(3))))
print(export_text(best, feature_names=list(x.columns)))          # if/else rules
plt.figure(figsize=(14, 6))
plot_tree(best, feature_names=list(x.columns), class_names=['Died', 'Survived'], filled=True); plt.show()
print("predict new:", best.predict(pd.DataFrame([[1, 1, 30, 80]], columns=x.columns)))

reg = DecisionTreeRegressor(max_depth=4, random_state=42)         # regression version (predicts a number)
xr = df[['pclass', 'sex', 'age']]
xr_tr, xr_te, yr_tr, yr_te = train_test_split(xr, df['fare'], test_size=0.2, random_state=42)
print("DT regressor R2:", r2_score(yr_te, reg.fit(xr_tr, yr_tr).predict(xr_te)))

def gini(counts):                                                 # by hand
    p = np.array(counts) / sum(counts)
    return 1 - (p ** 2).sum()
def entropy(counts):
    p = np.array(counts) / sum(counts)
    p = p[p > 0]
    return -(p * np.log2(p)).sum()
parent, left, right = [9, 5], [6, 1], [3, 4]
gain = entropy(parent) - (7 / 14 * entropy(left) + 7 / 14 * entropy(right))
print("gini:", gini(parent), " entropy:", entropy(parent), " information gain:", gain)


# %% ================== 6.6 COMPARE MODELS (LOGISTIC vs KNN vs DECISION TREE) ==================
# pip install pandas matplotlib seaborn scikit-learn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

df = sns.load_dataset('titanic')[['survived', 'pclass', 'sex', 'age', 'fare']].dropna()
df['sex'] = df['sex'].map({'male': 0, 'female': 1})
X, y = df.drop(columns='survived'), df['survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train, X_test = scaler.fit_transform(X_train), scaler.transform(X_test)

models = {"Logistic Regression": LogisticRegression(max_iter=1000),
          "KNN": KNeighborsClassifier(n_neighbors=7),
          "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42)}
accs = {}
for name, m in models.items():
    m.fit(X_train, y_train)
    accs[name] = accuracy_score(y_test, m.predict(X_test))
    print(f"{name}: {accs[name]:.4f}")
print("Best model:", max(accs, key=accs.get))

plt.bar(accs.keys(), accs.values(), color=['steelblue', 'orange', 'green'])
plt.ylim(0, 1); plt.ylabel('Accuracy'); plt.title('Model Comparison'); plt.show()


# %% ================== 7.1 K-MEANS - LAB CODE (ELBOW + CLUSTER PLOT) ==================
# pip install numpy pandas matplotlib scikit-learn
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('Mall_Customers.csv')
x = df.iloc[:, [3, 4]].values                  # Annual Income, Spending Score

# params: KMeans(n_clusters=8, init='k-means++'|'random', n_init=10, max_iter=300, random_state=None)
wcss_list = []                                 # elbow method: WCSS (inertia_) for k = 1..10
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(x)
    wcss_list.append(kmeans.inertia_)
plt.plot(range(1, 11), wcss_list, marker='o')
plt.title('The Elbow Method Graph'); plt.xlabel('Number of clusters (k)'); plt.ylabel('WCSS'); plt.show()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(x)
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42, n_init=10)
y_predict = kmeans.fit_predict(X_scaled)                         # cluster label of every row
centers = scaler.inverse_transform(kmeans.cluster_centers_)      # centroids back to original units

colors = ['blue', 'green', 'red', 'black', 'purple']
for k in range(5):
    plt.scatter(x[y_predict == k, 0], x[y_predict == k, 1], s=100, c=colors[k], label=f'Cluster {k + 1}')
plt.scatter(centers[:, 0], centers[:, 1], s=300, c='yellow', label='Centroid')
plt.title('Clusters of customers'); plt.xlabel('Annual Income (k$)'); plt.ylabel('Spending Score (1-100)')
plt.legend(); plt.show()


# %% ================== 7.2 K-MEANS - ALL FEATURES: DROP ID, ENCODE, UNSCALED vs SCALED ==================
# pip install pandas matplotlib scikit-learn
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('Mall_Customers.csv')
X = df.drop(columns=['CustomerID'])                              # never use ID (or a label column) as a feature
X = pd.get_dummies(X, drop_first=True, dtype=int)                # text column (Genre/Gender) -> 0/1

km_raw = KMeans(n_clusters=5, random_state=42, n_init=10)
labels_raw = km_raw.fit_predict(X)                               # (a) unscaled: big-number columns dominate

X_scaled = X.copy()
num_cols = X.columns                                             # or a subset, e.g. [c for c in X.columns if c != 'Age']
X_scaled[num_cols] = StandardScaler().fit_transform(X[num_cols]) # (b) scaled: every feature counts equally
km_sc = KMeans(n_clusters=5, random_state=42, n_init=10)
labels_sc = km_sc.fit_predict(X_scaled)

print("silhouette unscaled:", silhouette_score(X, labels_raw))   # -1..1, higher = better clusters
print("silhouette scaled  :", silhouette_score(X_scaled, labels_sc))
df['cluster'] = labels_sc
print(df['cluster'].value_counts().sort_index())
print(df.drop(columns='CustomerID').groupby('cluster').mean(numeric_only=True).round(1))   # cluster profiles

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(df.iloc[:, 3], df.iloc[:, 4], c=labels_raw, cmap='viridis'); ax[0].set_title('Unscaled')
ax[1].scatter(df.iloc[:, 3], df.iloc[:, 4], c=labels_sc, cmap='viridis'); ax[1].set_title('Scaled')
for a in ax:
    a.set_xlabel('Annual Income'); a.set_ylabel('Spending Score')
plt.tight_layout(); plt.show()


# %% ================== 7.3 K-MEANS - CHOOSE K WITH SILHOUETTE + COMPARE WITH TRUE LABELS + PREDICT NEW ==================
# pip install pandas matplotlib seaborn scikit-learn
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

df = sns.load_dataset('iris')
X = df.drop(columns='species')                                   # unsupervised: drop the label
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

scores = {}
for k in range(2, 9):                                            # silhouette needs k >= 2
    scores[k] = silhouette_score(X_scaled, KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_scaled))
print({k: round(v, 3) for k, v in scores.items()}, " best k:", max(scores, key=scores.get))
plt.plot(list(scores), list(scores.values()), marker='o')
plt.xlabel('k'); plt.ylabel('Silhouette score'); plt.title('Silhouette Method'); plt.show()

km = KMeans(n_clusters=3, random_state=42, n_init=10)
df['cluster'] = km.fit_predict(X_scaled)
print(pd.crosstab(df['species'], df['cluster']))                 # how clusters match real classes
print("inertia:", km.inertia_, " iterations:", km.n_iter_)
print("labels_:", km.labels_[:10])

new = pd.DataFrame([[5.0, 3.4, 1.5, 0.2]], columns=X.columns)
print("new flower -> cluster", km.predict(scaler.transform(new)))   # same scaler as training

plt.scatter(X_scaled[:, 2], X_scaled[:, 3], c=df['cluster'], cmap='viridis')
plt.scatter(km.cluster_centers_[:, 2], km.cluster_centers_[:, 3], c='red', marker='X', s=250, label='Centroids')
plt.xlabel('petal length (scaled)'); plt.ylabel('petal width (scaled)'); plt.legend(); plt.show()


# %% ================== 7.4 K-MEANS - FROM SCRATCH (numpy) ==================
# pip install numpy scikit-learn
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

X, _ = make_blobs(n_samples=200, centers=3, random_state=42)

def my_kmeans(X, k, iters=100, seed=0):
    rng = np.random.default_rng(seed)
    centroids = X[rng.choice(len(X), k, replace=False)]                     # 1) random centroids
    for _ in range(iters):
        dist = np.linalg.norm(X[:, None] - centroids[None, :], axis=2)      # distance to each centroid
        labels = dist.argmin(axis=1)                                        # 2) assign to nearest
        new = np.array([X[labels == j].mean(axis=0) for j in range(k)])     # 3) move to the mean
        if np.allclose(new, centroids):                                     # 4) stop when stable
            break
        centroids = new
    return labels, centroids, ((X - centroids[labels]) ** 2).sum()          # inertia = WCSS

labels, cents, inertia = my_kmeans(X, 3)
print("my inertia:", inertia, " sklearn inertia:", KMeans(n_clusters=3, random_state=42, n_init=10).fit(X).inertia_)
