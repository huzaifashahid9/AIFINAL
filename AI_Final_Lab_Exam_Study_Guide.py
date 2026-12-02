#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
################################################################################################
#  AI-2002  ARTIFICIAL INTELLIGENCE LAB  --  FINAL LAB EXAM  |  COMPLETE STUDY & PRACTICE FILE  #
################################################################################################

SYLLABUS COVERED (everything after the Lab Mid Exam: Labs 06-12)
  PART 1  Local Search + Genetic Algorithm (GA)          (Lab 06)
  PART 2  Constraint Satisfaction Problems (CSP)         (Lab 07)   -> Google OR-Tools CP-SAT
  PART 3  Adversarial Search (Minimax, Alpha-Beta)       (Lab 08)
  PART 4  Bayesian Network, Markov Model, Dynamic BN     (Lab 09)   -> pgmpy / numpy
  PART 5  EDA + Preprocessing + Evaluation Metrics       (Lab 10)   -> pandas, seaborn, sklearn
  PART 6  Supervised Learning: Linear Reg, Logistic Reg,
          KNN, Decision Tree (+ SVM from Lab 11)         (Lab 10/11 + ML Tasks PDF)
  PART 7  Unsupervised Learning: K-Means ONLY            (Lab 12)
  PART 8  Exam toolkit: function/parameter reference, mock questions, mistakes to avoid

HOW THIS FILE IS BUILT (read once!)
  * EVERY section is ONE self-contained function  ->  `def sec_X_Y():`
    - All imports are INSIDE the function, so you can copy the body into a Jupyter / Colab
      cell (remove the `def` line and un-indent) and it runs on its own.
  * Each section = one topic / one question type.  No "generalised" mega-code.
  * Run a section :        python AI_Final_Lab_Exam_Study_Guide.py 1.7
  * Run a whole part:      python AI_Final_Lab_Exam_Study_Guide.py 1        (all 1.x sections)
  * List all sections:     python AI_Final_Lab_Exam_Study_Guide.py
  * Run everything:        python AI_Final_Lab_Exam_Study_Guide.py all
  * No plot windows (just save PNGs):   add  --headless   (e.g.  ... all --headless)

------------------------------------------------------------------------------------------------
SETUP  (do this ONCE, today -- not in the exam)
------------------------------------------------------------------------------------------------
 1) Check Python (3.9 or newer is fine):
        python --version            (Windows)       python3 --version   (Mac / Linux)

 2) OPTIONAL but clean -- make a virtual environment:
        python -m venv venv
        venv\\Scripts\\activate              (Windows)
        source venv/bin/activate            (Mac / Linux)

 3) INSTALL EVERYTHING AT ONCE:
        pip install numpy pandas matplotlib seaborn scikit-learn ortools pgmpy

 4) ...or ONE LIBRARY AT A TIME (if one fails you know which):
        pip install numpy              # arrays, math, random numbers
        pip install pandas             # DataFrames, read_csv, EDA
        pip install matplotlib         # plots (plt.plot, plt.scatter, plt.bar ...)
        pip install seaborn            # nicer plots (heatmap, countplot, load_dataset)
        pip install scikit-learn       # ML:  import name is  sklearn
        pip install ortools            # CSP:  from ortools.sat.python import cp_model
        pip install pgmpy              # Bayesian Networks / DBN

 5) Google Colab / Jupyter notebook (put "!" in front):
        !pip install ortools pgmpy
        (Colab already has numpy, pandas, matplotlib, seaborn, scikit-learn)
    Install Jupyter itself:   pip install notebook      then run:   jupyter notebook

 6) If `pip` is not found:   python -m pip install ortools
    If permission error:      pip install --user ortools
    If Linux says "externally-managed-environment":  pip install --break-system-packages ortools
    Upgrade a library:        pip install --upgrade scikit-learn
    Check installed version:  pip show ortools        or      pip list

 7) Verify it all works:   python AI_Final_Lab_Exam_Study_Guide.py 0.1

 8) Genie / GeNIe (Lab 09 GUI tool, only for drawing Bayesian networks by hand):
        https://download.bayesfusion.com/files.html?category=Academia
    (Everything in the exam can be done with pgmpy code, which is in PART 4.)

 PACKAGE vs IMPORT NAME  (classic exam trap):
        pip install scikit-learn   ->  import sklearn
        pip install ortools        ->  from ortools.sat.python import cp_model
        pip install pgmpy          ->  from pgmpy.models import ...
------------------------------------------------------------------------------------------------
"""

import os
import sys

# ==============================================================================================
#  INFRASTRUCTURE (the section registry + command-line runner). You do NOT need to learn this.
# ==============================================================================================
SECTIONS = {}          # "1.1" -> (title, function)


def section(sid, title):
    """Decorator that registers a function as a runnable study section."""
    def deco(fn):
        SECTIONS[sid] = (title, fn)
        return fn
    return deco


def banner(text):
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)


# --- Practice-data helpers (ONLY so this file also works offline). In the exam you will just
#     load the dataset the question names, e.g.  sns.load_dataset('titanic') -----------------
def load_titanic():
    """EXAM LINE:  df = sns.load_dataset('titanic')   (needs internet the first time)"""
    import seaborn as sns
    return sns.load_dataset("titanic")


def load_california():
    """EXAM LINE:  housing = fetch_california_housing(as_frame=True); df = housing.frame
    Falls back to a synthetic look-alike if you are offline."""
    import numpy as np
    import pandas as pd
    try:
        from sklearn.datasets import fetch_california_housing
        return fetch_california_housing(as_frame=True).frame
    except Exception:
        print("[offline] using synthetic California-like data for practice")
        rng = np.random.default_rng(0)
        n = 2000
        df = pd.DataFrame({
            "MedInc": rng.gamma(4, 1, n), "HouseAge": rng.integers(1, 52, n).astype(float),
            "AveRooms": rng.normal(5.4, 1, n), "AveBedrms": rng.normal(1.1, 0.2, n),
            "Population": rng.integers(100, 5000, n).astype(float),
            "AveOccup": rng.normal(3, 0.5, n),
            "Latitude": rng.uniform(32.5, 42, n), "Longitude": rng.uniform(-124, -114, n)})
        df["MedHouseVal"] = (0.45 * df["MedInc"] + 0.01 * df["HouseAge"]
                             + rng.normal(0, 0.4, n)).clip(0.15, 5)
        return df


def ensure_mall_csv(path="Mall_Customers.csv"):
    """Lab 12 reads 'Mall_Customers.csv'. If you do not have it, this creates a look-alike."""
    import numpy as np
    import pandas as pd
    if os.path.exists(path):
        return path
    rng = np.random.default_rng(1)
    centers = [(25, 20), (25, 80), (55, 50), (88, 17), (88, 82)]     # income, spending
    rows = []
    for c in centers:
        for _ in range(40):
            rows.append((c[0] + rng.normal(0, 7), np.clip(c[1] + rng.normal(0, 7), 1, 99)))
    df = pd.DataFrame(rows, columns=["Annual Income (k$)", "Spending Score (1-100)"]).round(0)
    df.insert(0, "CustomerID", range(1, len(df) + 1))
    df.insert(1, "Genre", rng.choice(["Male", "Female"], len(df)))
    df.insert(2, "Age", rng.integers(18, 70, len(df)))
    df.to_csv(path, index=False)
    print(f"[created practice file {path}]")
    return path


# ==============================================================================================
#  PART 0 : ENVIRONMENT
# ==============================================================================================
@section("0.1", "Check that all libraries are installed (prints the pip command if one is missing)")
def sec_0_1():
    import importlib
    libs = [("numpy", "numpy"), ("pandas", "pandas"), ("matplotlib", "matplotlib"),
            ("seaborn", "seaborn"), ("sklearn", "scikit-learn"),
            ("ortools", "ortools"), ("pgmpy", "pgmpy")]
    print("Python", sys.version.split()[0])
    missing = []
    for imp, pipname in libs:
        try:
            m = importlib.import_module(imp)
            print(f"  OK       {imp:<12} {getattr(m, '__version__', '')}")
        except Exception as e:
            print(f"  MISSING  {imp:<12} -> pip install {pipname}   ({type(e).__name__})")
            missing.append(pipname)
    if not missing:
        print("\nAll libraries installed. You are ready.")
    else:
        print("\nInstall the missing ones with:\n   pip install " + " ".join(missing))


@section("0.2", "Install commands for every library (copy-paste list)")
def sec_0_2():
    print("""
ALL AT ONCE:
  pip install numpy pandas matplotlib seaborn scikit-learn ortools pgmpy

ONE BY ONE:
  pip install numpy
  pip install pandas
  pip install matplotlib
  pip install seaborn
  pip install scikit-learn
  pip install ortools
  pip install pgmpy

COLAB / JUPYTER CELL:
  !pip install ortools pgmpy

IMPORT NAMES (what you type in Python):
  import numpy as np
  import pandas as pd
  import matplotlib.pyplot as plt
  import seaborn as sns
  from sklearn.<module> import <Class>
  from ortools.sat.python import cp_model
  from pgmpy.models import DiscreteBayesianNetwork
""")


# ==============================================================================================
#  PART 1 : LOCAL SEARCH  +  GENETIC ALGORITHM   (Lab 06)
#  Theory in one glance
#    Beam search       : keep only the best k (beam width) candidates per level, using h(n).
#                        NOT complete, NOT optimal.  Discarded paths are never revisited.
#    Hill climbing     : always move to a better neighbour. Stops at local maximum/plateau/ridge.
#       simple         : first better neighbour (uses break)
#       steepest-ascent: best of ALL neighbours
#       stochastic     : random better neighbour
#    Simulated annealing: sometimes accepts WORSE moves (prob = e^(delta/T)), T cools down.
#    Genetic algorithm : population -> fitness -> selection -> crossover -> mutation -> repeat
#                        stops by: max generations / fitness threshold / stagnation / diversity
# ==============================================================================================
@section("1.1", "Beam Search on a graph with heuristic h(n)  (Lab 06 example, S -> G)")
def sec_1_1():
    # Graph: node -> [(neighbour, edge_cost), ...]
    graph = {
        'S': [('A', 2), ('B', 4), ('C', 3), ('D', 5), ('E', 1)],
        'A': [('F', 4), ('H', 6)],
        'B': [('I', 2), ('J', 3)],
        'C': [('K', 4)],
        'D': [('L', 3), ('M', 2)],
        'E': [('N', 5)],
        'F': [('G', 3)],
        'H': [], 'I': [], 'J': [], 'K': [], 'L': [], 'M': [], 'N': [], 'G': []
    }
    # h(n): smaller = closer to goal
    heuristic = {'S': 8, 'A': 6, 'B': 5, 'C': 7, 'D': 8, 'E': 9, 'F': 2, 'H': 10, 'I': 10,
                 'J': 10, 'K': 10, 'L': 10, 'M': 10, 'N': 10, 'G': 0}

    def beam_search(start, goal, beam_width=2, verbose=True):
        # each beam entry: (heuristic, path_cost, path)
        current_beam = [(heuristic[start], 0, [start])]
        level = 0
        while current_beam:
            if verbose:
                print(f"\n{'=' * 60}\nLEVEL {level}\n{'=' * 60}\nCurrent Beam:")
                for h, cost, path in current_beam:
                    print(f"  Path: {' -> '.join(path):<20} Cost: {cost:<3} h(n): {h}")
            # goal test
            for h, cost, path in current_beam:
                if path[-1] == goal:
                    return path, cost
            # generate all successors
            candidates = []
            for h, cost, path in current_beam:
                node = path[-1]
                for neighbour, edge_cost in graph.get(node, []):
                    if neighbour in path:            # avoid cycles
                        continue
                    candidates.append((heuristic[neighbour], cost + edge_cost, path + [neighbour]))
            if not candidates:
                break                                 # dead end -> beam search failed
            # rank by h(n) only (cost is just a tie-breaker), keep best k
            candidates.sort(key=lambda item: (item[0], item[1]))
            if verbose:
                print("Generated Candidates:")
                for h, cost, path in candidates:
                    print(f"  Path: {' -> '.join(path):<20} Cost: {cost:<3} h(n): {h}")
            current_beam = candidates[:beam_width]    # PRUNING
            if verbose:
                print(f"Keeping best {beam_width} candidate(s)")
            level += 1
        return None, float('inf')

    path, cost = beam_search('S', 'G', beam_width=2)
    print("\nFINAL RESULT (width 2):", path, "cost", cost)       # S->A->F->G cost 9

    banner("Effect of beam width (not complete: width 1 gets stuck)")
    for w in (1, 2, 3):
        p, c = beam_search('S', 'G', beam_width=w, verbose=False)
        print(f"beam_width={w}: path={p}  cost={c}")


@section("1.2", "Simple Hill Climbing (moves to the FIRST better neighbour)")
def sec_1_2():
    graph = {'A': ['B', 'C'], 'B': ['A', 'D'], 'C': ['A', 'E'], 'D': ['B', 'E'], 'E': ['C', 'D']}
    value = {'A': 4, 'B': 6, 'C': 5, 'D': 8, 'E': 7}          # higher = better

    def simple_hill_climbing(start):
        current = start
        path = [current]
        while True:
            print(f"\nCurrent State: {current}  Value: {value[current]}")
            moved = False
            for neighbor in graph[current]:                    # check one by one
                print(f"  Checking {neighbor} (value = {value[neighbor]})")
                if value[neighbor] > value[current]:           # FIRST better one
                    print(f"  Move to {neighbor} because {value[neighbor]} > {value[current]}")
                    current = neighbor
                    path.append(current)
                    moved = True
                    break                                      # <- the 'simple' part
            if not moved:
                print("\nNo better neighbor found.")
                break
        return path, value[current]

    path, final_value = simple_hill_climbing('A')
    print("\n" + "=" * 50 + "\nFINAL RESULT\n" + "=" * 50)
    print("Path        :", " -> ".join(path))
    print("Final State :", path[-1])
    print("Final Value :", final_value)                        # A->B->D value 8


@section("1.3", "Steepest-Ascent Hill Climbing (looks at ALL neighbours, takes the best)")
def sec_1_3():
    graph = {'A': ['B', 'C'], 'B': ['A', 'D'], 'C': ['A', 'E'], 'D': ['B', 'E'], 'E': ['C', 'D']}
    value = {'A': 4, 'B': 6, 'C': 5, 'D': 8, 'E': 7}

    def steepest_ascent_hill_climbing(start):
        current = start
        path = [current]
        while True:
            print(f"\nCurrent State: {current}   Current Value: {value[current]}")
            print("Neighbors:")
            for n in graph[current]:
                print(f"  {n} = {value[n]}")
            best_neighbor = max(graph[current], key=lambda node: value[node])   # BEST neighbour
            print(f"Best Neighbor: {best_neighbor} (value = {value[best_neighbor]})")
            if value[best_neighbor] <= value[current]:
                print("\nNo better neighbor found.")
                break
            current = best_neighbor
            path.append(current)
        return path, value[current]

    path, final_value = steepest_ascent_hill_climbing('A')
    print("\n" + "=" * 50 + "\nFINAL RESULT\n" + "=" * 50)
    print("Path        :", " -> ".join(path))
    print("Final State :", path[-1])
    print("Final Value :", final_value)
    print("""
Simple vs Steepest:
  neighbour evaluation : one by one          | all neighbours
  moves when           : first better found  | after checking all
  uses break           : yes                 | no
  computation          : less                | more""")


@section("1.4", "Stochastic Hill Climbing + local-maximum trap demo")
def sec_1_4():
    import random
    graph = {'A': ['B'], 'B': ['A', 'C'], 'C': ['B', 'D'], 'D': ['C', 'E'], 'E': ['D']}
    value = {'A': 1, 'B': 3, 'C': 2, 'D': 5, 'E': 4}     # B is a LOCAL max (3), D is GLOBAL (5)

    def stochastic_hill_climbing(start, max_steps=50):
        current = start
        path = [current]
        for _ in range(max_steps):
            better = [n for n in graph[current] if value[n] > value[current]]
            if not better:
                break                                      # stuck: local maximum
            current = random.choice(better)                # RANDOM better neighbour
            path.append(current)
        return path, value[current]

    for s in ['A', 'C', 'E']:
        p, v = stochastic_hill_climbing(s)
        print(f"start {s}: path {' -> '.join(p)}  final value {v}")
    print("\nStart A gets trapped at B (value 3) = LOCAL MAXIMUM; the global maximum is D (5).")
    print("Fixes: random restart, simulated annealing, genetic algorithm.")


@section("1.5", "N-Queens with Hill Climbing: simple, steepest-ascent and random-restart")
def sec_1_5():
    import random

    def calculate_conflicts(state):
        """number of attacking pairs; state[row] = column. Goal = 0"""
        conflicts = 0
        n = len(state)
        for row1 in range(n):
            for row2 in range(row1 + 1, n):
                same_column = state[row1] == state[row2]
                same_diagonal = abs(state[row1] - state[row2]) == abs(row1 - row2)
                if same_column or same_diagonal:
                    conflicts += 1
        return conflicts

    def get_neighbors(state):
        """move one queen to a different column in its own row"""
        neighbors = []
        n = len(state)
        for row in range(n):
            for col in range(n):
                if col != state[row]:
                    new_state = state.copy()
                    new_state[row] = col
                    neighbors.append(new_state)
        return neighbors

    def simple_hc(n):
        current = [random.randint(0, n - 1) for _ in range(n)]
        cur_c = calculate_conflicts(current)
        while True:
            nxt, nxt_c = None, cur_c
            for nb in get_neighbors(current):              # one by one
                c = calculate_conflicts(nb)
                if c < cur_c:
                    nxt, nxt_c = nb, c
                    break                                  # FIRST better
            if nxt is None:
                break
            current, cur_c = nxt, nxt_c
        return current, cur_c

    def steepest_hc(n):
        current = [random.randint(0, n - 1) for _ in range(n)]
        cur_c = calculate_conflicts(current)
        while True:
            best = min(get_neighbors(current), key=calculate_conflicts)   # BEST of all
            best_c = calculate_conflicts(best)
            if best_c >= cur_c:
                break
            current, cur_c = best, best_c
        return current, cur_c

    def random_restart(n, algo, tries=100):
        for t in range(1, tries + 1):
            state, c = algo(n)
            if c == 0:
                return state, t
        return None, tries

    def show_board(state):
        n = len(state)
        for r in range(n):
            print(" ".join("Q" if state[r] == c else "." for c in range(n)))

    N = 4
    s, c = simple_hc(N)
    print(f"Simple HC       (N={N}): state={s} conflicts={c}  (may stop at a local optimum)")
    s, c = steepest_hc(N)
    print(f"Steepest HC     (N={N}): state={s} conflicts={c}")
    N = 8
    s, tries = random_restart(N, steepest_hc)
    print(f"Random-restart steepest HC (N={N}): solved after {tries} restart(s): {s}")
    show_board(s)


@section("1.6", "Simulated Annealing (N-Queens and maximising a function)")
def sec_1_6():
    import math
    import random

    # ---------- A) N-Queens -------------------------------------------------------------
    def conflicts(state):
        n = len(state)
        return sum(1 for i in range(n) for j in range(i + 1, n)
                   if state[i] == state[j] or abs(state[i] - state[j]) == j - i)

    def sa_queens(n=8, T=10.0, cooling=0.995, steps=20000):
        state = [random.randrange(n) for _ in range(n)]
        cur = conflicts(state)
        for _ in range(steps):
            if cur == 0:
                break
            T = max(T * cooling, 1e-6)
            nxt = state.copy()
            nxt[random.randrange(n)] = random.randrange(n)      # random neighbour
            delta = cur - conflicts(nxt)                         # >0 means better (fewer conflicts)
            if delta > 0 or random.random() < math.exp(delta / T):   # accept worse sometimes
                state, cur = nxt, conflicts(nxt)
        return state, cur

    s, c = sa_queens(8)
    print("SA N-Queens:", s, "conflicts =", c)

    # ---------- B) maximise f(x) = -(x-3)^2 + 9 on [0, 10] -------------------------------
    f = lambda x: -(x - 3) ** 2 + 9
    x = random.uniform(0, 10)
    T = 5.0
    for _ in range(5000):
        T *= 0.999
        nx = min(10, max(0, x + random.uniform(-0.5, 0.5)))
        d = f(nx) - f(x)
        if d > 0 or random.random() < math.exp(d / max(T, 1e-9)):
            x = nx
    print(f"SA maximise f(x): x = {x:.3f}, f(x) = {f(x):.3f}   (true max at x=3, f=9)")


@section("1.7", "GA: N-Queens (chromosome = column of each row)  [Lab 06 main example]")
def sec_1_7():
    import random

    n = 8                       # board size
    population_size = 100
    mutation_rate = 0.1
    max_generations = 1000

    # Step 1: fitness = ratio of NON-attacking pairs (1.0 = perfect)
    def calculate_fitness(individual):
        non_attacking_pairs = 0
        total_pairs = n * (n - 1) // 2
        for i in range(n):
            for j in range(i + 1, n):
                if individual[i] != individual[j] and abs(individual[i] - individual[j]) != abs(i - j):
                    non_attacking_pairs += 1
        return non_attacking_pairs / total_pairs

    # Step 2: initial population (permutation -> no two queens share a column)
    def create_random_individual():
        return random.sample(range(n), n)

    # Step 3-4: selection - top 50 % become parents
    def select_parents(population, fitness_scores):
        sorted_population = [board for _, board in sorted(zip(fitness_scores, population),
                                                          key=lambda x: x[0], reverse=True)]
        return sorted_population[:len(population) // 2]

    # Step 5: crossover (single point) + repair duplicates
    def crossover(parent1, parent2):
        point = random.randint(1, n - 2)
        child = parent1[:point] + parent2[point:]
        missing = list(set(range(n)) - set(child))
        seen = set()
        for i in range(n):
            if child[i] in seen:
                child[i] = missing.pop()
            seen.add(child[i])
        return child

    # Step 6: mutation = swap two positions (keeps the permutation valid)
    def mutate(individual):
        idx1, idx2 = random.sample(range(n), 2)
        individual[idx1], individual[idx2] = individual[idx2], individual[idx1]
        return individual

    # Step 7: GA loop with convergence criteria
    def genetic_algorithm():
        population = [create_random_individual() for _ in range(population_size)]
        generation = 0
        best_fitness = 0
        while best_fitness < 1.0 and generation < max_generations:
            fitness_scores = [calculate_fitness(ind) for ind in population]
            best_fitness = max(fitness_scores)
            if generation % 10 == 0 or best_fitness == 1.0:
                print(f"Generation {generation:>4}  Best Fitness: {best_fitness:.4f}")
            if best_fitness == 1.0:
                break
            parents = select_parents(population, fitness_scores)
            new_population = [crossover(*random.sample(parents, 2)) for _ in range(population_size)]
            for i in range(len(new_population)):
                if random.random() < mutation_rate:
                    new_population[i] = mutate(new_population[i])
            population = new_population
            generation += 1
        best = max(population, key=calculate_fitness)
        return best, calculate_fitness(best)

    solution, fitness = genetic_algorithm()
    print("Best Solution:", solution)
    print("Best Fitness :", fitness)
    for r in range(n):
        print(" ".join("Q" if solution[r] == c else "." for c in range(n)))


@section("1.8", "GA: Hospital duty scheduling (chromosome = 2-D staff x shift matrix)  [Lab 06]")
def sec_1_8():
    import random

    # NOTE: 5 staff x max 7 shifts = 35 assignments < 21 shifts x 2 staff = 42 needed, so a penalty of 0
    # is IMPOSSIBLE with these numbers - the GA just gets as low as it can (that is expected).
    # Configuration
    num_staff = 5
    num_shifts = 21                 # 7 days * 3 shifts
    max_shifts_per_staff = 7
    required_staff_per_shift = 2
    population_size = 10
    mutation_rate = 0.1
    max_generations = 1000

    # Fitness = PENALTY (lower is better, 0 is perfect)
    def evaluate_fitness(schedule):
        penalty = 0
        for shift in range(num_shifts):                                     # coverage
            assigned = sum(schedule[staff][shift] for staff in range(num_staff))
            if assigned < required_staff_per_shift:
                penalty += (required_staff_per_shift - assigned) * 10       # under-staffed
        for staff in range(num_staff):                                      # back-to-back shifts
            for shift in range(num_shifts - 1):
                if schedule[staff][shift] == 1 and schedule[staff][shift + 1] == 1:
                    penalty += 5
        return penalty

    def create_random_schedule():
        schedule = [[0] * num_shifts for _ in range(num_staff)]
        for staff in range(num_staff):
            assigned = random.sample(range(num_shifts), random.randint(3, max_shifts_per_staff))
            for shift in assigned:
                schedule[staff][shift] = 1
        return schedule

    def select_parents(population, fitness_scores):                          # ascending: low penalty first
        sorted_population = [x for _, x in sorted(zip(fitness_scores, population), key=lambda t: t[0])]
        return sorted_population[:len(population) // 2]

    def crossover(parent1, parent2):                                         # single point over shifts
        point = random.randint(0, num_shifts - 1)
        return [parent1[i][:point] + parent2[i][point:] for i in range(num_staff)]

    def mutate(schedule):                                                    # swap 2 shifts of one staff
        staff = random.randint(0, num_staff - 1)
        s1, s2 = random.sample(range(num_shifts), 2)
        schedule[staff][s1], schedule[staff][s2] = schedule[staff][s2], schedule[staff][s1]
        return schedule

    population = [create_random_schedule() for _ in range(population_size)]
    best_schedule, best_fitness = None, float("inf")
    for generation in range(max_generations):
        fitness_scores = [evaluate_fitness(s) for s in population]
        gen_best = min(fitness_scores)
        if gen_best < best_fitness:                                          # elitism: remember the best
            best_fitness = gen_best
            best_schedule = [row[:] for row in population[fitness_scores.index(gen_best)]]
        if generation % 100 == 0:
            print(f"Generation {generation + 1}, Best Fitness: {best_fitness}")
        parents = select_parents(population, fitness_scores)
        new_population = [best_schedule]                                     # keep the elite
        while len(new_population) < population_size:
            p1, p2 = random.sample(parents, 2)
            child = crossover(p1, p2)
            if random.random() < mutation_rate:
                child = mutate(child)
            new_population.append(child)
        population = new_population

    print("\nBest penalty:", best_fitness)
    print("Best Schedule (Staff x Shifts):")
    for staff in range(num_staff):
        print(f"Staff {staff + 1}: {best_schedule[staff]}")


@section("1.9", "GA: OneMax (binary chromosome, maximise number of 1s) - the simplest GA")
def sec_1_9():
    import random
    LENGTH, POP, GENS, PM = 20, 30, 100, 0.02

    def fitness(ind):
        return sum(ind)                                   # count of 1s

    def create():
        return [random.randint(0, 1) for _ in range(LENGTH)]

    def tournament(pop, k=3):
        return max(random.sample(pop, k), key=fitness)    # best of k random individuals

    def crossover(a, b):
        p = random.randint(1, LENGTH - 1)
        return a[:p] + b[p:], b[:p] + a[p:]               # two children

    def mutate(ind):
        return [1 - g if random.random() < PM else g for g in ind]   # bit-flip

    pop = [create() for _ in range(POP)]
    for gen in range(GENS):
        best = max(pop, key=fitness)
        if gen % 5 == 0:
            print(f"gen {gen:>3}  best fitness {fitness(best)}/{LENGTH}")
        if fitness(best) == LENGTH:                       # fitness threshold reached
            print(f"gen {gen:>3}  SOLVED")
            break
        new = [best]                                      # elitism
        while len(new) < POP:
            c1, c2 = crossover(tournament(pop), tournament(pop))
            new += [mutate(c1), mutate(c2)]
        pop = new[:POP]
    print("Best:", max(pop, key=fitness))


@section("1.10", "GA: Maximise a function f(x) (binary encoding -> decode to real number)")
def sec_1_10():
    import math
    import random
    BITS, POP, GENS, PM = 12, 40, 80, 0.03
    LO, HI = 0, 10

    def decode(ind):                                      # binary list -> number in [LO, HI]
        value = int("".join(map(str, ind)), 2)
        return LO + value * (HI - LO) / (2 ** BITS - 1)

    def f(x):
        return x * math.sin(x)                            # function to maximise

    def fitness(ind):
        return f(decode(ind))

    pop = [[random.randint(0, 1) for _ in range(BITS)] for _ in range(POP)]
    for gen in range(GENS):
        pop.sort(key=fitness, reverse=True)
        parents = pop[:POP // 2]                          # truncation selection
        children = [pop[0]]                               # elitism
        while len(children) < POP:
            a, b = random.sample(parents, 2)
            p = random.randint(1, BITS - 1)
            child = a[:p] + b[p:]
            child = [1 - g if random.random() < PM else g for g in child]
            children.append(child)
        pop = children
    best = max(pop, key=fitness)
    print(f"best x = {decode(best):.4f}   f(x) = {fitness(best):.4f}")
    print("(true maximum of x*sin(x) on [0,10]: f = 7.9167 at x = 7.9787)")


@section("1.11", "GA: Guess a target string (chromosome = characters)")
def sec_1_11():
    import random
    TARGET = "HELLO AI LAB"
    GENES = "ABCDEFGHIJKLMNOPQRSTUVWXYZ "
    POP, PM = 100, 0.05

    def fitness(ind):
        return sum(1 for a, b in zip(ind, TARGET) if a == b)       # matching characters

    def create():
        return [random.choice(GENES) for _ in range(len(TARGET))]

    def crossover(a, b):                                           # uniform crossover
        return [x if random.random() < 0.5 else y for x, y in zip(a, b)]

    def mutate(ind):
        return [random.choice(GENES) if random.random() < PM else g for g in ind]

    pop = [create() for _ in range(POP)]
    generation = 0
    while True:
        pop.sort(key=fitness, reverse=True)
        if generation % 5 == 0 or fitness(pop[0]) == len(TARGET):
            print(f"Gen {generation:>3}: {''.join(pop[0])}   fitness={fitness(pop[0])}")
        if fitness(pop[0]) == len(TARGET) or generation >= 1000:
            break
        parents = pop[:POP // 2]
        pop = [pop[0]] + [mutate(crossover(*random.sample(parents, 2))) for _ in range(POP - 1)]
        generation += 1


@section("1.12", "GA: 0/1 Knapsack (binary chromosome, fitness with penalty for overweight)")
def sec_1_12():
    import random
    weights = [12, 7, 11, 8, 9, 6, 5, 14]
    values = [24, 13, 23, 15, 16, 11, 9, 28]
    CAPACITY = 40
    POP, GENS, PM = 30, 100, 0.05
    n = len(weights)

    def fitness(ind):
        w = sum(g * wt for g, wt in zip(ind, weights))
        v = sum(g * val for g, val in zip(ind, values))
        return v if w <= CAPACITY else 0                  # infeasible -> 0 (penalty)

    pop = [[random.randint(0, 1) for _ in range(n)] for _ in range(POP)]
    for _ in range(GENS):
        pop.sort(key=fitness, reverse=True)
        parents = pop[:POP // 2]
        new = [pop[0]]
        while len(new) < POP:
            a, b = random.sample(parents, 2)
            p = random.randint(1, n - 1)
            c = a[:p] + b[p:]
            c = [1 - g if random.random() < PM else g for g in c]
            new.append(c)
        pop = new
    best = max(pop, key=fitness)
    print("chosen items :", [i for i, g in enumerate(best) if g])
    print("total weight :", sum(g * w for g, w in zip(best, weights)), "/", CAPACITY)
    print("total value  :", fitness(best))


@section("1.13", "GA: Travelling Salesman (permutation chromosome, order crossover, swap mutation)")
def sec_1_13():
    import math
    import random
    cities = {'A': (0, 0), 'B': (2, 4), 'C': (5, 2), 'D': (6, 6), 'E': (8, 3), 'F': (3, 7), 'G': (1, 3)}
    names = list(cities)
    POP, GENS, PM = 60, 200, 0.2

    def dist(a, b):
        (x1, y1), (x2, y2) = cities[a], cities[b]
        return math.hypot(x1 - x2, y1 - y2)

    def route_length(route):                              # closed tour
        return sum(dist(route[i], route[(i + 1) % len(route)]) for i in range(len(route)))

    def fitness(route):
        return 1 / route_length(route)                    # shorter = fitter

    def order_crossover(p1, p2):                          # OX: copy a slice of p1, fill rest in p2's order
        a, b = sorted(random.sample(range(len(p1)), 2))
        child = [None] * len(p1)
        child[a:b] = p1[a:b]
        fill = [c for c in p2 if c not in child]
        for i in range(len(child)):
            if child[i] is None:
                child[i] = fill.pop(0)
        return child

    def mutate(route):                                    # swap two cities
        r = route[:]
        i, j = random.sample(range(len(r)), 2)
        r[i], r[j] = r[j], r[i]
        return r

    pop = [random.sample(names, len(names)) for _ in range(POP)]
    for g in range(GENS):
        pop.sort(key=route_length)
        if g % 40 == 0:
            print(f"gen {g:>3}: best length {route_length(pop[0]):.3f}")
        parents = pop[:POP // 2]
        new = [pop[0]]
        while len(new) < POP:
            c = order_crossover(*random.sample(parents, 2))
            if random.random() < PM:
                c = mutate(c)
            new.append(c)
        pop = new
    best = min(pop, key=route_length)
    print("best route:", " -> ".join(best + [best[0]]), f"  length = {route_length(best):.3f}")


@section("1.14", "GA operator toolbox: selection / crossover / mutation / termination variants")
def sec_1_14():
    import random
    import math

    # ---------------- SELECTION ----------------
    def roulette_wheel(population, fitnesses):            # probability proportional to fitness
        total = sum(fitnesses)
        r = random.uniform(0, total)
        running = 0
        for ind, fit in zip(population, fitnesses):
            running += fit
            if running >= r:
                return ind
        return population[-1]

    def tournament(population, fitnesses, k=3):           # best of k random
        picks = random.sample(list(zip(population, fitnesses)), k)
        return max(picks, key=lambda t: t[1])[0]

    def rank_selection(population, fitnesses):            # probability by rank, not raw value
        order = sorted(range(len(population)), key=lambda i: fitnesses[i])
        ranks = [0] * len(population)
        for r, i in enumerate(order, 1):
            ranks[i] = r
        return roulette_wheel(population, ranks)

    def truncation(population, fitnesses, fraction=0.5):  # top x % (used in the lab)
        ranked = [p for _, p in sorted(zip(fitnesses, population), key=lambda t: t[0], reverse=True)]
        return ranked[:int(len(ranked) * fraction)]

    # ---------------- CROSSOVER ----------------
    def single_point(a, b):
        p = random.randint(1, len(a) - 1)
        return a[:p] + b[p:]

    def two_point(a, b):
        i, j = sorted(random.sample(range(len(a)), 2))
        return a[:i] + b[i:j] + a[j:]

    def uniform(a, b):
        return [x if random.random() < 0.5 else y for x, y in zip(a, b)]

    def order_crossover(a, b):                            # permutations (TSP / N-Queens)
        i, j = sorted(random.sample(range(len(a)), 2))
        child = [None] * len(a)
        child[i:j] = a[i:j]
        rest = [x for x in b if x not in child]
        return [x if x is not None else rest.pop(0) for x in child]

    # ---------------- MUTATION ----------------
    def bit_flip(ind, pm=0.1):                            # binary
        return [1 - g if random.random() < pm else g for g in ind]

    def swap_mutation(ind):                               # permutations
        ind = ind[:]
        i, j = random.sample(range(len(ind)), 2)
        ind[i], ind[j] = ind[j], ind[i]
        return ind

    def inversion(ind):
        ind = ind[:]
        i, j = sorted(random.sample(range(len(ind)), 2))
        ind[i:j + 1] = reversed(ind[i:j + 1])
        return ind

    def random_reset(ind, genes, pm=0.1):                 # character / integer genes
        return [random.choice(genes) if random.random() < pm else g for g in ind]

    # ---------------- DEMO ----------------
    a, b = [1, 0, 1, 1, 0, 0, 1, 0], [0, 1, 0, 0, 1, 1, 0, 1]
    print("parents        :", a, b)
    print("single point   :", single_point(a, b))
    print("two point      :", two_point(a, b))
    print("uniform        :", uniform(a, b))
    print("bit flip       :", bit_flip(a, 0.3))
    pa, pb = [0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]
    print("order crossover:", order_crossover(pa, pb))
    print("swap mutation  :", swap_mutation(pa))
    print("inversion      :", inversion(pa))
    pop = [[random.randint(0, 1) for _ in range(6)] for _ in range(6)]
    fit = [sum(p) + 1 for p in pop]
    print("roulette pick  :", roulette_wheel(pop, fit), "| tournament:", tournament(pop, fit),
          "| rank:", rank_selection(pop, fit))

    # ---------------- TERMINATION CRITERIA (the 5 from the manual) ----------------
    print("""
TERMINATION / CONVERGENCE CRITERIA
  1) Max generations      : for gen in range(MAX_GEN)  /  while generation < 100
  2) Fitness threshold    : if best_fitness >= 0.95: break     (or ==1.0 / ==0 penalty)
  3) Stagnation           : if no improvement in best fitness for 50 generations: break
  4) Population diversity : if len(set(map(tuple, pop))) < 0.1*len(pop): break
  5) Target found         : if individual == TARGET: break""")

    # stagnation example
    best, stale = -1, 0
    for gen in range(1000):
        cur = min(gen // 7, 10)                           # pretend fitness keeps stalling at 10
        if cur > best:
            best, stale = cur, 0
        else:
            stale += 1
        if stale >= 50:
            print(f"stagnation stop at generation {gen}, best={best}")
            break


# ==============================================================================================
#  PART 2 : CONSTRAINT SATISFACTION PROBLEMS (CSP)   (Lab 07)      library: Google OR-Tools CP-SAT
#  Theory in one glance
#    CSP = (X variables, D domains, C constraints).  Constraint = (scope, relation).
#    Assignment types : consistent/legal (no constraint violated) | complete (all variables set)
#                       | partial (only some variables set)
#    Constraint types : unary (1 var) | binary (2 vars) | global (AllDifferent ...) | linear/non-linear
#    Consistency      : node (unary) | arc (binary) | path | k-consistency   (= constraint propagation)
#    Search           : backtracking + heuristics: MRV, degree, LCV + forward checking / AC-3
#
#  OR-Tools quick skeleton (MEMORISE):
#       from ortools.sat.python import cp_model
#       model  = cp_model.CpModel()
#       x      = model.NewIntVar(lo, hi, 'x')            # variable with domain lo..hi
#       model.Add(x != y)                                # constraint
#       solver = cp_model.CpSolver()
#       status = solver.Solve(model)                     # solve
#       if status in (cp_model.OPTIMAL, cp_model.FEASIBLE): print(solver.Value(x))
#  (new versions also accept snake_case: new_int_var, add, solve, value ... both work)
# ==============================================================================================
@section("2.1", "CSP Example 1: a,b,c in {1,2,3} all different -> ALL solutions + status constants")
def sec_2_1():
    from ortools.sat.python import cp_model

    # 1. create the model
    model = cp_model.CpModel()

    # 2. variables (domain 1..3)
    a = model.NewIntVar(1, 3, 'a')
    b = model.NewIntVar(1, 3, 'b')
    c = model.NewIntVar(1, 3, 'c')

    # 3. constraints: no two variables have the same value
    model.Add(a != b)
    model.Add(b != c)
    model.Add(a != c)

    # 4. solver + printer that prints EVERY solution
    solver = cp_model.CpSolver()
    solution_printer = cp_model.VarArraySolutionPrinter([a, b, c])
    solver.parameters.enumerate_all_solutions = True          # <- needed to get ALL solutions

    # 5. solve
    status = solver.Solve(model, solution_printer)
    print("\nstatus value :", status, "->", solver.StatusName(status))
    print("optimal      :", cp_model.OPTIMAL)
    print("Feasible     :", cp_model.FEASIBLE)
    print("InFeasible   :", cp_model.INFEASIBLE)
    print("UNKNOWN      :", cp_model.UNKNOWN)
    # solution_count is a METHOD in older OR-Tools and a PROPERTY in newer ones -> this works in both
    print("number of solutions (3! = 6) ->", (lambda c: c() if callable(c) else c)(solution_printer.solution_count))


@section("2.2", "CSP Example 2: shifts for Alice(X), Bob(Y), Charlie(Z); X != Y  (+ status mapping)")
def sec_2_2():
    from ortools.sat.python import cp_model

    model = cp_model.CpModel()
    num_vals = 3                                              # shifts 0,1,2
    x = model.NewIntVar(0, num_vals - 1, "x")
    y = model.NewIntVar(0, num_vals - 1, "y")
    z = model.NewIntVar(0, num_vals - 1, "z")
    model.Add(x != y)                                         # Alice and Bob must not share a shift

    # ---- A) enumerate all solutions (3*3*3 - 3*3 = 18) ----
    solver = cp_model.CpSolver()
    printer = cp_model.VarArraySolutionPrinter([x, y, z])
    solver.parameters.enumerate_all_solutions = True
    solver.Solve(model, printer)
    print("total solutions:", (lambda c: c() if callable(c) else c)(printer.solution_count))

    # ---- B) just ONE solution with readable status ----
    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    status_mapping = {cp_model.OPTIMAL: "OPTIMAL", cp_model.FEASIBLE: "FEASIBLE",
                      cp_model.INFEASIBLE: "INFEASIBLE", cp_model.UNKNOWN: "UNKNOWN"}
    print(f"\nSolver Status: {status_mapping.get(status, 'UNKNOWN')} ({status})")
    if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
        print(f"x = {solver.Value(x)}")
        print(f"y = {solver.Value(y)}")
        print(f"z = {solver.Value(z)}")
    else:
        print("No feasible solution found.")

    # ---- C) more exam-style variations of the SAME problem ----
    model.Add(z > x)                                          # Charlie's shift later than Alice's
    model.Add(x + y == 2)                                     # arithmetic constraint
    solver = cp_model.CpSolver()
    printer = cp_model.VarArraySolutionPrinter([x, y, z])
    solver.parameters.enumerate_all_solutions = True
    solver.Solve(model, printer)
    print("solutions after extra constraints:", (lambda c: c() if callable(c) else c)(printer.solution_count))


@section("2.3", "CSP Example 3: Drone grid path with Uniform Cost Search (Pythagoras sqrt(2) diagonal cost)")
def sec_2_3():
    import heapq
    import math

    class DronePathPlanner:
        def __init__(self, grid, start, goal, diagonal_only_cost=True):
            self.grid = grid                          # 1 = open, 0 = obstacle
            self.start = start
            self.goal = goal
            self.rows = len(grid)
            self.cols = len(grid[0])
            self.directions = [(-1, 0), (1, 0), (0, -1), (0, 1),           # straight moves
                               (-1, -1), (-1, 1), (1, -1), (1, 1)]         # diagonal moves
            self.diag_cost = math.sqrt(2)             # diagonal cost via Pythagoras: sqrt(1^2 + 1^2)
            self.uniform = diagonal_only_cost         # True = lab version (every move costs sqrt2)

        def is_valid(self, x, y):
            """inside the grid and not an obstacle"""
            return 0 <= x < self.rows and 0 <= y < self.cols and self.grid[x][y] == 1

        def move_cost(self, dx, dy):
            if self.uniform:
                return self.diag_cost                 # lab manual: sqrt(2) for ALL moves
            return self.diag_cost if dx != 0 and dy != 0 else 1.0     # realistic: straight = 1

        def ucs(self):
            """Uniform Cost Search -> cheapest path"""
            pq = [(0, self.start, None)]              # (cost, (x, y), parent)
            visited = set()
            parent = {}
            while pq:
                cost, (x, y), par = heapq.heappop(pq)
                if (x, y) in visited:
                    continue
                visited.add((x, y))
                parent[(x, y)] = par
                if (x, y) == self.goal:
                    return self.reconstruct_path(parent), cost
                for dx, dy in self.directions:
                    nx, ny = x + dx, y + dy
                    if self.is_valid(nx, ny) and (nx, ny) not in visited:
                        heapq.heappush(pq, (cost + self.move_cost(dx, dy), (nx, ny), (x, y)))
            return None, float('inf')                 # no path

        def reconstruct_path(self, parent):
            path, node = [], self.goal
            while node is not None:
                path.append(node)
                node = parent[node]
            return path[::-1]                         # start -> goal

    grid = [[1, 1, 1, 1, 1],
            [1, 0, 1, 0, 1],
            [1, 1, 1, 1, 1],
            [1, 0, 1, 0, 1],
            [1, 1, 1, 1, 1]]
    start, goal = (0, 0), (4, 4)

    drone = DronePathPlanner(grid, start, goal, diagonal_only_cost=True)
    path, cost = drone.ucs()
    print("Lab version (all moves cost sqrt2) :", path, f" cost={cost:.3f}" if path else "")
    drone = DronePathPlanner(grid, start, goal, diagonal_only_cost=False)
    path, cost = drone.ucs()
    print("Realistic (straight 1, diag sqrt2):", path, f" cost={cost:.3f}" if path else "")
    if not path:
        print("No valid path found!")


@section("2.4", "CSP Example 4: N-Queens with CP-SAT (count + print solutions)")
def sec_2_4():
    import time
    from ortools.sat.python import cp_model

    board_size = 8
    model = cp_model.CpModel()

    # one variable per COLUMN; its value = the ROW of the queen in that column
    queens = [model.NewIntVar(0, board_size - 1, f"x_{i}") for i in range(board_size)]

    model.AddAllDifferent(queens)                                              # different rows
    model.AddAllDifferent([queens[i] + i for i in range(board_size)])          # diagonal  /
    model.AddAllDifferent([queens[i] - i for i in range(board_size)])          # diagonal  \

    class NQueenSolutionPrinter(cp_model.CpSolverSolutionCallback):
        """Print intermediate solutions."""
        def __init__(self, queens, print_first=2):
            cp_model.CpSolverSolutionCallback.__init__(self)
            self._queens = queens
            self._solution_count = 0
            self._start_time = time.time()
            self._print_first = print_first

        def solution_count(self):
            return self._solution_count

        def on_solution_callback(self):                      # called for every solution
            if self._solution_count < self._print_first:
                print(f"Solution {self._solution_count}, time = {time.time() - self._start_time:.4f} s")
                n = len(self._queens)
                for i in range(n):                           # i = row
                    for j in range(n):                       # j = column
                        print("Q" if self.Value(self._queens[j]) == i else "_", end=" ")
                    print()
                print()
            self._solution_count += 1

        OnSolutionCallback = on_solution_callback            # older / newer OR-Tools name

    solver = cp_model.CpSolver()
    solution_printer = NQueenSolutionPrinter(queens)
    solver.parameters.enumerate_all_solutions = True
    status = solver.Solve(model, solution_printer)
    print("status:", solver.StatusName(status))
    print("number of solutions for 8-queens:", solution_printer.solution_count())   # 92

    # ---- quick: just ONE solution for N = 12 ----
    N = 12
    m = cp_model.CpModel()
    q = [m.NewIntVar(0, N - 1, f"q{i}") for i in range(N)]
    m.AddAllDifferent(q)
    m.AddAllDifferent([q[i] + i for i in range(N)])
    m.AddAllDifferent([q[i] - i for i in range(N)])
    s = cp_model.CpSolver()
    if s.Solve(m) in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print(f"one {N}-queens solution:", [s.Value(v) for v in q])


@section("2.5", "CSP: ALL variable-creation methods (int, bool, interval, optional interval, constant)")
def sec_2_5():
    from ortools.sat.python import cp_model

    model = cp_model.CpModel()

    # 1. Integer variables  (NewIntVar(lower, upper, name))
    x = model.NewIntVar(0, 10, 'x')                 # x in [0, 10]
    y = model.NewIntVar(-5, 5, 'y')                 # y in [-5, 5]

    # 2. Boolean variables (0 / 1)
    b1 = model.NewBoolVar('b1')
    b2 = model.NewBoolVar('b2')

    # 3. Interval variable for scheduling (start, size, end)
    start = model.NewIntVar(0, 10, 'start')
    size = 5                                        # fixed duration
    interval = model.NewFixedSizeIntervalVar(start, size, 'interval_task')

    # 4. Optional interval (only active if b1 == 1)
    optional_interval = model.NewOptionalFixedSizeIntervalVar(start, size, b1, 'optional_task')

    # 5. Constant, and a variable whose domain is an explicit list of allowed values
    five = model.NewConstant(5)
    even = model.NewIntVarFromDomain(cp_model.Domain.FromValues([0, 2, 4, 6, 8]), 'even')

    print("Integer Variables  :", x, y)
    print("Boolean Variables  :", b1, b2)
    print("Interval Variable  :", interval)
    print("Optional Interval  :", optional_interval)
    print("Constant           :", five)
    print("Domain variable    :", even)

    print("""
SUMMARY
  NewIntVar(lo, hi, name)                          integer in [lo, hi]
  NewBoolVar(name)                                 0 or 1
  NewFixedSizeIntervalVar(start, size, name)       task with known duration
  NewIntervalVar(start, size_var, end, name)       task whose duration is a variable
  NewOptionalFixedSizeIntervalVar(start,size,lit,name)  task active only if lit == 1
  NewConstant(value)                               a constant
  NewIntVarFromDomain(Domain.FromValues([...]), name)   only listed values allowed""")


@section("2.6", "CSP: ALL constraint-creation methods (Add, AllDifferent, Allowed/Forbidden, Min/Max, Div, Mult)")
def sec_2_6():
    from ortools.sat.python import cp_model

    model = cp_model.CpModel()
    x = model.NewIntVar(0, 10, "x")
    y = model.NewIntVar(0, 10, "y")
    z = model.NewIntVar(0, 10, "z")

    # Applying constraints
    model.Add(x + y <= 10)                                       # basic (linear) constraint
    model.AddAllDifferent([x, y, z])                             # all values different

    # Allowed combinations for (x, y)
    model.AddAllowedAssignments([x, y], [(1, 2), (3, 4)])        # ONLY these tuples allowed

    # Forbidden combinations (here they are already excluded by the line above; shown for syntax)
    model.AddForbiddenAssignments([x, y], [(1, 1), (2, 2)])

    # Min and Max targets (separate variables)
    min_target = model.NewIntVar(0, 10, "min_target")
    max_target = model.NewIntVar(0, 10, "max_target")
    model.AddMinEquality(min_target, [x, y, z])                  # min_target = min(x,y,z)
    model.AddMaxEquality(max_target, [x, y, z])                  # max_target = max(x,y,z)

    # Division constraint:  div_target = num // denom
    num = model.NewIntVar(1, 10, "num")
    denom = model.NewIntVar(1, 5, "denom")
    div_target = model.NewIntVar(0, 10, "div_target")
    model.AddDivisionEquality(div_target, num, denom)

    # Multiplication constraint:  prod_target = f0 * f1
    factors = [model.NewIntVar(1, 5, f"f{i}") for i in range(2)]
    prod_target = model.NewIntVar(1, 25, "prod_target")
    model.AddMultiplicationEquality(prod_target, factors)

    # Extra useful ones
    t = model.NewIntVar(0, 100, "t")
    model.AddAbsEquality(t, x - y)                               # t = |x - y|
    r = model.NewIntVar(0, 4, "r")
    model.AddModuloEquality(r, num, 5)                           # r = num % 5

    solver = cp_model.CpSolver()
    status = solver.Solve(model)

    if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
        print("Solution Found\n")
        print("x =", solver.Value(x))
        print("y =", solver.Value(y))
        print("z =", solver.Value(z))
        print("\nMinimum value =", solver.Value(min_target))
        print("Maximum value =", solver.Value(max_target))
        print("\nDivision result =", solver.Value(div_target))
        print("Numerator =", solver.Value(num))
        print("Denominator =", solver.Value(denom))
        print("\nProduct result =", solver.Value(prod_target))
        print("Factors =", [solver.Value(f) for f in factors])
        print("\n|x-y| =", solver.Value(t), "   num % 5 =", solver.Value(r))
    else:
        print("No feasible solution found.")

    print("""
CONSTRAINT METHOD TABLE (CamelCase = lab style, snake_case works in new versions too)
  Add(expr)                             model.Add(x + y == 5)       basic constraint
  AddAllDifferent(vars)                 all take unique values (sudoku, n-queens)
  AddElement(index, array, target)      array[index] == target (lookup table)
  AddCircuit(arcs)                      Hamiltonian circuit (routing / TSP)
  AddAllowedAssignments(vars, tuples)   only these tuples allowed
  AddForbiddenAssignments(vars, tuples) these tuples are forbidden
  AddMinEquality(target, vars)          target = min(vars)
  AddMaxEquality(target, vars)          target = max(vars)
  AddDivisionEquality(target,num,den)   target = num // den
  AddMultiplicationEquality(target,[..])target = product
  AddAbsEquality(target, expr)          target = |expr|
  AddModuloEquality(target, var, mod)   target = var % mod
  AddNoOverlap(intervals)               tasks do not overlap""")


@section("2.7", "CSP: Boolean logic constraints (implication, OnlyEnforceIf, exactly-one, at-most-one)")
def sec_2_7():
    from ortools.sat.python import cp_model

    model = cp_model.CpModel()
    a = model.NewBoolVar('a')          # Alice works
    b = model.NewBoolVar('b')          # Bob works
    c = model.NewBoolVar('c')          # Charlie works
    x = model.NewIntVar(0, 10, 'x')

    model.AddImplication(a, b)         # if Alice works then Bob must work   (a -> b)
    model.AddBoolOr([b, c])            # Bob or Charlie (at least one)
    model.AddAtMostOne([a, c])         # Alice and Charlie cannot both work
    model.Add(a + b + c >= 2)          # at least two people work
    model.Add(x == 7).OnlyEnforceIf(a)     # x must be 7 only when a is True
    model.Add(x == 0).OnlyEnforceIf(a.Not())   # otherwise x is 0

    solver = cp_model.CpSolver()
    solver.parameters.enumerate_all_solutions = True
    printer = cp_model.VarArraySolutionPrinter([a, b, c, x])
    status = solver.Solve(model, printer)
    print("status:", solver.StatusName(status), " solutions:", (lambda c: c() if callable(c) else c)(printer.solution_count))
    print("""
  AddBoolOr([..])      at least one true      AddBoolAnd([..])  all true
  AddBoolXOr([..])     odd number true        AddExactlyOne([..]) exactly one true
  AddAtMostOne([..])   zero or one true       AddImplication(a,b) a -> b
  .OnlyEnforceIf(lit)  enforce constraint only when lit is true      lit.Not()  negation""")


@section("2.8", "CSP: Map colouring (Australia) - classic exam question")
def sec_2_8():
    from ortools.sat.python import cp_model

    regions = ['WA', 'NT', 'SA', 'Q', 'NSW', 'V', 'T']
    neighbours = [('WA', 'NT'), ('WA', 'SA'), ('NT', 'SA'), ('NT', 'Q'), ('SA', 'Q'),
                  ('SA', 'NSW'), ('SA', 'V'), ('Q', 'NSW'), ('NSW', 'V')]
    colours = ['Red', 'Green', 'Blue']

    model = cp_model.CpModel()
    colour = {r: model.NewIntVar(0, len(colours) - 1, r) for r in regions}   # domain = colour index
    for a, b in neighbours:
        model.Add(colour[a] != colour[b])                                   # neighbours differ

    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    print("Status:", solver.StatusName(status))
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for r in regions:
            print(f"  {r:<4}= {colours[solver.Value(colour[r])]}")

    # How many colourings exist? (count all solutions)
    solver = cp_model.CpSolver()
    solver.parameters.enumerate_all_solutions = True
    class Counter(cp_model.CpSolverSolutionCallback):
        def __init__(self):
            cp_model.CpSolverSolutionCallback.__init__(self)
            self.n = 0
        def on_solution_callback(self):
            self.n += 1
        OnSolutionCallback = on_solution_callback
    cnt = Counter()
    solver.Solve(model, cnt)
    print("Total valid colourings with 3 colours:", cnt.n)

    # With only 2 colours the problem is INFEASIBLE
    model2 = cp_model.CpModel()
    c2 = {r: model2.NewIntVar(0, 1, r) for r in regions}
    for a, b in neighbours:
        model2.Add(c2[a] != c2[b])
    s2 = cp_model.CpSolver()
    print("With 2 colours ->", s2.StatusName(s2.Solve(model2)))


@section("2.9", "CSP: Sudoku (4x4 with partial assignment, and 9x9)")
def sec_2_9():
    from ortools.sat.python import cp_model

    def solve_sudoku(grid, box):
        """grid: n x n list, 0 = empty. box = (box_rows, box_cols). returns solved grid or None"""
        n = len(grid)
        model = cp_model.CpModel()
        cell = [[model.NewIntVar(1, n, f"c{r}{c}") for c in range(n)] for r in range(n)]
        for r in range(n):
            for c in range(n):
                if grid[r][c] != 0:
                    model.Add(cell[r][c] == grid[r][c])              # given clue = PARTIAL assignment
        for r in range(n):
            model.AddAllDifferent(cell[r])                            # rows
        for c in range(n):
            model.AddAllDifferent([cell[r][c] for r in range(n)])     # columns
        br, bc = box
        for r0 in range(0, n, br):                                    # sub-grids
            for c0 in range(0, n, bc):
                model.AddAllDifferent([cell[r0 + i][c0 + j] for i in range(br) for j in range(bc)])
        solver = cp_model.CpSolver()
        status = solver.Solve(model)
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return [[solver.Value(cell[r][c]) for c in range(n)] for r in range(n)]
        return None

    print("--- 4x4 Sudoku (2x2 boxes) ---")
    g4 = [[1, 0, 0, 2],               # 0 = empty cell  (this is a PARTIAL assignment)
          [0, 3, 4, 0],
          [0, 2, 1, 0],
          [4, 0, 0, 3]]
    sol = solve_sudoku(g4, (2, 2))
    print("solved (complete assignment):" if sol else "no solution")
    for row in sol or []:
        print(row)

    print("\n--- 9x9 Sudoku (3x3 boxes) ---")
    g9 = [[5, 3, 0, 0, 7, 0, 0, 0, 0],
          [6, 0, 0, 1, 9, 5, 0, 0, 0],
          [0, 9, 8, 0, 0, 0, 0, 6, 0],
          [8, 0, 0, 0, 6, 0, 0, 0, 3],
          [4, 0, 0, 8, 0, 3, 0, 0, 1],
          [7, 0, 0, 0, 2, 0, 0, 0, 6],
          [0, 6, 0, 0, 0, 0, 2, 8, 0],
          [0, 0, 0, 4, 1, 9, 0, 0, 5],
          [0, 0, 0, 0, 8, 0, 0, 7, 9]]
    sol = solve_sudoku(g9, (3, 3))
    print("solved (complete assignment):" if sol else "no solution")
    for row in sol or []:
        print(row)


@section("2.10", "CSP: Cryptarithm SEND + MORE = MONEY")
def sec_2_10():
    from ortools.sat.python import cp_model

    model = cp_model.CpModel()
    S = model.NewIntVar(1, 9, 'S')                 # leading digits cannot be 0
    E = model.NewIntVar(0, 9, 'E')
    N = model.NewIntVar(0, 9, 'N')
    D = model.NewIntVar(0, 9, 'D')
    M = model.NewIntVar(1, 9, 'M')
    O = model.NewIntVar(0, 9, 'O')
    R = model.NewIntVar(0, 9, 'R')
    Y = model.NewIntVar(0, 9, 'Y')
    letters = [S, E, N, D, M, O, R, Y]
    model.AddAllDifferent(letters)                 # each letter = different digit

    model.Add(1000 * S + 100 * E + 10 * N + D
              + 1000 * M + 100 * O + 10 * R + E
              == 10000 * M + 1000 * O + 100 * N + 10 * E + Y)

    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        v = {l.Name(): solver.Value(l) for l in letters}
        print(v)
        send = 1000 * v['S'] + 100 * v['E'] + 10 * v['N'] + v['D']
        more = 1000 * v['M'] + 100 * v['O'] + 10 * v['R'] + v['E']
        print(f"  {send}\n+ {more}\n= {send + more}")


@section("2.11", "CSP: Magic square 3x3 (all rows/cols/diagonals sum to 15)")
def sec_2_11():
    from ortools.sat.python import cp_model

    n, magic = 3, 15
    model = cp_model.CpModel()
    sq = [[model.NewIntVar(1, n * n, f"s{r}{c}") for c in range(n)] for r in range(n)]
    model.AddAllDifferent([sq[r][c] for r in range(n) for c in range(n)])
    for i in range(n):
        model.Add(sum(sq[i][j] for j in range(n)) == magic)            # row i
        model.Add(sum(sq[j][i] for j in range(n)) == magic)            # column i
    model.Add(sum(sq[i][i] for i in range(n)) == magic)                # main diagonal
    model.Add(sum(sq[i][n - 1 - i] for i in range(n)) == magic)        # anti diagonal

    class Count(cp_model.CpSolverSolutionCallback):
        def __init__(self):
            cp_model.CpSolverSolutionCallback.__init__(self)
            self.count = 0
            self.first = None
        def on_solution_callback(self):
            if self.first is None:
                self.first = [[self.Value(sq[r][c]) for c in range(n)] for r in range(n)]
            self.count += 1
        OnSolutionCallback = on_solution_callback

    solver = cp_model.CpSolver()
    solver.parameters.enumerate_all_solutions = True
    cb = Count()
    solver.Solve(model, cb)
    print("number of magic squares:", cb.count)                         # 8
    for row in cb.first:
        print(row)


@section("2.12", "CSP: Nurse / employee shift scheduling (3 nurses, 3 days, 3 shifts)")
def sec_2_12():
    from ortools.sat.python import cp_model

    num_nurses, num_shifts, num_days = 3, 3, 3
    all_nurses, all_shifts, all_days = range(num_nurses), range(num_shifts), range(num_days)
    names = ["Alice", "Bob", "Charlie"]
    shift_names = ["Morning", "Evening", "Night"]

    model = cp_model.CpModel()
    # shifts[(n, d, s)] = 1  if nurse n works shift s on day d
    shifts = {}
    for n in all_nurses:
        for d in all_days:
            for s in all_shifts:
                shifts[(n, d, s)] = model.NewBoolVar(f"shift_n{n}_d{d}_s{s}")

    # each shift on each day is assigned to exactly ONE nurse
    for d in all_days:
        for s in all_shifts:
            model.AddExactlyOne(shifts[(n, d, s)] for n in all_nurses)
    # each nurse works AT MOST one shift per day
    for n in all_nurses:
        for d in all_days:
            model.AddAtMostOne(shifts[(n, d, s)] for s in all_shifts)
    # distribute shifts evenly: 9 shifts / 3 nurses = 3 each
    min_shifts = (num_shifts * num_days) // num_nurses
    for n in all_nurses:
        total = sum(shifts[(n, d, s)] for d in all_days for s in all_shifts)
        model.Add(total >= min_shifts)
        model.Add(total <= min_shifts)
    # extra rule (typical exam twist): Alice never works the Night shift
    for d in all_days:
        model.Add(shifts[(0, d, 2)] == 0)

    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    print("Status:", solver.StatusName(status))
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for d in all_days:
            print(f"Day {d + 1}")
            for n in all_nurses:
                for s in all_shifts:
                    if solver.Value(shifts[(n, d, s)]):
                        print(f"   {names[n]:<8} works {shift_names[s]}")


@section("2.13", "CSP: Optimisation (Maximize / Minimize) and knapsack with CP-SAT")
def sec_2_13():
    from ortools.sat.python import cp_model

    # ---- A) maximise 3x + 2y subject to constraints ----
    model = cp_model.CpModel()
    x = model.NewIntVar(0, 20, 'x')
    y = model.NewIntVar(0, 20, 'y')
    model.Add(x + y <= 10)
    model.Add(x - y >= 2)
    model.Maximize(3 * x + 2 * y)                             # objective

    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    print("Status:", solver.StatusName(status))               # OPTIMAL (best possible)
    print("x =", solver.Value(x), " y =", solver.Value(y), " objective =", solver.ObjectiveValue())

    # ---- B) 0/1 knapsack ----
    weights = [12, 7, 11, 8, 9, 6, 5, 14]
    values = [24, 13, 23, 15, 16, 11, 9, 28]
    capacity = 40
    m = cp_model.CpModel()
    take = [m.NewBoolVar(f"take{i}") for i in range(len(weights))]
    m.Add(sum(w * t for w, t in zip(weights, take)) <= capacity)
    m.Maximize(sum(v * t for v, t in zip(values, take)))
    s = cp_model.CpSolver()
    st = s.Solve(m)
    print("\nKnapsack status:", s.StatusName(st))
    print("items:", [i for i, t in enumerate(take) if s.Value(t)], " value:", s.ObjectiveValue())

    # ---- C) minimise  (e.g. cost) ----
    m2 = cp_model.CpModel()
    a = m2.NewIntVar(0, 10, 'a')
    b = m2.NewIntVar(0, 10, 'b')
    m2.Add(a + 2 * b >= 8)
    m2.Minimize(5 * a + 3 * b)
    s2 = cp_model.CpSolver()
    s2.Solve(m2)
    print("\nMinimise 5a+3b s.t. a+2b>=8 ->  a =", s2.Value(a), " b =", s2.Value(b),
          " cost =", s2.ObjectiveValue())


@section("2.14", "CSP: Task scheduling with intervals + NoOverlap (minimise makespan)")
def sec_2_14():
    from ortools.sat.python import cp_model

    durations = {'A': 3, 'B': 2, 'C': 4, 'D': 2}
    horizon = sum(durations.values())
    model = cp_model.CpModel()
    starts, intervals = {}, []
    for t, d in durations.items():
        starts[t] = model.NewIntVar(0, horizon, f"start_{t}")
        intervals.append(model.NewFixedSizeIntervalVar(starts[t], d, f"task_{t}"))
    model.AddNoOverlap(intervals)                           # one machine -> tasks cannot overlap
    model.Add(starts['B'] >= starts['A'] + durations['A'])  # precedence: B after A
    makespan = model.NewIntVar(0, horizon, 'makespan')
    for t, d in durations.items():
        model.Add(makespan >= starts[t] + d)
    model.Minimize(makespan)

    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    print("Status:", solver.StatusName(status), " makespan =", solver.Value(makespan))
    for t in sorted(starts, key=lambda k: solver.Value(starts[k])):
        s = solver.Value(starts[t])
        print(f"  task {t}: start {s}, end {s + durations[t]}")


@section("2.15", "CSP: Solver status / parameters / infeasible example / limit solutions")
def sec_2_15():
    from ortools.sat.python import cp_model

    # ---- INFEASIBLE problem ----
    model = cp_model.CpModel()
    x = model.NewIntVar(0, 5, 'x')
    model.Add(x > 7)                                        # impossible
    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    print("status =", solver.StatusName(status), "(INFEASIBLE:", status == cp_model.INFEASIBLE, ")")

    # ---- Useful solver parameters / methods ----
    model = cp_model.CpModel()
    a = model.NewIntVar(0, 100, 'a')
    b = model.NewIntVar(0, 100, 'b')
    model.Add(a + b == 100)
    model.Maximize(a - b)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 10.0            # time limit
    solver.parameters.num_search_workers = 4                # parallel workers (num_workers in new versions)
    solver.parameters.log_search_progress = False           # True prints the solver log
    status = solver.Solve(model)
    print("status          :", solver.StatusName(status))
    print("objective value :", solver.ObjectiveValue())
    print("wall time       :", round(solver.WallTime(), 4), "s")
    print("conflicts       :", solver.NumConflicts(), "  branches:", solver.NumBranches())

    # ---- Stop after N solutions ----
    class LimitSolutions(cp_model.CpSolverSolutionCallback):
        def __init__(self, vars_, limit):
            cp_model.CpSolverSolutionCallback.__init__(self)
            self._vars, self._limit, self._count = vars_, limit, 0
        def on_solution_callback(self):
            self._count += 1
            print("solution", self._count, [self.Value(v) for v in self._vars])
            if self._count >= self._limit:
                self.StopSearch()
        OnSolutionCallback = on_solution_callback

    m = cp_model.CpModel()
    p = m.NewIntVar(0, 9, 'p')
    q = m.NewIntVar(0, 9, 'q')
    m.Add(p != q)
    s = cp_model.CpSolver()
    s.parameters.enumerate_all_solutions = True
    s.Solve(m, LimitSolutions([p, q], 3))


@section("2.16", "CSP from scratch in pure Python: backtracking + MRV + forward checking + AC-3")
def sec_2_16():
    from collections import deque

    # ---------- Problem: map colouring ----------
    variables = ['WA', 'NT', 'SA', 'Q', 'NSW', 'V', 'T']
    domains = {v: ['Red', 'Green', 'Blue'] for v in variables}
    neighbours = {
        'WA': ['NT', 'SA'], 'NT': ['WA', 'SA', 'Q'], 'SA': ['WA', 'NT', 'Q', 'NSW', 'V'],
        'Q': ['NT', 'SA', 'NSW'], 'NSW': ['Q', 'SA', 'V'], 'V': ['SA', 'NSW'], 'T': []}

    def consistent(var, value, assignment):
        """binary constraint: neighbours must have different colours"""
        return all(assignment.get(n) != value for n in neighbours[var])

    # ---------- AC-3 (arc consistency) ----------
    def ac3(doms):
        queue = deque((xi, xj) for xi in variables for xj in neighbours[xi])
        while queue:
            xi, xj = queue.popleft()
            revised = False
            for val in doms[xi][:]:
                if not any(val != other for other in doms[xj]):     # no supporting value in xj
                    doms[xi].remove(val)
                    revised = True
            if revised:
                if not doms[xi]:
                    return False
                for xk in neighbours[xi]:
                    if xk != xj:
                        queue.append((xk, xi))
        return True

    # ---------- Backtracking with MRV, degree, LCV, forward checking ----------
    stats = {"nodes": 0}

    def select_unassigned(assignment, doms):
        unassigned = [v for v in variables if v not in assignment]
        # MRV: fewest legal values; tie-break by DEGREE (most constraints on unassigned vars)
        return min(unassigned, key=lambda v: (len(doms[v]),
                                              -sum(1 for n in neighbours[v] if n not in assignment)))

    def order_values(var, doms, assignment):
        # LCV: try the value that rules out the fewest choices for neighbours first
        def ruled_out(val):
            return sum(1 for n in neighbours[var] if n not in assignment and val in doms[n])
        return sorted(doms[var], key=ruled_out)

    def backtrack(assignment, doms):
        stats["nodes"] += 1
        if len(assignment) == len(variables):
            return assignment                                      # complete + consistent
        var = select_unassigned(assignment, doms)
        for value in order_values(var, doms, assignment):
            if consistent(var, value, assignment):
                assignment[var] = value
                saved = {v: d[:] for v, d in doms.items()}
                doms[var] = [value]
                # forward checking: remove 'value' from unassigned neighbours' domains
                ok = True
                for n in neighbours[var]:
                    if n not in assignment and value in doms[n]:
                        doms[n].remove(value)
                        if not doms[n]:
                            ok = False
                if ok:
                    result = backtrack(assignment, doms)
                    if result:
                        return result
                del assignment[var]                                # undo (backtrack)
                for v in doms:
                    doms[v] = saved[v]
        return None

    print("Arc consistency AC-3 on the initial problem:", ac3({v: d[:] for v, d in domains.items()}))
    solution = backtrack({}, {v: d[:] for v, d in domains.items()})
    print("Solution:", solution)
    print("search nodes:", stats["nodes"])
    print("""
KEY TERMS
  MRV (minimum remaining values) : choose the variable with the smallest domain next
  Degree heuristic               : tie-break -> variable involved in most constraints
  LCV (least constraining value) : try the value that removes the fewest options from neighbours
  Forward checking               : after assigning, delete that value from neighbours' domains
  AC-3                           : repeatedly make every arc (Xi, Xj) consistent""")


@section("2.17", "CSP: OR-Tools CamelCase vs snake_case cheat table + common errors")
def sec_2_17():
    print("""
OLD STYLE (lab)                       NEW STYLE (also valid)
 cp_model.CpModel()                    cp_model.CpModel()
 model.NewIntVar(lo,hi,'x')            model.new_int_var(lo,hi,'x')
 model.NewBoolVar('b')                 model.new_bool_var('b')
 model.Add(x != y)                     model.add(x != y)
 model.AddAllDifferent(vars)           model.add_all_different(vars)
 model.Maximize(expr)                  model.maximize(expr)
 solver.Solve(model)                   solver.solve(model)
 solver.Solve(model, callback)         solver.solve(model, callback)
 solver.Value(x)                       solver.value(x)
 solver.StatusName(status)             solver.status_name(status)
 solver.ObjectiveValue()               solver.objective_value
 cp_model.VarArraySolutionPrinter([..])  same
 solver.parameters.enumerate_all_solutions = True    (same in both)

COMMON ERRORS
  * Forgetting  solver.parameters.enumerate_all_solutions = True  -> only ONE solution printed.
  * Using  ==  instead of  model.Add(a == b)  : a plain  a == b  is NOT a constraint until Add().
  * Using python  if x > 3  on a model variable -> use  model.Add(x > 3).OnlyEnforceIf(...)
  * Printing x instead of solver.Value(x) -> prints the variable object, not its value.
  * Checking  status == cp_model.OPTIMAL  only; FEASIBLE is also a valid answer.
  * N-Queens: variable value = ROW of the queen in that column.
  * pip name is  ortools  ->  import  from ortools.sat.python import cp_model
""")


# ==============================================================================================
#  PART 3 : ADVERSARIAL SEARCH   (Lab 08)
#  Theory in one glance
#    Game elements : Player(s), Actions(s), Result(s,a), Terminal-Test(s), Utility(s,p)
#                    utility: +1 Max wins, -1 Min wins, 0 draw.
#    Minimax       : Max picks the MAX child value, Min picks the MIN child value, values flow
#                    UP from the leaves (DFS + backtracking).
#    Alpha-Beta    : same answer as Minimax but prunes branches that cannot change the result.
#                    alpha = best value Max can guarantee (starts -inf)
#                    beta  = best value Min can guarantee (starts +inf)
#                    PRUNE when beta <= alpha.
#    Best case alpha-beta visits O(b^(d/2)) nodes instead of O(b^d).
# ==============================================================================================
@section("3.1", "Minimax with Agent + Environment classes  [Lab 08 main example]")
def sec_3_1():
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
            # in Minimax the goal is to compute the minimax value of the root node
            return "Goal reached" if node.minmax_value is not None else "Searching"

        def act(self, node, environment):
            goal_status = self.formulate_goal(node)
            if goal_status == "Goal reached":
                return f"Minimax value for root node: {node.minmax_value}"
            else:
                return environment.compute_minimax(node, self.depth)

    class Environment:
        def __init__(self, tree):
            self.tree = tree
            self.computed_nodes = []

        def get_percept(self, node):
            return node

        def compute_minimax(self, node, depth, maximizing_player=True):
            if depth == 0 or not node.children:                  # leaf / depth limit
                self.computed_nodes.append(node.value)
                return node.value
            if maximizing_player:
                value = -math.inf
                for child in node.children:
                    child_value = self.compute_minimax(child, depth - 1, False)
                    value = max(value, child_value)               # Max picks the largest
                node.minmax_value = value
                self.computed_nodes.append(node.value)
                return value
            else:
                value = math.inf
                for child in node.children:
                    child_value = self.compute_minimax(child, depth - 1, True)
                    value = min(value, child_value)               # Min picks the smallest
                node.minmax_value = value
                self.computed_nodes.append(node.value)
                return value

    def run_agent(agent, environment, start_node):
        percept = environment.get_percept(start_node)
        agent.act(percept, environment)

    # ---- sample tree:        A(Max)
    #                        B(Min)       C(Min)
    #                      D(Max) E(Max) F(Max) G(Max)
    #                      2  3   5  9   0  1   7  5
    root = Node('A')
    n1, n2 = Node('B'), Node('C')
    root.children = [n1, n2]
    n3, n4, n5, n6 = Node('D'), Node('E'), Node('F'), Node('G')
    n1.children = [n3, n4]
    n2.children = [n5, n6]
    n3.children = [Node(2), Node(3)]
    n4.children = [Node(5), Node(9)]
    n5.children = [Node(0), Node(1)]
    n6.children = [Node(7), Node(5)]

    depth = 3                                                     # define depth for Minimax
    agent = MinimaxAgent(depth)
    environment = Environment(root)
    run_agent(agent, environment, root)
    print("Computed Nodes:", environment.computed_nodes)
    print("Minimax values:")
    for name, nd in zip("ABCDEFG", [root, n1, n2, n3, n4, n5, n6]):
        print(f"{name}: {nd.minmax_value}")                       # A:3 B:3 C:1 D:3 E:9 F:1 G:7


@section("3.2", "Minimax + Alpha-Beta Pruning with Agent + Environment  [Lab 08 main example]")
def sec_3_2():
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
            goal_status = self.formulate_goal(node)
            if goal_status == "Goal reached":
                return f"Minimax value for root node: {node.minmax_value}"
            else:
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
                    alpha = max(alpha, value)
                    if beta <= alpha:
                        print("Pruned node:", child.value)     # <- cut-off happens after this child
                        break
                node.minmax_value = value
                return value
            else:
                value = math.inf
                for child in node.children:
                    value = min(value, self.alpha_beta_search(child, depth - 1, alpha, beta, True))
                    beta = min(beta, value)
                    if beta <= alpha:
                        print("Pruned node:", child.value)
                        break
                node.minmax_value = value
                return value

    def run_agent(agent, environment, start_node):
        percept = environment.get_percept(start_node)
        agent.act(percept, environment)

    # constructing the tree (same as 3.1)
    root = Node('A')
    n1, n2 = Node('B'), Node('C')
    root.children = [n1, n2]
    n3, n4, n5, n6 = Node('D'), Node('E'), Node('F'), Node('G')
    n1.children = [n3, n4]
    n2.children = [n5, n6]
    n3.children = [Node(2), Node(3)]
    n4.children = [Node(5), Node(9)]
    n5.children = [Node(0), Node(1)]
    n6.children = [Node(7), Node(5)]

    depth = 3
    agent = MinimaxAgent(depth)
    environment = Environment(root)
    run_agent(agent, environment, root)

    print("Computed Nodes:", environment.computed_nodes)
    print("Minimax values:")
    for name, nd in zip("ABCDEFG", [root, n1, n2, n3, n4, n5, n6]):
        print(f"{name}: {nd.minmax_value}")                       # G stays None -> it was pruned
    print("""
Note: 'Pruned node: x' is printed for the child x AFTER which the cut-off happened.
      Really skipped: the leaf 9 (under E) and the whole subtree G (leaves 7, 5).""")


@section("3.3", "Minimax and Alpha-Beta on a LIST of leaf scores (classic exam version + node counting)")
def sec_3_3():
    import math

    # perfect binary tree of height h; leaves are stored left -> right
    scores = [3, 5, 6, 9, 1, 2, 0, -1]
    height = 3                                       # 2^3 = 8 leaves

    visited = {"mm": 0, "ab": 0}

    def minimax(depth, index, is_max):
        visited["mm"] += 1
        if depth == height:                          # reached a leaf
            return scores[index]
        left = minimax(depth + 1, index * 2, not is_max)
        right = minimax(depth + 1, index * 2 + 1, not is_max)
        return max(left, right) if is_max else min(left, right)

    def alphabeta(depth, index, is_max, alpha, beta):
        visited["ab"] += 1
        if depth == height:
            return scores[index]
        if is_max:
            best = -math.inf
            for child in (index * 2, index * 2 + 1):
                best = max(best, alphabeta(depth + 1, child, False, alpha, beta))
                alpha = max(alpha, best)
                if beta <= alpha:
                    break                            # beta cut-off
            return best
        else:
            best = math.inf
            for child in (index * 2, index * 2 + 1):
                best = min(best, alphabeta(depth + 1, child, True, alpha, beta))
                beta = min(beta, best)
                if beta <= alpha:
                    break                            # alpha cut-off
            return best

    print("leaf scores :", scores)
    print("Minimax value (root = Max)   :", minimax(0, 0, True), "  nodes visited:", visited["mm"])
    print("AlphaBeta value              :", alphabeta(0, 0, True, -math.inf, math.inf),
          "  nodes visited:", visited["ab"])

    # ---- the same idea on a dictionary tree: also returns the BEST MOVE for Max ----
    tree = {'A': ['B', 'C', 'D'], 'B': [3, 12, 8], 'C': [2, 4, 6], 'D': [14, 5, 2]}   # classic 3-ply tree

    def value(node, is_max):
        if not isinstance(node, str):                # leaf (a number)
            return node
        vals = [value(ch, not is_max) for ch in tree[node]]
        return max(vals) if is_max else min(vals)

    root_children = tree['A']
    child_values = {c: value(c, False) for c in root_children}   # children of A are MIN nodes
    best_move = max(child_values, key=child_values.get)
    print("\ndictionary tree: values of A's children =", child_values)
    print("Max should move to", best_move, "-> minimax value of A =", child_values[best_move])   # B, 3


@section("3.4", "Alpha-Beta HAND-TRACE printer (alpha/beta at every node + which leaves are pruned)")
def sec_3_4():
    import math

    # tree from the lab:  A(Max) -> B(Min), C(Min) -> D,E,F,G (Max) -> leaves
    tree = {'A': ['B', 'C'], 'B': ['D', 'E'], 'C': ['F', 'G'],
            'D': [2, 3], 'E': [5, 9], 'F': [0, 1], 'G': [7, 5]}
    kind = {'A': 'MAX', 'B': 'MIN', 'C': 'MIN', 'D': 'MAX', 'E': 'MAX', 'F': 'MAX', 'G': 'MAX'}
    pruned = []

    def fmt(v):
        return "-inf" if v == -math.inf else "+inf" if v == math.inf else str(v)

    def ab(node, alpha, beta, indent=0):
        pad = "    " * indent
        if not isinstance(node, str):
            print(f"{pad}leaf {node}")
            return node
        print(f"{pad}{node} ({kind[node]})  alpha={fmt(alpha)} beta={fmt(beta)}")
        is_max = kind[node] == 'MAX'
        best = -math.inf if is_max else math.inf
        children = tree[node]
        for i, ch in enumerate(children):
            v = ab(ch, alpha, beta, indent + 1)
            if is_max:
                best = max(best, v)
                alpha = max(alpha, best)
            else:
                best = min(best, v)
                beta = min(beta, best)
            if beta <= alpha:                         # PRUNE
                rest = children[i + 1:]
                if rest:
                    pruned.extend(rest)
                    print(f"{pad}  -> PRUNE {rest}  (alpha={fmt(alpha)} >= beta={fmt(beta)})")
                break
        print(f"{pad}{node} returns {best}")
        return best

    result = ab('A', -math.inf, math.inf)
    print("\nOptimal value for Max:", result)
    print("Pruned (never evaluated):", pruned)        # [9, 'G']


@section("3.5", "Tic-Tac-Toe: unbeatable Minimax AI, Alpha-Beta AI, and node-count comparison")
def sec_3_5():
    import math

    WIN_LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
    nodes = {"mm": 0, "ab": 0}

    def winner(b):
        for i, j, k in WIN_LINES:
            if b[i] != ' ' and b[i] == b[j] == b[k]:
                return b[i]
        return None

    def is_full(b):
        return ' ' not in b

    def utility(b):                                   # X = Max (+1), O = Min (-1), draw = 0
        w = winner(b)
        return 1 if w == 'X' else -1 if w == 'O' else 0

    def minimax(b, is_max):
        nodes["mm"] += 1
        if winner(b) or is_full(b):                   # terminal test
            return utility(b)
        scores = []
        for i in range(9):
            if b[i] == ' ':                           # Actions(s)
                b[i] = 'X' if is_max else 'O'         # Result(s, a)
                scores.append(minimax(b, not is_max))
                b[i] = ' '                            # undo
        return max(scores) if is_max else min(scores)

    def alphabeta(b, is_max, alpha, beta):
        nodes["ab"] += 1
        if winner(b) or is_full(b):
            return utility(b)
        if is_max:
            best = -math.inf
            for i in range(9):
                if b[i] == ' ':
                    b[i] = 'X'
                    best = max(best, alphabeta(b, False, alpha, beta))
                    b[i] = ' '
                    alpha = max(alpha, best)
                    if beta <= alpha:
                        break
            return best
        best = math.inf
        for i in range(9):
            if b[i] == ' ':
                b[i] = 'O'
                best = min(best, alphabeta(b, True, alpha, beta))
                b[i] = ' '
                beta = min(beta, best)
                if beta <= alpha:
                    break
        return best

    def best_move(b, player):                         # returns the index of the best move
        is_max = player == 'X'
        best_idx, best_val = None, -math.inf if is_max else math.inf
        for i in range(9):
            if b[i] == ' ':
                b[i] = player
                v = alphabeta(b, not is_max, -math.inf, math.inf)
                b[i] = ' '
                if (is_max and v > best_val) or (not is_max and v < best_val):
                    best_val, best_idx = v, i
        return best_idx

    def show(b):
        for r in range(3):
            print(" " + " | ".join(b[3 * r:3 * r + 3]))
            if r < 2:
                print("---+---+---")
        print()

    # ---- A) node-count comparison from a position with 8 empty squares (X took the centre) ----
    board = [' '] * 9
    board[4] = 'X'
    v1 = minimax(board, False)                        # O to move
    v2 = alphabeta(board, False, -math.inf, math.inf)
    print(f"Minimax value {v1} (visited {nodes['mm']} nodes)  |  Alpha-Beta value {v2} (visited {nodes['ab']} nodes)")

    # ---- B) AI vs AI full game (perfect play -> draw) ----
    board = [' '] * 9
    player = 'X'
    while not (winner(board) or is_full(board)):
        move = best_move(board, player)
        board[move] = player
        player = 'O' if player == 'X' else 'X'
    show(board)
    print("Winner:", winner(board) or "DRAW (perfect play always draws)")

    # ---- C) solve a given mid-game position: X to move, find the winning move ----
    board = list("XO XO    ")                         # X at 0,3 ; O at 1,4  ->  X wins by playing 6 (column 0)
    show(board)
    print("Best move for X is square index:", best_move(board, 'X'), "(0-8, row by row)")


@section("3.6", "Depth-limited Minimax with a heuristic evaluation function (Tic-Tac-Toe lines)")
def sec_3_6():
    import math

    LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]

    def winner(b):
        for i, j, k in LINES:
            if b[i] != ' ' and b[i] == b[j] == b[k]:
                return b[i]

    def evaluate(b):
        """heuristic: (# lines still open for X) - (# lines still open for O)"""
        w = winner(b)
        if w == 'X':
            return 100
        if w == 'O':
            return -100
        x_open = sum(1 for l in LINES if all(b[i] != 'O' for i in l))
        o_open = sum(1 for l in LINES if all(b[i] != 'X' for i in l))
        return x_open - o_open

    def minimax(b, depth, is_max):
        if depth == 0 or winner(b) or ' ' not in b:   # depth limit reached -> use evaluation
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
    for d in (1, 2, 3, 4):
        vals = {}
        for i in range(9):
            board[i] = 'X'
            vals[i] = minimax(board, d - 1, False)
            board[i] = ' '
        best = max(vals, key=vals.get)
        print(f"depth {d}: best first move for X = {best}  (values {vals})")


@section("3.7", "Nim / sticks game solved with Minimax (take 1, 2 or 3; player taking the LAST stick wins)")
def sec_3_7():
    from functools import lru_cache

    @lru_cache(None)
    def minimax(sticks, is_max):
        """returns +1 if MAX wins, -1 if MIN wins with perfect play"""
        if sticks == 0:                               # previous player took the last stick and won
            return -1 if is_max else 1
        results = [minimax(sticks - t, not is_max) for t in (1, 2, 3) if t <= sticks]
        return max(results) if is_max else min(results)

    def best_take(sticks):
        moves = {t: minimax(sticks - t, False) for t in (1, 2, 3) if t <= sticks}
        return max(moves, key=moves.get), moves

    for n in range(1, 11):
        take, moves = best_take(n)
        print(f"{n:>2} sticks: Max {'WINS ' if minimax(n, True) == 1 else 'LOSES'}  best take = {take}  {moves}")
    print("\nPattern: Max loses exactly when sticks is a multiple of 4.")


# ==============================================================================================
#  PART 4 : BAYESIAN NETWORKS, MARKOV MODEL, DYNAMIC BAYESIAN NETWORKS   (Lab 09)
#  Theory in one glance
#    Bayesian Network = DAG (nodes = random variables, edges = direct influence)
#                       + one CPT (conditional probability table) per node.
#    Root node  : no parents  (needs P(X)).      Leaf node : no children.
#    Joint      : P(X1..Xn) = product over i of P(Xi | Parents(Xi))
#    Inference  : P(Query | Evidence) -> Variable Elimination (pgmpy) or enumeration (by hand).
#    Markov property : the future depends ONLY on the present state, not on the past.
#    Markov chain    : states + transition matrix (rows sum to 1).
#    Hidden Markov Model : hidden states + observations (emission probs). Forward / Viterbi.
#    Dynamic Bayesian Network : a BN repeated over time slices; edges inside a slice (intra) and
#                       edges from slice t to t+1 (inter / transition model).
#
#  pgmpy rules you MUST remember
#    * state 0 = False/No, state 1 = True/Yes (unless you pass state_names)
#    * TabularCPD(variable, variable_card, values, evidence=[...], evidence_card=[...])
#    * values has variable_card ROWS and (product of evidence_card) COLUMNS; every column sums to 1
#    * columns are ordered so the LAST evidence variable changes fastest
#      (Burglary,Earthquake): (0,0) (0,1) (1,0) (1,1)
# ==============================================================================================
@section("4.1", "Bayesian Network: Burglary-Alarm (pgmpy)  [Lab 09 main example]")
def sec_4_1():
    try:
        from pgmpy.models import DiscreteBayesianNetwork
    except ImportError:                                           # older pgmpy
        from pgmpy.models import BayesianNetwork as DiscreteBayesianNetwork
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.inference import VariableElimination

    # Step 1: structure (parent, child)
    model = DiscreteBayesianNetwork([
        ('Burglary', 'Alarm'),
        ('Earthquake', 'Alarm'),
        ('Alarm', 'JohnCalls'),
        ('Alarm', 'MaryCalls')
    ])

    # Step 2: CPDs.  row 0 = False, row 1 = True
    # P(Burglary)
    cpd_burglary = TabularCPD(variable='Burglary', variable_card=2, values=[[0.999], [0.001]])
    # P(Earthquake)
    cpd_earthquake = TabularCPD(variable='Earthquake', variable_card=2, values=[[0.998], [0.002]])
    # P(Alarm | Burglary, Earthquake)       columns: (B,E) = (0,0) (0,1) (1,0) (1,1)
    cpd_alarm = TabularCPD(
        variable='Alarm', variable_card=2,
        values=[
            [0.999, 0.71, 0.06, 0.05],        # Alarm = False
            [0.001, 0.29, 0.94, 0.95]         # Alarm = True
        ],
        evidence=['Burglary', 'Earthquake'], evidence_card=[2, 2])
    # P(JohnCalls | Alarm)                  columns: Alarm = 0, 1
    cpd_john = TabularCPD(
        variable='JohnCalls', variable_card=2,
        values=[[0.3, 0.9],                   # JohnCalls = False
                [0.7, 0.1]],                  # JohnCalls = True   <- numbers exactly as in the lab
        evidence=['Alarm'], evidence_card=[2])
    # P(MaryCalls | Alarm)
    cpd_mary = TabularCPD(
        variable='MaryCalls', variable_card=2,
        values=[[0.2, 0.99],
                [0.8, 0.01]],
        evidence=['Alarm'], evidence_card=[2])

    # Step 3: add CPDs to the model
    model.add_cpds(cpd_burglary, cpd_earthquake, cpd_alarm, cpd_john, cpd_mary)

    # Step 4: verify the model (sums to 1, shapes right)
    assert model.check_model(), "Model is incorrect"
    print("model is valid. nodes:", sorted(model.nodes()), "\nedges:", sorted(model.edges()))

    # Step 5: inference
    inference = VariableElimination(model)

    # Query: probability of a burglary given that both John and Mary called
    result = inference.query(variables=['Burglary'], evidence={'JohnCalls': 1, 'MaryCalls': 1})
    print("\nP(Burglary | JohnCalls=1, MaryCalls=1):")
    print(result)
    print("P(Burglary=True | J, M) =", round(float(result.values[1]), 6), "   <- tiny because of the lab CPT numbers")

    # More queries you may be asked
    print("\nP(Alarm | JohnCalls=1, MaryCalls=1):")
    print(inference.query(variables=['Alarm'], evidence={'JohnCalls': 1, 'MaryCalls': 1}))
    print("P(JohnCalls) (no evidence):")
    print(inference.query(variables=['JohnCalls']))
    print("P(Burglary, Earthquake | Alarm=1)  (two query variables):")
    print(inference.query(variables=['Burglary', 'Earthquake'], evidence={'Alarm': 1}))

    # Structure questions
    print("parents of Alarm  :", model.get_parents('Alarm'))
    print("children of Alarm :", model.get_children('Alarm'))
    print("root nodes        :", [n for n in model.nodes() if not model.get_parents(n)])
    print("leaf nodes        :", [n for n in model.nodes() if not model.get_children(n)])

    # ---- Same network with the TEXTBOOK numbers (Russell & Norvig): P(J|A)=0.90/0.05, P(M|A)=0.70/0.01 ----
    book = DiscreteBayesianNetwork(list(model.edges()))
    book.add_cpds(
        cpd_burglary, cpd_earthquake, cpd_alarm,
        TabularCPD('JohnCalls', 2, [[0.95, 0.10], [0.05, 0.90]], evidence=['Alarm'], evidence_card=[2]),
        TabularCPD('MaryCalls', 2, [[0.99, 0.30], [0.01, 0.70]], evidence=['Alarm'], evidence_card=[2]))
    q = VariableElimination(book).query(['Burglary'], evidence={'JohnCalls': 1, 'MaryCalls': 1})
    print("\nTextbook numbers -> P(Burglary=True | J, M) =", round(float(q.values[1]), 4))   # 0.2842


@section("4.2", "Bayesian Network: 'Computer failure' (the 3-node Genie example from the lab)")
def sec_4_2():
    try:
        from pgmpy.models import DiscreteBayesianNetwork
    except ImportError:
        from pgmpy.models import BayesianNetwork as DiscreteBayesianNetwork
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.inference import VariableElimination

    # Failure of electricity (E) -> Computer failure (F) <- Computer malfunctioning (M)
    model = DiscreteBayesianNetwork([('Electricity', 'Failure'), ('Malfunction', 'Failure')])

    # state 0 = yes, state 1 = no   (so the numbers read exactly like the Genie tables)
    sn = {'Electricity': ['yes', 'no'], 'Malfunction': ['yes', 'no'], 'Failure': ['yes', 'no']}
    cpd_e = TabularCPD('Electricity', 2, [[0.1], [0.9]], state_names={'Electricity': sn['Electricity']})
    cpd_m = TabularCPD('Malfunction', 2, [[0.2], [0.8]], state_names={'Malfunction': sn['Malfunction']})
    # columns (E,M): (yes,yes) (yes,no) (no,yes) (no,no)
    cpd_f = TabularCPD('Failure', 2,
                       [[1.0, 1.0, 0.5, 0.0],            # Failure = yes
                        [0.0, 0.0, 0.5, 1.0]],           # Failure = no
                       evidence=['Electricity', 'Malfunction'], evidence_card=[2, 2],
                       state_names=sn)
    model.add_cpds(cpd_e, cpd_m, cpd_f)
    assert model.check_model()

    infer = VariableElimination(model)
    print("P(Failure)  -> yes should be 0.19 (Genie shows 19%)")
    print(infer.query(['Failure']))
    print("P(Failure | Electricity = yes):")
    print(infer.query(['Failure'], evidence={'Electricity': 'yes'}))
    print("P(Electricity | Failure = yes)  (diagnosis, Bayes rule):")
    print(infer.query(['Electricity'], evidence={'Failure': 'yes'}))
    print("hand check: P(F) = 0.1*1 + 0.9*(0.2*0.5 + 0.8*0) =", 0.1 * 1 + 0.9 * (0.2 * 0.5 + 0.8 * 0))


@section("4.3", "Inference BY HAND (enumeration, no library) - check your exam calculations")
def sec_4_3():
    from itertools import product

    # CPTs as plain Python (True/False)
    P_B = {True: 0.001, False: 0.999}
    P_E = {True: 0.002, False: 0.998}
    P_A = {(True, True): 0.95, (True, False): 0.94, (False, True): 0.29, (False, False): 0.001}   # P(A=T | B,E)
    # The lab's CPTs are  JohnCalls [[0.3, 0.9],[0.7, 0.1]]  and  MaryCalls [[0.2, 0.99],[0.8, 0.01]]
    # (row 1 = True, columns = Alarm False, Alarm True), so:
    P_J = {True: 0.1, False: 0.7}      # P(J=T | Alarm)   (Alarm=True -> 0.1 , Alarm=False -> 0.7)
    P_M = {True: 0.01, False: 0.8}     # P(M=T | Alarm)
    # (these look 'inverted' compared with the textbook 0.90 / 0.70 for Alarm=True; we follow the lab
    #  so your answer matches sec 4.1. ALWAYS use the numbers printed in YOUR question.)

    def joint(b, e, a, j, m):
        """P(B,E,A,J,M) = P(B) P(E) P(A|B,E) P(J|A) P(M|A)"""
        pa = P_A[(b, e)] if a else 1 - P_A[(b, e)]
        pj = P_J[a] if j else 1 - P_J[a]
        pm = P_M[a] if m else 1 - P_M[a]
        return P_B[b] * P_E[e] * pa * pj * pm

    # P(B=T | J=T, M=T) = sum_{e,a} P(B=T,e,a,J,M)  /  sum_{b,e,a} P(b,e,a,J,M)
    num = sum(joint(True, e, a, True, True) for e, a in product([True, False], repeat=2))
    den = sum(joint(b, e, a, True, True) for b, e, a in product([True, False], repeat=3))
    print(f"numerator   P(B=T, J=T, M=T) = {num:.10f}")
    print(f"denominator P(J=T, M=T)      = {den:.10f}")
    print(f"P(Burglary=True | J=T, M=T)  = {num / den:.6f}     <- compare with sec 4.1 output")

    # A single full joint entry (typical 'compute the probability of this event' question)
    p = joint(False, False, True, True, True)
    print(f"\nP(not B, not E, A, J, M) = 0.999*0.998*0.001*0.1*0.01 = {p:.12f}")

    # Marginal P(Alarm = True)
    pa = sum(joint(b, e, True, j, m) for b, e, j, m in product([True, False], repeat=4))
    print(f"P(Alarm=True) = {pa:.6f}")
    print("""
RECIPE for 'find P(Q | evidence)':
  1. write the joint as  product of  P(node | parents)
  2. numerator   = sum of the joint over every HIDDEN variable with Q = q and the evidence fixed
  3. denominator = same but also summed over Q  (= P(evidence))
  4. divide     (that is Bayes / normalisation)""")


@section("4.4", "More Bayesian Networks: Rain-Sprinkler-GrassWet (explaining away) + Cancer example")
def sec_4_4():
    try:
        from pgmpy.models import DiscreteBayesianNetwork
    except ImportError:
        from pgmpy.models import BayesianNetwork as DiscreteBayesianNetwork
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.inference import VariableElimination

    # ---------------- A) Rain, Sprinkler -> WetGrass --------------------------------------
    model = DiscreteBayesianNetwork([('Rain', 'Sprinkler'), ('Rain', 'WetGrass'), ('Sprinkler', 'WetGrass')])
    model.add_cpds(
        TabularCPD('Rain', 2, [[0.8], [0.2]]),
        TabularCPD('Sprinkler', 2, [[0.6, 0.99],      # Sprinkler=F given Rain = F, T
                                    [0.4, 0.01]], evidence=['Rain'], evidence_card=[2]),
        # columns (Rain, Sprinkler): (0,0) (0,1) (1,0) (1,1)
        TabularCPD('WetGrass', 2, [[1.0, 0.1, 0.2, 0.01],
                                   [0.0, 0.9, 0.8, 0.99]], evidence=['Rain', 'Sprinkler'], evidence_card=[2, 2]))
    assert model.check_model()
    inf = VariableElimination(model)
    print("P(Rain | WetGrass=1):")
    print(inf.query(['Rain'], evidence={'WetGrass': 1}))
    print("P(Rain | WetGrass=1, Sprinkler=1)   <- smaller: the sprinkler 'explains away' the wet grass")
    print(inf.query(['Rain'], evidence={'WetGrass': 1, 'Sprinkler': 1}))

    # ---------------- B) Smoking -> Cancer -> XRay (medical diagnosis) --------------------
    med = DiscreteBayesianNetwork([('Smoking', 'Cancer'), ('Cancer', 'XRay')])
    med.add_cpds(
        TabularCPD('Smoking', 2, [[0.7], [0.3]]),
        TabularCPD('Cancer', 2, [[0.99, 0.9], [0.01, 0.1]], evidence=['Smoking'], evidence_card=[2]),
        TabularCPD('XRay', 2, [[0.9, 0.2], [0.1, 0.8]], evidence=['Cancer'], evidence_card=[2]))
    assert med.check_model()
    inf2 = VariableElimination(med)
    print("\nP(Cancer | XRay positive):")
    print(inf2.query(['Cancer'], evidence={'XRay': 1}))
    print("P(Smoking | XRay positive):")
    print(inf2.query(['Smoking'], evidence={'XRay': 1}))

    # ---------------- C) Independence questions -------------------------------------------
    print("\nactive trail from Smoking:", med.active_trail_nodes('Smoking'))
    print("Smoking independent of XRay given Cancer? ->",
          not med.is_dconnected('Smoking', 'XRay', observed=['Cancer']))


@section("4.5", "Markov Chain: marble bag (Lab 09) + weather chain with n-step and stationary distribution")
def sec_4_5():
    import numpy as np

    # ---------- A) the lab example: marble bag (2 red + 2 blue, put back) ----------
    states = ["Red", "Blue"]
    transition_matrix = np.array([[0.5, 0.5],         # From Red  -> Red or Blue
                                  [0.5, 0.5]])        # From Blue -> Red or Blue

    def simulate_markov_process(initial_state, num_steps):
        current_state = initial_state
        state_sequence = [current_state]
        for _ in range(num_steps):
            if current_state == "Red":
                next_state = np.random.choice(states, p=transition_matrix[0])
            else:
                next_state = np.random.choice(states, p=transition_matrix[1])
            state_sequence.append(str(next_state))
            current_state = str(next_state)
        return state_sequence

    initial_state = "Red"
    num_steps = 10
    state_sequence = simulate_markov_process(initial_state, num_steps)
    print(f"State sequence for {num_steps} steps starting from {initial_state}:")
    print(" -> ".join(state_sequence))

    # ---------- B) weather Markov chain ----------
    print("\n--- Weather chain (Sunny, Rainy) ---")
    names = ["Sunny", "Rainy"]
    P = np.array([[0.8, 0.2],        # row = today's state, column = tomorrow's state; rows sum to 1
                  [0.4, 0.6]])
    assert np.allclose(P.sum(axis=1), 1)
    start = np.array([1.0, 0.0])                       # today is Sunny for sure
    print("P(tomorrow)               =", start @ P)
    print("P(day after tomorrow)     =", start @ np.linalg.matrix_power(P, 2))
    print("P(state after 10 days)    =", start @ np.linalg.matrix_power(P, 10))
    print("P(Sunny -> Rainy in 2 steps) =", np.linalg.matrix_power(P, 2)[0, 1])

    # stationary distribution pi:  pi P = pi  (left eigenvector for eigenvalue 1)
    vals, vecs = np.linalg.eig(P.T)
    pi = np.real(vecs[:, np.argmin(abs(vals - 1))])
    pi = pi / pi.sum()
    print("stationary distribution   =", {n: round(float(v), 4) for n, v in zip(names, pi)})   # Sunny 2/3, Rainy 1/3

    # empirical check by simulating 100000 days
    rng = np.random.default_rng(0)
    s, counts = 0, np.zeros(2)
    for _ in range(100000):
        s = rng.choice(2, p=P[s])
        counts[s] += 1
    print("simulated frequencies     =", (counts / counts.sum()).round(3))

    # probability of a specific sequence: Sunny, Sunny, Rainy, Rainy given start Sunny
    seq = [0, 0, 1, 1]
    p = 1.0
    for a, b in zip(seq[:-1], seq[1:]):
        p *= P[a, b]
    print("P(S->S->R->R) =", round(p, 4), "  (= 0.8*0.2*0.6)")


@section("4.6", "Hidden Markov Model: forward algorithm + Viterbi (numpy, weather/umbrella)")
def sec_4_6():
    import numpy as np

    states = ["Rainy", "Sunny"]
    obs_names = ["Walk", "Shop", "Clean"]
    start_p = np.array([0.6, 0.4])                      # initial state distribution
    trans_p = np.array([[0.7, 0.3],                     # Rainy -> Rainy, Sunny
                        [0.4, 0.6]])                    # Sunny -> Rainy, Sunny
    emit_p = np.array([[0.1, 0.4, 0.5],                 # Rainy emits Walk, Shop, Clean
                       [0.6, 0.3, 0.1]])                # Sunny emits Walk, Shop, Clean
    observations = [0, 1, 2]                            # Walk, Shop, Clean

    # ---- Forward algorithm: P(observations) ----
    alpha = start_p * emit_p[:, observations[0]]
    for o in observations[1:]:
        alpha = (alpha @ trans_p) * emit_p[:, o]
    print("P(Walk, Shop, Clean) =", round(alpha.sum(), 6))          # 0.033612

    # ---- Viterbi: most likely hidden state sequence ----
    n, T = len(states), len(observations)
    delta = np.zeros((T, n))
    psi = np.zeros((T, n), dtype=int)
    delta[0] = start_p * emit_p[:, observations[0]]
    for t in range(1, T):
        for j in range(n):
            scores = delta[t - 1] * trans_p[:, j]
            psi[t, j] = np.argmax(scores)
            delta[t, j] = scores.max() * emit_p[j, observations[t]]
    path = [int(np.argmax(delta[-1]))]
    for t in range(T - 1, 0, -1):
        path.append(int(psi[t, path[-1]]))
    path.reverse()
    print("observations      :", [obs_names[o] for o in observations])
    print("most likely states:", [states[s] for s in path])           # Sunny, Rainy, Rainy
    print("probability       :", round(delta[-1].max(), 6))

    # ---- Filtering: P(state_t | obs_1..t) ----
    belief = start_p.copy()
    for t, o in enumerate(observations):
        if t > 0:
            belief = belief @ trans_p                                 # predict
        belief = belief * emit_p[:, o]                                # update with evidence
        belief = belief / belief.sum()                                # normalise
        print(f"t={t + 1} filtered belief  Rainy={belief[0]:.3f}  Sunny={belief[1]:.3f}")


@section("4.7", "Dynamic Bayesian Network (DBN) with pgmpy: umbrella world over time slices")
def sec_4_7():
    from pgmpy.models import DynamicBayesianNetwork as DBN
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.inference import DBNInference

    # Variables: Rain (hidden), Umbrella (observed).  Node = (name, time_slice)
    dbn = DBN()
    dbn.add_edges_from([
        (('Rain', 0), ('Umbrella', 0)),            # intra-slice edge: rain -> umbrella (sensor model)
        (('Rain', 0), ('Rain', 1)),                # inter-slice edge: rain today -> rain tomorrow (transition)
    ])

    # state 0 = False, state 1 = True
    cpd_rain0 = TabularCPD(('Rain', 0), 2, [[0.5], [0.5]])                       # prior P(Rain_0)
    cpd_umb0 = TabularCPD(('Umbrella', 0), 2, [[0.8, 0.1],                      # P(U | R): U=F
                                               [0.2, 0.9]],                     #           U=T
                          evidence=[('Rain', 0)], evidence_card=[2])
    cpd_rain1 = TabularCPD(('Rain', 1), 2, [[0.7, 0.3],                         # P(R_t+1 | R_t)
                                            [0.3, 0.7]],
                           evidence=[('Rain', 0)], evidence_card=[2])
    dbn.add_cpds(cpd_rain0, cpd_umb0, cpd_rain1)
    dbn.initialize_initial_state()                  # IMPORTANT: builds the t=0 / transition model
    print("DBN check_model:", dbn.check_model())

    infer = DBNInference(dbn)
    # filtering / prediction: P(Rain at slice 1 | Umbrella seen at slice 0)
    res = infer.forward_inference([('Rain', 1)], {('Umbrella', 0): 1})
    print("P(Rain_1 | Umbrella_0 = True):", res[('Rain', 1)].values.round(4))     # [0.3, 0.7] x ...
    res = infer.forward_inference([('Rain', 1)], {('Umbrella', 0): 0})
    print("P(Rain_1 | Umbrella_0 = False):", res[('Rain', 1)].values.round(4))
    print("""
DBN vocabulary
  time slice     : one copy of the variables for a time step (t = 0, 1, 2 ...)
  intra-slice    : edges inside a slice (Rain_t -> Umbrella_t)   = sensor / observation model
  inter-slice    : edges from slice t to t+1 (Rain_t -> Rain_t+1) = transition model
  filtering      : P(X_t | e_1..t)            prediction : P(X_t+k | e_1..t)
  smoothing      : P(X_k | e_1..t) for k < t  (uses future evidence too)""")


@section("4.8", "DBN by hand: filtering + prediction with numpy (Russell & Norvig umbrella numbers)")
def sec_4_8():
    import numpy as np

    # hidden state Rain_t ; evidence Umbrella_t
    prior = np.array([0.5, 0.5])                 # P(Rain_0)  -> [False, True]
    T = np.array([[0.7, 0.3],                    # P(R_t+1 | R_t):  row = R_t (F,T), col = R_t+1
                  [0.3, 0.7]])
    # sensor model P(U_t | R_t): columns are R_t = F, T
    sensor = {True: np.array([0.2, 0.9]),        # P(U=True | R)
              False: np.array([0.8, 0.1])}       # P(U=False | R)

    def filter_step(belief, umbrella):
        predicted = belief @ T                   # 1) predict:   sum_r P(R_t+1|r) P(r)
        updated = predicted * sensor[umbrella]   # 2) update with evidence
        return updated / updated.sum()           # 3) normalise

    belief = prior.copy()
    evidence = [True, True, False, True, True]   # umbrella observed on days 1..5
    for day, u in enumerate(evidence, 1):
        belief = filter_step(belief, u)
        print(f"day {day}: umbrella={u!s:<5}  P(Rain_{day} | u_1:{day}) = {belief[1]:.4f}")
    # day 1 -> 0.8182 , day 2 -> 0.8834  (textbook values)

    # prediction (no new evidence): belief drifts toward the stationary distribution (0.5, 0.5)
    print("\nPrediction with no evidence:")
    b = belief.copy()
    for k in range(1, 6):
        b = b @ T
        print(f"  +{k} day(s): P(Rain) = {b[1]:.4f}")


@section("4.9", "DBN via an UNROLLED Bayesian network (3 time slices in a normal pgmpy network)")
def sec_4_9():
    try:
        from pgmpy.models import DiscreteBayesianNetwork
    except ImportError:
        from pgmpy.models import BayesianNetwork as DiscreteBayesianNetwork
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.inference import VariableElimination

    # unrolled: R0 -> R1 -> R2 and Ri -> Ui   (same CPTs copied for every slice)
    model = DiscreteBayesianNetwork([('R0', 'R1'), ('R1', 'R2'),
                                     ('R0', 'U0'), ('R1', 'U1'), ('R2', 'U2')])
    trans = [[0.7, 0.3], [0.3, 0.7]]
    sens = [[0.8, 0.1], [0.2, 0.9]]
    model.add_cpds(
        TabularCPD('R0', 2, [[0.5], [0.5]]),
        TabularCPD('R1', 2, trans, evidence=['R0'], evidence_card=[2]),
        TabularCPD('R2', 2, trans, evidence=['R1'], evidence_card=[2]),
        TabularCPD('U0', 2, sens, evidence=['R0'], evidence_card=[2]),
        TabularCPD('U1', 2, sens, evidence=['R1'], evidence_card=[2]),
        TabularCPD('U2', 2, sens, evidence=['R2'], evidence_card=[2]))
    assert model.check_model()
    infer = VariableElimination(model)

    print("FILTERING  P(R2 | U0=1, U1=1, U2=1):")
    print(infer.query(['R2'], evidence={'U0': 1, 'U1': 1, 'U2': 1}))
    print("SMOOTHING  P(R0 | U0=1, U1=1, U2=1):")
    print(infer.query(['R0'], evidence={'U0': 1, 'U1': 1, 'U2': 1}))
    print("PREDICTION P(R2 | U0=1):")
    print(infer.query(['R2'], evidence={'U0': 1}))
    print("MOST LIKELY explanation (MAP) of R0,R1,R2 given U0=1,U1=1,U2=0:")
    print(infer.map_query(['R0', 'R1', 'R2'], evidence={'U0': 1, 'U1': 1, 'U2': 0}, show_progress=False))


# ==============================================================================================
#  PART 5 : EXPLORATORY DATA ANALYSIS (EDA), PREPROCESSING, VALIDATION, METRICS   (Lab 10)
#  Pipeline you should be able to write from memory:
#     load data -> EDA (shape, info, describe, isnull) -> clean (missing, duplicates, outliers)
#     -> encode categoricals -> scale numeric -> split X / y -> train_test_split
#     -> fit model -> predict -> evaluate (accuracy / confusion matrix / MSE / R2)
#  GOLDEN RULES
#     * Fit the scaler / encoder on TRAIN data only, then transform test (no data leakage).
#     * Scaling is needed for KNN, K-Means, SVM, Logistic/Linear regression (gradient based);
#       NOT needed for decision trees.
#     * Classification metric -> accuracy/precision/recall/F1/ROC-AUC.  Regression -> MSE/RMSE/MAE/R2.
# ==============================================================================================
@section("5.1", "Library basics from the lab: sklearn, seaborn, numpy, pandas, matplotlib mini-examples")
def sec_5_1():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from sklearn.linear_model import LinearRegression

    # --- scikit-learn ---
    X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)          # sklearn wants X as 2-D: (n_samples, n_features)
    y = np.array([2, 4, 6, 8, 10])
    model = LinearRegression()
    model.fit(X, y)
    print("Predictions:", model.predict(X))

    # --- seaborn ---
    data = pd.DataFrame({'x': [1, 2, 3, 4, 5], 'y': [2, 4, 6, 8, 10]})
    sns.scatterplot(x='x', y='y', data=data)
    plt.title("Scatter Plot")
    plt.show()

    # --- numpy ---
    arr = np.array([1, 2, 3, 4, 5])
    print("mean:", np.mean(arr), " std:", np.std(arr), " sum:", arr.sum(), " shape:", arr.shape)
    print("reshape:", arr.reshape(-1, 1).shape, " zeros:", np.zeros((2, 2)).tolist(),
          " arange:", np.arange(0, 10, 2), " random:", np.random.rand(2))

    # --- pandas ---
    df = pd.DataFrame({'name': ['A', 'B', 'C'], 'score': [90, 80, 70]})
    df.to_csv("sample.csv", index=False)                  # write
    df = pd.read_csv("sample.csv")                        # read
    print(df.head())

    # --- matplotlib bar chart ---
    categories = ["A", "B", "C", "D"]
    values = [10, 20, 15, 30]
    plt.bar(categories, values, color='green')
    plt.xlabel("Categories")
    plt.ylabel("Values")
    plt.title("Bar Chart Example")
    plt.show()


@section("5.2", "EDA command tour on the Titanic dataset (shape, info, describe, value_counts, groupby ...)")
def sec_5_2():
    import pandas as pd
    import seaborn as sns

    df = sns.load_dataset('titanic')                      # built-in dataset (needs internet once)

    print("shape (rows, cols) :", df.shape)                # df.shape -> number of rows and columns
    print("columns            :", list(df.columns))
    print("size / ndim        :", df.size, df.ndim)
    print("\n--- head / tail ---")
    print(df.head(3))                                      # first rows  (default 5)
    print(df.tail(2))                                      # last rows
    print("\n--- info() : dtypes + non-null counts + memory ---")
    df.info()
    print("\n--- describe() : count, mean, std, min, quartiles, max (numeric) ---")
    print(df.describe())
    print("\n--- describe(include='all') : also categorical columns ---")
    print(df.describe(include='all').T.head(6))
    print("\n--- dtypes ---")
    print(df.dtypes.head(8))
    print("\n--- missing values per column ---")
    print(df.isnull().sum())                               # df.isna().sum() is identical
    print("missing %:\n", (df.isnull().mean() * 100).round(1).head(6))
    print("\nduplicate rows:", df.duplicated().sum())
    print("\n--- unique values ---")
    print("nunique per column:\n", df.nunique().head(8))
    print("unique values of embarked:", df['embarked'].unique())
    print("\n--- value_counts ---")
    print(df['sex'].value_counts())
    print(df['survived'].value_counts(normalize=True).round(3))        # proportions
    print("\n--- correlation (numeric only) ---")
    print(df.corr(numeric_only=True).round(2)['survived'].sort_values(ascending=False))
    print("\n--- groupby / pivot / crosstab ---")
    print(df.groupby('sex')['survived'].mean().round(3))                # survival rate by sex
    print(df.groupby(['pclass', 'sex'])['survived'].agg(['mean', 'count']).round(3))
    print(df.pivot_table(values='survived', index='pclass', columns='sex', aggfunc='mean').round(3))
    print(pd.crosstab(df['pclass'], df['survived']))
    print("\n--- selecting / filtering ---")
    print(df[['sex', 'age', 'fare']].head(3))                           # select columns
    print(df[df['age'] > 60][['sex', 'age', 'survived']].head(3))       # filter rows
    print(df[(df['sex'] == 'female') & (df['pclass'] == 1)].shape)      # & (and)  | (or)  ~ (not)
    print(df.query("fare > 100 and survived == 1").shape)
    print(df.loc[0:2, ['sex', 'age']])                                  # by LABEL
    print(df.iloc[0:3, 0:3])                                            # by POSITION
    print("\n--- statistics of ONE column ---")
    print("mean", df['age'].mean(), "median", df['age'].median(), "mode", df['embarked'].mode()[0],
          "std", round(df['age'].std(), 2), "min", df['age'].min(), "max", df['age'].max(),
          "q1/q3", df['age'].quantile(0.25), df['age'].quantile(0.75), "skew", round(df['age'].skew(), 2))
    print("\n--- sorting / new column / rename / drop ---")
    print(df.sort_values('fare', ascending=False)[['fare', 'sex']].head(3))
    df['family_size'] = df['sibsp'] + df['parch'] + 1                   # feature engineering
    df = df.rename(columns={'sex': 'gender'})
    df = df.drop(columns=['alive', 'who'])                              # drop(columns=[...])
    print(df.columns.tolist())
    print("apply:", df['fare'].apply(lambda v: 'cheap' if v < 20 else 'expensive').value_counts().to_dict())


@section("5.3", "Handling MISSING values (drop, fill mean/median/mode, Unknown, SimpleImputer, groupby fill)")
def sec_5_3():
    import pandas as pd
    import seaborn as sns
    from sklearn.impute import SimpleImputer

    df = sns.load_dataset('titanic')
    print("missing before:\n", df.isnull().sum()[lambda s: s > 0])

    # 1) Drop rows with ANY missing value (loses a lot of data here!)
    df_cleaned = df.dropna()
    print("\nDataset after dropping missing values:", df_cleaned.shape, "  (was", df.shape, ")")

    # 2) Drop a column that is mostly missing
    print("deck missing %:", round(df['deck'].isnull().mean() * 100, 1))

    # 3) Lab approach: fill numeric with MEAN, categorical with MODE, deck with 'Unknown'
    df = sns.load_dataset('titanic')
    df['age'] = df['age'].fillna(df['age'].mean())                      # fill age with mean
    df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])    # fill embarked with mode
    df['embark_town'] = df['embark_town'].fillna(df['embark_town'].mode()[0])
    df['deck'] = df['deck'].astype(object).fillna('Unknown')            # (lab: astype(str).fillna('Unknown'))
    df = df.dropna()                                                    # drop remaining NaN if any
    print("\nconfirm no missing values:", df.isnull().sum().sum())

    # 4) Other ways
    d = sns.load_dataset('titanic')
    d['age_median'] = d['age'].fillna(d['age'].median())                # median (better with outliers)
    d['age_ffill'] = d['age'].ffill()                                   # forward fill
    d['age_by_class'] = d['age'].fillna(d.groupby('pclass')['age'].transform('median'))   # group-wise
    d['age_missing'] = d['age'].isnull().astype(int)                    # indicator column
    print("\nafter other methods, remaining NaN in age_by_class:", d['age_by_class'].isnull().sum())

    # 5) sklearn SimpleImputer  (strategy: 'mean', 'median', 'most_frequent', 'constant')
    imp = SimpleImputer(strategy='median')
    d[['age', 'fare']] = imp.fit_transform(d[['age', 'fare']])
    imp2 = SimpleImputer(strategy='most_frequent')
    d[['embarked']] = imp2.fit_transform(d[['embarked']])
    print("SimpleImputer done -> missing in age/fare/embarked:", d[['age', 'fare', 'embarked']].isnull().sum().tolist())


@section("5.4", "ENCODING categorical data: LabelEncoder, get_dummies (one-hot), OneHotEncoder, OrdinalEncoder, map")
def sec_5_4():
    import pandas as pd
    import seaborn as sns
    from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder

    df = sns.load_dataset('titanic')
    df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])

    # 3.3.1 Label encoding (binary categories): male -> 1, female -> 0 (alphabetical order)
    le = LabelEncoder()
    df['sex_le'] = le.fit_transform(df['sex'])
    print("LabelEncoder classes:", list(le.classes_), "->", df[['sex', 'sex_le']].head(3).values.tolist())

    # manual mapping (you control the numbers)
    df['sex_map'] = df['sex'].map({'male': 0, 'female': 1})

    # 3.3.2 One-Hot encoding (multi-class): one 0/1 column per category
    dummies = pd.get_dummies(df, columns=['embarked'], drop_first=True)   # drop_first avoids the dummy trap
    print("\nget_dummies columns:", [c for c in dummies.columns if c.startswith('embarked')])
    print(dummies[[c for c in dummies.columns if c.startswith('embarked')]].head(3))
    # dtype=int gives 0/1 instead of True/False
    print(pd.get_dummies(df['embarked'], prefix='emb', dtype=int).head(3))

    # sklearn OneHotEncoder
    ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')      # (older sklearn: sparse=False)
    arr = ohe.fit_transform(df[['embarked']])
    print("\nOneHotEncoder categories:", ohe.categories_[0], " output shape:", arr.shape)
    print("feature names:", ohe.get_feature_names_out())

    # OrdinalEncoder: when order matters (e.g. class 'First' < 'Second' < 'Third')
    oe = OrdinalEncoder(categories=[['Third', 'Second', 'First']])
    df['class_ord'] = oe.fit_transform(df[['class']].astype(str))
    print("\nOrdinalEncoder:", df[['class', 'class_ord']].drop_duplicates().values.tolist())

    # Encode every text column at once
    X = pd.get_dummies(df[['sex', 'embarked', 'pclass', 'fare']], drop_first=True, dtype=int)
    print("\nall-at-once get_dummies ->", list(X.columns))
    print("""
WHICH ENCODER?
  binary (2 categories)           -> LabelEncoder / map({..})
  nominal, many categories (no order) -> One-Hot (pd.get_dummies / OneHotEncoder)
  ordered categories (low<mid<high)   -> OrdinalEncoder / map
  Never LabelEncode a nominal feature for linear models / KNN (it invents an order).""")


@section("5.5", "SCALING: StandardScaler, MinMaxScaler, RobustScaler (+ manual formula, train/test, selected columns)")
def sec_5_5():
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

    df = sns.load_dataset('titanic')[['age', 'fare', 'pclass', 'survived']].dropna()
    X = df[['age', 'fare']]
    y = df['survived']

    # StandardScaler : z = (x - mean) / std    -> mean 0, std 1
    sc = StandardScaler()
    X_std = sc.fit_transform(X)
    print("StandardScaler mean ~", X_std.mean(axis=0).round(3), " std ~", X_std.std(axis=0).round(3))
    print("learned mean_:", sc.mean_.round(2), " scale_ (std):", sc.scale_.round(2))
    manual = (X['age'] - X['age'].mean()) / X['age'].std(ddof=0)
    print("manual z-score equals sklearn:", np.allclose(manual, X_std[:, 0]))

    # MinMaxScaler : (x - min) / (max - min)    -> range 0..1
    X_mm = MinMaxScaler().fit_transform(X)
    print("MinMax range:", X_mm.min(axis=0), X_mm.max(axis=0))

    # RobustScaler : (x - median) / IQR  -> resistant to outliers
    X_rb = RobustScaler().fit_transform(X)
    print("Robust median ~", np.median(X_rb, axis=0).round(3))

    # CORRECT workflow: split first, fit on TRAIN, transform both
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)          # learn mean/std from TRAIN only
    X_test_s = scaler.transform(X_test)                # reuse them on TEST   (NOT fit_transform!)
    print("train mean ~", X_train_s.mean(axis=0).round(3), " test mean (not exactly 0) =", X_test_s.mean(axis=0).round(3))

    # Scale only SOME columns of a DataFrame (exam: 'scale all features except age')
    d = df.copy()
    cols_to_scale = ['fare']                           # leave 'age' untouched
    d[cols_to_scale] = StandardScaler().fit_transform(d[cols_to_scale])
    print("\nscaled only fare ->", d[['age', 'fare']].describe().loc[['mean', 'std']].round(2).to_dict())

    # Undo scaling
    print("inverse_transform:", scaler.inverse_transform(X_test_s[:2]).round(1).tolist(), "vs", X_test.iloc[:2].values.tolist())


@section("5.6", "OUTLIERS (IQR + Z-score) and DUPLICATES")
def sec_5_6():
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns

    df = sns.load_dataset('titanic')
    print("rows:", len(df), " duplicate rows:", df.duplicated().sum())
    df = df.drop_duplicates()                                    # remove duplicates
    print("rows after drop_duplicates:", len(df))

    # IQR rule: outlier if x < Q1 - 1.5*IQR  or  x > Q3 + 1.5*IQR
    q1, q3 = df['fare'].quantile(0.25), df['fare'].quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = df[(df['fare'] < low) | (df['fare'] > high)]
    print(f"IQR: Q1={q1:.2f} Q3={q3:.2f} IQR={iqr:.2f} bounds=({low:.2f}, {high:.2f}) -> {len(outliers)} outliers")

    # remove them
    df_no = df[(df['fare'] >= low) & (df['fare'] <= high)]
    print("rows after removing outliers:", len(df_no))

    # or CAP them (winsorise)
    capped = df['fare'].clip(lower=low, upper=high)
    print("max fare before / after capping:", df['fare'].max(), "/", round(capped.max(), 2))

    # Z-score rule: |z| > 3
    z = (df['fare'] - df['fare'].mean()) / df['fare'].std()
    print("Z-score outliers (|z|>3):", int((np.abs(z) > 3).sum()))

    # Visual check: box plot
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    sns.boxplot(x=df['fare'], ax=ax[0]); ax[0].set_title("fare with outliers")
    sns.boxplot(x=df_no['fare'], ax=ax[1]); ax[1].set_title("fare after IQR removal")
    plt.tight_layout()
    plt.show()


@section("5.7", "DATA VISUALISATION tour: hist, box, count, bar, scatter, line, pie, heatmap, pairplot, subplots")
def sec_5_7():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns

    df = sns.load_dataset('titanic')

    # 1) Histogram of numeric features (lab line)
    df[['age', 'fare']].hist(bins=20, figsize=(8, 4))
    plt.show()
    # seaborn histogram with density curve
    sns.histplot(df['age'].dropna(), bins=20, kde=True)
    plt.title("Age distribution")
    plt.show()

    # 2) Count plot (categorical frequency)  -> 'Survival count plot'
    sns.countplot(x='survived', data=df)
    plt.title("Survival Count")
    plt.xlabel("Survived (0 = No, 1 = Yes)")
    plt.show()
    sns.countplot(x='pclass', hue='survived', data=df)           # split by another variable
    plt.title("Survival by class")
    plt.show()

    # 3) Box plot / violin plot
    sns.boxplot(x='pclass', y='age', data=df)
    plt.show()
    sns.violinplot(x='sex', y='age', data=df)
    plt.show()

    # 4) Bar plot (mean of y per category)
    sns.barplot(x='sex', y='survived', data=df)
    plt.title("Survival rate by sex")
    plt.show()

    # 5) Scatter plot
    sns.scatterplot(x='age', y='fare', hue='survived', data=df)
    plt.title("Age vs Fare")
    plt.show()
    plt.scatter(df['age'], df['fare'], c='blue', alpha=0.5)       # pure matplotlib version
    plt.xlabel("age"); plt.ylabel("fare")
    plt.show()

    # 6) Line plot
    plt.plot([1, 2, 3, 4], [10, 20, 15, 30], marker='o', linestyle='--', color='red', label='series')
    plt.legend(); plt.grid(True)
    plt.show()

    # 7) Pie chart
    df['sex'].value_counts().plot.pie(autopct='%1.1f%%')
    plt.ylabel("")
    plt.show()

    # 8) CORRELATION HEATMAP (numeric columns only)
    corr = df.corr(numeric_only=True)
    plt.figure(figsize=(7, 5))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title("Correlation Heatmap")
    plt.show()

    # 9) Pair plot (all numeric pairs)
    sns.pairplot(df[['survived', 'age', 'fare', 'pclass']].dropna(), hue='survived')
    plt.show()

    # 10) Several plots in one figure
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    sns.histplot(df['age'].dropna(), ax=axes[0])
    sns.countplot(x='sex', data=df, ax=axes[1])
    sns.boxplot(x='pclass', y='fare', data=df, ax=axes[2])
    plt.tight_layout()
    plt.savefig("titanic_eda.png", dpi=100)                        # save to file
    plt.show()
    print("saved titanic_eda.png")


@section("5.8", "TRAIN-TEST SPLIT variants (80/20, 70/30, 60/20/20, stratify) + Naive Bayes example from the lab")
def sec_5_8():
    import numpy as np
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import GaussianNB

    # Generate dummy dataset (lab)
    X = np.random.rand(100, 5)                       # 100 samples, 5 features
    y = np.random.randint(0, 2, 100)                 # binary target (0 or 1)

    # Splitting the data into 80% training and 20% testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print("80/20 ->", X_train.shape, X_test.shape)

    # 70/30 split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    print("70/30 ->", X_train.shape, X_test.shape)

    # 60/20/20  (train / validation / test) = split twice
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)          # 80 / 20
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)  # 0.25*0.8 = 0.2
    print("60/20/20 ->", len(X_train), len(X_val), len(X_test))

    # stratify keeps the class ratio equal in train and test (important for imbalanced classes)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print("class ratio train/test:", y_train.mean().round(3), y_test.mean().round(3))

    # Create a Naive Bayes model, train, predict, evaluate (lab)
    model = GaussianNB()
    model.fit(X_train, y_train)                      # Train the model on training data
    y_pred = model.predict(X_test)                   # Predict on test data
    accuracy = accuracy_score(y_test, y_pred)        # Evaluate
    print(f"Model Accuracy: {accuracy:.2f}")

    print("""
train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True, stratify=None)
   test_size    : fraction (0.2) or an int count      train_size : the complement
   random_state : any int -> same split every run     stratify=y : keep class proportions
   returns      : X_train, X_test, y_train, y_test   (in THIS order)
   Underfitting = bad on train AND test.   Overfitting = great on train, bad on test.""")


@section("5.9", "K-Fold and Leave-One-Out cross validation (lab code) + cross_val_score + StratifiedKFold")
def sec_5_9():
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import (KFold, LeaveOneOut, StratifiedKFold, cross_val_score)

    # Load dataset
    df = sns.load_dataset("titanic")

    # Select features and target, handling missing values
    X = df[['age', 'fare']].fillna(df[['age', 'fare']].mean())
    y = df['survived']
    X = pd.DataFrame(X)                              # DataFrame -> use .iloc[]
    y = pd.Series(y)

    # ---- 4.1 K-Fold (5 splits) ----
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    model = LogisticRegression()
    accuracy_scores = []
    for train_index, test_index in kf.split(X):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        model.fit(X_train, y_train)                  # train model
        y_pred = model.predict(X_test)               # predict and evaluate
        accuracy_scores.append(accuracy_score(y_test, y_pred))
    print("fold accuracies:", np.round(accuracy_scores, 3))
    print("K-Fold CV Average Accuracy:", np.mean(accuracy_scores))

    # ---- 4.2 Leave-One-Out CV (K = number of samples) ----
    Xs, ys = X.iloc[:200], y.iloc[:200]              # first 200 rows only -> quick
    loo = LeaveOneOut()
    loo_scores = []
    for train_index, test_index in loo.split(Xs):
        model.fit(Xs.iloc[train_index], ys.iloc[train_index])
        loo_scores.append(accuracy_score(ys.iloc[test_index], model.predict(Xs.iloc[test_index])))
    print("LOOCV Average Accuracy (200 rows):", np.mean(loo_scores))

    # ---- shortcut: cross_val_score does the whole loop in ONE line ----
    scores = cross_val_score(LogisticRegression(), X, y, cv=5, scoring='accuracy')
    print("\ncross_val_score(cv=5):", scores.round(3), " mean =", scores.mean().round(4))

    # ---- StratifiedKFold keeps class ratios in every fold ----
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(LogisticRegression(), X, y, cv=skf)
    print("StratifiedKFold mean accuracy:", scores.mean().round(4))


@section("5.10", "CLASSIFICATION METRICS: confusion matrix, accuracy, precision, recall, F1 (+ manual formulas)")
def sec_5_10():
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                                 confusion_matrix, ConfusionMatrixDisplay, f1_score,
                                 precision_score, recall_score)
    from sklearn.model_selection import train_test_split

    df = sns.load_dataset('titanic')[['pclass', 'sex', 'age', 'fare', 'survived']].dropna()
    df['sex'] = df['sex'].map({'male': 0, 'female': 1})
    X, y = df.drop(columns='survived'), df['survived']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_pred = LogisticRegression(max_iter=1000).fit(X_train, y_train).predict(X_test)

    cm = confusion_matrix(y_test, y_pred)                 # rows = ACTUAL, columns = PREDICTED
    print("confusion matrix [[TN FP],[FN TP]]:\n", cm)
    tn, fp, fn, tp = cm.ravel()
    print(f"TN={tn} FP={fp} FN={fn} TP={tp}")

    print("\n--- sklearn ---")
    print("accuracy         :", round(accuracy_score(y_test, y_pred), 4))
    print("precision        :", round(precision_score(y_test, y_pred), 4))
    print("recall           :", round(recall_score(y_test, y_pred), 4))
    print("f1               :", round(f1_score(y_test, y_pred), 4))
    print("balanced accuracy:", round(balanced_accuracy_score(y_test, y_pred), 4))

    print("\n--- manual formulas ---")
    print("accuracy  = (TP+TN)/(TP+TN+FP+FN) =", round((tp + tn) / (tp + tn + fp + fn), 4))
    print("precision = TP/(TP+FP)            =", round(tp / (tp + fp), 4), "  (of predicted positives, how many are right)")
    print("recall    = TP/(TP+FN)            =", round(tp / (tp + fn), 4), "  (of actual positives, how many found)")
    pr, rc = tp / (tp + fp), tp / (tp + fn)
    print("F1        = 2PR/(P+R)             =", round(2 * pr * rc / (pr + rc), 4))
    print("specificity TN/(TN+FP)            =", round(tn / (tn + fp), 4))

    print("\n", classification_report(y_test, y_pred, target_names=['Died', 'Survived']))

    # plots
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Pred 0', 'Pred 1'], yticklabels=['Actual 0', 'Actual 1'])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.show()
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)      # one-line alternative
    plt.show()


@section("5.11", "ROC CURVE and AUC (lab code: predict_proba -> roc_curve -> roc_auc_score -> plot)")
def sec_5_11():
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, roc_curve
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeClassifier

    df = sns.load_dataset('titanic')[['pclass', 'sex', 'age', 'fare', 'survived']].dropna()
    df['sex'] = df['sex'].map({'male': 0, 'female': 1})
    x, y = df.drop(columns='survived'), df['survived']
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    DT = DecisionTreeClassifier(max_depth=4, random_state=42).fit(x_train, y_train)

    # To compute ROC we need probability estimates, not just the predicted class.
    probabilities = DT.predict_proba(x_test)[:, 1]            # probability of class '1'

    fpr, tpr, thresholds = roc_curve(y_test, probabilities)   # Calculate ROC curve
    roc_auc = roc_auc_score(y_test, probabilities)            # Calculate ROC_AUC score
    print("AUC:", round(roc_auc, 4))

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')
    plt.fill_between(fpr, tpr, color='skyblue', alpha=0.4)    # shaded area under the curve
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')    # random classifier
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve with AUC Area')
    plt.legend(loc='lower right')
    plt.show()

    # compare two models on the same plot
    lr = LogisticRegression(max_iter=1000).fit(x_train, y_train)
    for name, mdl in [("Decision Tree", DT), ("Logistic Regression", lr)]:
        p = mdl.predict_proba(x_test)[:, 1]
        f, t, _ = roc_curve(y_test, p)
        plt.plot(f, t, label=f"{name} (AUC={roc_auc_score(y_test, p):.2f})")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.legend(); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC comparison")
    plt.show()
    print("TPR = TP/(TP+FN) (recall)   FPR = FP/(FP+TN).  AUC 1.0 perfect, 0.5 random guessing.")


@section("5.12", "REGRESSION METRICS: MAE, MSE, RMSE, R2, explained variance, max error (+ manual formulas)")
def sec_5_12():
    import numpy as np
    from sklearn.metrics import (d2_absolute_error_score, explained_variance_score, max_error,
                                 mean_absolute_error, mean_squared_error, r2_score)

    y_true = np.array([3.0, 5.0, 2.5, 7.0, 4.5])
    y_pred = np.array([2.8, 5.4, 2.9, 6.5, 4.0])

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)                                  # (squared=False was removed in new sklearn)
    r2 = r2_score(y_true, y_pred)
    print("MAE  :", round(mae, 4), "  = mean(|y - y_hat|)")
    print("MSE  :", round(mse, 4), "  = mean((y - y_hat)^2)")
    print("RMSE :", round(rmse, 4), "  = sqrt(MSE)")
    print("R2   :", round(r2, 4), "  = 1 - SS_res / SS_tot")
    print("Explained variance:", round(explained_variance_score(y_true, y_pred), 4))
    print("Max error         :", round(max_error(y_true, y_pred), 4))
    print("D2 absolute error :", round(d2_absolute_error_score(y_true, y_pred), 4))

    # manual
    residuals = y_true - y_pred                          # error (residual) = actual - predicted
    print("\nmanual MAE :", np.abs(residuals).mean().round(4))
    print("manual MSE :", (residuals ** 2).mean().round(4))
    ss_res = (residuals ** 2).sum()
    ss_tot = ((y_true - y_true.mean()) ** 2).sum()
    print("manual R2  :", round(1 - ss_res / ss_tot, 4))
    print("R2 as % (lab 'testing accuracy' style):", round(r2 * 100, 2), "%")
    print("""
Remember: R2 = 1 perfect, 0 = as good as predicting the mean, negative = worse than the mean.
Lower MSE / RMSE / MAE = better.  RMSE is in the SAME units as y, MSE is in squared units.""")


# ==============================================================================================
#  PART 6 : SUPERVISED LEARNING  (Lab 10, Lab 11, ML Tasks PDF)
#  Linear Regression | Logistic Regression | KNN | Decision Tree  (+ SVM from Lab 11)
#  Theory in one glance
#    Supervised = labelled data (features X, target y).  Classification: y categorical.
#    Regression: y continuous.
#    Linear regression  : y = b0 + b1*x   (least squares, minimise MSE).   Metrics: MSE, RMSE, R2
#    Logistic regression: p = sigmoid(b0 + b.x) = 1/(1+e^-z), class = 1 if p >= 0.5. CLASSIFIER.
#    KNN                : predict by majority (or mean) of the k nearest points. Needs SCALING.
#    Decision tree      : if/else splits chosen by Gini or Entropy (information gain).
#  Standard recipe (memorise the 6 lines):
#       X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#       model = Algorithm(...)         model.fit(X_train, y_train)
#       y_pred = model.predict(X_test)  -> evaluate with a metric
# ==============================================================================================
@section("6.1", "LINEAR REGRESSION: simple (one feature) - sklearn + manual formula + plot + predict new value")
def sec_6_1():
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split

    rng = np.random.default_rng(0)
    x = rng.uniform(1, 10, 60)                          # hours studied
    y = 3.5 * x + 10 + rng.normal(0, 2, 60)             # marks = 3.5*hours + 10 + noise
    X = x.reshape(-1, 1)                                # sklearn needs 2-D X

    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    LR = LinearRegression()
    ModelLR = LR.fit(x_train, y_train)
    PredictionLR = ModelLR.predict(x_test)
    print("slope (b1)    :", LR.coef_[0].round(3))
    print("intercept (b0):", round(LR.intercept_, 3))
    print("MSE :", round(mean_squared_error(y_test, PredictionLR), 3))
    print("RMSE:", round(float(np.sqrt(mean_squared_error(y_test, PredictionLR))), 3))
    teachLR = r2_score(y_test, PredictionLR)
    print("===LR Testing Accuracy===  R2 * 100 =", round(teachLR * 100, 2), "%")
    print("predict marks for 8 hours:", LR.predict([[8]]).round(2))

    # manual least squares:  b1 = sum((x-xm)(y-ym)) / sum((x-xm)^2) ,  b0 = ym - b1*xm
    xm, ym = x_train.mean(), y_train.mean()
    b1 = ((x_train.ravel() - xm) * (y_train - ym)).sum() / ((x_train.ravel() - xm) ** 2).sum()
    b0 = ym - b1 * xm
    print("manual b1, b0:", round(b1, 3), round(b0, 3), "(same as sklearn)")

    plt.scatter(x_test, y_test, label="actual")
    plt.plot(x_test, PredictionLR, "r-", label="regression line")
    plt.xlabel("Hours"); plt.ylabel("Marks"); plt.legend(); plt.title("Simple Linear Regression")
    plt.show()


@section("6.2", "LINEAR REGRESSION: multiple features, coefficients table + gradient descent from scratch")
def sec_6_2():
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(1)
    n = 200
    df = pd.DataFrame({"sqft": rng.uniform(500, 3500, n), "bedrooms": rng.integers(1, 6, n),
                       "age": rng.integers(0, 50, n)})
    df["price"] = 120 * df["sqft"] + 8000 * df["bedrooms"] - 900 * df["age"] + rng.normal(0, 15000, n)

    X, y = df[["sqft", "bedrooms", "age"]], df["price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    m = LinearRegression().fit(X_train, y_train)
    print(pd.DataFrame({"feature": X.columns, "coefficient": m.coef_.round(2)}))
    print("intercept:", round(m.intercept_, 1), "  R2 test:", round(r2_score(y_test, m.predict(X_test)), 4))
    print("predicted price of 2000 sqft, 3 bed, 10 yrs:", m.predict(pd.DataFrame([[2000, 3, 10]], columns=X.columns)).round(0))

    # ---- gradient descent from scratch (scaled features) ----
    sc = StandardScaler()
    Xs = sc.fit_transform(X_train)
    ys = y_train.values
    w = np.zeros(Xs.shape[1]); b = 0.0; lr = 0.1
    for epoch in range(500):
        pred = Xs @ w + b
        err = pred - ys
        w -= lr * (2 / len(ys)) * (Xs.T @ err)          # d(MSE)/dw
        b -= lr * (2 / len(ys)) * err.sum()             # d(MSE)/db
    pred_test = sc.transform(X_test) @ w + b
    print("gradient descent R2 test:", round(r2_score(y_test, pred_test), 4), "(close to sklearn)")


@section("6.3", "ML TASK Q1: California Housing REGRESSION (EDA + StandardScaler + LinearReg + DecisionTreeRegressor)")
def sec_6_3():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeRegressor

    # Part 1: Data preprocessing & EDA -------------------------------------------------------
    df = load_california()          # EXAM: from sklearn.datasets import fetch_california_housing
                                    #       df = fetch_california_housing(as_frame=True).frame
    print(df.shape); df.info()
    print(df.describe().round(2))
    print("missing:", df.isnull().sum().sum())                      # handle if any: df = df.dropna()

    plt.scatter(df['MedInc'], df['MedHouseVal'], alpha=0.3)          # scatter: MedInc vs House value
    plt.xlabel("MedInc"); plt.ylabel("MedHouseVal"); plt.title("Income vs House Value")
    plt.show()
    plt.figure(figsize=(8, 6))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")   # correlation heatmap
    plt.title("Correlation Heatmap")
    plt.show()
    print("Insight: MedInc has the strongest positive correlation with MedHouseVal.")

    X = df.drop(columns='MedHouseVal').copy()                         # features
    y = df['MedHouseVal']                                             # target
    num_cols = X.select_dtypes(include='number').columns              # numerical features

    # Part 2: split, scale, train --------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])       # fit on train
    X_test[num_cols] = scaler.transform(X_test[num_cols])             # transform test

    lr = LinearRegression().fit(X_train, y_train)
    dt = DecisionTreeRegressor(max_depth=8, random_state=42).fit(X_train, y_train)

    # Part 3: evaluation -----------------------------------------------------------------------
    results = {}
    for name, model in [("Linear Regression", lr), ("Decision Tree Regressor", dt)]:
        pred = model.predict(X_test)
        results[name] = (mean_squared_error(y_test, pred), r2_score(y_test, pred), pred)
        print(f"{name:<25} MSE = {results[name][0]:.4f}   R2 = {results[name][1]:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (name, (mse, r2, pred)) in zip(axes, results.items()):
        ax.scatter(y_test, pred, alpha=0.3)
        ax.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')       # perfect-prediction line
        ax.set_title(f"{name} (R2={r2:.2f})"); ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
    plt.tight_layout(); plt.show()
    best = max(results, key=lambda k: results[k][1])
    print("Better model (higher R2, lower MSE):", best)


@section("6.4", "ML TASK 1 (Lab 11): House price prediction (clean, encode neighborhood, feature impact, predict new)")
def sec_6_4():
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split

    # synthetic data standing in for the CSV (exam: df = pd.read_csv('house_prices.csv'))
    rng = np.random.default_rng(3)
    n = 300
    df = pd.DataFrame({
        "sqft": rng.integers(600, 3500, n).astype(float),
        "bedrooms": rng.integers(1, 6, n).astype(float),
        "bathrooms": rng.integers(1, 4, n).astype(float),
        "age": rng.integers(0, 60, n).astype(float),
        "neighborhood": rng.choice(["Downtown", "Suburb", "Rural"], n)})
    base = {"Downtown": 60000, "Suburb": 30000, "Rural": 0}
    df["price"] = (110 * df["sqft"] + 7000 * df["bedrooms"] + 9000 * df["bathrooms"] - 600 * df["age"]
                   + df["neighborhood"].map(base) + rng.normal(0, 12000, n))
    df.loc[rng.choice(n, 15, replace=False), "sqft"] = np.nan          # inject missing values
    df.loc[rng.choice(n, 10, replace=False), "neighborhood"] = np.nan

    # 1) clean missing values
    df["sqft"] = df["sqft"].fillna(df["sqft"].median())
    df["neighborhood"] = df["neighborhood"].fillna(df["neighborhood"].mode()[0])
    # 2) encode categorical (one-hot)
    df = pd.get_dummies(df, columns=["neighborhood"], drop_first=True, dtype=int)
    # 3) feature relevance: correlation with price
    print(df.corr()["price"].drop("price").sort_values(ascending=False).round(3))
    # 4) train + evaluate
    X, y = df.drop(columns="price"), df["price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    pred = model.predict(X_test)
    print("\nMSE:", round(mean_squared_error(y_test, pred), 1), " RMSE:", round(np.sqrt(mean_squared_error(y_test, pred)), 1),
          " R2:", round(r2_score(y_test, pred), 4))
    print(pd.Series(model.coef_, index=X.columns).round(1).sort_values(ascending=False))
    # 5) predict a NEW house (columns must match training columns & order!)
    new = pd.DataFrame([{"sqft": 1800, "bedrooms": 3, "bathrooms": 2, "age": 10,
                         "neighborhood_Rural": 0, "neighborhood_Suburb": 1}])[X.columns]
    print("predicted price of the new house:", round(float(model.predict(new)[0]), 0))


@section("6.5", "LOGISTIC REGRESSION basics: sigmoid, predict_proba, threshold, coefficients, odds, multi-class")
def sec_6_5():
    import numpy as np
    from sklearn.datasets import load_breast_cancer, load_iris
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    # sigmoid by hand
    sigmoid = lambda z: 1 / (1 + np.exp(-z))
    print("sigmoid(0)=", sigmoid(0), " sigmoid(2)=", round(sigmoid(2), 4), " sigmoid(-2)=", round(sigmoid(-2), 4))

    # ---- binary classification ----
    data = load_breast_cancer()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    sc = StandardScaler()
    X_train, X_test = sc.fit_transform(X_train), sc.transform(X_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    print("\naccuracy:", round(accuracy_score(y_test, clf.predict(X_test)), 4))
    proba = clf.predict_proba(X_test[:3])
    print("predict_proba (col0=P(class 0), col1=P(class 1)):\n", proba.round(3))
    print("predict (threshold 0.5):", clf.predict(X_test[:3]))
    print("custom threshold 0.8   :", (clf.predict_proba(X_test[:3])[:, 1] >= 0.8).astype(int))
    print("coef_ shape:", clf.coef_.shape, " intercept_:", clf.intercept_.round(3))
    print("odds ratio of first feature = exp(coef):", np.exp(clf.coef_[0][0]).round(3))
    z = X_test[0] @ clf.coef_[0] + clf.intercept_[0]
    print("manual p = sigmoid(w.x + b) =", round(sigmoid(z), 4), " == predict_proba:", clf.predict_proba(X_test[:1])[0, 1].round(4))

    # ---- multi-class (3 iris species) ----
    Xi, yi = load_iris(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(Xi, yi, test_size=0.2, random_state=42)
    multi = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    print("\nmulti-class iris accuracy:", round(multi.score(Xte, yte), 4), " classes:", multi.classes_)

    print("""
LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', max_iter=100, class_weight=None)
   C = inverse regularisation strength (smaller = stronger regularisation)
   max_iter -> raise it (e.g. 1000) if you see a ConvergenceWarning""")


@section("6.6", "ML TASK Q2: Titanic CLASSIFICATION (EDA, encode, scale, LogisticRegression + DecisionTree, CM, bar chart)")
def sec_6_6():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    # Part 1: import + EDA -----------------------------------------------------------------------
    df = sns.load_dataset('titanic')
    print(df.shape); print(df.describe().round(2))
    sns.countplot(x='survived', data=df); plt.title("Survival count"); plt.show()
    plt.figure(figsize=(7, 5))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt='.2f'); plt.title("Correlations"); plt.show()
    print("Insight: females and 1st class survived more; fare correlates positively with survival.")

    # missing values
    df['age'] = df['age'].fillna(df['age'].median())
    df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
    # keep useful columns, encode categoricals
    df = df[['survived', 'pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked']]
    df['sex'] = df['sex'].map({'male': 0, 'female': 1})
    df = pd.get_dummies(df, columns=['embarked'], drop_first=True, dtype=int)

    X = df.drop(columns='survived').copy()
    y = df['survived']

    # Part 2: split, standardise numeric columns, train --------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    num_cols = ['age', 'fare', 'sibsp', 'parch']
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    models = {"Logistic Regression": LogisticRegression(max_iter=1000),
              "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42)}
    accs = {}
    for name, m in models.items():
        m.fit(X_train, y_train)
        pred = m.predict(X_test)
        accs[name] = accuracy_score(y_test, pred)                    # Part 3: accuracy
        print(f"\n{name}: accuracy = {accs[name]:.4f}")
        print("confusion matrix:\n", confusion_matrix(y_test, pred))

    plt.bar(accs.keys(), accs.values(), color=['steelblue', 'orange'])   # accuracy comparison
    plt.ylabel("Accuracy"); plt.ylim(0, 1); plt.title("Model accuracy comparison")
    plt.show()
    print("Better model:", max(accs, key=accs.get))


@section("6.7", "KNN: classification (choose k, scaling effect), manual KNN from scratch, KNN regressor, GridSearch")
def sec_6_7():
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns
    from sklearn.datasets import load_wine
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.preprocessing import StandardScaler

    X, y = load_wine(return_X_y=True)                         # features on VERY different scales
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # 1) basic KNN
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    print("UNscaled accuracy:", round(accuracy_score(y_test, knn.predict(X_test)), 4))

    # 2) KNN needs SCALING (distance based)
    sc = StandardScaler()
    Xtr_s, Xte_s = sc.fit_transform(X_train), sc.transform(X_test)
    knn = KNeighborsClassifier(n_neighbors=5).fit(Xtr_s, y_train)
    print("scaled   accuracy:", round(accuracy_score(y_test, knn.predict(Xte_s)), 4))
    print(classification_report(y_test, knn.predict(Xte_s)))

    # 3) choose the best k by looping (k odd to avoid ties)
    ks = range(1, 26, 2)
    accs = []
    for k in ks:
        m = KNeighborsClassifier(n_neighbors=k).fit(Xtr_s, y_train)
        accs.append(m.score(Xte_s, y_test))
    best_k = list(ks)[int(np.argmax(accs))]
    print("best k:", best_k, " accuracy:", round(max(accs), 4))
    plt.plot(list(ks), accs, marker='o'); plt.xlabel("k"); plt.ylabel("accuracy"); plt.title("Choosing k"); plt.show()

    # 4) options: distance metric, weights
    knn2 = KNeighborsClassifier(n_neighbors=5, weights='distance', metric='manhattan').fit(Xtr_s, y_train)
    print("weighted manhattan accuracy:", round(knn2.score(Xte_s, y_test), 4))
    print("neighbors of first test point (distances, indices):", knn.kneighbors(Xte_s[:1])[0].round(2), knn.kneighbors(Xte_s[:1])[1])

    # 5) GridSearchCV for k
    grid = GridSearchCV(KNeighborsClassifier(), {'n_neighbors': range(1, 21), 'weights': ['uniform', 'distance']}, cv=5)
    grid.fit(Xtr_s, y_train)
    print("GridSearch best:", grid.best_params_, round(grid.best_score_, 4))

    # 6) KNN from scratch (Euclidean distance + majority vote)
    def knn_predict(Xtr, ytr, x, k=5):
        dist = np.sqrt(((Xtr - x) ** 2).sum(axis=1))             # distance to every training point
        nearest = np.argsort(dist)[:k]                           # indices of k smallest
        return np.bincount(ytr[nearest]).argmax()                # majority vote
    manual = np.array([knn_predict(Xtr_s, y_train, x, 5) for x in Xte_s])
    print("manual KNN accuracy:", round(accuracy_score(y_test, manual), 4), "(matches sklearn)")

    # 7) KNN regressor (average of neighbours' target)
    rng = np.random.default_rng(0)
    xr = np.sort(rng.uniform(0, 6, 80)).reshape(-1, 1)
    yr = np.sin(xr).ravel() + rng.normal(0, 0.15, 80)
    reg = KNeighborsRegressor(n_neighbors=5).fit(xr, yr)
    print("KNN regressor predict(3.0):", reg.predict([[3.0]]).round(3), "(sin(3)=0.141)")


@section("6.8", "DECISION TREE classifier: lab code, train/test accuracy, tree plot, rules, importance, depth, Gini/Entropy by hand")
def sec_6_8():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

    df = sns.load_dataset('titanic')[['survived', 'pclass', 'sex', 'age', 'fare']].dropna()
    df['sex'] = df['sex'].map({'male': 0, 'female': 1})
    x, y = df.drop(columns='survived'), df['survived']
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    # ----- lab code -----
    DT = DecisionTreeClassifier()                                    # Initialize
    ModelDT = DT.fit(x_train, y_train)                               # Train
    PredictionDT = DT.predict(x_test)                                # Test
    print("===DT Training Accuracy===")
    tracDT = DT.score(x_train, y_train)                              # score() gives accuracy directly
    TrainingAccDT = tracDT * 100
    print(f"Training Accuracy: {TrainingAccDT:.2f}%")
    print("===DT Testing Accuracy===")
    teacDT = accuracy_score(y_test, PredictionDT)
    testingAccDT = teacDT * 100
    print(f"Testing Accuracy: {testingAccDT:.2f}%   (train 100% vs test lower = OVERFITTING)")

    # ----- control overfitting -----
    for d in (1, 2, 3, 4, 5, 8, None):
        m = DecisionTreeClassifier(max_depth=d, random_state=42).fit(x_train, y_train)
        print(f"max_depth={d!s:<5} train={m.score(x_train, y_train):.3f}  test={m.score(x_test, y_test):.3f}")

    best = DecisionTreeClassifier(max_depth=3, criterion='entropy', min_samples_split=10, random_state=42).fit(x_train, y_train)
    print("\nentropy tree depth 3 test acc:", round(best.score(x_test, y_test), 4))
    print("feature importances:", dict(zip(x.columns, best.feature_importances_.round(3))))
    print("\nRULES (export_text):\n", export_text(best, feature_names=list(x.columns)))
    plt.figure(figsize=(14, 6))
    plot_tree(best, feature_names=list(x.columns), class_names=['Died', 'Survived'], filled=True)
    plt.show()
    print("predict one passenger [pclass=1, sex=1, age=30, fare=80]:",
          best.predict(pd.DataFrame([[1, 1, 30, 80]], columns=x.columns)))

    # ----- Gini / Entropy / Information gain BY HAND -----
    def gini(counts):
        p = np.array(counts) / sum(counts)
        return 1 - (p ** 2).sum()
    def entropy(counts):
        p = np.array(counts) / sum(counts)
        p = p[p > 0]
        return -(p * np.log2(p)).sum()
    parent = [9, 5]                                       # 9 yes, 5 no
    left, right = [6, 1], [3, 4]                          # a split
    n = sum(parent)
    print("\nparent: gini =", round(gini(parent), 4), " entropy =", round(entropy(parent), 4))
    gain = entropy(parent) - (sum(left) / n * entropy(left) + sum(right) / n * entropy(right))
    print("Information Gain of the split = H(parent) - weighted H(children) =", round(gain, 4))
    print("""
DecisionTreeClassifier(criterion='gini'|'entropy', max_depth=None, min_samples_split=2,
                       min_samples_leaf=1, random_state=None)
Terms: root node, decision node, leaf (terminal) node, branch, parent/child, splitting.
Pre-pruning = max_depth / min_samples_*   Post-pruning = ccp_alpha.""")


@section("6.9", "ML TASK 2 (Lab 11): SPAM email classifier (text -> numbers, train, evaluate, 'deploy' with joblib)")
def sec_6_9():
    import joblib
    import numpy as np
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import make_pipeline

    spam = ["win a free prize now", "free money click here", "claim your free reward", "urgent offer win cash",
            "limited offer buy now", "congratulations you won a lottery", "cheap loans click now", "free gift card offer"]
    ham = ["meeting at 10 tomorrow", "please review the report", "lunch with the team today", "project deadline is friday",
           "can we reschedule our call", "notes from the lecture attached", "see you at the lab", "assignment submission reminder"]
    texts = spam * 4 + ham * 4
    labels = [1] * len(spam) * 4 + [0] * len(ham) * 4            # 1 = spam, 0 = not spam

    X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.25, random_state=42, stratify=labels)

    # text -> numeric features (word counts / TF-IDF)
    vec = CountVectorizer()                                      # or TfidfVectorizer()
    Xtr = vec.fit_transform(X_train)                             # learn vocabulary on TRAIN only
    Xte = vec.transform(X_test)
    print("vocabulary size:", len(vec.vocabulary_), " matrix shape:", Xtr.shape)

    for name, model in [("Logistic Regression", LogisticRegression(max_iter=1000)), ("Naive Bayes", MultinomialNB())]:
        model.fit(Xtr, y_train)
        pred = model.predict(Xte)
        print(f"\n{name}: accuracy = {accuracy_score(y_test, pred):.3f}")
        print(confusion_matrix(y_test, pred))
        print(classification_report(y_test, pred, target_names=['not spam', 'spam']))

    # numeric features version (frequency of words, length, hyperlinks) works the same with X = DataFrame

    # 'Deploy': one pipeline object (vectoriser + model), save and reload, classify NEW emails
    pipe = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
    joblib.dump(pipe, "spam_model.pkl")
    loaded = joblib.load("spam_model.pkl")
    new_emails = ["free prize click now", "team meeting moved to monday"]
    for e, p in zip(new_emails, loaded.predict(new_emails)):
        print(f"'{e}' -> {'SPAM' if p else 'not spam'}")


@section("6.10", "ML TASK 3 (Lab 11): high-value vs low-value customers (scaling, SVM hyperplane, tree RULES, evaluation)")
def sec_6_10():
    import numpy as np
    import pandas as pd
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier, export_text

    rng = np.random.default_rng(5)
    n = 300
    df = pd.DataFrame({"spending_6m": rng.gamma(4, 300, n), "age": rng.integers(18, 70, n).astype(float),
                       "visits": rng.integers(1, 40, n).astype(float), "frequency": rng.uniform(0.1, 5, n)})
    df["high_value"] = ((df["spending_6m"] > 1200) & (df["visits"] > 12)).astype(int)
    df.loc[rng.choice(n, 10, replace=False), "age"] = np.nan                    # missing
    df.loc[3, "spending_6m"] = 50000                                            # outlier

    # 1) clean: missing + outliers (IQR cap) + scaling
    df["age"] = df["age"].fillna(df["age"].median())
    q1, q3 = df["spending_6m"].quantile([0.25, 0.75])
    df["spending_6m"] = df["spending_6m"].clip(upper=q3 + 1.5 * (q3 - q1))
    X, y = df.drop(columns="high_value"), df["high_value"]
    # 2) split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    sc = StandardScaler()
    Xtr, Xte = sc.fit_transform(X_train), sc.transform(X_test)

    # 3) separating hyperplane: linear SVM   w.x + b = 0
    svm = SVC(kernel='linear', C=1.0).fit(Xtr, y_train)
    print("hyperplane weights w:", dict(zip(X.columns, svm.coef_[0].round(3))))
    print("hyperplane bias b   :", svm.intercept_.round(3))
    print("number of support vectors:", svm.n_support_)
    print("SVM accuracy:", round(accuracy_score(y_test, svm.predict(Xte)), 4))

    # 4) rules: decision tree
    tree = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train)
    print("\nRules that classify customers:\n", export_text(tree, feature_names=list(X.columns)))
    print("tree accuracy:", round(tree.score(X_test, y_test), 4))
    print(classification_report(y_test, tree.predict(X_test)))


@section("6.11", "SVM (Lab 11 code): iris binary, RBF kernel + linear / poly kernels")
def sec_6_11():
    from sklearn import datasets
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC

    # Load dataset
    iris = datasets.load_iris()
    X = iris.data
    y = iris.target
    y = (y == 0).astype(int)                                  # convert to binary classification problem

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Train SVM model with RBF kernel
    svm = SVC(kernel='rbf', C=1, gamma='scale')
    svm.fit(X_train, y_train)

    # Make predictions + evaluate
    y_pred = svm.predict(X_test)
    print("SVM Accuracy:", accuracy_score(y_test, y_pred))

    # Other kernels:  linear K=x.x'   poly K=(x.x'+c)^d   rbf K=exp(-gamma*||x-x'||^2)
    for k in ['linear', 'poly', 'rbf', 'sigmoid']:
        m = SVC(kernel=k).fit(X_train, y_train)
        print(f"kernel={k:<8} accuracy={m.score(X_test, y_test):.3f}")
    print("C = penalty for mistakes (large C = narrow margin, risk of overfit); gamma = RBF reach.")


@section("6.12", "COMPARE ALL classifiers: LogReg, KNN, Decision Tree, SVM + Pipeline + bar chart")
def sec_6_12():
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score, train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    df = sns.load_dataset('titanic')
    X = df[['pclass', 'sex', 'age', 'fare', 'embarked']]
    y = df['survived']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # ColumnTransformer: different preprocessing for numeric and categorical columns
    num, cat = ['pclass', 'age', 'fare'], ['sex', 'embarked']
    pre = ColumnTransformer([
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), num),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('oh', OneHotEncoder(handle_unknown='ignore'))]), cat)])

    models = {"Logistic Regression": LogisticRegression(max_iter=1000), "KNN (k=7)": KNeighborsClassifier(7),
              "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42), "SVM": SVC()}
    scores = {}
    for name, m in models.items():
        pipe = Pipeline([('prep', pre), ('model', m)]).fit(X_train, y_train)     # preprocessing + model in one object
        scores[name] = pipe.score(X_test, y_test)
        cv = cross_val_score(Pipeline([('prep', pre), ('model', m)]), X, y, cv=5).mean()
        print(f"{name:<20} test acc = {scores[name]:.3f}   5-fold CV = {cv:.3f}")
    plt.bar(scores.keys(), scores.values()); plt.xticks(rotation=20); plt.ylim(0, 1)
    plt.ylabel("accuracy"); plt.title("Model comparison"); plt.tight_layout(); plt.show()


# ==============================================================================================
#  PART 7 : UNSUPERVISED LEARNING - K-MEANS ONLY  (Lab 12)
#  Theory in one glance
#    Unsupervised = NO target column.  K-Means groups similar rows into k clusters.
#    Algorithm: 1) pick k random centroids  2) assign each point to nearest centroid
#               3) move each centroid to the mean of its points  4) repeat 2-3 until stable
#    inertia_ (WCSS) = sum of squared distances of points to their centroid (lower = tighter)
#    Elbow method: plot inertia for k=1..10, pick the k where the curve bends.
#    Silhouette score: -1..1, higher is better (pick k with the max).
#    K-Means is distance based -> SCALE features (StandardScaler) when units differ.
#    Never include ID columns or the target/label in the features.
#  Core code (memorise):
#       km = KMeans(n_clusters=5, random_state=42, n_init=10)
#       labels = km.fit_predict(X)          # cluster id of every row
#       km.cluster_centers_                 # centroids      km.inertia_   # WCSS
# ==============================================================================================
@section("7.1", "K-MEANS Lab: Mall Customers (elbow method, k=5, plot clusters + centroids)")
def sec_7_1():
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    path = ensure_mall_csv()                                 # exam: df = pd.read_csv('Mall_Customers.csv')
    df = pd.read_csv(path)
    print(df.head()); print(df.shape); print(df.isnull().sum())

    X = df[['Annual Income (k$)', 'Spending Score (1-100)']]  # choose 2 features (easy to plot)
    Xs = StandardScaler().fit_transform(X)                    # scale -> cluster on scaled data

    # Elbow method
    wcss = []
    for k in range(1, 11):
        km = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        km.fit(Xs)
        wcss.append(km.inertia_)
    plt.plot(range(1, 11), wcss, marker='o')
    plt.xlabel("Number of clusters k"); plt.ylabel("WCSS (inertia)"); plt.title("Elbow Method")
    plt.show()
    print("WCSS:", [round(w, 1) for w in wcss])

    # Final model with the chosen k (elbow at 5 for this data)
    kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(Xs)

    # plot in ORIGINAL units: centroids must be converted back (inverse_transform) if you scaled
    sc = StandardScaler().fit(X)
    centers = sc.inverse_transform(kmeans.cluster_centers_)
    plt.figure(figsize=(7, 5))
    plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=df['Cluster'], cmap='viridis', s=40)
    plt.scatter(centers[:, 0], centers[:, 1], c='red', marker='X', s=250, label='Centroids')
    plt.xlabel('Annual Income (k$)'); plt.ylabel('Spending Score (1-100)')
    plt.title("Customer segments (k=5)"); plt.legend(); plt.show()

    print(df['Cluster'].value_counts().sort_index())
    print(df.groupby('Cluster')[['Annual Income (k$)', 'Spending Score (1-100)']].mean().round(1))
    print("predict cluster of new customer (income 70, score 80):",
          kmeans.predict(sc.transform(pd.DataFrame([[70, 80]], columns=X.columns))))


@section("7.2", "ML TASK Q3: IRIS clustering (EDA, silhouette to choose k, KMeans, centroids plot, compare with species)")
def sec_7_2():
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    # Part 1: EDA
    df = sns.load_dataset('iris')
    print(df.shape); print(df.describe().round(2)); print(df['species'].value_counts())
    sns.pairplot(df, hue='species'); plt.show()
    print("Insight: petal length/width separate setosa clearly; versicolor and virginica overlap a bit.")

    X = df.drop(columns='species')                            # unsupervised: drop the label
    Xs = StandardScaler().fit_transform(X)

    # Part 2: silhouette score for k = 2..8
    scores = {}
    for k in range(2, 9):
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(Xs)
        scores[k] = silhouette_score(Xs, labels)
        print(f"k={k}  silhouette={scores[k]:.4f}")
    plt.plot(list(scores), list(scores.values()), marker='o'); plt.xlabel("k"); plt.ylabel("silhouette")
    plt.title("Silhouette method"); plt.show()
    print("max silhouette at k =", max(scores, key=scores.get),
          "(k=2 is mathematically best, but species are 3 -> use k=3 when domain knowledge says so)")

    # Part 3: final k=3, centroids, compare with real species
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    df['cluster'] = km.fit_predict(Xs)
    print(pd.crosstab(df['species'], df['cluster']))          # how well clusters match species
    plt.scatter(Xs[:, 2], Xs[:, 3], c=df['cluster'], cmap='viridis')
    plt.scatter(km.cluster_centers_[:, 2], km.cluster_centers_[:, 3], c='red', marker='X', s=250, label='centroids')
    plt.xlabel("petal length (scaled)"); plt.ylabel("petal width (scaled)"); plt.legend()
    plt.title("Iris K-Means (k=3)"); plt.show()
    print("inertia:", round(km.inertia_, 3))


@section("7.3", "LAB 12 TASK 1: all features except CustomerID, Genre encoded - UNSCALED vs SCALED (all but Age), compare")
def sec_7_3():
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    df = pd.read_csv(ensure_mall_csv())
    df = df.drop(columns=['CustomerID'])                                  # IDs carry no information
    df['Genre'] = df['Genre'].map({'Male': 0, 'Female': 1})               # encode (or LabelEncoder / get_dummies)
    print(df.head())

    # (a) without scaling
    k = 5
    km1 = KMeans(n_clusters=k, random_state=42, n_init=10)
    lab1 = km1.fit_predict(df)
    print("UNSCALED  inertia:", round(km1.inertia_, 1), " silhouette:", round(silhouette_score(df, lab1), 4))

    # (b) scale ALL features except Age
    df2 = df.copy()
    cols = [c for c in df2.columns if c != 'Age']
    df2[cols] = StandardScaler().fit_transform(df2[cols])
    km2 = KMeans(n_clusters=k, random_state=42, n_init=10)
    lab2 = km2.fit_predict(df2)
    print("SCALED(not Age) inertia:", round(km2.inertia_, 1), " silhouette:", round(silhouette_score(df2, lab2), 4))
    print("""Comparison: inertia values are NOT comparable across different scales.
 - Unscaled: the feature with the largest numbers (Income, Age) dominates the distance.
 - Scaled (but Age left raw): Age (18-70) now dominates the scaled features (range ~ -2..3)!
 - Best practice: scale ALL numeric features, so every feature has equal influence.""")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'], c=lab1, cmap='viridis'); ax[0].set_title("Unscaled")
    ax[1].scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'], c=lab2, cmap='viridis'); ax[1].set_title("Scaled (all but Age)")
    for a in ax:
        a.set_xlabel("Income"); a.set_ylabel("Spending Score")
    plt.tight_layout(); plt.show()


@section("7.4", "LAB 12 TASK 2: vehicles dataset (dict data) - exclude vehicle_type, unscaled vs scaled, compare")
def sec_7_4():
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    data = {
        'vehicle_type': ['Car', 'Car', 'Truck', 'Truck', 'Bike', 'Bike', 'Car', 'Truck', 'Bike', 'Car'],
        'weight_kg': [1200, 1300, 3500, 3800, 150, 180, 1250, 3600, 160, 1150],
        'engine_cc': [1500, 1800, 5000, 5500, 150, 200, 1600, 5200, 180, 1400],
        'max_speed': [180, 200, 120, 110, 100, 120, 190, 115, 105, 175]}
    df = pd.DataFrame(data)
    print(df)

    X = df.drop(columns=['vehicle_type'])        # clustering is unsupervised: don't use the label column

    km1 = KMeans(n_clusters=3, random_state=42, n_init=10)
    df['cluster_unscaled'] = km1.fit_predict(X)
    Xs = StandardScaler().fit_transform(X)
    km2 = KMeans(n_clusters=3, random_state=42, n_init=10)
    df['cluster_scaled'] = km2.fit_predict(Xs)

    print(df)
    print("silhouette unscaled:", round(silhouette_score(X, df['cluster_unscaled']), 4))
    print("silhouette scaled  :", round(silhouette_score(Xs, df['cluster_scaled']), 4))
    print(pd.crosstab(df['vehicle_type'], df['cluster_scaled']))   # do clusters match the real types?
    print("Observation: weight_kg & engine_cc have huge numbers -> unscaled clustering is driven by them;"
          " scaling gives max_speed a fair vote.")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(X['weight_kg'], X['max_speed'], c=df['cluster_unscaled'], cmap='viridis', s=80); ax[0].set_title("Unscaled")
    ax[1].scatter(X['weight_kg'], X['max_speed'], c=df['cluster_scaled'], cmap='viridis', s=80); ax[1].set_title("Scaled")
    for a in ax:
        a.set_xlabel("weight_kg"); a.set_ylabel("max_speed")
    plt.tight_layout(); plt.show()


@section("7.5", "LAB 12 TASK 3: students (GPA, study_hours, attendance) - scale, elbow k=2..6, final k, scatter, ID+cluster df")
def sec_7_5():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(7)
    n = 60
    grp = rng.integers(0, 3, n)                                     # 3 hidden student types
    df = pd.DataFrame({
        'student_id': [f"S{i:03d}" for i in range(1, n + 1)],
        'GPA': np.clip(np.array([2.2, 3.0, 3.7])[grp] + rng.normal(0, 0.2, n), 0, 4),
        'study_hours': np.array([5, 12, 22])[grp] + rng.normal(0, 2, n),
        'attendance_rate': np.clip(np.array([60, 80, 95])[grp] + rng.normal(0, 4, n), 0, 100)})
    print(df.head())

    features = ['GPA', 'study_hours', 'attendance_rate']
    Xs = StandardScaler().fit_transform(df[features])               # scale the features (not the ID!)

    inertias = []
    ks = range(2, 7)
    for k in ks:
        inertias.append(KMeans(n_clusters=k, random_state=42, n_init=10).fit(Xs).inertia_)
    plt.plot(list(ks), inertias, marker='o'); plt.xlabel("k"); plt.ylabel("inertia"); plt.title("Elbow (k=2..6)"); plt.show()
    print("inertias:", [round(i, 1) for i in inertias])

    best_k = 3                                                      # elbow choice (justify from the plot)
    km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    df['cluster'] = km.fit_predict(Xs)

    plt.scatter(df['study_hours'], df['GPA'], c=df['cluster'], cmap='viridis', s=60)
    plt.xlabel("study_hours"); plt.ylabel("GPA"); plt.title("Students: study_hours vs GPA by cluster"); plt.show()

    print(df[['student_id', 'cluster']].head(15))                   # dataframe of student IDs and clusters
    print(df.groupby('cluster')[features].mean().round(2))          # cluster profiles


@section("7.6", "K-MEANS FROM SCRATCH (numpy) + attributes/methods cheat table + PCA for plotting")
def sec_7_6():
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.datasets import make_blobs
    from sklearn.decomposition import PCA

    X, _ = make_blobs(n_samples=200, centers=3, cluster_std=1.0, random_state=42)

    def my_kmeans(X, k, iters=100, seed=0):
        rng = np.random.default_rng(seed)
        centroids = X[rng.choice(len(X), k, replace=False)]            # 1) random initial centroids
        for it in range(iters):
            dist = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)   # (n, k) distances
            labels = dist.argmin(axis=1)                                # 2) assign to nearest
            new = np.array([X[labels == j].mean(axis=0) if (labels == j).any() else centroids[j]
                            for j in range(k)])                         # 3) recompute means
            if np.allclose(new, centroids):                             # 4) converged
                print("converged after", it + 1, "iterations")
                break
            centroids = new
        inertia = ((X - centroids[labels]) ** 2).sum()
        return labels, centroids, inertia

    labels, cents, inertia = my_kmeans(X, 3)
    print("my centroids:\n", cents.round(3), "\nmy inertia:", round(inertia, 2))
    km = KMeans(n_clusters=3, random_state=42, n_init=10).fit(X)
    print("sklearn inertia:", round(km.inertia_, 2), "(should be about equal)")

    print("""
KMeans(n_clusters=8, init='k-means++', n_init=10, max_iter=300, random_state=None)
  .fit(X)            learn centroids          .fit_predict(X)  fit + return labels
  .predict(Xnew)     nearest-centroid label   .labels_         label of each training row
  .cluster_centers_  centroids (k x features) .inertia_        WCSS      .n_iter_  iterations used
  silhouette_score(X, labels)  -> -1..1 higher better
  Why random_state/n_init? start centroids are random -> different runs can give different clusters.
  Limits: must choose k, assumes round equal-size clusters, sensitive to outliers and scale.""")

    # more than 2 features -> reduce to 2 with PCA only for plotting
    X4 = np.hstack([X, X[:, :2] * 0.5])
    p = PCA(n_components=2).fit_transform(X4)
    print("PCA shape for plotting:", p.shape)


# ==============================================================================================
#  PART 8 : EXAM TOOLKIT  (function reference, mock questions, mistakes checklist)
#  The cheat sheet gives only function NAMES + descriptions. THIS part shows the ARGUMENTS.
#  Each section just prints a reference card: run it, or read the text in the code.
# ==============================================================================================
@section("8.1", "REFERENCE: pandas + numpy functions WITH parameters")
def sec_8_1():
    print("""
PANDAS  (import pandas as pd)
 pd.read_csv('f.csv', sep=',', header=0, index_col=None, names=None, usecols=None, nrows=None, na_values=None)
 pd.DataFrame(dict_or_list, columns=[...], index=[...])       pd.Series(data, index=[...], name='x')
 df.head(n=5) / df.tail(n) / df.sample(n=5, random_state=1, frac=None)
 df.shape  df.columns  df.dtypes  df.index  df.values  df.size  df.ndim
 df.info()  df.describe(include='all')  df.nunique()  df.value_counts()  s.value_counts(normalize=True)
 df.isnull().sum()  df.notnull()  df.isna().mean()*100
 df.dropna(axis=0, how='any', subset=['c'], inplace=False)
 df.fillna(value) / df['c'].fillna(df['c'].mean())  / df.fillna(method='ffill')   (new pandas: df.ffill())
 df.drop(columns=['c'], index=[0], axis=1)                  df.drop_duplicates(subset=None, keep='first')
 df.rename(columns={'old':'new'})                           df.astype({'c':'int'})  pd.to_numeric(s, errors='coerce')
 df.loc[rows, cols] (labels)   df.iloc[rows, cols] (positions)   df[df['c'] > 5]   df.query('c > 5')
 df.sort_values(by='c', ascending=False)                    df.reset_index(drop=True)   df.set_index('c')
 df.groupby('c')['v'].agg(['mean','sum','count'])           df.pivot_table(values='v', index='a', columns='b', aggfunc='mean')
 df.apply(func, axis=0|1)   s.map({'a':1})   s.replace({'a':1})   s.str.lower()/.str.strip()/.str.contains('x')
 df.corr(numeric_only=True)   df.cov()   df.mean()/.median()/.std()/.var()/.min()/.max()/.quantile(0.25)/.skew()
 pd.get_dummies(df, columns=['c'], drop_first=True, dtype=int)   pd.cut(s, bins, labels)   pd.qcut(s, q=4)
 pd.concat([a, b], axis=0|1)   pd.merge(a, b, on='k', how='inner|left|right|outer')   df.to_csv('o.csv', index=False)
 df.select_dtypes(include='number'|'object')   df.duplicated().sum()   df.clip(lower, upper)   df.round(2)

NUMPY  (import numpy as np)
 np.array([..])  np.zeros((r,c))  np.ones(n)  np.arange(start, stop, step)  np.linspace(a, b, num)  np.eye(n)
 np.random.seed(42)  np.random.rand(n)  np.random.randn(n)  np.random.randint(low, high, size)  np.random.choice(a, size, replace)
 rng = np.random.default_rng(0); rng.normal(mu, sigma, n); rng.uniform(a, b, n); rng.integers(a, b, n)
 a.reshape(-1, 1)  a.ravel()  a.T  a.shape  a.dtype  np.concatenate([a,b])  np.hstack  np.vstack
 np.mean/median/std/var/sum/min/max/argmin/argmax(a, axis=0|1)   np.sqrt  np.exp  np.log  np.abs  np.dot(a,b) / a @ b
 np.where(cond, x, y)   np.unique(a, return_counts=True)   np.sort  np.argsort   np.percentile(a, [25,75])   np.round(a, 2)
 np.corrcoef(x, y)   np.isnan(a)   np.nan_to_num   np.allclose(a, b)
""")


@section("8.2", "REFERENCE: matplotlib + seaborn + sklearn functions WITH parameters")
def sec_8_2():
    print("""
MATPLOTLIB  (import matplotlib.pyplot as plt)
 plt.figure(figsize=(8,5))            fig, ax = plt.subplots(nrows, ncols, figsize=(w,h))
 plt.plot(x, y, color='r', linestyle='--', marker='o', label='L')    plt.scatter(x, y, c=labels, cmap='viridis', s=40, alpha=0.5)
 plt.bar(names, values, color=..)     plt.barh   plt.hist(x, bins=20, edgecolor='k')   plt.boxplot(x)   plt.pie(v, labels=l, autopct='%1.1f%%')
 plt.xlabel('x') plt.ylabel('y') plt.title('t') plt.legend() plt.grid(True) plt.xticks(rotation=45) plt.xlim(a,b) plt.ylim(a,b)
 plt.tight_layout()   plt.savefig('f.png', dpi=150)   plt.show()      (ax.set_title / set_xlabel / set_ylabel for subplots)

SEABORN  (import seaborn as sns)
 sns.load_dataset('titanic'|'iris'|'tips')     sns.histplot(data=df, x='c', kde=True, bins=20)   sns.kdeplot
 sns.countplot(x='c', data=df, hue='h')        sns.barplot(x, y, data)   sns.boxplot(x='cat', y='num', data=df)   sns.violinplot
 sns.scatterplot(x, y, hue='h', data=df)       sns.pairplot(df, hue='species')   sns.lineplot
 sns.heatmap(df.corr(numeric_only=True), annot=True, fmt='.2f', cmap='coolwarm')

SKLEARN
 train_test_split(X, y, test_size=0.2, random_state=42, stratify=y, shuffle=True)
 StandardScaler()/MinMaxScaler()  .fit(Xtrain)  .transform(X)  .fit_transform(Xtrain)  .inverse_transform(X)
 LabelEncoder().fit_transform(col)   OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)   OrdinalEncoder(categories=[[..]])
 SimpleImputer(strategy='mean'|'median'|'most_frequent'|'constant', fill_value=..)
 LinearRegression().fit(X, y)  .predict(X)  .coef_  .intercept_  .score(X, y)  (score = R2)
 LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs')  .predict_proba(X)  .coef_  .intercept_
 KNeighborsClassifier(n_neighbors=5, weights='uniform'|'distance', metric='minkowski'|'euclidean'|'manhattan', p=2)  .kneighbors(X)
 DecisionTreeClassifier(criterion='gini'|'entropy', max_depth=None, min_samples_split=2, min_samples_leaf=1, random_state=42)
      .feature_importances_  .get_depth()  .get_n_leaves()   plot_tree(model, feature_names=.., class_names=.., filled=True)   export_text(model, feature_names=..)
 SVC(kernel='linear'|'rbf'|'poly', C=1.0, gamma='scale', probability=False)
 KMeans(n_clusters=3, init='k-means++', n_init=10, max_iter=300, random_state=42)  .fit_predict  .cluster_centers_  .labels_  .inertia_
 GaussianNB()  MultinomialNB()
 METRICS: accuracy_score(y_true, y_pred)  precision_score / recall_score / f1_score(y_true, y_pred, average='binary'|'macro'|'weighted')
          confusion_matrix(y_true, y_pred) -> [[TN, FP],[FN, TP]]   classification_report(y_true, y_pred)   roc_auc_score(y_true, y_proba)   roc_curve
          mean_squared_error(y_true, y_pred)  mean_absolute_error  r2_score(y_true, y_pred)   silhouette_score(X, labels)
 cross_val_score(model, X, y, cv=5, scoring='accuracy')   KFold(n_splits=5, shuffle=True, random_state=42)   LeaveOneOut()
 GridSearchCV(model, param_grid, cv=5, scoring=None)  .best_params_  .best_score_  .best_estimator_
 Pipeline([('name', step), ...])   make_pipeline(step1, step2)   ColumnTransformer([('n', transformer, cols), ...])
 joblib.dump(model, 'm.pkl')   joblib.load('m.pkl')

OR-TOOLS CP-SAT  (from ortools.sat.python import cp_model)
 model = cp_model.CpModel()    x = model.NewIntVar(lb, ub, 'x')   b = model.NewBoolVar('b')
 model.Add(x + y == 10)   model.AddAllDifferent([x, y, z])   model.AddAllowedAssignments([x, y], [(0, 1), (1, 0)])
 model.AddMaxEquality(t, [..])  AddMinEquality  AddDivisionEquality(t, a, b)  AddMultiplicationEquality(t, [a, b])  AddAbsEquality
 model.Add(x > 3).OnlyEnforceIf(b)    model.AddBoolOr([..]) AddBoolAnd AddImplication(a, b) AddExactlyOne([..]) AddAtMostOne
 model.Maximize(expr) / Minimize(expr)   model.NewIntervalVar(start, size, end, 'i')   model.AddNoOverlap([i1, i2])
 solver = cp_model.CpSolver(); status = solver.Solve(model)   solver.Value(x)   solver.ObjectiveValue()
 status in (cp_model.OPTIMAL, cp_model.FEASIBLE)   cp_model.INFEASIBLE   solver.parameters.enumerate_all_solutions = True
 solver.parameters.max_time_in_seconds = 10    solver.StatusName(status)   solver.NumConflicts()   solver.WallTime()

PGMPY  (Bayesian networks)
 DiscreteBayesianNetwork([('A','B'), ...])   TabularCPD('B', 2, [[..],[..]], evidence=['A'], evidence_card=[2])
 model.add_cpds(cpd1, cpd2, ...)   model.check_model()   VariableElimination(model).query(variables=['A'], evidence={'B': 1})
 DynamicBayesianNetwork()  add_edges_from([(('A',0),('B',0)), (('A',0),('A',1))])  initialize_initial_state()  DBNInference(dbn).forward_inference
""")


@section("8.3", "MOCK EXAM: likely questions mapped to the section that solves them")
def sec_8_3():
    qs = [
        ("GA: solve N-Queens / OneMax / maximise f(x) / target string / knapsack / TSP / duty scheduling", "1.7 - 1.13"),
        ("GA: list selection, crossover, mutation types; termination criteria", "1.14"),
        ("Hill climbing / simulated annealing / beam search on a small problem", "1.1 - 1.6"),
        ("CSP: 3 variables all different; Sudoku; SEND+MORE; map colouring; magic square", "2.1, 2.8 - 2.10"),
        ("CSP: scheduling nurses / shifts; NoOverlap intervals; optimisation (maximise)", "2.2, 2.12 - 2.14"),
        ("CSP: AC-3, MRV, forward checking by hand (CSP cheat sheet)", "2.16"),
        ("Adversarial: minimax / alpha-beta on a tree, count pruned nodes", "3.1 - 3.4"),
        ("Adversarial: tic-tac-toe best move, Nim, depth-limited heuristic", "3.5 - 3.7"),
        ("Bayesian network: burglary alarm, computer failure, sprinkler; query P(A|evidence)", "4.1 - 4.4"),
        ("Dynamic BN / HMM / Markov chain: filtering, Viterbi, DBN with pgmpy", "4.5 - 4.9"),
        ("EDA: describe, missing values, outliers, encoding, scaling, plots", "5.1 - 5.7"),
        ("Split data, K-fold, metrics, ROC", "5.8 - 5.12"),
        ("Linear regression (simple/multiple), California housing, house price", "6.1 - 6.4"),
        ("Logistic regression / Titanic classification + comparison with decision tree", "6.5, 6.6"),
        ("KNN: choose k, scaling, from scratch", "6.7"),
        ("Decision tree: accuracy, overfitting, rules, Gini / entropy", "6.8"),
        ("Spam classifier; high-value customers; SVM", "6.9 - 6.11"),
        ("K-Means: elbow, silhouette, mall customers, iris, vehicles, students", "7.1 - 7.5"),
    ]
    print(f"{'QUESTION TYPE':<95} SECTION")
    for q, s in qs:
        print(f"{q:<95} {s}")
    print("""
PRACTICE METHOD: for each row, read the section once, close it, then re-type the solution from memory.
Do the timed run:  python AI_Final_Lab_Exam_Study_Guide.py <id>   and compare your output.""")


@section("8.4", "COMMON MISTAKES + EXAM-DAY CHECKLIST")
def sec_8_4():
    print("""
GENERAL
 [ ] Read the question: which columns are features, which is the target, what must be PRINTED / PLOTTED.
 [ ] Fit scalers/encoders/imputers on TRAIN only, then transform test (no data leakage).
 [ ] X must be 2-D for sklearn: X = df[['col']]  (double brackets) or x.reshape(-1, 1).
 [ ] Same random_state=42 everywhere so results are reproducible.
 [ ] Label every plot: title, xlabel, ylabel, legend; call plt.show().
 [ ] Never use the target column or ID columns as features (clustering: drop labels and IDs).
 [ ] New data for predict() needs the same columns, order and preprocessing as training.
ML
 [ ] Regression -> MSE / RMSE / R2.   Classification -> accuracy, confusion matrix, precision / recall / F1.
 [ ] LogisticRegression is a CLASSIFIER despite the name. Raise max_iter=1000 on ConvergenceWarning.
 [ ] KNN and K-Means and SVM need SCALING; decision trees do not.
 [ ] Decision tree train 100% but test low = overfitting -> limit max_depth.
 [ ] pandas: pd.get_dummies(..., dtype=int) so columns are 0/1 not True/False.
 [ ] mean_squared_error returns a float (no squared=False in new sklearn -> use np.sqrt).
 [ ] K-Means: set n_init=10 and random_state; elbow = inertia_ vs k; silhouette higher = better.
GA
 [ ] Define: population, fitness, selection, crossover, mutation, elitism, termination.
 [ ] Keep the best individual (elitism); crossover point must be inside the chromosome.
CSP (OR-Tools)
 [ ] Create vars -> add constraints -> Solve -> check status (OPTIMAL / FEASIBLE) -> solver.Value(var).
 [ ] Domains: NewIntVar(lb, ub, name) are inclusive of both ends.
 [ ] Use AddAllDifferent for 'all different', OnlyEnforceIf for conditional constraints.
ADVERSARIAL
 [ ] MAX nodes take the max, MIN nodes take the min; alpha-beta prunes when beta <= alpha.
 [ ] Same final value as minimax, fewer nodes visited.
BAYES
 [ ] Each TabularCPD column sums to 1; evidence_card matches parent cardinalities; call check_model().
 [ ] DBN: nodes are (name, time_slice); define slice 0 and the transition 0 -> 1, then initialize_initial_state().
INSTALL:  pip install numpy pandas matplotlib seaborn scikit-learn ortools pgmpy joblib
""")


# ==============================================================================================
#  COMMAND-LINE RUNNER  (you do not need to learn this part)
# ==============================================================================================
def list_sections():
    print(__doc__.split("HOW THIS FILE IS BUILT")[0])
    print("AVAILABLE SECTIONS   (run one with:  python AI_Final_Lab_Exam_Study_Guide.py <id>)\n")
    last_part = None
    for sid, (title, _) in SECTIONS.items():
        part = sid.split(".")[0]
        if part != last_part:
            print()
            last_part = part
        print(f"  {sid:>5}  {title}")
    print("\nExamples:   python AI_Final_Lab_Exam_Study_Guide.py 2.4"
          "\n            python AI_Final_Lab_Exam_Study_Guide.py 6      (whole PART 6)"
          "\n            python AI_Final_Lab_Exam_Study_Guide.py all --headless")


def run_ids(ids):
    for sid in ids:
        title, fn = SECTIONS[sid]
        banner(f"SECTION {sid}: {title}")
        fn()


def main(argv):
    headless = "--headless" in argv
    args = [a for a in argv if not a.startswith("--")]
    if headless:
        os.environ["MPLBACKEND"] = "Agg"           # no plot windows; plt.show() does nothing
    if not args:
        list_sections()
        return
    wanted = []
    for a in args:
        if a == "all":
            wanted += list(SECTIONS)
        elif a in SECTIONS:
            wanted.append(a)
        else:                                      # a part number such as "3" -> every 3.x
            wanted += [s for s in SECTIONS if s.split(".")[0] == a]
    if not wanted:
        print("Unknown section. Run without arguments to see the list.")
        return
    run_ids(wanted)


if __name__ == "__main__":
    main(sys.argv[1:])
