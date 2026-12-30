import random
import math


# Визначення функції Сфери
def sphere_function(x):
    return sum(xi ** 2 for xi in x)


def _clamp(value, low, high):
    return max(low, min(high, value))


# Hill Climbing
def hill_climbing(func, bounds, iterations=1000, epsilon=1e-6):
    step_size = 0.1
    current_point = [random.uniform(low, high) for low, high in bounds]
    current_value = func(current_point)

    for _ in range(iterations):
        neighbors = []
        for i, (low, high) in enumerate(bounds):
            for delta in (-step_size, step_size):
                neighbor = list(current_point)
                neighbor[i] = _clamp(neighbor[i] + delta, low, high)
                neighbors.append(neighbor)

        best_neighbor = min(neighbors, key=func)
        best_neighbor_value = func(best_neighbor)

        if best_neighbor_value < current_value:
            if abs(current_value - best_neighbor_value) < epsilon:
                current_point = best_neighbor
                current_value = best_neighbor_value
                break
            current_point = best_neighbor
            current_value = best_neighbor_value
        else:
            step_size *= 0.5
            if step_size < epsilon:
                break

    return current_point, current_value


# Random Local Search
def random_local_search(func, bounds, iterations=1000, epsilon=1e-6):
    step_size = 0.5
    current_point = [random.uniform(low, high) for low, high in bounds]
    current_value = func(current_point)

    for _ in range(iterations):
        new_point = [
            _clamp(current_point[i] + random.uniform(-step_size, step_size), low, high)
            for i, (low, high) in enumerate(bounds)
        ]
        new_value = func(new_point)

        if new_value < current_value:
            distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(current_point, new_point)))
            value_diff = abs(current_value - new_value)
            current_point = new_point
            current_value = new_value
            if value_diff < epsilon or distance < epsilon:
                break

    return current_point, current_value


# Simulated Annealing
def simulated_annealing(func, bounds, iterations=1000, temp=1000, cooling_rate=0.95, epsilon=1e-6):
    step_size = 0.5
    current_point = [random.uniform(low, high) for low, high in bounds]
    current_value = func(current_point)
    best_point = list(current_point)
    best_value = current_value

    for _ in range(iterations):
        if temp < epsilon:
            break

        new_point = [
            _clamp(current_point[i] + random.uniform(-step_size, step_size), low, high)
            for i, (low, high) in enumerate(bounds)
        ]
        new_value = func(new_point)
        delta = new_value - current_value

        if delta < 0 or random.random() < math.exp(-delta / temp):
            current_point = new_point
            current_value = new_value

            if current_value < best_value:
                best_point = list(current_point)
                best_value = current_value

        temp *= cooling_rate

    return best_point, best_value


if __name__ == "__main__":
    # Межі для функції
    bounds = [(-5, 5), (-5, 5)]

    # Виконання алгоритмів
    print("Hill Climbing:")
    hc_solution, hc_value = hill_climbing(sphere_function, bounds)
    print("Розв'язок:", hc_solution, "Значення:", hc_value)

    print("\nRandom Local Search:")
    rls_solution, rls_value = random_local_search(sphere_function, bounds)
    print("Розв'язок:", rls_solution, "Значення:", rls_value)

    print("\nSimulated Annealing:")
    sa_solution, sa_value = simulated_annealing(sphere_function, bounds)
    print("Розв'язок:", sa_solution, "Значення:", sa_value)
