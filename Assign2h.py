import random
import time
from multiprocessing import Pool, cpu_count

# ------------------------------------------
# Sequential Bubble Sort
# ------------------------------------------
def sequential_bubble_sort(arr):
    a = arr.copy()
    n = len(a)

    for i in range(n):
        for j in range(0, n - i - 1):
            if a[j] > a[j + 1]:
                a[j], a[j + 1] = a[j + 1], a[j]

    return a


# ------------------------------------------
# Parallel Bubble Sort
# (Odd-Even Transposition Sort)
# ------------------------------------------
def bubble_phase(args):
    arr, start = args
    arr = arr.copy()

    for i in range(start, len(arr) - 1, 2):
        if arr[i] > arr[i + 1]:
            arr[i], arr[i + 1] = arr[i + 1], arr[i]

    return arr


def parallel_bubble_sort(arr):
    a = arr.copy()
    n = len(a)

    with Pool(cpu_count()) as pool:
        for _ in range(n):
            # Even phase
            a = pool.apply(bubble_phase, ((a, 0),))
            # Odd phase
            a = pool.apply(bubble_phase, ((a, 1),))

    return a


# ------------------------------------------
# Merge Function
# ------------------------------------------
def merge(left, right):
    result = []
    i = j = 0

    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1

    result.extend(left[i:])
    result.extend(right[j:])
    return result


# ------------------------------------------
# Sequential Merge Sort
# ------------------------------------------
def sequential_merge_sort(arr):
    if len(arr) <= 1:
        return arr

    mid = len(arr) // 2
    left = sequential_merge_sort(arr[:mid])
    right = sequential_merge_sort(arr[mid:])

    return merge(left, right)


# ------------------------------------------
# Parallel Merge Sort
# ------------------------------------------
def parallel_merge_sort(arr):
    if len(arr) <= 1:
        return arr

    mid = len(arr) // 2

    with Pool(2) as pool:
        left, right = pool.map(
            sequential_merge_sort,
            [arr[:mid], arr[mid:]]
        )

    return merge(left, right)


# ------------------------------------------
# Main Program
# ------------------------------------------
if __name__ == "__main__":
    SIZE = 8000
    data = [random.randint(1, 10000) for _ in range(SIZE)]

    print("\nArray Size:", SIZE)

    # Sequential Bubble Sort
    start = time.perf_counter()
    sequential_bubble_sort(data)
    end = time.perf_counter()
    print("Sequential Bubble Sort Time:", round(end - start, 4), "seconds")

    # Parallel Bubble Sort
    start = time.perf_counter()
    parallel_bubble_sort(data)
    end = time.perf_counter()
    print("Parallel Bubble Sort Time:", round(end - start, 4), "seconds")

    # Sequential Merge Sort
    start = time.perf_counter()
    sequential_merge_sort(data)
    end = time.perf_counter()
    print("Sequential Merge Sort Time:", round(end - start, 4), "seconds")

    # Parallel Merge Sort
    start = time.perf_counter()
    parallel_merge_sort(data)
    end = time.perf_counter()
    print("Parallel Merge Sort Time:", round(end - start, 4), "seconds")