import numpy as np
import time

# CUDA GPU SUPPORT
try:
    from numba import cuda
    GPU_AVAILABLE = cuda.is_available()
except:
    GPU_AVAILABLE = False


# ------------------------------------------
# Sequential (CPU) Computation
# ------------------------------------------
def sequential_operations(arr):
    start = time.perf_counter()

    maximum = np.max(arr)
    minimum = np.min(arr)
    total = np.sum(arr)
    average = np.mean(arr)
    std_dev = np.std(arr)

    end = time.perf_counter()

    return maximum, minimum, average, std_dev, end - start


# ------------------------------------------
# CUDA Kernel (Max Reduction)
# ------------------------------------------
if GPU_AVAILABLE:
    @cuda.jit
    def max_reduction_kernel(data, result):
        shared = cuda.shared.array(1024, dtype=np.float32)

        tid = cuda.threadIdx.x
        i = cuda.grid(1)

        if i < data.size:
            shared[tid] = data[i]
        else:
            shared[tid] = -1e9  # very small number

        cuda.syncthreads()

        stride = cuda.blockDim.x // 2

        while stride > 0:
            if tid < stride:
                if shared[tid + stride] > shared[tid]:
                    shared[tid] = shared[tid + stride]

            cuda.syncthreads()
            stride //= 2

        if tid == 0:
            result[cuda.blockIdx.x] = shared[0]


# ------------------------------------------
# CUDA Parallel Computation
# ------------------------------------------
def parallel_cuda_operations(arr):
    start = time.perf_counter()

    d_arr = cuda.to_device(arr.astype(np.float32))

    threads = 1024
    blocks = (arr.size + threads - 1) // threads

    d_result = cuda.device_array(blocks, dtype=np.float32)

    max_reduction_kernel[blocks, threads](d_arr, d_result)
    cuda.synchronize()

    # Final reduction on CPU
    max_gpu = np.max(d_result.copy_to_host())

    # Other operations on CPU (simplified)
    min_gpu = np.min(arr)
    avg_gpu = np.mean(arr)
    std_gpu = np.std(arr)

    end = time.perf_counter()

    return max_gpu, min_gpu, avg_gpu, std_gpu, end - start


# ------------------------------------------
# Main Program
# ------------------------------------------
if __name__ == "__main__":
    N = int(input("Enter N (large size): "))

    print("\nGenerating Random Vector...")
    V = np.random.rand(N).astype(np.float32) * 1000

    # Sequential
    seq_max, seq_min, seq_avg, seq_std, seq_time = sequential_operations(V)

    print("\nSequential Results")
    print("Maximum :", seq_max)
    print("Minimum :", seq_min)
    print("Average :", seq_avg)
    print("Std Dev :", seq_std)
    print("Time :", round(seq_time, 6), "seconds")

    # Parallel CUDA
    if GPU_AVAILABLE:
        par_max, par_min, par_avg, par_std, par_time = parallel_cuda_operations(V)

        print("\nCUDA Parallel Results")
        print("Maximum :", par_max)
        print("Minimum :", par_min)
        print("Average :", par_avg)
        print("Std Dev :", par_std)
        print("Time :", round(par_time, 6), "seconds")
    else:
        print("\nCUDA GPU NOT AVAILABLE.")
        print("Parallel GPU execution skipped.")