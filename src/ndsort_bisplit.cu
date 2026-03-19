/*********************************************************************
 *  Non-Dominated-sort (NDSort) implementation on CUDA
 *  –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
 *  The code is split into three parts:
 *   1) Sorting        (ndsort_sort_cu)
 *   2) Ranking        (ndsort_order_cu)
 *   3) Index recovery (ndsort_recover_cu)
 *********************************************************************/

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cub/cub.cuh>
#include <iostream>
#include <type_traits>
#include <utility>
#include <array>
#include <thrust/iterator/zip_iterator.h>
#include <stdio.h>
#include <cub/cub.cuh>

/* ------------------------------------------------------------------ *
 *  Helper: unpack C-style array into a tuple at compile time
 * ------------------------------------------------------------------ */
template <typename F, typename T, size_t N, size_t... Is>
auto unpackArrayImpl(F &&f, const T (&arr)[N], std::index_sequence<Is...>)
{
    return std::forward<F>(f)(arr[Is]...);
}

template <typename F, typename T, size_t N>
auto unpackArray(F &&f, const T (&arr)[N])
{
    return unpackArrayImpl(std::forward<F>(f), arr, std::make_index_sequence<N>{});
}

/* ------------------------------------------------------------------ *
 *  Functor: lexicographical comparator for zipped tuples
 * ------------------------------------------------------------------ */
template <typename T, int M>
struct LexCompare
{
    template <typename... Args>
    __host__ __device__ bool operator()(const thrust::tuple<Args...> &a, const thrust::tuple<Args...> &b) const
    {
        auto aa = reinterpret_cast<const T(&)[M]>(a);
        auto bb = reinterpret_cast<const T(&)[M]>(b);
#pragma unroll
        for (int i = 0; i < M - 1; ++i)
        {
            if (aa[i] < bb[i])
                return true;
            if (aa[i] > bb[i])
                return false;
        }
        return aa[M - 1] < bb[M - 1];
    }
};

/* ------------------------------------------------------------------ *
 *  Part 1: Sort N multi-dimensional points by lexicographical order
 * ------------------------------------------------------------------ */
template <typename T, typename Int, int M>
void ndsort_sort_cu(T *x_t, T *temp_x, Int *rank, Int *temp_rank, int N)
{
    /* Build array of pointers to each column */
    const T *xs[M];
    T *temp_xs[M];
#pragma unroll
    for (int i = 0; i < M; ++i)
    {
        xs[i] = x_t + i * N;
        temp_xs[i] = temp_x + i * N;
    }
    /* Zip the columns into a single iterator */
    auto tuple = unpackArray([](auto... args)
                             { return thrust::make_tuple(args...); }, xs);
    auto x_zip = thrust::make_zip_iterator(tuple);
    auto temp_tuple = unpackArray([](auto... args)
                                  { return thrust::make_tuple(args...); }, temp_xs);
    auto temp_x_zip = thrust::make_zip_iterator(temp_tuple);

    /* Determine temporary storage requirement */
    size_t temp_storage_bytes = 0;
    cub::DeviceMergeSort::SortPairsCopy(nullptr, temp_storage_bytes, x_zip, rank, temp_x_zip, temp_rank, N, LexCompare<T, M>());

    /* Allocate temporary storage via PyTorch tensor */
    torch::Tensor d_temp_storage = torch::empty(
        {static_cast<int64_t>(temp_storage_bytes)},
        torch::dtype(torch::kUInt8).device(torch::kCUDA));
    void *d_temp_storage_ptr = d_temp_storage.data_ptr<uint8_t>();

    /* Perform the actual sort */
    cub::DeviceMergeSort::SortPairsCopy(d_temp_storage_ptr, temp_storage_bytes, x_zip, rank, temp_x_zip, temp_rank, N, LexCompare<T, M>());
}

/* ------------------------------------------------------------------ *
 *  Device helper: true if vector a dominates vector b
 * ------------------------------------------------------------------ */
template <typename T, int M>
__device__ inline bool dominates(T (&a)[M], T (&b)[M])
{
    bool all = true, any = false;
#pragma unroll
    for (int i = 0; i < M; i++)
    {
        any = any | (a[i] < b[i]);
        all = all & (a[i] <= b[i]);
    }
    return all & any;
}

/* ------------------------------------------------------------------ *
 *  Part 2.1  –  First stage: intra-block ranking
 *  Each block handles ≤1024 points.  Shared memory is used
 *  to implement a bitonic-like dominance propagation.
 * ------------------------------------------------------------------ */
template <typename T, typename Int, int M>
__global__ void kernel_func1(T *value, Int *resOrder, int N)
{
    Int blockBegin = blockIdx.x * 1024;
    Int blockEnd = min(blockBegin + 1024, N);
    Int blockSize = blockEnd - blockBegin;
    Int curIdx = blockBegin + threadIdx.x;     
    __shared__ unsigned short tempOrder[1024];
    __shared__ unsigned short order[1024];
    order[threadIdx.x] = 0;
    tempOrder[threadIdx.x] = 0;
    __syncthreads();
    if (curIdx >= N)
        return;

    /* Load current point into registers */
    T curLocalValue[M];
    T localValue[M];
#pragma unroll
    for (uint8_t i = 0; i < M; ++i)
    {
        localValue[i] = value[i * N + curIdx];
    }

    /* ---------- Warp-level reduction ---------- */
    int num = 1;
    while (true)
    {
        // 确定当前循环的参数
        Int curNum = 1u << num;
        num++;
        Int curHalf = curNum >> 1;
        Int laneId = threadIdx.x & 0x1f; // 确定当前线程的laneId
        Int innerId = laneId & (curNum - 1); // 组内的id
        Int groupBeginId = laneId - innerId;
        Int groupMidId = groupBeginId + curHalf;
        Int groupEndId = groupBeginId + curNum;

        for (Int now = groupMidId; now < groupEndId; ++now)
        {
            // 加载数据
#pragma unroll
            for (int i = 0; i < M; ++i)
            {
                // curLocalValue[i] = value[i * N + dataNow];
                curLocalValue[i] = __shfl_sync(0xffffffff, localValue[i], now);
            }
            // 用每个thread对应的tempOrder来判断支配关系
            if (innerId < now && dominates<T, M>(localValue, curLocalValue))
            {
                tempOrder[threadIdx.x] = order[threadIdx.x] + 1;
            }
            else
            {
                tempOrder[threadIdx.x] = 0;
            }
            // printf("datnow=%d tempOrder[%d] = %d\n", dataNow, threadIdx.x, tempOrder[threadIdx.x]);
            __syncthreads();
            // 找到最大值，并更新order数组
            for (Int offset = curHalf; offset > 0; offset >>= 1)
            {
                if (innerId < groupBeginId + offset)
                {
                    tempOrder[threadIdx.x] = max(tempOrder[threadIdx.x], tempOrder[threadIdx.x + offset]);
                }
                __syncthreads();
            }
            // 更新order数组
            if (innerId == groupBeginId)
            {
                Int idx = threadIdx.x - laneId + now;
                order[idx] = tempOrder[threadIdx.x];
            }
            __syncthreads();
        }
        if (curNum >= 32 || curNum >= blockSize)
            break;
    }

    while (true)
    {
        // 确定当前循环的参数
        Int curNum = 1u << num;
        num++;
        Int curBegin = threadIdx.x - threadIdx.x & (curNum - 1);
        Int curHalf = curNum >> 1;
        Int curMid = curBegin + curHalf;
        Int curEnd = curBegin + curNum;

        for (Int now = curMid; now < curEnd; ++now)
        {
            Int dataNow = min(now + blockBegin, N - 1);
            // 加载数据
#pragma unroll
            for (int i = 0; i < M; ++i)
            {
                curLocalValue[i] = value[i * N + dataNow];
            }
            // 用每个thread对应的tempOrder来判断支配关系
            if (threadIdx.x < now && dominates<T, M>(localValue, curLocalValue))
            {
                tempOrder[threadIdx.x] = order[threadIdx.x] + 1;
            }
            else
            {
                tempOrder[threadIdx.x] = 0;
            }
            __syncthreads();
            // 找到最大值，并更新order数组
            for (Int offset = curHalf; offset > 0; offset >>= 1)
            {
                if (threadIdx.x < curBegin + offset)
                {
                    tempOrder[threadIdx.x] = max(tempOrder[threadIdx.x], tempOrder[threadIdx.x + offset]);
                }
                __syncthreads();
            }
            // 更新order数组
            if (threadIdx.x == curBegin)
            {
                order[now] = tempOrder[threadIdx.x];
                // printf("order[%d] = %d\n", now, order[now]);
            }
            __syncthreads();
        }
        if (curNum >= blockSize)
            break;
    }
    __syncthreads();
    if (threadIdx.x < blockSize)
    {
        resOrder[curIdx] = order[threadIdx.x];
    }
}

// Part 2.2 - Kernel 2: Global Update
template <typename T, typename Int, int M>
__global__ void kernel_func2_1(int N, int group_size, T *value, Int *order, Int *dominator)
{
    // 当前线程在后半段里的“局部”编号
    int tid_in_back = blockIdx.x * blockDim.x + threadIdx.x;
    // 反推出全局 idx
    int half = group_size >> 1;
    int group_id    = tid_in_back / half;           // 属于第几个 group
    int lane = tid_in_back & (half - 1);            // 在 group 后半段里的第几个
    int begin       = group_id * group_size;
    int mid         = begin + half;                 // 前半段终点
    int idx         = mid + lane;                   // 真正的全局下标
    if (idx >= N)
        return;
    T curLocalValue[M];
    T localValue[M];
    Int curOrder = order[idx];
    Int curDominator = dominator[idx];
    // load data， 其中data是按列存储的
#pragma unroll
    for (int i = 0; i < M; ++i)
    {
        localValue[i] = value[i * N + idx];
    }
    // 对比前一半的解
    for (int i = begin; i < mid; i++)
    {
#pragma unroll
        for (int j = 0; j < M; ++j)
        {
            curLocalValue[j] = value[j * N + i];
        }
        if (dominates<T, M>(curLocalValue, localValue) && order[i] + 1 > curOrder)
        {
            curOrder = order[i] + 1;
            curDominator = i;
        }
    }
    order[idx] = curOrder;
    dominator[idx] = curDominator;
}


template <typename T, typename Int, int M>
__global__ void kernel_func2_2(int N, int group_size, Int now_order, T *value, Int *ori_order, Int *order, Int *dominator)
{
    // 当前线程在后半段里的“局部”编号
    int tid_in_back = blockIdx.x * blockDim.x + threadIdx.x;
    // 反推出全局 idx
    int half = group_size >> 1;
    int group_id = tid_in_back / half; // 属于第几个 group
    int lane = tid_in_back & (half - 1);     // 在 group 后半段里的第几个 & (curNum - 1)
    int begin = group_id * group_size;
    int mid = begin + half; // 前半段终点
    int idx = mid + lane;   // 真正的全局下标
    if (idx >= N || ori_order[idx] != now_order)
        return;
    T curLocalValue[M];
    T localValue[M];
    Int curOrder = order[idx];
    Int curDominator = dominator[idx];
#pragma unroll
    for (int i = 0; i < M; ++i)
    {
        localValue[i] = value[i * N + idx];
    }
    for (int i = mid; i < idx; i++)
    {
        if (curDominator >= 0 && order[i] < order[curDominator])
            continue;

#pragma unroll
        for (int j = 0; j < M; ++j)
        {
            curLocalValue[j] = value[j * N + i];
        }
        if (order[i] + 1 > curOrder && dominates<T, M>(curLocalValue, localValue))
        {
            curOrder = order[i] + 1;
            curDominator = i;
        }
    }
    order[idx] = curOrder;
    dominator[idx] = curDominator;
}


template <typename T, typename Int, int M>
void ndsort_order_cu(T *x, Int *order, int N)
{
    // first stage: block_size <= 1024 (L1 Cache = 128KB, 1024 * 32 ints)
    int block_size = 1024;
    int block_num = (N + block_size - 1) / block_size;
    kernel_func1<T, Int, M><<<block_num, block_size>>>(x, order, N);
    cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        std::cerr << "ndsort kernel_func1 launch failed: " << cudaGetErrorString(err) << "\n";
    }

    if (block_num == 1)
        return;

    // std::cout<< "into second stage\n" << std::endl;
    // second stage: block_size > 1024
    torch::Tensor d_ori_order_tensor = torch::empty({N}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    torch::Tensor d_dominator_tensor = torch::full({N}, -1, torch::dtype(torch::kInt32).device(torch::kCUDA));
    int *d_ori_order = d_ori_order_tensor.data_ptr<int>();
    int *d_dominator = d_dominator_tensor.data_ptr<int>();
    int threadsPerBlock = 1024;
    Int max_order;
    Int *d_max = nullptr; // device 上的最大值
    cudaMalloc(&d_max, sizeof(Int));
    size_t temp_bytes = 0;
    cub::DeviceReduce::Max(nullptr, temp_bytes, order, d_max, N);
    void *d_temp = nullptr;
    cudaMalloc(&d_temp, temp_bytes);
    for (int group_size = 1024 * 2; group_size < N << 1; group_size <<= 1 )
    {
        // first step: get the max_order
        cub::DeviceReduce::Max(d_temp, temp_bytes,
                               order, // 输入数组
                               d_max, // 输出最大值的 device 地址
                               N);
        cudaMemcpy(&max_order, d_max, sizeof(Int), cudaMemcpyDeviceToHost);

        // second step: every individual compare with the earlier half in parallel
        int half = group_size >> 1;
        int total_back = ((N + group_size - 1) / group_size) * half;
        block_num = (total_back + threadsPerBlock - 1) / threadsPerBlock;

        cudaMemcpy(d_ori_order, order, sizeof(Int[N]), cudaMemcpyDeviceToDevice);
        kernel_func2_1<T, Int, M><<<block_num, threadsPerBlock>>>(N, group_size, x, order, d_dominator);
        cudaDeviceSynchronize();
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            std::cerr << "kernel_func2_1 launch failed: " << cudaGetErrorString(err) << "\n";
        }

        // third step: every individual in the same order compare with the earlier ones in parallel
        for (Int now_order = 1; now_order <= max_order; now_order++)
        {
            kernel_func2_2<T, Int, M><<<block_num, threadsPerBlock>>>(N, group_size, now_order, x, d_ori_order, order, d_dominator);
            cudaDeviceSynchronize();
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess)
            {
                std::cerr << "kernel_func2_2 launch failed: " << cudaGetErrorString(err) << "\n";
            }
        }
    }
};

// recover part
// A is the sorted array, B is the index array, C is the result array
__global__ void ndsort_recover_cu(int *A, int *B, int *C, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)
    {
        C[B[i]] = A[i];
    }
}

// sort dispatcher
template <int M>
struct SortDispatcher
{
    template <typename scalar_t>
    static void run(torch::Tensor &x, torch::Tensor &temp, torch::Tensor &idx, torch::Tensor &tempIdx, int N)
    {
        ndsort_sort_cu<scalar_t, int, M>(
            x.data_ptr<scalar_t>(),
            temp.data_ptr<scalar_t>(),
            idx.data_ptr<int>(),
            tempIdx.data_ptr<int>(),
            N);
    }
};

// ordering dispatcher
template <int M>
struct OrderDispatcher
{
    template <typename scalar_t>
    static void run(torch::Tensor &x, torch::Tensor &idx, int N)
    {
        ndsort_order_cu<scalar_t, int, M>(
            x.data_ptr<scalar_t>(),
            idx.data_ptr<int>(),
            N);
    }
};

template <int... Ms>
struct DispatcherImpl;

template <int M, int... Ms>
struct DispatcherImpl<M, Ms...>
{
    template <typename scalar_t>
    static void sort_run(torch::Tensor &x, torch::Tensor &temp, torch::Tensor &idx, torch::Tensor &tempIdx, int N, int dim)
    {
        if (dim == M)
        {
            SortDispatcher<M>::template run<scalar_t>(x, temp, idx, tempIdx, N);
        }
        else
        {
            DispatcherImpl<Ms...>::template sort_run<scalar_t>(x, temp, idx, tempIdx, N, dim);
        }
    }

    template <typename scalar_t>
    static void order_run(torch::Tensor &x, torch::Tensor &idx, int N, int dim)
    {
        if (dim == M)
        {
            OrderDispatcher<M>::template run<scalar_t>(x, idx, N);
        }
        else
        {
            DispatcherImpl<Ms...>::template order_run<scalar_t>(x, idx, N, dim);
        }
    }
};

// 终止递归
template <>
struct DispatcherImpl<>
{
    template <typename scalar_t>
    static void sort_run(torch::Tensor &, torch::Tensor &, torch::Tensor &, torch::Tensor &, int, int dim)
    {
        TORCH_CHECK(false, "Unsupported sort dimension: ", dim);
    }

    template <typename scalar_t>
    static void order_run(torch::Tensor &, torch::Tensor &, int, int dim)
    {
        TORCH_CHECK(false, "Unsupported order dimension: ", dim);
    }
};

// 自动生成整数序列的Dispatcher (2~20)
struct NDSortDispatcherAll
{
    template <typename scalar_t>
    static void run(torch::Tensor &x, torch::Tensor &temp, torch::Tensor &idx, torch::Tensor &tempIdx, int N, int dim)
    {
        DispatcherImpl<2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20>::template sort_run<scalar_t>(
            x, temp, idx, tempIdx, N, dim);
    }
};

struct OrderDispatcherAll
{
    template <typename scalar_t>
    static void run(torch::Tensor &x, torch::Tensor &idx, int N, int dim)
    {
        DispatcherImpl<2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20>::template order_run<scalar_t>(
            x, idx, N, dim);
    }
};

// x: (M, N) contiguous tensor which is a transpose of the tensor to be sorted
// std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
torch::Tensor ndsort_fw_cu(torch::Tensor x)
{
    int M = x.size(0);
    int N = x.size(1);
    // malloc in PyTorch x.type()
    torch::Tensor sorted_tensor = torch::empty({M, N}, torch::dtype(x.dtype()).device(torch::kCUDA));
    torch::Tensor idx_tensor = torch::arange({N}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    torch::Tensor sorted_idx_tensor = torch::empty({N}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    // for fast dispatch
    // SortDispatcher<3>::run<float>(x, sorted_tensor, idx_tensor, sorted_idx_tensor, N);
    AT_DISPATCH_ALL_TYPES(x.scalar_type(), "ndsort_lexsort_cu", [&]
                          { NDSortDispatcherAll::run<scalar_t>(x, sorted_tensor, idx_tensor, sorted_idx_tensor, N, M); });
    // idx_tensor = torch::empty({N}, torch::dtype(torch::kInt32).device(torch::kCUDA)); // zeros
    // OrderDispatcher<3>::run<float>(sorted_tensor, idx_tensor, N);
    AT_DISPATCH_ALL_TYPES(x.scalar_type(), "ndsort_order_cu", [&]
                          { OrderDispatcherAll::run<scalar_t>(sorted_tensor, idx_tensor, N, M); });

    // 把idx中的值，纠正为对应未被排序前的x的索引
    int threads_per_block = 1024;
    int blocks = (N + threads_per_block - 1) / threads_per_block;
    torch::Tensor order = torch::empty({N}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    ndsort_recover_cu<<<blocks, threads_per_block>>>(idx_tensor.data_ptr<int>(), sorted_idx_tensor.data_ptr<int>(), order.data_ptr<int>(), N);
    // std::make_tuple(sorted_idx_tensor, idx_tensor, order);
    return order;
}