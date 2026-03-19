// ==========================================
//  Non-Dominated-sort (NDSort) implementation on CUDA
//  –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
//  The code is split into three parts:
//   1) Sorting        (ndsort_sort_cu)
//   2) Ranking        (ndsort_order_cu)
//   3) Index recovery (ndsort_recover_cu)
// ==========================================

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cub/cub.cuh>
#include <iostream>
#include <type_traits>
#include <utility>
#include <array>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>
#include <stdio.h>

// ==========================================
// Helper Utilities
// ==========================================
// unpack C-style array into a tuple at compile time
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

// lexicographical comparator for zipped tuples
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
            if (aa[i] < bb[i]) return true;
            if (aa[i] > bb[i]) return false;
        }
        return aa[M - 1] < bb[M - 1];
    }
};

// ==========================================
// Part 1: Sort N multi-dimensional points by lexicographical order
// ==========================================

template <typename T, typename Int, int M>
void ndsort_sort_cu(T *x_t, T *temp_x, Int *rank, Int *temp_rank, int N)
{
    const T *xs[M];
    T *temp_xs[M];
#pragma unroll
    for (int i = 0; i < M; ++i)
    {
        xs[i] = x_t + i * N;
        temp_xs[i] = temp_x + i * N;
    }
    
    auto tuple = unpackArray([](auto... args){ return thrust::make_tuple(args...); }, xs);
    auto x_zip = thrust::make_zip_iterator(tuple);
    auto temp_tuple = unpackArray([](auto... args){ return thrust::make_tuple(args...); }, temp_xs);
    auto temp_x_zip = thrust::make_zip_iterator(temp_tuple);

    size_t temp_storage_bytes = 0;
    cub::DeviceMergeSort::SortPairsCopy(nullptr, temp_storage_bytes, x_zip, rank, temp_x_zip, temp_rank, N, LexCompare<T, M>());

    torch::Tensor temp_storage = torch::empty({(long)temp_storage_bytes}, torch::dtype(torch::kUInt8).device(torch::kCUDA));
    void *d_temp_storage = temp_storage.data_ptr();

    cub::DeviceMergeSort::SortPairsCopy(d_temp_storage, temp_storage_bytes, x_zip, rank, temp_x_zip, temp_rank, N, LexCompare<T, M>());
}

// ==========================================
// Device helper: true if vector a dominates vector b
// ==========================================

template <typename T, int M>
__device__ inline bool dominates(const T *a, const T *b)
{
    // A dominates B if A <= B for all and A < B for at least one
    bool all = true, any = false;
#pragma unroll
    for (int i = 0; i < M; i++)
    {
        bool smaller = a[i] < b[i];
        bool smaller_equal = a[i] <= b[i];
        any = any | smaller;
        all = all & smaller_equal;
    }
    return all & any;
}

// Part 2.1 
// Kernel 1: intra-block ranking
// 负责计算每个 Block 内部的 Rank （每个block内最多1024个点）
template <typename T, typename Int, int M>
__global__ void kernel_block_rank(T *value, Int *order, int N)
{
    int blockBegin = blockIdx.x * 1024;
    int blockEnd = min(blockBegin + 1024, N);
    int blockSize = blockEnd - blockBegin;
    int curIdx = blockBegin + threadIdx.x;

    __shared__ unsigned short tempOrder[1024];
    __shared__ unsigned short order_shm[1024];
    
    order_shm[threadIdx.x] = 0;
    tempOrder[threadIdx.x] = 0;
    __syncthreads();

    if (curIdx >= N) return;

    T localValue[M];
#pragma unroll
    for (int i = 0; i < M; ++i) localValue[i] = value[i * N + curIdx];

    // --- Block Sort Logic ---
    // Warp - level reduction
    T curLocalValue[M];
    int num = 1;
    while (true)
    {
        // 确定当前循环的参数
        int curNum = 1u << num;
        num++;
        int curHalf = curNum >> 1;
        int laneId = threadIdx.x & 0x1f; // 确定当前线程的laneId
        int innerId = laneId & (curNum - 1); // 组内的id
        int groupBeginId = laneId - innerId;
        int groupMidId = groupBeginId + curHalf;
        int groupEndId = groupBeginId + curNum;

        for (int now = groupMidId; now < groupEndId; ++now)
        {
            // 加载数据
#pragma unroll
            for (int i = 0; i < M; ++i)
                curLocalValue[i] = __shfl_sync(0xffffffff, localValue[i], now);

            // 用每个thread对应的tempOrder来判断支配关系
            if (innerId < now && dominates<T, M>(localValue, curLocalValue))
                tempOrder[threadIdx.x] = order_shm[threadIdx.x] + 1;
            else
                tempOrder[threadIdx.x] = 0;

            __syncthreads();

            // 找到最大值，并更新order数组
            for (int offset = curHalf; offset > 0; offset >>= 1)
            {
                if (innerId < groupBeginId + offset)
                    tempOrder[threadIdx.x] = max(tempOrder[threadIdx.x], tempOrder[threadIdx.x + offset]);
                __syncthreads();
            }
            // 更新order数组
            if (innerId == groupBeginId)
            {
                int idx = threadIdx.x - laneId + now; 
                order_shm[idx] = tempOrder[threadIdx.x];
            }
            __syncthreads();
        }
        if (curNum >= 32 || curNum >= blockSize) break;
    }
    
    // wrap 间的排序
    while (true)
    {
        int curNum = 1u << num;
        num++;
        int curBegin = threadIdx.x - (threadIdx.x & (curNum - 1));
        int curHalf = curNum >> 1;
        int curMid = curBegin + curHalf;
        int curEnd = curBegin + curNum;

        for (int now = curMid; now < curEnd; ++now)
        {
            int dataNow = min(now + blockBegin, N - 1);
#pragma unroll
            for (int i = 0; i < M; ++i) curLocalValue[i] = value[i * N + dataNow]; 

            if (threadIdx.x < now && dominates<T, M>(localValue, curLocalValue))
                tempOrder[threadIdx.x] = order_shm[threadIdx.x] + 1;
            else
                tempOrder[threadIdx.x] = 0;
            
            __syncthreads();
            for (int offset = curHalf; offset > 0; offset >>= 1)
            {
                if (threadIdx.x < curBegin + offset)
                    tempOrder[threadIdx.x] = max(tempOrder[threadIdx.x], tempOrder[threadIdx.x + offset]);
                __syncthreads();
            }
            if (threadIdx.x == curBegin) order_shm[now] = tempOrder[threadIdx.x];
            __syncthreads();
        }
        if (curNum >= blockSize) break;
    }

    __syncthreads();
    if (threadIdx.x < blockSize)
    {
        order[curIdx] = order_shm[threadIdx.x];
    }
}

// Kernel 2: Global Update
// 关键点：所有线程必须执行相同次数的 Tile 加载循环，保证 __syncthreads() 不死锁
template <typename T, typename Int, int M>
__global__ void kernel_global_update(T *value, Int *order, int *changed_flag, int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int blockEndIdx = (blockIdx.x + 1) * blockDim.x; // 当前组的最大全局索引

    // Load current particle data
    T myValue[M];
    Int myRank = 0;
    Int oldRank = 0;
    
    if (idx < N) {
        #pragma unroll
        for (int k = 0; k < M; ++k) myValue[k] = value[k * N + idx];
        myRank = order[idx];
        oldRank = myRank;
    }

    const int TILE_SIZE = 64; 
    __shared__ T tileValue[M][TILE_SIZE];
    __shared__ Int tileRank[TILE_SIZE];

    // 循环条件必须对 Block 内所有线程一致。我们直接循环到 N。
    // 虽然有些线程其实不需要看后面的数据，但为了同步必须陪跑。
    // 效率影响很小，因为 N 通常不大，且 Shared Mem 加载很快。
    for (int base = 0; base < N; base += TILE_SIZE)
    {
        if (base >= blockEndIdx) break; // 如果Tile的起始位置超出了本Block所有线程的范围，则跳过
        // 1. Load Tile (Cooperative loading)
        int tile_idx = base + threadIdx.x;
        if (tile_idx < N)
        {
            #pragma unroll
            for(int k=0; k<M; ++k) tileValue[k][threadIdx.x] = value[k * N + tile_idx];
            tileRank[threadIdx.x] = order[tile_idx];
        }
        __syncthreads(); // 这里的 Sync 是安全的，因为所有线程都在循环里

        // 2. Compute
        // 只有当 idx 有效，并且 base 在 idx 之前时才需要计算
        // (因为数据已按第一维度排序，我们只需检查之前的元素)
        if (idx < N && base < idx) 
        {
            int limit = min(TILE_SIZE, idx - base); // 只比较 tile 中 idx 之前的元素
            // 如果 base + TILE_SIZE < idx，limit 就是 TILE_SIZE (256)
            // 如果 idx 落在当前 tile 中，limit 就是 idx - base (只比前面的)
            
            for (int j = 0; j < limit; ++j)
            {
                // Pruning: if potential dominator's rank is not high enough to push me up, skip.
                if (tileRank[j] >= myRank)
                {
                    bool all = true, any = false;
                    #pragma unroll
                    for(int k=0; k<M; ++k) {
                        T val_j = tileValue[k][j]; // Access from Shared Memory
                        T val_i = myValue[k];      // Access from Register
                        if (val_j < val_i) any = true;
                        if (val_j > val_i) all = false;
                    }
                    
                    if (all && any) 
                    {
                        if (tileRank[j] + 1 > myRank) {
                            myRank = tileRank[j] + 1;
                        }
                    }
                }
            }
        }
        __syncthreads(); // Barrier for next load
    }

    if (idx < N && myRank > oldRank)
    {
        order[idx] = myRank;
        *changed_flag = 1; 
    }
}

template <typename T, typename Int, int M>
void ndsort_order_cu(T *x, Int *order, int N)
{
    // Stage 1: Block Init
    int block_size = 1024;
    int block_num = (N + block_size - 1) / block_size;
    kernel_block_rank<T, Int, M><<<block_num, block_size>>>(x, order, N);
    
    if (N <= 1024) return; 

    // Stage 2: Global Iterative Fix
    torch::Tensor changed_tensor = torch::zeros({1}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    int *d_changed = changed_tensor.data_ptr<int>();
    
    int update_block_size = 64; 
    int update_grid_size = (N + update_block_size - 1) / update_block_size;

    int max_iter = N; 
    for (int i = 0; i < max_iter; ++i)
    {
        cudaMemset(d_changed, 0, sizeof(int));
        kernel_global_update<T, Int, M><<<update_grid_size, update_block_size>>>(x, order, d_changed, N);
        
        int h_changed = 0;
        cudaMemcpy(&h_changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost);
        if (h_changed == 0) break;
    }
}

// ==========================================
// Part 4 & 5: Recovery and Dispatch
// ==========================================

__global__ void ndsort_recover_cu(int *A, int *B, int *C, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) C[B[i]] = A[i];
}

template <int M>
struct SortDispatcher {
    template <typename scalar_t>
    static void run(torch::Tensor &x, torch::Tensor &temp, torch::Tensor &idx, torch::Tensor &tempIdx, int N) {
        ndsort_sort_cu<scalar_t, int, M>(x.data_ptr<scalar_t>(), temp.data_ptr<scalar_t>(), idx.data_ptr<int>(), tempIdx.data_ptr<int>(), N);
    }
};

template <int M>
struct OrderDispatcher {
    template <typename scalar_t>
    static void run(torch::Tensor &x, torch::Tensor &idx, int N) {
        ndsort_order_cu<scalar_t, int, M>(x.data_ptr<scalar_t>(), idx.data_ptr<int>(), N);
    }
};

template <int... Ms> struct DispatcherImpl;
template <int M, int... Ms>
struct DispatcherImpl<M, Ms...> {
    template <typename scalar_t>
    static void sort_run(torch::Tensor &x, torch::Tensor &temp, torch::Tensor &idx, torch::Tensor &tempIdx, int N, int dim) {
        if (dim == M) SortDispatcher<M>::template run<scalar_t>(x, temp, idx, tempIdx, N);
        else DispatcherImpl<Ms...>::template sort_run<scalar_t>(x, temp, idx, tempIdx, N, dim);
    }
    template <typename scalar_t>
    static void order_run(torch::Tensor &x, torch::Tensor &idx, int N, int dim) {
        if (dim == M) OrderDispatcher<M>::template run<scalar_t>(x, idx, N);
        else DispatcherImpl<Ms...>::template order_run<scalar_t>(x, idx, N, dim);
    }
};
template <> struct DispatcherImpl<> {
    template <typename scalar_t> static void sort_run(torch::Tensor &, torch::Tensor &, torch::Tensor &, torch::Tensor &, int, int) { TORCH_CHECK(false, "Unsupported dim"); }
    template <typename scalar_t> static void order_run(torch::Tensor &, torch::Tensor &, int, int) { TORCH_CHECK(false, "Unsupported dim"); }
};

struct NDSortDispatcherAll {
    template <typename scalar_t>
    static void run(torch::Tensor &x, torch::Tensor &temp, torch::Tensor &idx, torch::Tensor &tempIdx, int N, int dim) {
        DispatcherImpl<2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20>::template sort_run<scalar_t>(x, temp, idx, tempIdx, N, dim);
    }
};

struct OrderDispatcherAll {
    template <typename scalar_t>
    static void run(torch::Tensor &x, torch::Tensor &idx, int N, int dim) {
        DispatcherImpl<2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20>::template order_run<scalar_t>(x, idx, N, dim);
    }
};

torch::Tensor ndsort_fw_cu(torch::Tensor x)
{
    int M = x.size(0);
    int N = x.size(1);
    torch::Tensor sorted_tensor = torch::empty({M, N}, torch::dtype(x.dtype()).device(torch::kCUDA));
    torch::Tensor idx_tensor = torch::arange({N}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    torch::Tensor sorted_idx_tensor = torch::empty({N}, torch::dtype(torch::kInt32).device(torch::kCUDA));

    AT_DISPATCH_ALL_TYPES(x.scalar_type(), "ndsort_lexsort_cu", [&] { 
        NDSortDispatcherAll::run<scalar_t>(x, sorted_tensor, idx_tensor, sorted_idx_tensor, N, M); 
    });
    
    torch::Tensor rank_tensor = torch::zeros({N}, torch::dtype(torch::kInt32).device(torch::kCUDA));

    AT_DISPATCH_ALL_TYPES(x.scalar_type(), "ndsort_order_cu", [&] { 
        OrderDispatcherAll::run<scalar_t>(sorted_tensor, rank_tensor, N, M); 
    });

    int threads_per_block = 1024;
    int blocks = (N + threads_per_block - 1) / threads_per_block;
    torch::Tensor final_order = torch::empty({N}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    
    ndsort_recover_cu<<<blocks, threads_per_block>>>(rank_tensor.data_ptr<int>(), sorted_idx_tensor.data_ptr<int>(), final_order.data_ptr<int>(), N);
    
    return final_order;
}