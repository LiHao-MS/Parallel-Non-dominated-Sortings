#include <iostream>
#include <vector>

// ndsort_cuda.h
#ifndef NDSORT_CUDA_H
#define NDSORT_CUDA_H

struct Individual {
    std::vector<int> values; // D维属性值
    int order = 0;           // 初始化排序等级
    int id;                  // 原始索引
    int dominator;           // 支配者ID
    bool done;               // order更新标志
};

void printPopulation(int num, int dim, float *value, int *order);

void computeOrders(int num, int dim, float *d_value, int *d_order);

void computeOrders_test(int num, int dim, float *h_value, int *h_order);

#endif