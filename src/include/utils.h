#include <torch/extension.h>

#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_DIM(x) TORCH_CHECK(x.dim() == 2, #x " must be 2D tensor")
#define CHECK_INPUT(x)   \
    CHECK_CUDA(x);       \
    CHECK_CONTIGUOUS(x); \
    CHECK_DIM(x)

// std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ndsort_fw_cu(
//     torch::Tensor x);

torch::Tensor ndsort_fw_cu(
    torch::Tensor x);