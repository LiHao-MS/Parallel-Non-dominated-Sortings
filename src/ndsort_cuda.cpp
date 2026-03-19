#include "utils.h"
#include <torch/extension.h>

// std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
torch::Tensor ndsort_cuda(
    torch::Tensor x)
{
    CHECK_INPUT(x);
    return ndsort_fw_cu(x);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("ndsort_cuda", &ndsort_cuda);
}