import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
def test_matmul_cpu_gpu_match():
    torch.manual_seed(0)

    A = torch.rand(256, 512, dtype=torch.float32, device="cpu")
    B = torch.rand(512, 128, dtype=torch.float32, device="cpu")
    cpu_res = A @ B

    a_gpu = A.to("cuda")
    b_gpu = B.to("cuda")
    gpu_res = a_gpu @ b_gpu
    assert gpu_res.device.type == "cuda"
    gpu_res_to_cpu = gpu_res.to("cpu")
    torch.testing.assert_close(cpu_res, gpu_res_to_cpu, rtol=1e-4, atol=1e-4)
