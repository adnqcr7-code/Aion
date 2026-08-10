import os
print('PJRT_DEVICE:', os.environ.get('PJRT_DEVICE', '<unset>'))
try:
    import torch
    print('PyTorch:', torch.__version__)
    print('CUDA available:', torch.cuda.is_available())
    if torch.cuda.is_available():
        print('CUDA device:', torch.cuda.get_device_name(0))
except Exception as e:
    print('PyTorch check failed:', repr(e))
try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr
    print('torch_xla:', getattr(torch_xla, '__version__', '<unknown>'))
    print('XLA device:', xm.xla_device())
    print('XLA device count:', xr.global_runtime_device_count())
except Exception as e:
    print('torch_xla check failed:', repr(e))
