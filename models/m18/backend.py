import os
from functools import lru_cache


def threads():
    n = int(os.getenv('M18_THREADS', '8'))
    if not 1 <= n <= 8:
        raise ValueError('M18_THREADS must be 1 to 8')
    return n


@lru_cache(None)
def device():
    import torch
    torch.set_num_threads(threads())
    requested = os.getenv('M18_DEVICE', 'cpu').lower()
    if requested == 'cpu':
        return 'cpu'
    if requested not in ('auto', 'xpu'):
        raise ValueError('M18_DEVICE must be cpu, auto or xpu')
    try:
        if not hasattr(torch, 'xpu') or not torch.xpu.is_available():
            raise RuntimeError('XPU unavailable')
        with torch.enable_grad():
            layer = torch.nn.Linear(4, 1, device='xpu')
            opt = torch.optim.AdamW(layer.parameters(), foreach=False)
            torch.sin(layer(torch.ones(2, 4, device='xpu'))).square().mean().backward()
            opt.step()
            torch.xpu.synchronize()
        print(torch.xpu.get_device_name(0), flush=True)
        return 'xpu'
    except Exception as exc:
        if requested == 'xpu':
            raise RuntimeError('XPU probe failed. Use M18_DEVICE=cpu') from exc
        print('XPU probe failed, using CPU:', exc, flush=True)
        return 'cpu'
