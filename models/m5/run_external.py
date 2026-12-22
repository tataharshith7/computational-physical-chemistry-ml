from . import run_pls as runner
from models.external_eval import run

if __name__ == '__main__':
    print('Intel XPU:', runner.require_xpu())
    runner.torch.set_num_threads(1)
    run(runner, runner.PROCESSED/'external')
