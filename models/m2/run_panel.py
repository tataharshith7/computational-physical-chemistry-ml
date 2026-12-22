from . import run_ridge as runner
from models.panel_eval import run

if __name__ == "__main__":
    run(runner, runner.PROCESSED / "external")
