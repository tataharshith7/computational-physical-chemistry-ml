from . import run_lasso as runner
from models.panel_eval import run

if __name__ == "__main__":
    run(runner, runner.PROCESSED / "external")
