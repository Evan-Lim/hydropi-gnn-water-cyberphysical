"""End-to-end runner executing all four experiments and regenerating manuscript figures."""

from src.exp1_batadal_cyber import run_experiment_1
from src.exp2_battledim_leak import run_experiment_2
from src.exp3_joint_cyber_physical import run_experiments_3_and_4
from src.generate_figures import main as generate_figures


def main() -> None:
    run_experiment_1()
    run_experiment_2()
    run_experiments_3_and_4()
    generate_figures()
    print("All experiments and figures completed successfully.")


if __name__ == "__main__":
    main()
