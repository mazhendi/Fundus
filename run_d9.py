"""Train only D9 and compare it with completed D6, D7 and D8 validation runs."""

from run_d7 import main

if __name__ == "__main__":
    main(target="d9", description=__doc__)
