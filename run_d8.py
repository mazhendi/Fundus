"""Train only D8 and compare it with completed D6 and D7 validation runs."""

from run_d7 import main

if __name__ == "__main__":
    main(target="d8", description=__doc__)
