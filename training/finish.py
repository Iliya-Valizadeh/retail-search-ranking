"""Shrink the chosen models, build the demo files, and only then open the closed test.

Stops before the closed test if the shrunk model lost too much on the practice queries.

Run: python training/finish.py --student student_2_layers --teacher big_deberta --teacher-text full
"""

from __future__ import annotations

import json
import subprocess
import sys

from practice import HERE, OUT

ALLOWED_LOSS = 0.01


def step(*args: str) -> None:
    print("run", *args, flush=True)
    subprocess.run([sys.executable, *args], cwd=HERE, check=True)


def main() -> None:
    choice = sys.argv[1:]
    student = choice[choice.index("--student") + 1]
    step("shrink.py", "--student", student)
    lost = -json.loads((OUT / "shrink.json").read_text())["shrunk_minus_full"]["gap"]
    if lost > ALLOWED_LOSS:
        raise SystemExit(f"The shrunk model lost {lost} on practice. The closed test stays closed.")
    step("make_catalogue.py")
    step("baseline.py")
    step("expected.py", str(OUT))
    step("final_test.py", *choice, "--rehearse")  # same code on the practice queries, to catch bugs first
    step("final_test.py", *choice)
    step("catalogue.py", "--role", "closed_test")


if __name__ == "__main__":
    main()
