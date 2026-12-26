from __future__ import annotations

import sys


def main() -> None:
    task = None
    argv = sys.argv[1:]
    for i, arg in enumerate(argv):
        if arg == "--task" and i + 1 < len(argv):
            task = argv[i + 1].lower()
    if task is not None:
        argv = [a for j, a in enumerate(argv)
                if a != "--task" and j != argv.index("--task") + 1]

    if task in ("t1", "t2", "t1t2"):
        from .pipeline import main as t1t2_main
        sys.argv = [sys.argv[0]] + argv
        t1t2_main()
        return

    from .t5_pipeline import main as t5_main
    t5_main(argv)


if __name__ == "__main__":
    main()
