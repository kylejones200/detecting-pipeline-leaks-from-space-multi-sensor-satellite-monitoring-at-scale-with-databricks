"""Allow ``python -m pipeline_leaks``."""

from pipeline_leaks.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
