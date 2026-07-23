"""Strategy XVI.

Date: 2025-11-25
Author: Midnight Sun Team #24 - MSXVI
Group: Strategy_XVI
"""

if __package__:
    from .gui import main
else:  # pragma: no cover - supports running from simulation/
    from gui import main

if __name__ == "__main__":
    main()
