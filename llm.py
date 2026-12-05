#!/usr/bin/env python3
"""Run the DeepSeek Colab CLI from a checkout."""

import sys


if __name__ == "__main__":
    if sys.version_info < (3, 9):
        sys.exit("llm.py needs Python 3.9 or newer (this is %d.%d)" % sys.version_info[:2])

    from deepseek_colab.cli import main

    main()
