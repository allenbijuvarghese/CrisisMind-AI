"""
CrisisMind AI - Unified Test Runner
Runs all automated verification, multi-agent, and benchmark test suites.

Usage:
  python run_tests.py              # Runs all test suites
  python run_tests.py --agents     # Runs multi-agent suite
  python run_tests.py --benchmark  # Runs allocation benchmark suite
  python run_tests.py --workflow   # Runs zero-API workflow suite
"""

import os
import sys

# Auto-switch to project virtual environment (venv) if invoked with system Python
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_VENV_PYTHON = os.path.join(_BASE_DIR, "venv", "Scripts", "python.exe")
if os.path.exists(_VENV_PYTHON) and os.path.normcase(sys.executable) != os.path.normcase(_VENV_PYTHON):
    import subprocess
    try:
        sys.exit(subprocess.call([_VENV_PYTHON] + sys.argv))
    except KeyboardInterrupt:
        sys.exit(0)

import argparse

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from tests.test_multi_agent import run_multi_agent_tests
from tests.test_allocation_benchmark import run_tests as run_alloc_tests
from tests.test_workflow import run_tests as run_workflow_tests

def main():
    parser = argparse.ArgumentParser(description="CrisisMind AI Test Suite Runner")
    parser.add_argument("--agents", action="store_true", help="Run Multi-Agent Verification Suite")
    parser.add_argument("--benchmark", action="store_true", help="Run Allocation Benchmark Suite")
    parser.add_argument("--workflow", action="store_true", help="Run Zero-API Workflow Suite")
    args = parser.parse_args()

    run_all = not (args.agents or args.benchmark or args.workflow)

    if args.agents or run_all:
        run_multi_agent_tests()

    if args.benchmark or run_all:
        run_alloc_tests()

    if args.workflow or run_all:
        run_workflow_tests()

if __name__ == "__main__":
    main()
