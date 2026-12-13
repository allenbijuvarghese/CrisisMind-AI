import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tests.test_multi_agent import run_multi_agent_tests

if __name__ == "__main__":
    run_multi_agent_tests()
