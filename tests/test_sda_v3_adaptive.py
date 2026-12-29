"""Run the adaptive regression suite in both unittest discovery and V3 CI."""
from importlib.util import find_spec
import shutil
import sys
import unittest


def load_tests(loader, tests, pattern):
    if (not sys.platform.startswith('linux') or not shutil.which('g++')
            or any(find_spec(name) is None for name in ('pandas', 'scipy'))):
        raise unittest.SkipTest('Adaptive research tests require Linux, g++, pandas and scipy')
    for module in ('test_model', 'test_stream', 'revision.test_report', 'revision.test_replication'):
        tests.addTests(loader.loadTestsFromName('research.adaptive.' + module))
    return tests
