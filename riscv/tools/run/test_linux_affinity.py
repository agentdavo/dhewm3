from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from linux_affinity import host_cpus


class AffinityTests(unittest.TestCase):
    @patch('linux_affinity.os.sched_getaffinity', create=True, return_value={1, 4, 5, 6, 7, 9})
    def test_automatic_selection_respects_cpuset_and_skips_siblings(self, _):
        with tempfile.TemporaryDirectory() as tmp:
            topology = Path(tmp)
            for cpu, siblings in [(1, '0-1'), (4, '4,9'), (5, '5'), (6, '6'), (7, '7'), (9, '4,9')]:
                directory = topology / f'cpu{cpu}' / 'topology'
                directory.mkdir(parents=True)
                (directory / 'thread_siblings_list').write_text(siblings + '\n')
            self.assertEqual(host_cpus(topology=topology), [1, 4, 5, 6])
            with patch('linux_affinity.os.sched_getaffinity', return_value={1, 4, 9}):
                self.assertEqual(host_cpus(topology=topology), [1, 4])

    @patch('linux_affinity.os.sched_getaffinity', create=True, return_value={1, 4, 9})
    def test_explicit_selection_stays_within_launcher_affinity(self, _):
        self.assertEqual(host_cpus('9,1'), [9, 1])
        self.assertEqual(host_cpus('all'), [1, 4, 9])
        with self.assertRaises(ValueError):
            host_cpus('1,2')
