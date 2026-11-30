import struct
import unittest
from win_affinity import performance_mask


def record(cpu, efficiency, group=0, size=32, core=None):
    data = bytearray(size)
    struct.pack_into('<II', data, 0, size, 0)
    struct.pack_into('<H', data, 12, group)
    data[14], data[15], data[18] = cpu, cpu if core is None else core, efficiency
    return data


class AffinityTests(unittest.TestCase):
    def test_interleaved_hybrid_cores(self):
        data = b''.join(record(i, int(i in (0, 1, 6, 7, 8, 9, 18, 19))) for i in range(20))
        self.assertEqual(performance_mask(data, (1 << 20) - 1), 0xc03c3)

    def test_allowed_cpus_and_variable_records(self):
        data = record(0, 1, size=40) + record(1, 0) + record(2, 1)
        self.assertEqual(performance_mask(data, 6), 4)
        self.assertEqual(performance_mask(data, 2), 2)

    def test_four_distinct_performance_cores(self):
        fast = (0, 1, 6, 7, 8, 9, 18, 19)
        data = b''.join(record(i, int(i in fast), core=i // 2) for i in range(20))
        self.assertEqual(performance_mask(data, (1 << 20) - 1, 4), 0x40141)

    def test_limited_affinity_uses_available_siblings_and_core_classes(self):
        data = record(0, 1) + record(1, 1, core=0) + record(2, 0)
        self.assertEqual(performance_mask(data, 6, 4), 6)
        with self.assertRaises(ValueError):
            performance_mask(b'', 7, 4)

    def test_homogeneous_and_unknown_records(self):
        data = struct.pack('<II', 8, 99) + record(0, 0) + record(1, 0)
        self.assertEqual(performance_mask(data, 3), 3)

    def test_other_groups_and_no_records(self):
        self.assertEqual(performance_mask(record(0, 3, group=1), 7), 7)
        self.assertEqual(performance_mask(b'', 7), 7)

    def test_bad_record(self):
        with self.assertRaises(ValueError):
            performance_mask(struct.pack('<II', 0, 0), 1)


if __name__ == '__main__':
    unittest.main()
