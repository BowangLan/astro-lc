"""PLD native-port contract checks; uses the prepared local benchmark datasets."""
import importlib.util
import math
import struct
import unittest
from pathlib import Path

import pld_core
from workload import _load_case

ROOT = Path(__file__).resolve().parents[5]


def bits(value):
    return struct.pack('>d', value)


class PldPortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        libraries = list((Path(__file__).parent / '.fast/lib').glob('fa_pld_core_pld_extract_core*'))
        if not libraries:
            raise RuntimeError('Run fast-anything verify and enable for PLD first')
        spec = importlib.util.spec_from_file_location('fa_pld_core_pld_extract_core', libraries[0])
        cls.native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.native)

    def test_enabled_native_dispatch(self):
        self.assertEqual(pld_core.pld_extract_core.__module__, 'fa_pld_core_pld_extract_core')

    def test_repeatable_real_outputs(self):
        for filename, order, components in [('kepler-pixels-473.json', 0, 0), ('k2-pixels-512.json', 1, 4)]:
            args = (*_load_case(ROOT / '.cache/astro-benchmark/datasets' / filename), order, components, 42)
            first = self.native.pld_extract_core(*args)
            second = self.native.pld_extract_core(*args)
            self.assertEqual(len(first[0]), len(args[0]))
            for actual, expected in zip(first, second):
                self.assertEqual([bits(v) for v in actual], [bits(v) for v in expected])
            self.assertTrue(all(math.isfinite(v) for v in first[0]))

    def test_invalid_inputs_raise_value_error(self):
        args = [[1.0], [1.0], [1.0], False, False, 1, 1, [0], [], 'Kepler', 0, 0, 42]
        cases = [(5, 0, 'dimensions'), (7, [], 'not aligned'), (7, [-1], 'out of bounds'),
                 (7, [2], 'out of bounds'), (2, [], 'matching length'), (10, -1, 'settings')]
        for index, value, message in cases:
            changed = args.copy()
            changed[index] = value
            with self.subTest(index=index, value=value), self.assertRaisesRegex(ValueError, message):
                self.native.pld_extract_core(*changed)


if __name__ == '__main__':
    unittest.main()
