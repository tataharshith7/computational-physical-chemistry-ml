import unittest
from unittest.mock import patch
from .backend import select


class BackendTests(unittest.TestCase):
    def test_cpu_only(self):
        with patch.dict('os.environ', {'M14_DEVICE':'gpu'}, clear=True):
            self.assertEqual(select(), dict(device_type='cpu', num_threads=8))

    def test_lower_limit(self):
        with patch.dict('os.environ', M14_THREADS='2'):
            self.assertEqual(select()['num_threads'], 2)

    def test_bad_limit(self):
        with patch.dict('os.environ', M14_THREADS='9'):
            with self.assertRaises(ValueError):
                select()
