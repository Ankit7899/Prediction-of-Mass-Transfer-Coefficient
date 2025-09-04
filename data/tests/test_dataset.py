import unittest
from data.dataset import generate_synthetic_kla_data

class TestDataset(unittest.TestCase):
    def test_generate_synthetic_kla_data(self):
        df = generate_synthetic_kla_data(100)
        self.assertEqual(len(df), 100)
        self.assertIn('kLa', df.columns)
        self.assertTrue((df['kLa'] > 0).all())

if __name__ == "__main__":
    unittest.main()
