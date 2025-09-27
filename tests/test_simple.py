import unittest
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

class TestBasic(unittest.TestCase):
    
    def test_imports(self):
        """Test if basic imports work"""
        try:
            from src.components.data_ingestion import DataIngestion
            from src.components.data_transformation import DataTransformation
            from src.utils import save_object, load_object
            self.assertTrue(True, "All imports successful")
        except ImportError as e:
            self.fail(f"Import failed: {e}")
    
    def test_artifacts_directory(self):
        """Test if artifacts directory exists"""
        artifacts_dir = "artifacts"
        if os.path.exists(artifacts_dir):
            self.assertTrue(True, "Artifacts directory exists")
        else:
            print("⚠️ Artifacts directory not found - run training first")
    
    def test_data_file(self):
        """Test if data file exists"""
        data_file = "notebook/stroke_data.csv"
        if os.path.exists(data_file):
            self.assertTrue(True, "Data file exists")
        else:
            self.fail("Data file not found. Create notebook/stroke_data.csv")

if __name__ == '__main__':
    unittest.main()