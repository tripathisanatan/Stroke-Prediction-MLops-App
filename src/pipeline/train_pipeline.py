import os
import sys

# Add the project root to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

if __name__ == "__main__":
    print("="*50)
    print("🚀 STROKE PREDICTION TRAINING PIPELINE STARTED")
    print("="*50)

    try:
        # Step 1: Data Ingestion
        print("\n📥 Step 1: Starting Data Ingestion...")
        data_ingestion = DataIngestion()
        train_data_path, test_data_path = data_ingestion.initiate_data_ingestion()
        print("✅ Data Ingestion Completed!")

        # Step 2: Data Transformation
        print("\n🔄 Step 2: Starting Data Transformation...")
        data_transformation = DataTransformation()
        train_arr, test_arr, _ = data_transformation.initiate_data_transformation(train_data_path, test_data_path)
        print("✅ Data Transformation Completed!")

        # Step 3: Model Training
        print("\n🤖 Step 3: Starting Model Training...")
        model_trainer = ModelTrainer()
        score = model_trainer.initiate_model_trainer(train_arr, test_arr)
        
        print("="*50)
        print(f"🎉 TRAINING COMPLETED SUCCESSFULLY!")
        print(f"🏆 Best Model ROC-AUC Score: {score:.4f}")
        print("📁 Model saved in artifacts/model.pkl")
        print("📁 Preprocessor saved in artifacts/preprocessor.pkl")
        print("="*50)
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        print("Please check the error message above and fix the issue.")
        import traceback
        traceback.print_exc()