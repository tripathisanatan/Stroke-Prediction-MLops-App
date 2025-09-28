from setuptools import find_packages, setup
import os

def get_requirements(file_path: str):
    """Return list of requirements from requirements.txt"""
    requirements = []
    if os.path.exists(file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as file_obj:
                requirements = file_obj.readlines()
                requirements = [req.strip() for req in requirements if req.strip()]
                # Remove -e . if present
                if '-e .' in requirements:
                    requirements.remove('-e .')
        except Exception as e:
            print(f"Error reading requirements.txt: {e}")
            # Fallback to hardcoded requirements
            return [
                'pandas>=1.5.0',
                'numpy>=1.24.0',
                'scikit-learn>=1.2.0',
                'matplotlib>=3.7.0',
                'seaborn>=0.12.0',
                'Flask>=2.2.0',
                'mlflow>=2.2.0',
                'xgboost>=1.7.0',
                'boto3>=1.26.0'
            ]
    else:
        # Fallback requirements if file doesn't exist
        requirements = [
            'pandas>=1.5.0',
            'numpy>=1.24.0',
            'scikit-learn>=1.2.0',
            'matplotlib>=3.7.0',
            'seaborn>=0.12.0',
            'Flask>=2.2.0',
            'mlflow>=2.2.0',
            'xgboost>=1.7.0',
            'boto3>=1.26.0'
        ]
    
    return requirements

setup(
    name='src',
    version='0.0.1',
    author='Sanatan Tripathi',
    author_email='tripathisanatan3@gmail.com',
    description='Stroke Prediction ML Pipeline',
    packages=find_packages(),
    install_requires=get_requirements('requirements.txt'),
    python_requires='>=3.8',
)