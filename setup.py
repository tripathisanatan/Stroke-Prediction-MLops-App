from setuptools import find_packages, setup
import os

def get_requirements(file_path: str):
    """Return list of requirements from requirements.txt"""
    requirements = []
    if os.path.exists(file_path):
        with open(file_path) as file_obj:
            requirements = file_obj.readlines()
            requirements = [req.replace("\n", "") for req in requirements]
            # Remove -e . if present
            if '-e .' in requirements:
                requirements.remove('-e .')
    return requirements

setup(
    name='src',
    version='0.0.1',
    author='Sanatan Tripathi',
    author_email='tripathisanatan3.com',
    description='Stroke Prediction ML Pipeline',
    packages=find_packages(),
    install_requires=get_requirements('requirements.txt') if os.path.exists('requirements.txt') else [
        'pandas>=1.5.0',
        'numpy>=1.24.0',
        'scikit-learn>=1.2.0',
        'matplotlib>=3.7.0',
        'seaborn>=0.12.0',
        'Flask>=2.2.0',
        'mlflow>=2.2.0',
        'xgboost>=1.7.0',
    ],
    python_requires='>=3.8',
)