from setuptools import setup, find_packages

setup(
    name="comment-category-predictor",
    version="1.0.0",
    packages=find_packages(where="."),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.26.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.4.0",
        "scipy>=1.12.0",
        "lightgbm>=4.3.0",
        "joblib>=1.3.0",
        "fastapi>=0.111.0",
        "uvicorn[standard]>=0.29.0",
        "pydantic>=2.0.0",
    ],
)
