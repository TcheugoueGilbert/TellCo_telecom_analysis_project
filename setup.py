from setuptools import find_packages, setup

setup(
    name="tellco-telecom-analysis",
    version="1.0.0",
    description="User overview, engagement, experience and satisfaction analytics for TellCo xDR data",
    packages=find_packages(include=["src", "src.*", "dashboard", "dashboard.*"]),
    install_requires=[
        "pandas>=2.0",
        "numpy>=1.24",
        "scikit-learn>=1.3",
        "sqlalchemy>=2.0",
        "streamlit>=1.25",
        "plotly>=5.15",
        "matplotlib>=3.7",
        "mlflow>=2.4",
        "python-dotenv>=1.0",
        "psutil>=5.9",
        "pyyaml>=6.0",
    ],
    extras_require={
        "postgres": ["psycopg2-binary>=2.9"],
        "mysql": ["pymysql>=1.1"],
        "dev": ["pytest>=7.4", "pytest-cov>=4.1", "black", "isort", "flake8"],
    },
    entry_points={"console_scripts": ["tellco-pipeline=src.cli:main"]},
    python_requires=">=3.9",
)
