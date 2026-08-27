"""
Setup script for Railway Event Detection package.

Install with: pip install -e .
"""

from setuptools import setup, find_packages
import os

# Read README for long description
here = os.path.abspath(os.path.dirname(__file__))
try:
    with open(os.path.join(here, 'README.md'), encoding='utf-8') as f:
        long_description = f.read()
except FileNotFoundError:
    long_description = "Railway Event Detection using Machine Learning"

# Read runtime requirements. Lines starting with '-r' are include directives
# for pip and are not valid requirement specifiers, so they are skipped.
try:
    with open(os.path.join(here, 'requirements.txt'), encoding='utf-8') as f:
        requirements = [
            line.strip() for line in f
            if line.strip()
            and not line.startswith('#')
            and not line.startswith('-')
        ]
except FileNotFoundError:
    requirements = [
        'numpy>=1.21.0',
        'pandas>=1.3.0',
        'scipy>=1.7.0',
        'scikit-learn>=1.2,<1.8',
        'xgboost>=1.5.0',
        'matplotlib>=3.6.0',
        'seaborn>=0.12.0',
        'tqdm>=4.62.0',
    ]

setup(
    name='railway-event-detection',
    version='1.0.0',
    author='Mohammad Adoul Amin',
    author_email='mohammed.amin.adoul@associated.ltu.se',
    description='Machine learning framework for railway infrastructure event detection',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/AminAI-eng/railway-event-detection',
    project_urls={
        'Paper': 'https://doi.org/10.1016/j.treng.2025.100414',
        'Source': 'https://github.com/AminAI-eng/railway-event-detection',
        'Bug Reports': 'https://github.com/AminAI-eng/railway-event-detection/issues',
    },
    packages=find_packages(),
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'Intended Audience :: Developers',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Scientific/Engineering :: Information Analysis',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
        'Operating System :: OS Independent',
    ],
    keywords=[
        'railway', 'vibration', 'machine learning', 'event detection',
        'infrastructure monitoring', 'classification', 'feature selection',
        'condition monitoring', 'predictive maintenance'
    ],
    python_requires='>=3.8',
    install_requires=requirements,
    extras_require={
        'dev': [
            'pytest>=7.0.0',
            'pytest-cov>=3.0.0',
            'black>=22.0.0',
            'flake8>=4.0.0',
            'isort>=5.10.0',
            'jupyter>=1.0.0',
            'ipykernel>=6.0.0',
        ],
    },
    entry_points={
        'console_scripts': [
            'railway-detect=src.main:main',
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
