#!/usr/bin/env python
"""
Setup configuration for deepfake-detection package.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="deepfake-detection",
    version="1.0.0-alpha",
    author="Deepfake Detection Team",
    author_email="contact@example.com",
    description="Advanced deepfake detection using face edge features and ML ensemble methods",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/deepfake-detection",
    project_urls={
        "Bug Tracker": "https://github.com/yourusername/deepfake-detection/issues",
        "Documentation": "https://github.com/yourusername/deepfake-detection/blob/main/README.md",
        "Source Code": "https://github.com/yourusername/deepfake-detection",
    },
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Multimedia :: Video",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "timm>=0.9.0",
        "facenet-pytorch>=2.5.0",
        "mediapipe>=0.8.0",
        "opencv-python>=4.8.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "scipy>=1.11.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "pillow>=10.0.0",
        "tqdm>=4.66.0",
    ],
    extras_require={
        "dev": [
            "jupyter>=1.0.0",
            "jupyter-notebook>=7.0.0",
            "ipython>=8.0.0",
            "pytest>=7.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.0.0",
        ],
        "gpu": [
            "torch>=2.0.0[cuda]",
        ],
    },
    entry_points={
        "console_scripts": [
            "deepfake-preprocess=src.preprocessing.preprocess_videos:main",
            "deepfake-extract-edges=src.features.extract_face_edges:main",
            "deepfake-clean=src.preprocessing.clean_dataset:main",
            "deepfake-train-multiclass=src.training.train_multiclass_kfold:main",
            "deepfake-evaluate=src.evaluation.evaluate_multiclass:main",
        ],
    },
    keywords=[
        "deepfake",
        "detection",
        "face",
        "forensics",
        "video",
        "machine-learning",
        "deep-learning",
        "ensemble",
        "pytorch",
    ],
    include_package_data=True,
    zip_safe=False,
)
