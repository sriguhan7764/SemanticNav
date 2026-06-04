from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [
        line.strip()
        for line in fh
        if line.strip() and not line.startswith("#") and not line.startswith("# Optional")
    ]

# Core requirements (always needed)
install_requires = [
    "langchain>=0.1.0",
    "langchain-core>=0.1.0",
    "langchain-openai>=0.0.5",
    "openai>=1.0.0",
    "networkx>=3.0",
    "numpy>=1.24.0",
    "scipy>=1.10.0",
    "shapely>=2.0.0",
    "pyquaternion>=0.9.9",
    "Pillow>=10.0.0",
    "matplotlib>=3.7.0",
    "pyyaml>=6.0",
    "tqdm>=4.65.0",
    "pydantic>=2.0.0",
]

extras_require = {
    "vision": [
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "transformers>=4.35.0",
        "opencv-python>=4.8.0",
    ],
    "simulation": [
        "habitat-sim>=0.2.5",
    ],
    "ros2": [
        # rclpy must be installed via apt in a ROS2 environment
        # pip install does not provide it
    ],
    "dev": [
        "pytest>=7.0.0",
        "pytest-cov>=4.0.0",
        "black>=23.0.0",
        "isort>=5.12.0",
        "flake8>=6.0.0",
        "mypy>=1.0.0",
    ],
    "all": [
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "transformers>=4.35.0",
        "opencv-python>=4.8.0",
    ],
}

setup(
    name="semanticnav",
    version="0.1.0",
    author="SemanticNav Authors",
    author_email="semanticnav@example.com",
    description="LLM-based spatial reasoning with topological maps for language-guided indoor navigation",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/example/semanticnav",
    packages=find_packages(exclude=["tests*", "scripts*", "ros2*"]),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Robotics",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.9",
    install_requires=install_requires,
    extras_require=extras_require,
    entry_points={
        "console_scripts": [
            "semanticnav-run=scripts.run_navigation:main",
            "semanticnav-eval=scripts.eval_r2r:main",
            "semanticnav-build-map=scripts.build_map:main",
            "semanticnav-visualize=scripts.visualize_trajectory:main",
        ],
    },
    include_package_data=True,
    package_data={
        "semanticnav": ["configs/*.yaml"],
    },
)
