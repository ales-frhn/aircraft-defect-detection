from setuptools import setup, find_packages

setup(
    name="aircraft-defect-detection",
    version="1.0.0",
    description="Real-time aircraft structural defect detection using YOLOv8",
    author="Your Name",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "ultralytics>=8.2.0",
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "opencv-python>=4.8.0",
        "numpy>=1.24.0",
        "Pillow>=10.0.0",
        "streamlit>=1.28.0",
        "roboflow>=1.1.0",
        "scikit-learn>=1.3.0",
        "albumentations>=1.3.0",
    ],
)
