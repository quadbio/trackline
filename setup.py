from setuptools import setup
from pathlib import Path

project_root_dir = Path(__file__).parent.resolve()
with open(project_root_dir / "requirements.txt", "r", encoding="utf-8") as _file:
    INSTALL_REQUIRES = _file.read().splitlines()

setup(
    name="trackline",
    packages=["trackline", "trackline.measurements", "trackline.HMM", "trackline.analysis"],
    package_dir={
        "trackline": "trackline",
        "trackline.measurements": "trackline/00_measurements",
        "trackline.HMM": "trackline/01_HMM",
        "trackline.analysis": "trackline/02_clustering",
    },
    version="0.0.1",
    description="Trackline",
    install_requires=INSTALL_REQUIRES,
    author="quadbio",
    license="MIT",
)
