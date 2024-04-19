from setuptools import find_packages, setup
from pathlib import Path

project_root_dir = Path(__file__).parent.resolve()
with open(project_root_dir / "requirements.txt", "r", encoding="utf-8") as _file:
    INSTALL_REQUIRES = _file.read().splitlines()
    
setup(
    name='trackline',
    packages=find_packages(),
    version='0.0.1',
    description='Trackline',
    install_requires=INSTALL_REQUIRES,
    author='quadbio',
    license='MIT',
)
