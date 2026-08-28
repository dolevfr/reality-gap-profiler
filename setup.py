"""Compatibility shim for Ubuntu environments with pre-PEP-621 setuptools."""

from setuptools import find_packages, setup


setup(
    name="reality-gap-profiler",
    version="0.2.0",
    package_dir={"": "src"},
    packages=find_packages("src"),
    entry_points={"console_scripts": ["reality-gap=reality_gap.cli:main"]},
)
