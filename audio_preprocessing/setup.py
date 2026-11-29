from glob import glob

from setuptools import setup

pkg = "audio_preprocessing"

setup(
    name=pkg,
    version="0.1.0",
    packages=[pkg],
    install_requires=["setuptools"],
    # colcon picks its pytest runner only when setup.py declares this.
    tests_require=["pytest"],
    zip_safe=True,
    maintainer="Yohannes",
    maintainer_email="yohatad123@gmail.com",
    description="Beamforming and hum-removal front-end for Pepper's four head microphones",
    license="BSD-3-Clause",
    entry_points={
        "console_scripts": [
            "audio_preprocessing = audio_preprocessing.audio_preprocessing_application:main",
        ],
    },
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{pkg}"]),
        (f"share/{pkg}", ["package.xml"]),
        (f"share/{pkg}/launch", glob("launch/*.launch.py")),
        (f"share/{pkg}/config", glob("config/*")),
        (f"share/{pkg}/data", glob("data/*")),
    ],
)
