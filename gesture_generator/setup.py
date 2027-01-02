from glob import glob

from setuptools import setup

pkg = "gesture_generator"

setup(
    name=pkg,
    version="0.1.0",
    packages=[pkg],
    install_requires=["setuptools"],
    # colcon runs pytest only when setup.py declares it (see text_to_speech/setup.py)
    tests_require=["pytest"],
    zip_safe=True,
    maintainer="DEC Project",
    maintainer_email="dec-pepper-tour@andrew.cmu.edu",
    description="Co-speech gestures from the speech audio (EMAGE), retargeted onto Pepper",
    license="BSD-3-Clause",
    # The node runs in its own virtual environment: a launcher script, not an entry point
    scripts=["scripts/gesture_generator"],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{pkg}"]),
        (f"share/{pkg}", ["package.xml"]),
        (f"share/{pkg}/launch", glob("launch/*.launch.py")),
        (f"share/{pkg}/config", glob("config/*")),
    ],
)
