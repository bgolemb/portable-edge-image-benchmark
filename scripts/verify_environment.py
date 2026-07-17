"""Print and validate the project's Python environment."""

import importlib
import platform
import sys
from importlib.metadata import PackageNotFoundError, version


REQUIRED_PYTHON = (3, 11)

REQUIRED_PACKAGES = {
    "numpy": "numpy",
    "onnx": "onnx",
    "onnxruntime": "onnxruntime",
    "onnxscript": "onnxscript",
    "pillow": "PIL",
    "torch": "torch",
    "torchvision": "torchvision",
}


def check_python_version() -> bool:
    """Return whether the active Python version matches the project version."""
    current = sys.version_info[:2]

    if current != REQUIRED_PYTHON:
        print(
            f"Expected Python {REQUIRED_PYTHON[0]}.{REQUIRED_PYTHON[1]}, "
            f"but found {current[0]}.{current[1]}.",
            file=sys.stderr,
        )
        return False

    return True


def check_package(distribution_name: str, import_name: str) -> bool:
    """Import one dependency and print its installed version."""
    try:
        importlib.import_module(import_name)
        installed_version = version(distribution_name)
    except (ImportError, PackageNotFoundError) as exc:
        print(f"{distribution_name:<15} FAILED: {exc}", file=sys.stderr)
        return False

    print(f"{distribution_name:<15} {installed_version}")
    return True


def main() -> int:
    """Run the environment checks and return a shell exit code."""
    print(f"Python:       {platform.python_version()}")
    print(f"Interpreter:  {sys.executable}")
    print(f"Architecture: {platform.machine()}")
    print()

    all_checks_passed = check_python_version()

    for distribution_name, import_name in REQUIRED_PACKAGES.items():
        package_passed = check_package(distribution_name, import_name)
        all_checks_passed = package_passed and all_checks_passed

    if not all_checks_passed:
        print("\nEnvironment verification failed.", file=sys.stderr)
        return 1

    print("\nEnvironment verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())