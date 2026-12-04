"""Grading logic shipped into the Modal image (see modal_grade.py)."""

import importlib.util
import sys
import tempfile
from pathlib import Path

import yaml


def grade_one(cases_root: str, case: str, source: str) -> dict:
    case_dir = Path(cases_root) / case
    task = yaml.safe_load((case_dir / "task.yml").read_text())
    tmp = Path(tempfile.mkdtemp())
    for name in ("reference.py", "task.py"):
        (tmp / name).write_text((case_dir / name).read_text())
    (tmp / "submission.py").write_text(source)
    sys.path.insert(0, str(tmp))
    spec = importlib.util.spec_from_file_location("reference", tmp / "reference.py")
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    spec2 = importlib.util.spec_from_file_location("submission", tmp / "submission.py")
    submission = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(submission)
    passed = 0
    for t in task["tests"]:
        try:
            if reference.check_implementation(submission.custom_kernel, t):
                passed += 1
        except Exception:
            pass
    return {
        "case": case,
        "all_pass": passed == len(task["tests"]),
        "n_pass": passed,
        "n_tests": len(task["tests"]),
    }
