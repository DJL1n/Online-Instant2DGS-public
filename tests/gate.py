"""Single process for both clean and compute-sanitizer runs."""

import runpy
from tests import regression, api

regression.full()
api.compare()
for check in ("posecheck", "ncheck", "sparsecheck"):
    runpy.run_module("tests." + check, run_name="__main__")
