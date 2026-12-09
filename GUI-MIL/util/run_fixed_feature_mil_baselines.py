from __future__ import annotations

import sys

from run_all_patient_baselines import MIL_MODELS, main


def inject_fixed_arguments() -> None:
    if "--models" in sys.argv[1:]:
        raise SystemExit("run_fixed_feature_mil_baselines.py fixes --models to the five MIL baselines")
    if "--run-name" not in sys.argv[1:]:
        sys.argv.extend(["--run-name", "mil_fixed"])
    sys.argv.extend(["--models", *MIL_MODELS])


if __name__ == "__main__":
    inject_fixed_arguments()
    main()
