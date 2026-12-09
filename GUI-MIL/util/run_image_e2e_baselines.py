from __future__ import annotations

import sys

from run_all_patient_baselines import IMAGE_MODELS, main


def inject_fixed_arguments() -> None:
    if "--models" in sys.argv[1:]:
        raise SystemExit("run_image_e2e_baselines.py fixes --models to the five image baselines")
    if "--run-name" not in sys.argv[1:]:
        sys.argv.extend(["--run-name", "image_e2e"])
    sys.argv.extend(["--models", *IMAGE_MODELS])


if __name__ == "__main__":
    inject_fixed_arguments()
    main()
