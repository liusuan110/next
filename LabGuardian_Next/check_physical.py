"""Run the packaged single-photo fixtures and confirm zero network requests."""
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.physical_rc.prepare import SmokeReader, predict
from labguardian.contact_verifier import readers


def main():
    repo = Path(__file__).resolve().parent.parent
    model_inputs = repo / "local_assets" / "agent_data" / "physical_boards"
    if not (model_inputs / "manifest.json").is_file():
        raise SystemExit("Unpack the separately shared local_assets first. See ASSETS.md.")
    kernels, _ = readers(jumpers=True)
    with TemporaryDirectory(prefix="labguardian-physical-") as directory:
        output = Path(directory)
        for case in ("B12", "B14"):
            result = predict(model_inputs, case, output / case, SmokeReader())
            if result["status"] != "finished" or result["network_requests"] != 0 or result["electrical"] is None:
                raise RuntimeError(f"Physical fixture failed for {case}")
            print(f"{case}: calibration, tool loop and compilation passed, network requests 0")
    print(f"{len(kernels)} RGB/geometry kernels import successfully")


if __name__ == "__main__":
    main()
