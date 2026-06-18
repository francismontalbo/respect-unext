"""Export a ResPECT-UNeXt model summary."""

from pathlib import Path

from respect_unext.architecture import write_respect_unext_reference_summary


def main():
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    txt, js = write_respect_unext_reference_summary(
        text_path=out_dir / "respect_unext_model_summary.txt",
        json_path=out_dir / "respect_unext_model_summary.json",
    )
    print(txt)
    print(js)


if __name__ == "__main__":
    main()
