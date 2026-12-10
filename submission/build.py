"""Rebuild the two-file Canvas ZIP for the signed Project 2 submission."""
import argparse
import hashlib
import io
from pathlib import Path
import zipfile


REPORT_NAME = "Few-Shot-Anomaly-Detection_Yin-Ming_Liu-Jingyao.pdf"
DEMO_NAME = "anomaly_demo.zip"
PACKAGE_NAME = "AIAA3201_Project2_Yin_Ming_Liu_Jingyao.zip"
REPORT_SHA = "388eb5395b7429925b3deb459d093080668c22f6f3766d6ba937798f1280dec4"
DEMO_SHA = "165c277df854a427e2f3035d2a6c773d78e16b816fdb42e674324608d844d948"
PACKAGE_SHA = "a5b122f6a4e36a76631278f736da5c18379c7ccbb5ff4b6786ba2e8685ee5e0b"


def verified_bytes(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}; expected {expected}")
    return data


def build(demo_path: Path, output_dir: Path) -> Path:
    report = verified_bytes(Path(__file__).resolve().parents[1] / "report/main.pdf", REPORT_SHA)
    demo = verified_bytes(demo_path, DEMO_SHA)
    with zipfile.ZipFile(io.BytesIO(demo)) as inner:
        damaged = inner.testzip()
        if damaged is not None:
            raise ValueError(f"Damaged demo member: {damaged}")

    # Preserve the original submission metadata across operating systems.
    members = [
        (REPORT_NAME, (2026, 12, 8, 21, 39, 12), report),
        (DEMO_NAME, (2026, 12, 8, 21, 25, 0), demo),
    ]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, timestamp, data in members:
            info = zipfile.ZipInfo(name, timestamp)
            info.create_system = 0
            info.external_attr = 0o100666 << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_STORED)
    with zipfile.ZipFile(buffer) as archive:
        if archive.namelist() != [REPORT_NAME, DEMO_NAME] or archive.testzip() is not None:
            raise ValueError("Submission ZIP failed its two-member integrity check")
    packaged = buffer.getvalue()
    if hashlib.sha256(packaged).hexdigest() != PACKAGE_SHA:
        raise ValueError("Generated ZIP differs from the verified course submission")

    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / PACKAGE_NAME
    try:
        output = destination.open("xb")
    except FileExistsError:
        verified_bytes(destination, PACKAGE_SHA)
    else:
        try:
            with output:
                output.write(packaged)
        except BaseException:
            destination.unlink()
            raise
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", required=True, type=Path, help="Local copy of the released anomaly_demo.zip")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for the combined submission ZIP")
    args = parser.parse_args()
    try:
        path = build(args.demo, args.output_dir)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Submission build failed: {exc}\n")
    print(f"{PACKAGE_SHA}  {path}")


if __name__ == "__main__":
    main()
