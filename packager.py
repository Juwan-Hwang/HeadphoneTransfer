"""
HTFC Package Exporter Module
Packages compilation outputs into a standardized, shareable .htfc bundle (ZIP archive).
"""

import os
import zipfile
import shutil


def create_htfc_package(output_dir: str, package_name: str | None = None) -> str:
    """
    Create a standardized .htfc bundle containing all artifacts and manifest.
    
    Files included:
    - metadata.json (as manifest.json)
    - transfer_filter.wav
    - config.txt
    - transfer.csv
    - verification.csv
    - verification_dense.csv
    - report.png
    """
    if package_name is None:
        package_name = "transfer_bundle.htfc"
    elif not package_name.endswith(".htfc"):
        package_name += ".htfc"

    package_path = os.path.join(output_dir, package_name)

    files_to_pack = [
        ("metadata.json", "manifest.json"),
        ("transfer_filter.wav", "transfer_filter.wav"),
        ("config.txt", "config.txt"),
        ("transfer.csv", "transfer.csv"),
        ("verification.csv", "verification.csv"),
        ("verification_dense.csv", "verification_dense.csv"),
        ("report.png", "report.png"),
    ]

    with zipfile.ZipFile(package_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for src_name, arc_name in files_to_pack:
            src_path = os.path.join(output_dir, src_name)
            if os.path.exists(src_path):
                zf.write(src_path, arcname=arc_name)

    return package_path
