#!/usr/bin/env python3
"""Generate winget manifests for the Polysom Studio Windows installer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

PACKAGE_IDENTIFIER = "LucidMachines.PolysomStudio"
MANIFEST_VERSION = "1.6.0"
REPO_URL = "https://github.com/lucid-machines/LucidMachines"


def _quote(value: str) -> str:
    return json.dumps(value)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def render_manifests(version: str, installer_url: str, installer_sha256: str) -> dict[str, str]:
    tag = f"v{version}"
    version_yaml = "\n".join(
        [
            f"PackageIdentifier: {PACKAGE_IDENTIFIER}",
            f"PackageVersion: {version}",
            "DefaultLocale: en-US",
            "ManifestType: version",
            f"ManifestVersion: {MANIFEST_VERSION}",
            "",
        ]
    )
    installer_yaml = "\n".join(
        [
            f"PackageIdentifier: {PACKAGE_IDENTIFIER}",
            f"PackageVersion: {version}",
            "InstallerType: inno",
            "Scope: user",
            "InstallModes:",
            "  - interactive",
            "  - silent",
            "  - silentWithProgress",
            "UpgradeBehavior: install",
            "InstallerSwitches:",
            '  Silent: "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART"',
            '  SilentWithProgress: "/SILENT /SUPPRESSMSGBOXES /NORESTART"',
            "Installers:",
            "  - Architecture: x64",
            f"    InstallerUrl: {installer_url}",
            f"    InstallerSha256: {installer_sha256}",
            "ManifestType: installer",
            f"ManifestVersion: {MANIFEST_VERSION}",
            "",
        ]
    )
    locale_yaml = "\n".join(
        [
            f"PackageIdentifier: {PACKAGE_IDENTIFIER}",
            f"PackageVersion: {version}",
            "PackageLocale: en-US",
            f"Publisher: {_quote('Lucid Machines')}",
            "PublisherUrl: https://lucidmachines.co",
            "PublisherSupportUrl: https://github.com/lucid-machines/LucidMachines/issues",
            f"Author: {_quote('Lucid Machines')}",
            f"PackageName: {_quote('Polysom Studio')}",
            f"PackageUrl: {REPO_URL}",
            "License: Apache-2.0",
            f"LicenseUrl: {REPO_URL}/blob/main/LICENSE",
            f"Copyright: {_quote('Copyright (c) 2026 Lucid Machines')}",
            "ShortDescription: Local workbench for training, evaluating, and running Lucid Machines models",
            (
                "Description: Polysom Studio provides a native Windows desktop workspace for managing "
                "datasets, running training jobs, evaluating checkpoints, and serving Lucid Machines models "
                "locally with an integrated Python engine."
            ),
            "Tags:",
            "  - ai",
            "  - llm",
            "  - machine-learning",
            "  - studio",
            "  - pytorch",
            f"ReleaseNotesUrl: {REPO_URL}/releases/tag/{tag}",
            "ManifestType: defaultLocale",
            f"ManifestVersion: {MANIFEST_VERSION}",
            "",
        ]
    )
    return {
        f"{PACKAGE_IDENTIFIER}.yaml": version_yaml,
        f"{PACKAGE_IDENTIFIER}.installer.yaml": installer_yaml,
        f"{PACKAGE_IDENTIFIER}.locale.en-US.yaml": locale_yaml,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="Package version, e.g. 1.1.1")
    parser.add_argument("--installer", required=True, type=Path, help="Path to PolysomStudioSetup.exe")
    parser.add_argument("--installer-url", default="", help="Override the release download URL")
    parser.add_argument("--sha256", default="", help="Override the installer SHA-256 (uppercase hex)")
    parser.add_argument("--output-root", required=True, type=Path, help="Directory for generated YAML manifests")
    args = parser.parse_args()

    if not args.installer.is_file():
        parser.error(f"installer not found: {args.installer}")
    installer_url = args.installer_url or (
        f"{REPO_URL}/releases/download/v{args.version}/{args.installer.name}"
    )
    installer_sha256 = (args.sha256 or file_sha256(args.installer)).upper()
    manifests = render_manifests(args.version, installer_url, installer_sha256)
    args.output_root.mkdir(parents=True, exist_ok=True)
    for name, text in manifests.items():
        (args.output_root / name).write_text(text, encoding="utf-8", newline="\n")
        print(f"[winget] wrote {args.output_root / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
