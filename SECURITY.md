# Security & Code Signing Policy

## Reporting a Vulnerability

If you discover a security vulnerability in **Lucid Machines**, **Polysom Studio**, or the **`kcx` CLI**, please report it privately to:

- **Email:** `contact@lucidmachines.co` (or `founder@lucidmachines.co`)

Please include reproduction steps, affected version/commit, and impact. We will acknowledge reports within 72 hours and coordinate a fix before public disclosure.

---

## Release Integrity & Build Provenance

All official releases of Lucid Machines (`PolysomStudioSetup.exe`, portable bundles, Python wheels, and research PDFs) are built reproducibly in GitHub Actions from tagged commits on `lucid-machines/LucidMachines` via [`.github/workflows/release.yml`](.github/workflows/release.yml).

Users can verify downloaded artifacts using:
1. **SHA-256 checksums:** Compare against `SHA256SUMS.txt` attached to each GitHub Release.
2. **GitHub Sigstore Build Provenance Attestations:**
   ```bash
   gh attestation verify PolysomStudioSetup.exe -R lucid-machines/LucidMachines
   ```
3. **PyPI Trusted Publishing:** Python packages (`lucid-machines`) are published directly from GitHub Actions OIDC without long-lived API tokens.

---

## Code Signing Policy (SignPath Foundation)

Free code signing is requested / provided by [SignPath.io](https://signpath.io/), with certificates by the [SignPath Foundation](https://signpath.org/).

- **Author / Maintainer & Approver:** Yash Bhardwaj (`founder@lucidmachines.co`)
- **Committers & Reviewers:** Repository maintainers of `lucid-machines/LucidMachines`
- **Build System:** GitHub Actions (`.github/workflows/release.yml`) from public git tags on `main` only
- **Privacy Policy:** Polysom Studio and `kcx` run locally on the user's machine and do **not** transmit prompts, model weights, telemetry, or personal data to Lucid Machines servers. Network requests occur only when the user explicitly downloads models (Hugging Face / Ollama), checks for updates, or configures their own external API provider key.
