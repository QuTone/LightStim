# Publishing LightStim

Only maintainers run [Publish distributions](../.github/workflows/release.yml).
A push to `main` prepares a candidate. Creating a tag does not upload anything.

## Configure the two destinations

1. Configure the GitHub environments `testpypi` and `pypi` with required
   reviewers. Restrict the former to the protected `main` branch and the
   latter to protected release tags such as `v1.0.0`. Review the tag rules
   and who can create tags before enabling publication.
2. Configure a [Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
   for `lightstim` separately on TestPyPI and PyPI. Use owner `QuTone`,
   repository `LightStim`, workflow filename `release.yml`, and the matching
   environment name on each index. For a new project, use a pending publisher.
   Confirm that the intended maintainers can administer both projects.
3. Keep upload credentials out of CI. Only the environment-gated upload job
   can request an OIDC token. It receives the selected artifact by ID and
   runs the publisher without checking out or executing the project.

## Freeze the candidate

1. Review the changelog, citation, package version, supported platforms,
   example outputs and versioned links before merging. Include a release
   date only if confirmed before the build. Check that the version and
   filenames are unused on both indexes.
2. After merge, wait for a successful [CI](../.github/workflows/ci.yml)
   **push** run on `main`. Record the commit SHA and the numeric run ID
   from the Actions URL. The `distributions` artifact contains one sdist
   and three CPython wheels built from it for Linux x86-64.
3. Download that artifact, inspect its contents and compare the SHA-256
   values with the build log. Confirm all licenses, examples and native
   modules are present. Review everything intended for public distribution.
   Use a clean checkout of the same commit with submodules initialized.
   Extract the artifact into an empty `dist/` and run the checks below
   with Python 3.11, 3.12 and 3.13 available on Linux.

```bash
python3.12 -m pip install twine
python3.12 -m twine check --strict dist/*
python3.12 .github/scripts/check_dist.py
bash .github/scripts/test_packages.sh
```

The install checks create fresh environments and run the
[evaluation examples](api/evaluation.md) from outside the checkout.
They also exercise the minimum Stim, Sinter and PyMatching versions and a
source install with both compilers disabled.

## Rehearse and publish

1. With approval, manually run **Publish distributions** on `main` with
   `index=testpypi` and the recorded `ci_run_id`. Check the commit, file
   inventory and hashes before approving the `testpypi` deployment.
2. Wait for the verification job. It compares every published filename and
   SHA-256 with the candidate, checks for yanked files and tests a fresh
   CPython 3.12 installation. It resolves dependencies separately, then
   installs LightStim from the selected index alone with the exact wheel
   hash. Both the memory and physical T examples must pass.
3. Once approved for release, tag **that commit** with `v` followed by the
   package version. Manually run **Publish distributions** on this tag with
   `index=pypi` and the **same CI run ID**. Before production approval the
   workflow repeats the TestPyPI checks. Confirm the artifact ID and hashes
   match the rehearsal. Approve the `pypi` deployment only after review.
4. Wait for the same checks against PyPI. Inspect the PyPI page, links,
   citation and default installation. Record both release run URLs, the tag,
   the commit and the hashes with the release notes.

## Announce the published version

1. After PyPI verification, publish a GitHub Release from the **existing**
   production tag. Select **Set as latest release** for a new stable version.
   Link to the PyPI version, a reproducible example and migration guidance.
2. Check that the repository sidebar and `/releases/latest` show the intended
   version. The package workflow uploads to the package index only.
3. Update the README, installation guide and changelog on `main` to reflect
   availability. Keep the published tag and artifacts unchanged. PyPI uses
   the packaged `docs/pypi.md` for its project description.

## If a check fails

Stop before the next deployment. For a failed post-upload verification, check
index availability and compare the published files before retrying only the
failed verification job. A partial upload requires explicit reconciliation.
Do not blindly retry publication, delete a version or move a published tag.
A rebuild can change hashes even for the same commit. If the candidate
changes after rehearsal, plan a fresh version and repeat the checks before
publishing. Retain the original CI artifact through both deployments.
