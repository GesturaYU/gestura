# Contributing

How the team works in this repository.

## Setup

Use Python 3.13 (3.11 is the minimum). On Windows, cued sessions need 3.13 or newer, because Python 3.12 gives `host_monotonic_ns` in 15 ms steps (see the reader README).

Create a virtual environment in the repository folder and install the packages you need:

| Work | Command |
|---|---|
| Recording, dataset, evaluation, tests and the setup application prototype | `python -m pip install -r requirements.txt` |
| Model training (from-scratch model, Mantis) | `python -m pip install -r requirements-models.txt` |

`requirements-models.txt` includes `requirements.txt` and adds `torch` and `mantis-tsfm`. The recording computers do not need it.

Notes on PyTorch:

- On Windows and macOS, the `torch` package from PyPI is the CPU build.
- On Linux, the PyPI package also installs the CUDA libraries (several GB). For a CPU-only setup, install the pinned version from the CPU index first, then the file:

  ```
  python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
  python -m pip install -r requirements-models.txt
  ```

- To train on a GPU, install the CUDA build of the same `torch` version first, then the file. The CUDA build of `torch` 2.15.0 is on the `cu132` index (`cu130` stops at 2.14.x). Without this step, pip replaces a CUDA build with the CPU build from PyPI:

  ```
  python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
  python -m pip install -r requirements-models.txt
  ```

- `torch` 2.15.0 has macOS packages for Apple Silicon only, not for Intel Macs.

Package versions of new dependencies are pinned. `pandas` stays below 3.0 because `mantis-tsfm` 1.1.0 requires `pandas<3.0`.

## Continuous integration

Every pull request to `main` runs the tests with GitHub Actions ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)): `python -m pytest -rs` with Python 3.13 on Linux, Windows and macOS. The result appears in the checks of the pull request, and the workflow can also be started by hand from the Actions tab.

- The `pytest` job installs `requirements.txt` only. On Linux it also installs the Qt system libraries, and Qt runs without a display (`QT_QPA_PLATFORM=offscreen`).
- No test needs a real receiver: the reader and recording tests use fake serial ports. A test that needs a specific operating system is skipped with a reason, not failed (`pytest.mark.skipif(..., reason=...)`), for example the pseudo-terminal test on Windows and the drive-letter tests on Linux and macOS. `-rs` prints these reasons in the log.
- A second job, `models`, runs on Linux and Windows: it installs torch 2.15.0 (CPU build) and `requirements-models.txt` and runs `tests/models` and `tests/runtime`. The `pytest` job does not install them, so tests that need them must skip when the packages are missing, for example with `pytest.importorskip("torch")`. A new test outside these two folders that needs torch must also be added to the command of the `models` job, otherwise no job runs it. Tests that need the real Mantis weights still skip.
- Fix a failing run before you request a review.

## Workflow: GitHub Flow

- `main` always works. Nobody pushes to it directly; the ruleset on `main` rejects direct pushes.
- Every change belongs to a Jira issue. Create one branch per issue from the latest `main`:

  ```
  git checkout main
  git pull
  git checkout -b story/GES-12-recording-script
  ```

- When the work is ready, push the branch and open a pull request into `main`.
- After at least one approval, the author merges the pull request. Do not delete the merged branch on GitHub: the course uses the branches for evaluation.

## Branch names

```
<type>/GES-<number>-<short-description>
```

- `<type>` follows the Jira issue type: `story`, `task` or `bug`.
- The short description is in English and lowercase, with words separated by hyphens.

Examples: `story/GES-12-recording-script`, `task/GES-13-update-readme`, `bug/GES-14-fix-port-detection`.

## Commit messages

```
GES-<number>: <summary>
```

- Start with the Jira key, followed by a colon.
- Write the summary in one line, in English and in the imperative: "Add", "Fix", "Update".

Example: `GES-12: Add recording script`

The Jira key in branch names, commits and pull request titles links the work to the issue in Jira.

## Pull requests and review

- The title starts with the Jira key, like a commit message: `GES-12: Add recording script`.
- The description says what changed, why, and what the reviewer should check.
- The tests must pass in CI (see Continuous integration) before merging.
- At least one approval from another team member is required before merging. You cannot approve your own pull request.
- Review comments and answers stay on the pull request, not in chat, so the discussion stays with the code.
- In Jira, move the issue to In Progress when you start, to In Review when the pull request is opened, and to Done after it is merged.

## Other rules

- Changes to shared setup files (`requirements*.txt`) go to `main` first in a small pull request, before the stories that need them. Update your branch from `main` before requesting a review.
- Never commit recordings or participant data. They go under `data/`, which is in `.gitignore`. The repository is public.
- Everything in the repository (code, comments, documents, commit messages) is written in English.
