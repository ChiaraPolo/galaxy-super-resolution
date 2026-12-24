# Update the existing GitHub repository (Windows PowerShell)

The repository already exists at <https://github.com/ChiaraPolo/galaxy-super-resolution>.
You do **not** need to run `git init`, `git remote add`, or configure your identity again.

1. Download the reviewed ZIP and extract it. Open the **inner** `galaxy-super-resolution` folder in File Explorer. Copy its contents (including hidden `.gitignore` and `.gitattributes`) into the **existing local repository** (the folder already containing `.git`, `README.md`, and `scripts/`), choosing **Replace files in destination** when asked. Do not copy the new folder as a nested subfolder. **Never delete your existing `.git` directory.**
2. In File Explorer, open the existing repository folder, click its address bar, type `powershell`, and press Enter. Run:

```powershell
git status --short
git add -A
git commit -m "Review and document complete research code"
git push
```

`git status --short` is a safeguard: review the paths before committing. Existing model/data outputs should not appear; `.gitignore` excludes common directories. If Git says there is *nothing to commit*, it means the files already match the latest commit. If there is a merge or push error, stop and inspect it rather than using `--force`.

Optionally install and run tests in a Python environment:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

The Python dependencies can require substantial downloads. A full scientific re-run still requires obtaining the original dataset and retraining or recovering the frozen model checkpoints.
