# Upload the repository to GitHub without a ChatGPT connector

Target: `https://github.com/ChiaraPolo/galaxy-super-resolution.git`

## Initial push from a local terminal

1. Download the prepared ZIP and extract it. Open a terminal in the folder
   containing `README.md` (the **repository root**).
2. Install Git if not already available and configure your Git identity.
3. Run:

```bash
git init
git branch -M main
git add .
git status
git commit -m "Initial research-code release"
git remote add origin https://github.com/ChiaraPolo/galaxy-super-resolution.git
git push -u origin main
```

If the GitHub repository was created with an initial README/commit, the remote
is not empty. In that case do **not** force-push: first fetch/reconcile the
remote history or use a clean empty repository instead.

Authentication for HTTPS pushes normally uses Git Credential Manager, GitHub
CLI, or a personal access token, **not your GitHub account password**.

## Subsequent updates

After changing files locally, use `git status`, `git add`, `git commit` and
`git push` to publish a new version. Do not upload intermediate large
checkpoints/dataset files: `.gitignore` excludes the usual directories and
weights, but always check `git status` before committing.

## Before making it public

Keep the repository private until author credit, licensing, dataset usage
conditions, and cross-environment reproducibility have been checked. See
[`PUBLICATION_CHECKLIST.md`](PUBLICATION_CHECKLIST.md).
