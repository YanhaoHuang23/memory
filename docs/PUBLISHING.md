# Publishing to GitHub

The release ZIP contains a single `memory/` directory and excludes datasets,
checkpoints, backups, local agent settings, and Git metadata. A separate local
Git checkout can be used directly, or extract the ZIP into a fresh directory.
Keep the private original backup outside the public repository.

Create an empty GitHub repository named `memory` (or another name). Do not add a
GitHub-generated license that conflicts with the included CBCR terms.
From the extracted release directory:

```bash
git init
git add .
git diff --cached --stat
git commit -m "Initial NeuroMem research release"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/memory.git
git push -u origin main
```

If using the prepared standalone Git checkout, it already has a `main` branch
and staged files: review `git diff --cached --stat`, then start with the commit
command above. Set your Git author name/email if Git requests them.

Use the description: “Persistent online token memory for EmT EEG research
models (CBCR non-commercial license).” Before publishing new results, record
your own full training validation and preserve the third-party notices.
