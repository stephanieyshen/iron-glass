# Mac setup (Apple Silicon)

One-time setup for coding on Iron Glass: VS Code, Git, and Python.
Every command goes in the **Terminal** app (or VS Code's built-in terminal).
Takes about 20 minutes.

## 1. Homebrew, Git, Python, GitHub CLI

Homebrew is the Mac package manager. Skip this line if `brew --version` already works.

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

At the end it prints two "Next steps" commands (`echo ... >> ~/.zprofile` and `eval ...`). Run them.

```bash
brew install git python@3.12 gh
git --version && python3.12 --version && gh --version
```

(The Python that ships with macOS is 3.9, too old for this project. Use `python3.12`.)

## 2. Tell Git who you are, and log in to GitHub

```bash
git config --global user.name  "Your Name"
git config --global user.email "the-email-on-your-github-account"
git config --global init.defaultBranch main

gh auth login
```

For `gh auth login` pick: **GitHub.com**, **HTTPS**, **Yes** (authenticate Git), **Login with a web browser**.
After this, `git push` just works with no passwords or tokens.

## 3. VS Code

1. Download from https://code.visualstudio.com and drag it into Applications.
2. Open it, press `Cmd+Shift+P`, type **Shell Command: Install 'code' command in PATH**, press Enter.
   Now `code .` in a terminal opens that folder in VS Code.
3. Extensions (left sidebar, the four-squares icon): install **Python** (Microsoft).
   The repo also suggests it when you open it.

## 4. Get the code

```bash
mkdir -p ~/code && cd ~/code
git clone https://github.com/stephanieyshen/iron-glass.git
cd iron-glass
code .
```

## 5. Python environment

In VS Code's terminal (`` Ctrl+` ``), inside the `iron-glass` folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # prompt now starts with (.venv)
pip install -r requirements.txt
pip install -e .
pytest                             # all tests should pass
```

VS Code picks up `.venv` automatically (see `.vscode/settings.json`). New
terminals in VS Code activate it for you. In a plain Terminal window, run
`source .venv/bin/activate` each time.

## 6. Try the detector

```bash
python scripts/detect_images.py --demo   # no camera needed; look in out/
python scripts/make_markers.py           # print out/markers/*.png at 100% scale
python scripts/live.py --lens-mm 30      # live camera
```

The first `live.py` run asks for camera access. If the window is black, open
**System Settings > Privacy & Security > Camera**, turn on **Visual Studio Code**
(or **Terminal**), then quit and reopen it. Use `--camera 1` for a USB camera.

## 7. Commit and push (you choose the message)

Either in VS Code's **Source Control** panel (branch icon on the left): review
the changes, type your message in the box, click **Commit**, then **Sync / Push**.

Or in the terminal:

```bash
git status                       # see what changed
git add -A                       # stage everything (the .gitignore keeps data/out/.venv out)
git commit -m "your message here"
git push -u origin main          # -u only needed the first time
```

Later pushes are just `git push`. Pull teammates' work with `git pull` before you start.

If your team prefers branches and pull requests:

```bash
git switch -c cv-tip-detector
git add -A && git commit -m "your message"
git push -u origin cv-tip-detector    # then open the PR link it prints
```
