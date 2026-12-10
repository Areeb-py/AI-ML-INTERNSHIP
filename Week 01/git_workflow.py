"""The everyday Git workflow, run for real in a temporary repository.

Nothing here touches your own repositories: everything happens in a temporary
folder that is deleted at the end.
"""
import subprocess
import tempfile
from pathlib import Path


def git(*args, cwd):
    # A throwaway name and email, so your own Git identity is not used
    command = ["git", "-c", "user.name=Student", "-c", "user.email=student@example.com", *args]
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    print(f"$ git {' '.join(args)}")
    output = (result.stdout + result.stderr).strip()
    if output:
        print("    " + output.replace("\n", "\n    "))
    return result


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
    repo = Path(folder)

    # 1. Create a repository and make the first commit
    git("init", "-q", "-b", "main", cwd=repo)
    (repo / "analysis.py").write_text("print('version 1')\n")
    git("status", "--short", cwd=repo)          # ?? = Git does not track this file yet
    git("add", "analysis.py", cwd=repo)         # staging: choose what goes in the commit
    git("commit", "-q", "-m", "First version", cwd=repo)

    # 2. Work on a branch so main stays safe
    git("switch", "-q", "-c", "new-feature", cwd=repo)
    (repo / "analysis.py").write_text("print('version 2')\n")
    git("diff", "--stat", cwd=repo)
    git("commit", "-q", "-am", "Improve the analysis", cwd=repo)

    # 3. Merge the branch back into main
    git("switch", "-q", "main", cwd=repo)
    git("merge", "new-feature", cwd=repo)

    # 4. .gitignore: files Git should never track
    (repo / ".gitignore").write_text(".venv/\n__pycache__/\n*.csv\n")
    (repo / "big_data.csv").write_text("a,b\n1,2\n")
    git("status", "--short", cwd=repo)          # big_data.csv is not listed

    # 5. History
    git("add", ".gitignore", cwd=repo)
    git("commit", "-q", "-m", "Add .gitignore", cwd=repo)
    git("log", "--oneline", cwd=repo)
