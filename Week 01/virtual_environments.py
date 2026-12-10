"""What a virtual environment is, shown by creating one in a temporary folder."""
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

print("This Python:", sys.executable)
print("Running inside a virtual environment:", sys.prefix != sys.base_prefix)

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
    env = Path(folder) / ".venv"
    venv.create(env, with_pip=False)            # same as: python -m venv .venv

    python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")

    code = "import sys; print(sys.prefix != sys.base_prefix)"
    inside = subprocess.run([str(python), "-c", code], capture_output=True, text=True).stdout.strip()
    print("\nCreated:", env.name, "->", sorted(p.name for p in env.iterdir()))
    print("Its Python says it is inside a virtual environment:", inside)

    code = "import importlib.util as u; print(u.find_spec('pandas') is not None)"
    has_pandas = subprocess.run([str(python), "-c", code], capture_output=True, text=True).stdout.strip()
    print("pandas available in the new environment:", has_pandas, "(it starts empty)")

print("\nUsual commands (PowerShell):")
print("  python -m venv .venv                          create")
print("  .\\.venv\\Scripts\\Activate.ps1                 activate")
print("  python -m pip install -r requirements.txt     install this project's libraries")
print("  deactivate                                    leave")
