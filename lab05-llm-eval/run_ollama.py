import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

URL = "https://ollama.com/download/ollama-linux-amd64.tar.zst"
INSTALL_DIR = Path.home() / "ollama"
OLLAMA = INSTALL_DIR / "bin" / "ollama"


def main():
    if not OLLAMA.is_file():
        print(f"Installing Ollama in {INSTALL_DIR}")
        with TemporaryDirectory(dir=INSTALL_DIR.parent) as tmp:
            archive = Path(tmp) / "ollama.tar.zst"
            package = Path(tmp) / "package"
            package.mkdir()
            subprocess.run(["curl", "-fsSL", URL, "-o", archive], check=True)
            subprocess.run(["tar", "-I", "zstd", "-xf", archive, "-C", package], check=True)
            package.rename(INSTALL_DIR)

    os.execv(OLLAMA, [str(OLLAMA), "serve"])


if __name__ == "__main__":
    main()
