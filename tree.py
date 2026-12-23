from pathlib import Path

root = Path(".")
excluded = {".venv", ".git", "__pycache__", "node_modules"}

def show_tree(path, prefix=""):
    entries = sorted(
        (p for p in path.iterdir()
         if p.name not in excluded),
        key=lambda p: (p.is_file(), p.name.lower())
    )

    for i, entry in enumerate(entries):
        last = i == len(entries) - 1
        print(prefix + ("└── " if last else "├── ") + entry.name)

        if entry.is_dir():
            show_tree(entry, prefix + ("    " if last else "│   "))

show_tree(root)