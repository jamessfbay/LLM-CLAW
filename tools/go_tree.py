"""Extract regular .go paths, including tests, from a pinned local GitHub tree.

The caller establishes repo and base provenance. A renamed repository may
have a different canonical URL in the snapshot; URLs are not identity checks.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 -I tools/go_tree.py TREE_JSON_PATH")

    # Load a private copy even under -I, without changing the shared CLI's languages.
    path = Path(__file__).resolve().with_name("git_tree_input.py")
    spec = spec_from_file_location("git_tree_input", path)
    validator = module_from_spec(spec)
    spec.loader.exec_module(validator)
    validator.EXTENSIONS = {"go": (".go",)}
    validator.main()


if __name__ == "__main__":
    main()
