"""Run index, search and grounded answering on an isolated example Git repository."""

import argparse
import json
import logging
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

from git import Actor, Repo
from pydantic import ValidationError
from pydantic_settings import SettingsError

from codeqa.application import open_application
from codeqa.config import Settings
from codeqa.errors import CodeQAError
from codeqa.logging import configure_logging
from codeqa.presentation import show_answer, show_index, show_search

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable results")
    arguments = parser.parse_args()
    configure_logging()
    try:
        source = ROOT / ".local/demo-repo"
        source.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "examples/network_client.py", source / "network_client.py")
        repository = Repo.init(source)
        repository.git.add("network_client.py")
        if not repository.head.is_valid() or repository.is_dirty(working_tree=False):
            actor = Actor("CodeQA demo", "demo@example.invalid")
            repository.index.commit("Update timeout example", author=actor, committer=actor)
        settings = Settings(_env_file=arguments.env_file, index_dir=ROOT / ".codeqa/demo-index")
        with open_application(settings, source) as application:
            report = application.indexer.index()
            hits = application.searcher.search("retry on request timeout", limit=2)
            answer = application.answers.ask(
                "Where is the timeout argument passed to urlopen? Include a source citation.",
                limit=1,
            )
        if arguments.json:
            sys.stdout.write(
                json.dumps(
                    {"index": asdict(report), "search": asdict(hits), "answer": asdict(answer)},
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )
        else:
            show_index(report)
            show_search(hits)
            show_answer(answer)
        return 0
    except (ValidationError, SettingsError):
        logging.error("Set model API settings in the private environment file")
    except (CodeQAError, OSError) as error:
        logging.error("Demo failed: %s", error)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
