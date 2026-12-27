from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory


def test_all_alembic_revision_ids_fit_version_column():
    project_root = Path(__file__).resolve().parents[1]
    config = Config(str(project_root / "alembic.ini"))
    script_directory = ScriptDirectory.from_config(config)

    revisions = list(script_directory.walk_revisions())

    assert revisions
    assert all(len(revision.revision) <= 32 for revision in revisions)
