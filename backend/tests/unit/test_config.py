from pathlib import Path

from app.core.config import PROJECT_ROOT, Settings, resolve_project_root
from app.db.sqlite import SQLiteDatabase, sqlite_path_from_url


def test_project_root_uses_repository_markers_for_local_layout(tmp_path: Path) -> None:
    project = tmp_path / "incidentiq"
    module = project / "backend" / "app" / "core" / "config.py"
    module.parent.mkdir(parents=True)
    module.touch()
    (project / "backend").mkdir(exist_ok=True)
    (project / "pyproject.toml").touch()

    assert resolve_project_root(module) == project.resolve()


def test_project_root_uses_application_parent_for_docker_layout(tmp_path: Path) -> None:
    container_root = tmp_path / "app"
    module = container_root / "app" / "core" / "config.py"
    module.parent.mkdir(parents=True)
    module.touch()

    assert resolve_project_root(module) == container_root.resolve()
    assert resolve_project_root(module) / "reports" == container_root.resolve() / "reports"


def test_local_settings_env_file_remains_at_project_root() -> None:
    assert Settings.model_config["env_file"] == PROJECT_ROOT / ".env"


def test_local_database_url_keeps_repository_relative_default() -> None:
    settings = Settings(_env_file=None)

    assert settings.DATABASE_URL == "sqlite:///./incidentiq.db"
    assert sqlite_path_from_url(settings.DATABASE_URL) == (PROJECT_ROOT / "incidentiq.db").resolve()


def test_docker_database_uses_named_persistent_volume_and_initializes_its_directory(
    tmp_path: Path,
) -> None:
    compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "DATABASE_URL: sqlite:////app/data/incidentiq.db" in compose
    assert "- incidentiq_database:/app/data" in compose
    assert "  incidentiq_database:" in compose

    database = SQLiteDatabase(f"sqlite:///{tmp_path / 'persistent' / 'incidentiq.db'}")
    database.initialize()
    assert database.path.is_file()
    assert database.path.parent.name == "persistent"


def test_compose_forwards_groq_key_without_storing_a_secret() -> None:
    compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")

    assert "GROQ_API_KEY: ${GROQ_API_KEY:-}" in compose
    assert "GROQ_API_KEY=" in example.splitlines()
    assert ".env" in gitignore.splitlines()
    assert "!.env.example" in gitignore.splitlines()
