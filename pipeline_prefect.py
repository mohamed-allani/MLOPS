"""Atelier 3 - Pipeline MLOps orchestre avec Prefect.

Lancement :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train        # (alias : entrainement)
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow install
    python pipeline_prefect.py --flow clean

Options utiles :
    --strict          qualite/securite bloquantes (sinon : simple rapport)
    --skip-install    ne pas relancer pip install
    --repo-url URL    clone/pull du depot git avant tout (etape 06)

Les fonctions ML sont recuperees dans main.py (sinon model_pipeline.py) :
    prepare_data, train_model, save_model, load_model, evaluate_model
Voir la section "A ADAPTER" si vos signatures sont differentes.
"""

import argparse
import functools
import importlib
import inspect
import os
import shutil
import subprocess  # nosec B404
import sys
from pathlib import Path
from typing import Optional

from prefect import flow, get_run_logger, task

try:  # Prefect 3.x : pas de cache (modeles / DataFrames en entree de task)
    from prefect.cache_policies import NO_CACHE

    TASK_OPTS = {"cache_policy": NO_CACHE}
except ImportError:  # Prefect 2.x
    TASK_OPTS = {}

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
PROJECT_DIR = Path(os.getenv("PROJECT_DIR") or Path(__file__).resolve().parent)
MODEL_PATH = Path(os.getenv("MODEL_PATH") or PROJECT_DIR / "model.joblib")

# Etapes qualite / securite : uniquement nos fichiers (sinon scan trop long)
TARGET_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
DEV_TOOLS = ["black", "flake8", "pylint", "bandit", "pytest"]
PYLINT_MIN_SCORE = 7.0
MAX_LINE_LENGTH = 88  # compatible avec black

PY = sys.executable

EXAMPLE_TEST = """\
# Exemple de test unitaire genere automatiquement par le pipeline Prefect.
import importlib

import pytest

ML_FUNCTIONS = (
    "prepare_data",
    "train_model",
    "save_model",
    "load_model",
    "evaluate_model",
)


def _find(name):
    for module_name in ("main", "model_pipeline"):
        module = importlib.import_module(module_name)
        if hasattr(module, name):
            return getattr(module, name)
    return None


@pytest.mark.parametrize("name", ML_FUNCTIONS)
def test_ml_function_is_available(name):
    function = _find(name)
    assert function is not None, f"{name} introuvable"
    assert callable(function)


def test_pipeline_flows_are_defined():
    module = pytest.importorskip("pipeline_prefect")
    expected = {
        "all_flow": "all",
        "train_flow": "train",
        "evaluate_flow": "evaluate",
        "code_flow": "code",
    }
    for attribute, flow_name in expected.items():
        assert getattr(module, attribute).name == flow_name
"""


# --------------------------------------------------------------------------
# Utilitaires
# --------------------------------------------------------------------------
def run_cmd(cmd, label, strict=True):
    """Execute une commande dans PROJECT_DIR et journalise sa sortie.

    strict=False : un code retour != 0 est signale mais ne bloque pas.
    """
    logger = get_run_logger()
    logger.info("$ %s", " ".join(cmd))
    cwd = PROJECT_DIR if PROJECT_DIR.is_dir() else None
    result = subprocess.run(  # nosec B603
        cmd, cwd=cwd, capture_output=True, text=True, check=False
    )
    output = (result.stdout + result.stderr).strip()
    if output:
        logger.info("\n%s", output)
    if result.returncode != 0:
        message = f"{label} : echec (code {result.returncode})"
        if strict:
            raise RuntimeError(message)
        logger.warning("%s - non bloquant (utiliser --strict pour bloquer)", message)
    return result.returncode


def _targets():
    """Fichiers existants parmi TARGET_FILES."""
    return [f for f in TARGET_FILES if (PROJECT_DIR / f).exists()]


def _data_path():
    """Chemin du CSV : variable DATA_PATH, sinon l'unique .csv du projet."""
    if os.getenv("DATA_PATH"):
        path = Path(os.environ["DATA_PATH"])
        return path if path.is_absolute() else PROJECT_DIR / path
    candidates = sorted([*PROJECT_DIR.glob("*.csv"), *PROJECT_DIR.glob("data/*.csv")])
    if len(candidates) == 1:
        return candidates[0]
    raise FileNotFoundError(
        f"CSV introuvable ou ambigu (trouves : {[c.name for c in candidates]}). "
        "Definissez DATA_PATH=chemin/vers/fichier.csv"
    )


def _call_prepare_data(function):
    """Appelle prepare_data(); lui passe le CSV si la fonction l'exige."""
    required = [
        param
        for param in inspect.signature(function).parameters.values()
        if param.default is param.empty
        and param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD)
    ]
    return function(str(_data_path())) if required else function()


@functools.lru_cache(maxsize=1)
def _project_functions():
    """Import paresseux des fonctions ML : main.py d'abord, puis model_pipeline.py.

    L'import est fait au moment de l'execution (et non a l'import du module)
    pour que le projet puisse etre clone/mis a jour juste avant.
    """
    if str(PROJECT_DIR) not in sys.path:
        sys.path.insert(0, str(PROJECT_DIR))
    names = (
        "prepare_data",
        "train_model",
        "save_model",
        "load_model",
        "evaluate_model",
    )
    found = {}
    for module_name in ("main", "model_pipeline"):
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name != module_name:
                raise
            continue
        for name in names:
            if name not in found and hasattr(module, name):
                found[name] = getattr(module, name)
    missing = [n for n in names if n not in found]
    if missing:
        raise ImportError(f"Fonctions introuvables (main/model_pipeline) : {missing}")
    return found


# --------------------------------------------------------------------------
# TASKS - etape 06 : recuperation du projet
# --------------------------------------------------------------------------
@task(name="Recuperer le projet (git)", retries=2, retry_delay_seconds=15, **TASK_OPTS)
def fetch_project(repo_url: Optional[str] = None):
    """git clone si le dossier n'est pas un depot, sinon git pull."""
    logger = get_run_logger()
    if not repo_url:
        logger.info("Aucune URL de depot fournie : etape ignoree.")
        return
    if (PROJECT_DIR / ".git").exists():
        run_cmd(["git", "-C", str(PROJECT_DIR), "pull", "--ff-only"], "git pull")
    else:
        run_cmd(["git", "clone", repo_url, str(PROJECT_DIR)], "git clone")


# --------------------------------------------------------------------------
# TASKS - dependances et suivi du code (etape 04)
# --------------------------------------------------------------------------
@task(name="Installer les dependances", retries=1, retry_delay_seconds=10, **TASK_OPTS)
def install_dependencies():
    """Installe requirements.txt puis les outils qualite/securite/tests."""
    logger = get_run_logger()
    requirements = PROJECT_DIR / "requirements.txt"
    if requirements.exists():
        run_cmd(
            [PY, "-m", "pip", "install", "-q", "-r", str(requirements)],
            "pip install -r requirements.txt",
        )
    else:
        logger.warning("requirements.txt introuvable dans %s", PROJECT_DIR)
    run_cmd([PY, "-m", "pip", "install", "-q", *DEV_TOOLS], "pip install outils")


@task(name="Formatage du code (black)", **TASK_OPTS)
def format_code():
    """Formate les fichiers du projet avec black."""
    files = _targets()
    if not files:
        get_run_logger().warning("Aucun fichier a formater.")
        return
    run_cmd([PY, "-m", "black", *files], "black")


@task(name="Qualite du code (flake8 + pylint)", **TASK_OPTS)
def code_quality(strict: bool = False):
    """Analyse la qualite du code (flake8 + pylint)."""
    files = _targets()
    if not files:
        get_run_logger().warning("Aucun fichier a analyser.")
        return
    run_cmd(
        [PY, "-m", "flake8", f"--max-line-length={MAX_LINE_LENGTH}", *files],
        "flake8",
        strict,
    )
    run_cmd(
        [PY, "-m", "pylint", f"--fail-under={PYLINT_MIN_SCORE}", *files],
        "pylint",
        strict,
    )


@task(name="Securite du code (bandit)", **TASK_OPTS)
def code_security(strict: bool = False):
    """Analyse de securite du code avec bandit."""
    files = _targets()
    if not files:
        get_run_logger().warning("Aucun fichier a analyser.")
        return
    # -ll : ne remonte que les alertes de severite moyenne ou haute
    run_cmd([PY, "-m", "bandit", "-ll", "-q", *files], "bandit", strict)


@task(name="Tests unitaires (pytest)", **TASK_OPTS)
def unit_tests():
    """Cree un exemple de test s'il n'existe pas, puis lance pytest."""
    logger = get_run_logger()
    test_file = PROJECT_DIR / "tests" / "test_pipeline.py"
    if not test_file.exists():
        test_file.parent.mkdir(parents=True, exist_ok=True)
        test_file.write_text(EXAMPLE_TEST, encoding="utf-8")
        logger.info("Exemple de test cree : %s", test_file)
    # python -m pytest ajoute le dossier courant au PYTHONPATH
    run_cmd([PY, "-m", "pytest", "-q", "tests"], "pytest")


# --------------------------------------------------------------------------
# TASKS - donnees et modele (etape 02)
# --------------------------------------------------------------------------
@task(name="Preparation des donnees", **TASK_OPTS)
def prepare_data_task():
    """Charge et prepare les donnees via prepare_data() du projet."""
    # ===== A ADAPTER : retour de prepare_data() =====
    # Ici : X_train, X_test, y_train, y_test (les 4 premiers elements).
    # Le CSV est passe automatiquement si prepare_data(csv_path) l'exige
    # (voir DATA_PATH). Si l'ordre du retour est different, ajustez la ligne suivante.
    result = _call_prepare_data(_project_functions()["prepare_data"])
    x_train, x_test, y_train, y_test = result[:4]
    get_run_logger().info("Donnees pretes : %s lignes (train)", len(x_train))
    return {"X_train": x_train, "X_test": x_test, "y_train": y_train, "y_test": y_test}


@task(name="Entrainement du modele", **TASK_OPTS)
def train_model_task(x_train, y_train):
    """Entraine le modele avec train_model() du projet."""
    # ===== A ADAPTER : train_model(X_train, y_train) -> model =====
    model = _project_functions()["train_model"](x_train, y_train)
    get_run_logger().info("Modele entraine : %s", type(model).__name__)
    return model


@task(name="Sauvegarder le modele", **TASK_OPTS)
def save_model_task(model):
    """Sauvegarde le modele sur disque."""
    # ===== A ADAPTER : save_model(model, path) =====
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    _project_functions()["save_model"](model, str(MODEL_PATH))
    get_run_logger().info("Modele sauvegarde : %s", MODEL_PATH)


@task(name="Charger le modele", **TASK_OPTS)
def load_model_task():
    """Charge le modele sauvegarde."""
    # ===== A ADAPTER : load_model(path) -> model =====
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH} introuvable : lancez d'abord --flow train (ou all)."
        )
    model = _project_functions()["load_model"](str(MODEL_PATH))
    get_run_logger().info("Modele charge : %s", MODEL_PATH)
    return model


@task(name="Evaluer le modele", **TASK_OPTS)
def evaluate_model_task(model, x_test, y_test):
    """Evalue le modele sur le jeu de test."""
    # ===== A ADAPTER : evaluate_model(model, X_test, y_test) =====
    result = _project_functions()["evaluate_model"](model, x_test, y_test)
    get_run_logger().info("Resultat de l'evaluation : %s", result)
    return result


@task(name="Nettoyage de l'espace de travail", **TASK_OPTS)
def clean_workspace():
    """Supprime les dossiers de cache (__pycache__, .pytest_cache...)."""
    logger = get_run_logger()
    skip = {".git", ".venv", "venv", "site-packages", "node_modules"}
    removed = 0
    for pattern in ("__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"):
        for path in PROJECT_DIR.rglob(pattern):
            if skip.isdisjoint(path.parts):
                shutil.rmtree(path, ignore_errors=True)
                removed += 1
    logger.info("%s dossier(s) temporaire(s) supprime(s).", removed)


# --------------------------------------------------------------------------
# FLOWS
# --------------------------------------------------------------------------
@flow(name="install", log_prints=True)
def install_flow():
    """Installation des dependances."""
    install_dependencies()


@flow(name="code", log_prints=True)
def code_flow(install: bool = True, strict: bool = False):
    """Suivi du code : dependances -> format -> qualite -> securite -> tests."""
    if install:
        install_dependencies()
    format_code()
    code_quality(strict)
    code_security(strict)
    unit_tests()


@flow(name="train", log_prints=True)
def train_flow():
    """Preparation des donnees + entrainement (+ sauvegarde pour evaluate)."""
    data = prepare_data_task()
    model = train_model_task(data["X_train"], data["y_train"])
    save_model_task(model)


@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    """Chargement du modele sauvegarde + evaluation."""
    data = prepare_data_task()
    model = load_model_task()
    return evaluate_model_task(model, data["X_test"], data["y_test"])


@flow(name="clean", log_prints=True)
def clean_flow():
    """Maintenance : suppression des caches."""
    clean_workspace()


@flow(name="all", log_prints=True)
def all_flow(
    repo_url: Optional[str] = None, install: bool = True, strict: bool = False
):
    """Pipeline complet : git -> code -> donnees -> train -> save -> evaluate."""
    fetch_project(repo_url or os.getenv("PROJECT_REPO_URL"))
    code_flow(install=install, strict=strict)
    data = prepare_data_task()
    model = train_model_task(data["X_train"], data["y_train"])
    save_model_task(model)
    return evaluate_model_task(model, data["X_test"], data["y_test"])


FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,  # alias (nom utilise dans l'enonce)
    "evaluate": evaluate_flow,
    "code": code_flow,
    "install": install_flow,
    "clean": clean_flow,
}


# --------------------------------------------------------------------------
# Point d'entree
# --------------------------------------------------------------------------
def parse_args():
    """Lit les options de la ligne de commande."""
    parser = argparse.ArgumentParser(description="Pipeline MLOps avec Prefect")
    parser.add_argument("--flow", choices=sorted(FLOWS), default="all")
    parser.add_argument(
        "--strict", action="store_true", help="qualite/securite bloquantes"
    )
    parser.add_argument(
        "--skip-install", action="store_true", help="sauter pip install"
    )
    parser.add_argument(
        "--repo-url", default=None, help="depot git a cloner/mettre a jour"
    )
    return parser.parse_args()


def main():
    """Lance le flow demande en ligne de commande."""
    args = parse_args()
    kwargs = {}
    if args.flow in ("all", "code"):
        kwargs["install"] = not args.skip_install
        kwargs["strict"] = args.strict
    if args.flow == "all":
        kwargs["repo_url"] = args.repo_url
    FLOWS[args.flow](**kwargs)


if __name__ == "__main__":
    main()
