"""Flask blueprints for the voting application."""

from __future__ import annotations

from flask import Flask

from routes.authentication import authentication_bp
from routes.demo import demo_bp
from routes.main import main_bp
from routes.mantra import mantra_bp
from routes.mobile import mobile_bp
from routes.registration import registration_bp
from routes.scoring import scoring_bp
from routes.voting import voting_bp

BLUEPRINTS = (
    main_bp,
    demo_bp,
    mobile_bp,
    mantra_bp,
    registration_bp,
    authentication_bp,
    scoring_bp,
    voting_bp,
)


def register_blueprints(app: Flask) -> None:
    """Registers every application blueprint on ``app``."""
    for blueprint in BLUEPRINTS:
        app.register_blueprint(blueprint)
