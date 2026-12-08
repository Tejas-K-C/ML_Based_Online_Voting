"""Application factory and development entry point.

The Flask routes live in :mod:`routes`; this module only wires the app
together, performs one-time startup work, and exposes a few networking helpers
for backwards compatibility.
"""

from __future__ import annotations

import threading

from flask import Flask

from config import SECRET_KEY, settings
from database.db import init_db
from modules.ml_model import train_model
from modules.mobile_sessions import mobile_fp_sessions
from modules.network import (
    get_all_ipv4_addresses as get_all_ips,
    get_local_ip,
    get_public_tunnel_url,
    start_cloudflared_tunnel,
    start_tunnel_in_background,
)
from routes import register_blueprints

__all__ = [
    "app",
    "create_app",
    "get_all_ips",
    "get_local_ip",
    "get_public_tunnel_url",
    "mobile_fp_sessions",
    "start_cloudflared_tunnel",
]


def create_app(*, auto_init_db: bool = True, auto_train_model: bool = True) -> Flask:
    """Builds a configured Flask application.

    Database creation and model training are deferred until the first request
    so that importing the app (for tests or tooling) has no side effects.
    """
    app = Flask(__name__)
    app.secret_key = SECRET_KEY
    app.config["AUTO_INIT_DB"] = auto_init_db
    app.config["AUTO_TRAIN_MODEL"] = auto_train_model
    app.config["SERVICES_READY"] = False
    app.config["SERVICES_LOCK"] = threading.Lock()

    register_blueprints(app)
    _register_startup_hook(app)
    return app


def _register_startup_hook(app: Flask) -> None:
    @app.before_request
    def initialize_services():
        if app.config.get("SERVICES_READY"):
            return None

        with app.config["SERVICES_LOCK"]:
            if app.config.get("SERVICES_READY"):
                return None
            if app.config.get("AUTO_INIT_DB", True):
                init_db()
            if app.config.get("AUTO_TRAIN_MODEL", True):
                train_model()
            app.config["SERVICES_READY"] = True
        return None


# Module-level instance for ``flask run`` and ``from app import app``.
app = create_app()


def main() -> None:
    """Starts the optional mobile tunnel and runs the development server."""
    if settings.enable_tunnel:
        start_tunnel_in_background(settings.port)
    app.run(
        debug=settings.debug,
        host=settings.host,
        port=settings.port,
        use_reloader=False,
    )


def __getattr__(name):
    # Preserve the old ``app.PUBLIC_TUNNEL_URL`` module attribute.
    if name == "PUBLIC_TUNNEL_URL":
        return get_public_tunnel_url()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    main()
