"""Public landing page and results dashboard."""

from __future__ import annotations

from flask import Blueprint, render_template

from database.db import get_total_voted, get_total_voters, get_vote_counts

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def index():
    return render_template("index.html")


@main_bp.route("/results")
def results():
    vote_counts = get_vote_counts()
    total_voters = get_total_voters()
    total_voted = get_total_voted()
    turnout = round(total_voted / total_voters * 100, 1) if total_voters else 0
    return render_template(
        "results.html",
        vote_counts=vote_counts,
        total_voters=total_voters,
        total_voted=total_voted,
        turnout=turnout,
    )


@main_bp.route("/fingerprint-demo")
def fingerprint_demo():
    return render_template("fingerprint_demo.html")
