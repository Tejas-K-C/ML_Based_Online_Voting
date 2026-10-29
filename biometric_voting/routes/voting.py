"""Ballot display and vote casting."""

from __future__ import annotations

from flask import (
    Blueprint,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from config import CANDIDATES
from database.db import get_voter_by_id, mark_voted
from modules.email_module import send_voting_confirmation_email

voting_bp = Blueprint("voting", __name__)


@voting_bp.route("/vote", methods=["GET", "POST"])
def vote():
    if "voter_id" not in session:
        flash("Please authenticate before voting.", "warning")
        return redirect(url_for("authentication.authenticate"))

    voter_id = session["voter_id"]
    voter = get_voter_by_id(voter_id)

    if not voter or voter.get("has_voted"):
        session.clear()
        flash("Duplicate voting prevented: You have already cast your vote.", "error")
        return redirect(url_for("authentication.authenticate"))

    if request.method == "GET":
        return render_template(
            "vote.html", voter_name=session["voter_name"], candidates=CANDIDATES
        )

    candidate = request.form.get("candidate", "").strip()
    if candidate not in CANDIDATES:
        return jsonify({"status": "error", "message": "Invalid candidate selection."})

    voter_name = session["voter_name"]
    voter_email = session.get("voter_email")

    success, message = mark_voted(voter_id, candidate)
    if not success:
        session.clear()
        return jsonify({"status": "error", "message": message})

    if voter_email:
        try:
            send_voting_confirmation_email(voter_email, voter_name, candidate)
        except Exception as error:  # pragma: no cover - email is best effort
            print(f"[EMAIL WARN] Error sending vote confirmation email: {error}")

    session.clear()
    return jsonify(
        {
            "status": "success",
            "message": (
                f"Thank you {voter_name}! Your vote for '{candidate}' has been "
                "securely cast and sealed."
            ),
        }
    )
