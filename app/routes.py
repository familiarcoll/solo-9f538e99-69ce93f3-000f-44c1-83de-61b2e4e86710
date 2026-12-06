"""HTTP routes: server-rendered console plus the JSON API."""

from __future__ import annotations

from typing import Any

from flask import Blueprint, current_app, jsonify, render_template, request

from .studio import StudioError

bp = Blueprint("qc_head_migration", __name__)


def studio():
    return current_app.extensions["studio"]


def acceptance():
    return current_app.extensions["acceptance"]


def json_body() -> dict[str, Any]:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        from .studio import ValidationError

        raise ValidationError("请求体必须是 JSON 对象。")
    return data


@bp.get("/")
def index():
    state = studio().snapshot()
    # Keep the checkpoint boot document byte-shape compatible with the console;
    # the acceptance console receives its own boot script tag.
    return render_template(
        "index.html", boot=state, acceptance_boot=acceptance().snapshot()
    )


@bp.get("/api/health")
def health():
    return jsonify({"ok": True, "service": "qc-head-migration", "format": "qc-head-migration/1"})


@bp.get("/api/state")
def get_state():
    return jsonify({"ok": True, "state": studio().snapshot()})


@bp.post("/api/train")
def train():
    body = json_body()
    state = studio().train(
        base_revision=body.get("base_revision"),
        base_schema_version=body.get("base_schema_version"),
        features=body.get("features"),
        label_ids=body.get("label_ids"),
        lr=body.get("lr"),
        momentum=body.get("momentum"),
    )
    return jsonify({"ok": True, "state": state})


@bp.post("/api/staged/commit")
def staged_commit():
    state, action = studio().commit_staged()
    return jsonify({"ok": True, "state": state, "action": action})


@bp.post("/api/staged/discard")
def staged_discard():
    state, action = studio().discard_staged()
    return jsonify({"ok": True, "state": state, "action": action})


@bp.post("/api/migration/request")
def migration_request():
    body = json_body()
    state, action = studio().submit_migration(
        base_revision=body.get("base_revision"),
        base_schema_version=body.get("base_schema_version"),
        target_labels=body.get("target_labels"),
        note=body.get("note", ""),
    )
    return jsonify({"ok": True, "state": state, "action": action})


@bp.post("/api/migration/cancel")
def migration_cancel():
    state = studio().cancel_migration_request()
    return jsonify({"ok": True, "state": state})


@bp.post("/api/reset")
def reset_checkpoint():
    state = studio().reset()
    return jsonify({"ok": True, "state": state})


# ------------------------------------------------------------- acceptance 验收

@bp.get("/api/acceptance/state")
def acceptance_state():
    return jsonify({"ok": True, "acceptance": acceptance().snapshot()})


@bp.post("/api/acceptance/run")
def acceptance_run():
    body = json_body()
    doc = acceptance().run_round(
        domains_raw=body.get("domains"),
        max_trials_raw=body.get("max_trials"),
        reverify=body.get("reverify", True),
    )
    return jsonify({"ok": True, "acceptance": doc})


@bp.post("/api/acceptance/clear")
def acceptance_clear():
    return jsonify({"ok": True, "acceptance": acceptance().clear()})


def register_error_handlers(app) -> None:
    from .acceptance import AcceptanceError
    from .studio import StudioError

    @app.errorhandler(AcceptanceError)
    def handle_acceptance_error(error: AcceptanceError):
        return (
            jsonify({"ok": False, "error": {"code": error.code, "message": str(error)}}),
            error.status,
        )

    @app.errorhandler(StudioError)
    def handle_studio_error(error: StudioError):
        return (
            jsonify({"ok": False, "error": {"code": error.code, "message": str(error)}}),
            error.status,
        )

    @app.errorhandler(404)
    def handle_not_found(error):  # noqa: ANN001
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": {"code": "not_found", "message": "接口不存在。"}}), 404
        return error.get_response()

    @app.errorhandler(405)
    def handle_method_not_allowed(error):  # noqa: ANN001
        if request.path.startswith("/api/"):
            return jsonify(
                {"ok": False, "error": {"code": "method_not_allowed", "message": "请求方法不允许。"}}
            ), 405
        return error.get_response()
