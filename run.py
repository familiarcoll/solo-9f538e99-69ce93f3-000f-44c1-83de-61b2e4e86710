"""Local development / container entry point: ``python run.py``."""

import os

from app import create_app

app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("QC_PORT", os.environ.get("PORT", "8000")))
    host = os.environ.get("QC_HOST", "0.0.0.0")
    # threaded=True so the RLock-protected studio serves concurrent API calls.
    app.run(host=host, port=port, threaded=True, debug=False)
