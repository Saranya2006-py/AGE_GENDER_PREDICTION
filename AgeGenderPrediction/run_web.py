"""
Entry point for the browser-based (Flask) version.

Run with:
    python run_web.py

Then open:
    http://127.0.0.1:5000
"""

from web.server import app

if __name__ == "__main__":
    app.run(debug=True, port=5000)
