"""Compose-only webhook sink for local alert testing."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer


class AlertLog(BaseHTTPRequestHandler):
    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        for alert in payload["alerts"]:
            print(json.dumps(alert))
        self.send_response(204)
        self.end_headers()


if __name__ == "__main__":
    HTTPServer(("", 8080), AlertLog).serve_forever()
