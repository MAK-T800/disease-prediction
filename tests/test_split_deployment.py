"""Verification tests for Option A (Split Deployment): Vercel UI + API proxy + Flask CORS backend."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "screening") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "screening"))

from app import app as symptom_app  # noqa: E402
from server import app as screening_app, MODULES  # noqa: E402


class TestSplitDeployment(unittest.TestCase):
    def test_backend_cors_and_preflight(self) -> None:
        for flask_app in (symptom_app, screening_app):
            client = flask_app.test_client()
            opt = client.options("/api/predict", headers={"Origin": "https://medpredict.vercel.app"})
            self.assertEqual(opt.status_code, 204)
            self.assertEqual(opt.headers.get("Access-Control-Allow-Origin"), "*")
            self.assertIn("POST", opt.headers.get("Access-Control-Allow-Methods", ""))

            health = client.get("/api/health", headers={"Origin": "https://medpredict.vercel.app"})
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.headers.get("Access-Control-Allow-Origin"), "*")

    def test_vercel_public_build_and_config(self) -> None:
        pub = BASE_DIR / "public"
        self.assertTrue((BASE_DIR / "vercel.json").exists())
        self.assertTrue((BASE_DIR / ".vercelignore").exists())
        self.assertTrue((BASE_DIR / "api" / "[...path].js").exists())
        self.assertTrue((BASE_DIR / "render.yaml").exists())
        self.assertTrue((BASE_DIR / "railway.json").exists())
        self.assertTrue((BASE_DIR / "Procfile").exists())
        self.assertTrue((BASE_DIR / "requirements.txt").exists())

        vercel_cfg = json.loads((BASE_DIR / "vercel.json").read_text(encoding="utf8"))
        self.assertEqual(vercel_cfg["outputDirectory"], "public")
        self.assertTrue(vercel_cfg["cleanUrls"])

        expected_pages = ["index", "symptoms", *MODULES.keys()]
        for key in expected_pages:
            page_path = pub / f"{key}.html"
            self.assertTrue(page_path.exists(), f"Missing static page: {page_path}")

        for rel in (
            "static/dashboard.css",
            "static/dashboard.js",
            "static/cases.js",
            "static/cloud-status.js",
            "original/css/styles.css",
            "original/js/app.js",
        ):
            self.assertTrue((pub / rel).exists(), f"Missing static asset: {rel}")

        # Ensure .vercelignore never uses unanchored 'static/' which would exclude public/static/!
        ignore_lines = [
            ln.strip()
            for ln in (BASE_DIR / ".vercelignore").read_text(encoding="utf8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        self.assertNotIn("static/", ignore_lines, "Unanchored 'static/' in .vercelignore breaks public/static/!")
        self.assertIn("/static/", ignore_lines)

    def test_vercel_node_proxy_handler_end_to_end(self) -> None:
        # Execute api/[...path].js directly in Node against a local loopback mock backend.
        node_test = r"""
const assert = require('assert');
const http = require('http');
const handler = require('./api/[...path].js');

function makeRes() {
  const headers = {};
  let statusCode = 200;
  let body = null;
  const res = {
    setHeader(k, v) { headers[k.toLowerCase()] = v; },
    status(c) { statusCode = c; return res; },
    json(obj) { headers['content-type'] = 'application/json'; body = Buffer.from(JSON.stringify(obj)); return res; },
    send(b) { body = Buffer.isBuffer(b) ? b : Buffer.from(String(b)); return res; },
    end() { return res; },
    get _status() { return statusCode; },
    get _headers() { return headers; },
    get _body() { return body; },
  };
  return res;
}

(async () => {
  // 1) Explicitly empty BACKEND_URL -> 503
  process.env.BACKEND_URL = '';
  let r1 = makeRes();
  await handler({ method: 'GET', url: '/api/health', headers: {} }, r1);
  assert.strictEqual(r1._status, 503);
  assert.ok(JSON.parse(r1._body.toString()).error.includes('BACKEND_URL'));

  // 2) Live mock upstream backend
  const srv = http.createServer((req, res) => {
    const chunks = [];
    req.on('data', c => chunks.push(c));
    req.on('end', () => {
      if (req.url === '/api/health') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ status: 'ok', diseases_count: 66 }));
      } else if (req.url === '/api/predict' && req.method === 'POST') {
        const parsed = JSON.parse(Buffer.concat(chunks).toString());
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: true, echoed: parsed.symptoms }));
      } else if (req.url === '/api/report.pdf' && req.method === 'POST') {
        res.writeHead(200, {
          'Content-Type': 'application/pdf',
          'Content-Disposition': 'attachment; filename="MP-TEST.pdf"',
        });
        res.end(Buffer.from('%PDF-1.4\nFAKEPDF'));
      } else {
        res.writeHead(404); res.end('Not found');
      }
    });
  });

  await new Promise(resolve => srv.listen(0, '127.0.0.1', resolve));
  const port = srv.address().port;
  process.env.BACKEND_URL = `http://127.0.0.1:${port}/`;

  try {
    // GET JSON proxy
    let r2 = makeRes();
    await handler({ method: 'GET', url: '/api/health', headers: {} }, r2);
    assert.strictEqual(r2._status, 200);
    assert.strictEqual(JSON.parse(r2._body.toString()).diseases_count, 66);

    // POST JSON proxy (pre-parsed body like Vercel runtime)
    let r3 = makeRes();
    await handler({
      method: 'POST',
      url: '/api/predict',
      headers: { 'content-type': 'application/json' },
      body: { symptoms: ['cough', 'high_fever'] },
    }, r3);
    assert.strictEqual(r3._status, 200);
    assert.deepStrictEqual(JSON.parse(r3._body.toString()).echoed, ['cough', 'high_fever']);

    // POST binary PDF proxy
    let r4 = makeRes();
    await handler({
      method: 'POST',
      url: '/api/report.pdf',
      headers: { 'content-type': 'application/json' },
      body: { id: 'MP-TEST' },
    }, r4);
    assert.strictEqual(r4._status, 200);
    assert.strictEqual(r4._headers['content-type'], 'application/pdf');
    assert.ok(r4._headers['content-disposition'].includes('MP-TEST.pdf'));
    assert.ok(r4._body.toString().startsWith('%PDF-1.4'));

    // Path traversal blocked
    let r5 = makeRes();
    await handler({ method: 'GET', url: '/api/../etc/passwd', headers: {} }, r5);
    assert.strictEqual(r5._status, 400);
  } finally {
    srv.close();
  }
  console.log('NODE_PROXY_OK');
})();
"""
        proc = subprocess.run(
            ["node", "-e", node_test],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(proc.returncode, 0, f"Node proxy test failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
        self.assertIn("NODE_PROXY_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
