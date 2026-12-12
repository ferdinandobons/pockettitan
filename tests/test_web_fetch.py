"""Public page handling without real DNS or HTTP."""
from email.message import Message
import socket
import unittest
from unittest.mock import patch, Mock

from pockettitan import web_fetch as f


class Fetch(unittest.TestCase):
    def response(self, status=200, location=None, body=b"<h1>Title</h1>"):
        res = Mock(status=status, headers=Message())
        res.headers["Content-Type"] = "text/html"
        if location:
            res.headers["Location"] = location
        res.read.return_value = body
        return res

    def test_denied_before_dns(self):
        with patch.object(socket, "getaddrinfo") as dns:
            for url in ["file:///tmp/x", "http://example.org", "https://127.0.0.1", "https://localhost/",
                        "https://user@example.com", "https://example.com:8080/", "https://home.local/"]:
                self.assertEqual(f.web_fetch(url), f._BLOCKED)
            dns.assert_not_called()

    def test_private_and_mixed_records(self):
        for ip in ("127.0.0.1", "10.0.0.1", "169.254.169.254", "::1", "fe80::1", "::ffff:10.1.1.1",
                   "224.1.2.3", "64:ff9b::a00:1"):
            with patch.object(socket, "getaddrinfo", return_value=[
                    (2, 1, 6, "", ("8.8.8.8", 443)), (2, 1, 6, "", (ip, 443))]), patch.object(socket, "socket") as sock:
                with self.assertRaises(ValueError):
                    f._Connection("example.org").connect()
                sock.assert_not_called()

    def test_tls_uses_original_name_and_checked_address(self):
        conn = f._Connection("example.org")
        conn._context = Mock()
        with patch.object(socket, "getaddrinfo", return_value=[(2, 1, 6, "", ("8.8.8.8", 443))]) as dns, \
                patch.object(socket, "socket") as sock:
            conn.connect()
            dns.assert_called_once()
            sock.return_value.connect.assert_called_once_with(("8.8.8.8", 443))
            conn._context.wrap_socket.assert_called_once_with(sock.return_value, server_hostname="example.org")

    def test_extract_and_redirect(self):
        with patch.object(f, "_Connection") as conn:
            conn.return_value.getresponse.side_effect = [
                self.response(301, "/page"), self.response(body=b"<script>bad()</script><style>css</style>"
                    b"<nav>links</nav><main>Hello &amp; welcome</main>")]
            result = f.web_fetch("https://example.org/")
            self.assertIn("https://example.org/page", result)
            self.assertIn("Hello & welcome", result)
            self.assertNotIn("bad()", result)
            self.assertNotIn("links", result)
            self.assertEqual(conn.return_value.close.call_count, 2)

    def test_cross_site_redirect_and_body_limits(self):
        with patch.object(f, "_Connection") as conn:
            conn.return_value.getresponse.return_value = self.response(302, "https://other.example/")
            self.assertIn("refused", f.web_fetch("https://example.org/"))
            self.assertEqual(conn.call_count, 1)
            conn.return_value.getresponse.return_value = self.response(body=b"A" * (f._MAX_BODY + 1))
            self.assertIn("exceeds", f.web_fetch("https://example.org/"))
            conn.return_value.getresponse.return_value.headers.replace_header("Content-Type", "application/pdf")
            self.assertIn("Tool failed", f.web_fetch("https://example.org/"))
