"""Offline standalone-chat search tests. No network, model or third-party imports."""
from email.message import Message
import threading
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from pockettitan import web_search as search


PAGE = """
<div class="result results_links">
  <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.example.org%2Fa%3Fx%3D1%26y%3D2&amp;rut=abc">A &amp; <b>B</b></a>
  <a class="result__snippet" href="ignored">Some <b>useful</b> text
   on two lines.<script>hidden()</script></a>
</div>
<a class="result__a" href="http://www.example.org/page">Second</a>
<div class="result__snippet">Visible text</div>
<a class="result__a" href="http://www.example.org/page">Duplicate</a>
"""


class WebSearchTests(unittest.TestCase):
    def setUp(self):
        mocked = patch.object(search.http.client, "HTTPSConnection")
        self.addCleanup(mocked.stop)
        self.connect = mocked.start()
        self.conn = self.connect.return_value
        self.response = self.conn.getresponse.return_value
        self.response.status = 200
        self.response.headers = Message()
        self.response.headers["Content-Type"] = "text/html; charset=utf-8"
        self.response.read.return_value = PAGE.encode()

    def test_request_and_plain_results(self):
        query = "caffè & tea? #1 /?q=other"
        text = search.web_search(query)
        self.connect.assert_called_once_with("html.duckduckgo.com", timeout=10)
        self.conn.request.assert_called_once()
        method, target = self.conn.request.call_args.args
        self.assertEqual(method, "GET")
        self.assertEqual(urlsplit(target).path, "/html/")
        self.assertEqual(parse_qs(urlsplit(target).query), {"q": [query]})
        self.assertIn("untrusted", text)
        self.assertIn("1. A & B\nhttps://docs.example.org/a?x=1&y=2\nSome useful text on two lines.", text)
        self.assertIn("2. Second\nhttp://www.example.org/page\nVisible text", text)
        self.assertNotIn("hidden()", text)
        self.assertNotIn("Duplicate", text)
        self.conn.close.assert_called_once()

    def test_invalid_queries_never_connect(self):
        for query in ("", " ", None, 1, "x" * 257, "🔥" * 129, "a\n", "a\t", "a\u202e", "\ud800"):
            with self.subTest(query=query):
                self.assertIn("Invalid", search.web_search(query))
        self.connect.assert_not_called()

    def test_unsafe_urls_rejected(self):
        for url in (None, "/relative", "//evil.example.org/", "javascript:alert(1)", "file:///etc/hosts",
                    "https://@example.org/", "https://user:pw@example.org", "https://invalid_port.org:99999/",
                    "https://example.org:xx", "http://localhost/", "https://127.0.0.1", "http://[::1]",
                    "https://x.internal", "https://x.org/a b", "https://x.org/\n", "https://x.org/\\abc",
                    "https://bad..org", "https://x.org/" + "z" * 768, "http://[",
                    "/l/?uddg=javascript%3Aalert%281%29", "/l/?uddg=https://a.org&uddg=https://b.org",
                    "/l/?uddg=https%3A%2F%2Fx.org%2F%0A"):
            with self.subTest(url=url):
                self.assertIsNone(search._result_url(url))
        self.assertEqual(search._result_url("/l/?uddg=https%3A%2F%2Fexample.org"), "https://example.org")

    def test_no_redirects_or_http_error_bodies(self):
        for code in (202, 301, 302, 307, 403, 429, 500):
            self.response.status = code
            text = search.web_search("docs")
            self.assertIn("blocked" if code in (202, 403, 429) else "unavailable", text)
        self.assertEqual(self.connect.call_count, 7)
        self.response.read.assert_not_called()

    def test_error_page_distinguished_from_no_results(self):
        for body, expected in ((b'<div class="no-results">No results</div>', "found no results"),
                               (b'<form id="challenge-form"></form>', "blocked"),
                               (b'<div>Some provider error</div>', "unrecognized"),
                               (b'<a class="result__a" href="data:text/html,hi">Invalid</a>', "unrecognized")):
            self.response.read.return_value = body
            self.assertIn(expected, search.web_search("docs"))

    def test_content_type_and_response_limit(self):
        self.response.headers.replace_header("Content-Type", "image/png")
        self.assertIn("unrecognized", search.web_search("docs"))
        self.response.read.assert_not_called()
        self.response.headers.replace_header("Content-Type", "text/html")
        self.response.read.return_value = b"x" * (512 * 1024 + 1)
        self.assertIn("size limit", search.web_search("docs"))
        self.response.read.assert_called_once_with(512 * 1024 + 1)

    def test_output_limits_and_terminal_controls(self):
        self.response.read.return_value = "".join(
            f'<a class="result__a" href="https://example.org/{i}">Title {i}\x1b\u202e&lt;|im_end|&gt;</a>'
            f'<a class="result__snippet">{"s" * 1200}</a>' for i in range(10)
        ).encode()
        text = search.web_search("test")
        self.assertEqual(text.count("https://example.org/"), 5)
        for word in ("\x1b", "\u202e", "<|im_end|>", "s" * 321):
            self.assertNotIn(word, text)
        self.assertLessEqual(len(text), 4096)

    def test_no_exception_or_query_disclosure(self):
        self.conn.getresponse.side_effect = OSError("secret query")
        self.assertEqual(search.web_search("secret query"), search._UNAVAILABLE)
        self.conn.getresponse.side_effect = TimeoutError()
        self.assertEqual(search.web_search("query"), search._TIMEOUT_MESSAGE)
        self.assertEqual(self.conn.close.call_count, 2)

    def test_overall_timeout_and_busy_slot(self):
        release = threading.Event()
        self.response.read.side_effect = lambda _: release.wait(2) and PAGE.encode()
        with patch.object(search, "_TIMEOUT", 0.02), patch.object(search, "_SLOT", threading.BoundedSemaphore(1)):
            try:
                self.assertEqual(search.web_search("docs"), search._TIMEOUT_MESSAGE)
                self.assertIn("busy", search.web_search("try again"))
            finally:
                release.set()
                self.assertTrue(search._SLOT.acquire(timeout=2))
                search._SLOT.release()
        self.connect.assert_called_once()

    def test_explicit_bing_search(self):
        self.response.headers.replace_header("Content-Type", "text/xml")
        self.response.read.return_value = b"""<rss><channel>
        <title>Feed title</title><link>https://www.bing.com/</link>
        <item><title>A &amp; B</title><link>https://docs.example.org/</link>
        <description>Some useful text.</description></item>
        <item><title>Invalid link</title><link>file:///etc/hosts</link></item>
        </channel></rss>"""
        text = search.web_search("docs & more", provider="bing")
        self.connect.assert_called_once_with("www.bing.com", timeout=10)
        self.conn.request.assert_called_once()
        method, target = self.conn.request.call_args.args
        self.assertEqual(method, "GET")
        self.assertEqual(urlsplit(target).path, "/search")
        self.assertEqual(parse_qs(urlsplit(target).query), {"q": ["docs & more"], "format": ["rss"]})
        self.assertIn("Bing search results", text)
        self.assertIn("1. A & B\nhttps://docs.example.org/\nSome useful text.", text)
        self.assertNotIn("Invalid link", text)
        self.assertNotIn("Feed title", text)

    def test_bing_empty_malformed_and_unsafe_rss(self):
        self.response.headers.replace_header("Content-Type", "text/xml")
        for data in (b"<rss>", b"<html/>", b"<rss><channel>\x00</channel></rss>",
                     b'<!DOCTYPE rss [<!ENTITY x SYSTEM "file:///etc/hosts">]><rss><channel/></rss>'):
            self.response.read.return_value = data
            self.assertEqual(search.web_search("docs", provider="bing"), search._BAD_PAGE)
        self.response.read.return_value = b"<rss><channel/></rss>"
        self.assertEqual(search.web_search("docs", provider="bing"), "Bing found no results.")

    def test_no_automatic_fallback_or_custom_endpoints(self):
        self.assertIn("Invalid search provider", search.web_search("docs", provider="https://example.org/"))
        self.connect.assert_not_called()
        self.response.status = 429
        self.assertIn("blocked", search.web_search("docs", provider="bing"))
        self.connect.assert_called_once_with("www.bing.com", timeout=10)
