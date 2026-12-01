import threading
import unittest
import urllib.request

from moviemaker import server


class ServerTest(unittest.TestCase):
    def test_top_page_served(self):
        srv = server.make_server(port=0)
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                body = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("MovieMaker", body)
            self.assertIn("指示", body)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
