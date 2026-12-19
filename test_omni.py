import base64
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from moviemaker import omni


class OmniTests(unittest.TestCase):
    def test_reject_reflected_input(self):
        with self.assertRaises(ValueError):
            omni.output_video({"steps":[{"type":"user_input","content":[
                {"type":"video","mime_type":"video/mp4","data":"YWJj"}]}]})

    def test_no_key(self):
        with patch.dict(os.environ,{"GEMINI_API_KEY":""}),patch("urllib.request.build_opener") as send:
            with self.assertRaises(ValueError):
                omni.render(b"","",4,"9:16","test.mp4",lambda:None,print)
            send.assert_not_called()

    def test_transport(self):
        png = b"\x89PNG\r\n\x1a\nexample"
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{"GEMINI_API_KEY":"test-secret"}), \
                patch("urllib.request.build_opener") as opener,patch.object(omni,"require_decodable_video") as verify:
            path = Path(tmp)/"result.mp4"
            send = opener.return_value.open
            def run():
                omni.render(png,"踊る",4,"9:16",path,lambda:None,lambda msg:None)
            send.return_value = io.BytesIO(b'{"steps":[]}')
            with self.assertRaises(ValueError):
                run()
            self.assertFalse(path.exists())
            send.return_value = io.BytesIO(json.dumps({"steps":[{"type":"model_output","content":[
                {"type":"video","mime_type":"video/mp4","data":"YWJj"}]}]}).encode())
            run()
            request = send.call_args.args[0]
            data = json.loads(request.data)
            self.assertEqual(request.full_url,omni.URL)
            self.assertNotIn(b"test-secret",request.data)
            self.assertEqual(base64.b64decode(data["input"][0]["data"]),png)
            self.assertEqual(data["input"][1]["text"],"踊る")
            self.assertEqual(data["response_format"]["duration"],"4s")
            verify.assert_called_once()
            self.assertEqual(path.read_bytes(),b"abc")
            with self.assertRaises(FileExistsError):
                run()
            self.assertEqual(send.call_count,2)
