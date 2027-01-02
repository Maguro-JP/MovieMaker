import hashlib,json,tempfile,unittest
from pathlib import Path
from hunyuan15_snapshot_verify import verify_snapshot

class Verify(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache=Path(self.tmp.name)
        self.rev="a"*40
        self.reg=self.cache/"registry.json"
        self.dest=self.cache/"text"/self.rev
        self.dest.mkdir(parents=True)
        self.file=self.dest/"model_index.json"
        self.file.write_bytes(b"correct")
        record={"revision":self.rev,"files":{"model_index.json":{"bytes":7,"sha256":hashlib.sha256(b"correct").hexdigest()}}}
        self.reg.write_text(json.dumps({"text":record,"image":record}))

    def verify(self,mode="text"):
        return verify_snapshot(self.cache,mode,_registry=self.reg)

    def test_valid(self):
        self.assertEqual(self.verify(),self.dest)

    def test_wrong_mode(self):
        with self.assertRaisesRegex(ValueError,"missing"):
            self.verify("image")

    def test_same_length_corruption(self):
        self.file.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError,"does not match"):
            self.verify()

    def test_extra_file_rejected(self):
        (self.dest/"alternative.bin").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError,"file list"):
            self.verify()

    def test_symlink_rejected(self):
        other=self.dest.parent/"other.json"
        self.file.rename(other)
        self.file.symlink_to(other)
        with self.assertRaisesRegex(ValueError,"symbolic link"):
            self.verify()
