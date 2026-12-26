"""Only this bundle's child processes need the Python 3.10 backports."""

import sys

if sys.version_info[:2] == (3, 10):
    import datetime
    import hashlib

    datetime.UTC = datetime.UTC

    def file_digest(stream, digest):
        h = hashlib.new(digest) if isinstance(digest, str) else digest()
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
        return h

    hashlib.file_digest = file_digest
