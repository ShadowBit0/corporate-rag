"""Loopback-only SMTP/IMAP wire fixture for the S3 integration test."""

import re
import shutil
import ssl
import subprocess
from base64 import b64decode
from contextlib import contextmanager
from email import policy
from email.parser import BytesParser
from pathlib import Path
from socketserver import StreamRequestHandler, ThreadingTCPServer
from threading import Thread

import pytest


class LocalServer(ThreadingTCPServer):
    daemon_threads = True

    def __init__(self, handler, tls, delivered, inbox):
        self.tls, self.delivered, self.inbox = tls, delivered, inbox
        super().__init__(("127.0.0.1", 0), handler)

    def get_request(self):
        connection, address = super().get_request()
        try:
            return self.tls.wrap_socket(connection, server_side=True), address
        except OSError:
            connection.close()
            raise


class SMTP(StreamRequestHandler):
    def handle(self):
        emit = self.wfile.write
        emit(b"220 loopback ESMTP\r\n")
        recipients = []
        expert = False
        while command := self.rfile.readline():
            name, _, arguments = command.rstrip(b"\r\n").partition(b" ")
            name = name.lower()
            if name == b"ehlo":
                emit(b"250-loopback\r\n250 AUTH PLAIN\r\n")
            elif name == b"auth":
                scheme, _, encoded = arguments.partition(b" ")
                expert = scheme == b"PLAIN" and b64decode(encoded) == b"\0expert@example.test\0test"
                emit(b"235 authenticated\r\n" if expert else b"535 denied\r\n")
            elif name == b"mail":
                recipients = []
                emit(b"250 accepted\r\n")
            elif name == b"rcpt":
                recipients.append(arguments.decode().split("<", 1)[1].split(">", 1)[0])
                emit(b"250 accepted\r\n")
            elif name == b"data":
                emit(b"354 end with dot\r\n")
                lines = []
                while line := self.rfile.readline():
                    if line == b".\r\n":
                        break
                    lines.append(line[1:] if line.startswith(b"..") else line)
                message = BytesParser(policy=policy.SMTP).parsebytes(b"".join(lines))
                del message["Authentication-Results"]
                if expert:
                    message["Authentication-Results"] = (
                        "edge.example.test; auth=pass smtp.auth=expert@example.test"
                    )
                self.server.delivered.append((message, recipients))
                if "agent@example.test" in recipients:
                    self.server.inbox.append(message.as_bytes())
                emit(b"250 stored\r\n")
            elif name == b"quit":
                emit(b"221 closing\r\n")
                return
            else:
                emit(b"500 unsupported fixture command\r\n")


class IMAP(StreamRequestHandler):
    def handle(self):
        emit = self.wfile.write
        emit(b"* OK loopback IMAP4rev1\r\n")
        while command := self.rfile.readline():
            tag, verb, *arguments = command.rstrip(b"\r\n").split(maxsplit=2)
            if verb == b"CAPABILITY":
                emit(b"* CAPABILITY IMAP4rev1\r\n")
            elif verb == b"EXAMINE":
                emit(f"* {len(self.server.inbox)} EXISTS\r\n".encode())
                emit(b"* OK [UIDVALIDITY 1] stable\r\n")
            elif verb == b"UID" and arguments[0].startswith(b"SEARCH"):
                start = int(re.search(rb"UID (\d+):\*", arguments[0])[1])
                numbers = " ".join(str(n) for n in range(start, len(self.server.inbox) + 1))
                emit(f"* SEARCH {numbers}\r\n".encode())
            elif verb == b"UID" and arguments[0].startswith(b"FETCH"):
                _, number, item = arguments[0].split(maxsplit=2)
                data = self.server.inbox[int(number) - 1]
                emit(b"* " + number + b" FETCH (UID " + number)
                if item == b"(RFC822.SIZE)":
                    emit(f" RFC822.SIZE {len(data)})\r\n".encode())
                else:
                    emit(f" BODY[] {{{len(data)}}}\r\n".encode() + data + b")\r\n")
            elif verb == b"LOGOUT":
                emit(b"* BYE closing\r\n" + tag + b" OK done\r\n")
                return
            elif verb not in {b"LOGIN", b"CLOSE"}:
                emit(tag + b" BAD unsupported fixture command\r\n")
                continue
            emit(tag + (b" OK [READ-ONLY] selected\r\n" if verb == b"EXAMINE" else b" OK done\r\n"))


@contextmanager
def loopback_gateway(tmp_path, monkeypatch):
    openssl = shutil.which("openssl")
    bundled = Path("C:/Program Files/Git/usr/bin/openssl.exe")
    if not openssl and bundled.is_file():
        openssl = str(bundled)
    if not openssl:
        pytest.skip("OpenSSL is needed for the loopback TLS fixture")
    certificate, key = tmp_path / "loopback.pem", tmp_path / "loopback-key.pem"
    subprocess.run(
        [
            openssl,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=loopback.invalid",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
            "-keyout",
            str(key),
            "-out",
            str(certificate),
        ],
        check=True,
        capture_output=True,
    )
    monkeypatch.setenv("SSL_CERT_FILE", str(certificate))
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(certificate, key)
    delivered, inbox = [], []
    with (
        LocalServer(SMTP, tls, delivered, inbox) as smtp,
        LocalServer(IMAP, tls, delivered, inbox) as imap,
    ):
        threads = [Thread(target=server.serve_forever, daemon=True) for server in (smtp, imap)]
        for thread in threads:
            thread.start()
        try:
            yield smtp.server_address[1], imap.server_address[1], delivered
        finally:
            for server in (smtp, imap):
                server.shutdown()
            for thread in threads:
                thread.join()
