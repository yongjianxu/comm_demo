"""Private replay-control socket used only by the benchmark client."""
from contextlib import contextmanager
from pathlib import Path
import os, socket, socketserver, threading, traceback

def notify(label):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(110)
        sock.connect(os.environ['DIAG_SOCKET'])
        sock.sendall((label or 'STOP').encode())
        sock.shutdown(socket.SHUT_WR)
        if sock.makefile('rb').readline()!=b'OK\n':
            raise RuntimeError('monitor acknowledgment missing')

@contextmanager
def replay(label):
    if label is not None:
        notify(label)
    try:
        yield
    finally:
        if label is not None:
            notify(None)

@contextmanager
def server(mon,folder):
    path=str(folder/'ctrl.sock')
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.request.settimeout(5)
            label=self.rfile.read(256).decode()
            if not label:
                return
            mon.command(None if label=='STOP' else label)
            self.wfile.write(b'OK\n')
    with socketserver.UnixStreamServer(path,Handler) as s:
        thread=threading.Thread(target=s.serve_forever,kwargs={'poll_interval':.2},daemon=True)
        thread.start()
        os.environ['DIAG_SOCKET']=path
        try:
            yield
        finally:
            s.shutdown()
            thread.join()
            os.environ.pop('DIAG_SOCKET',None)
            Path(path).unlink(missing_ok=True)
