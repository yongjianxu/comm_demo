"""Manual use or integration with a non-Python client. One private socket per run."""
from pathlib import Path
import argparse
import os
import re
import signal
import socket
import socketserver
from monitor import Monitor

def serve(folder):
    class Request(socketserver.StreamRequestHandler):
        def handle(self):
            self.request.settimeout(5)
            command=self.rfile.readline(256).decode().strip()
            args=command.split()
            if command=='status':
                reply='ACTIVE '+m.current if m.current else 'IDLE'
            elif command=='quit' and m.current is None:
                self.server.finished=True
                reply='CLOSING'
            elif command=='stop' and m.current:
                m.command(None)
                reply=f'DONE {m.count}'
            elif (len(args)==2 and args[0]=='start' and not m.current and
                  re.fullmatch(r'[a-zA-Z0-9._-]{1,100}',args[1]) and args[1] not in m.labels):
                m.command(args[1])
                reply=f'READY {m.count}'
            else:
                reply='ERROR invalid transition or duplicate label'
            self.wfile.write((reply+'\n').encode())

    class Server(socketserver.UnixStreamServer):
        finished=False
        def handle_error(self,request,client_address):
            self.finished=True
            raise

    sock=folder/'monitor.sock'
    with Monitor(folder) as m:
        with Server(str(sock),Request) as service:
            def stop(*args):
                service.finished=True
            service.timeout=0.5
            signal.signal(signal.SIGTERM,stop)
            signal.signal(signal.SIGINT,stop)
            print('IDLE',sock,flush=True)
            try:
                while not service.finished:
                    service.handle_request()
            finally:
                sock.unlink(missing_ok=True)

def client(folder,action,label):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
        sock.settimeout(110)
        sock.connect(str(folder/'monitor.sock'))
        sock.sendall((action+' '+label+'\n').encode())
        reply=sock.makefile('r').readline().strip()
    if not reply or reply.startswith('ERROR'):
        raise SystemExit(reply or 'Missing controller response')
    print(reply)

if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['serve','start','stop','status','quit'])
    parser.add_argument('folder',type=Path)
    parser.add_argument('label',nargs='?',default='')
    args=parser.parse_args()
    path=args.folder.resolve()
    if len(str(path/'monitor.sock').encode())>=108:
        parser.error('Choose a shorter run folder path')
    if (args.action=='start')!=bool(args.label):
        parser.error('Only start takes a label, which must be unique')
    if args.action=='serve':
        serve(path)
    else:
        client(path,args.action,args.label)
