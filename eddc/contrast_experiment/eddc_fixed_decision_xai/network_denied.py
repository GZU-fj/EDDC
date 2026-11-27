"""Hermetic local verification boundary, installed before application imports."""
import socket
from contextlib import ExitStack, contextmanager
from unittest.mock import patch


@contextmanager
def deny_network():
    with ExitStack() as stack:
        for name in ("connect", "connect_ex", "send", "sendall", "sendto", "sendmsg", "bind", "listen", "accept"):
            if hasattr(socket.socket, name):
                stack.enter_context(patch.object(socket.socket, name, side_effect=AssertionError("NETWORK_FORBIDDEN")))
        for name in ("create_connection", "getaddrinfo", "gethostbyname", "gethostbyname_ex"):
            stack.enter_context(patch.object(socket, name, side_effect=AssertionError("DNS_OR_NETWORK_FORBIDDEN")))
        yield
