"""HTTP connections shared by the local client and SSH tunnel probe."""

import http.client


def http_call(port, method, path, body=None, headers=None, timeout=10, host='127.0.0.1'):
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        return conn, conn.getresponse()
    except BaseException:
        conn.close()
        raise
