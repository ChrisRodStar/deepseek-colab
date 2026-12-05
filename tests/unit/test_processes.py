"""Tests for processes."""

import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from deepseek_colab import colab, processes, tunnel


class ProcessesTests(unittest.TestCase):
    def test_ssh_cmd_windows_quoting(self):
        command = [r'C:\Users\Jo Doe\.local\bin\colab.exe', '--auth', 'oauth2']
        ssh_key = r'C:\Users\Jo Doe\llm 100%\state\id_ed25519'
        with patch.object(colab, 'COLAB', command), patch.object(tunnel, 'SSH_KEY', ssh_key), patch.object(tunnel, 'NAME', 'unit'):
            cmd = tunnel.ssh_cmd(28999, win=True)
        self.assertEqual(cmd[cmd.index('-F') + 1], 'NUL')
        self.assertIn('UserKnownHostsFile=NUL', cmd)
        self.assertEqual(cmd[cmd.index('-i') + 1], r'C:\Users\Jo Doe\llm 100%\state\id_ed25519')
        self.assertEqual(cmd[cmd.index('-L') + 1], '127.0.0.1:28999:127.0.0.1:18080')
        self.assertIn(r'ProxyCommand="C:\Users\Jo Doe\.local\bin\colab.exe" --auth oauth2 ssh --proxy-mode -s unit -i '
                      r'"C:\Users\Jo Doe\llm 100%%\state\id_ed25519"', cmd)
        self.assertEqual(cmd[-1], 'unit')

    def test_split_cmd(self):
        self.assertEqual(processes.split_cmd(r'"C:\Program Files\Py\python.exe" C:\t\fake.py', win=True),
                         [r'C:\Program Files\Py\python.exe', r'C:\t\fake.py'])
        self.assertEqual(processes.split_cmd("python3 '/a b/c.py'", win=False), ['python3', '/a b/c.py'])

    def test_proc_identity(self):
        self.assertTrue(processes.alive(processes.me()))
        with patch.object(processes, 'proc_start', return_value='current'):
            self.assertFalse(processes.alive({'pid': os.getpid(), 'start': 'other'}))
        p = subprocess.Popen(['true'])
        p.wait()
        self.assertIsNone(processes.proc_start(p.pid))
        self.assertFalse(processes.alive({'pid': p.pid, 'start': None}))

    def test_auto_create_detection(self):
        p = subprocess.Popen([sys.executable, '-c', "import sys; sys.stderr.write(\"[colab] Creating runtime 'unit'...\\n\")"], stderr=subprocess.PIPE)
        hits = []
        tunnel.drain_tunnel_stderr(p, lambda: hits.append(1))
        p.wait()
        p.stderr.close()
        self.assertEqual(hits, [1])
