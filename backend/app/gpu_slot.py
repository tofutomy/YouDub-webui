"""跨进程协调 YouDub 和工作台对本机 GPU 的使用。"""

import os
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path


@contextmanager
def gpu_slot(on_wait, check_cancelled):
    # 与 LootGameVideo 的 gpu_slot.py 共用路径和写事务。连接关闭或进程退出时，系统会释放锁。
    path = os.environ.get("LOOTGAMEVIDEO_GPU_LOCK") or Path(tempfile.gettempdir()) / "youdub-lootgamevideo-gpu.sqlite3"
    with closing(sqlite3.connect(path, timeout=0)) as connection:
        waiting = False
        while True:
            check_cancelled()
            try:
                connection.execute("BEGIN IMMEDIATE")
                break
            except sqlite3.OperationalError as error:
                if str(error) != "database is locked":
                    raise
                if not waiting:
                    waiting = True
                    on_wait()
                    connection.execute("PRAGMA busy_timeout = 1000")
        check_cancelled()
        yield
