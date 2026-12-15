import glob
import os
import shutil
import subprocess
import sys
import zipfile

from pyspark.sql import SparkSession


def get_spark(cfg, app_name: str = "FavoritaDemandForecasting") -> SparkSession:
    # Pastikan worker Spark memakai interpreter Python yang sama (penting di Windows/venv)
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    if os.name == "nt":
        _windows_fixes()
    # Mode lokal tidak butuh IP jaringan. Tanpa ini Spark memakai IP WiFi/LAN saat itu; bila jaringan
    # berganti (IP berubah) muncul "BindException: Cannot assign requested address ... sparkDriver".
    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
    builder = (
        SparkSession.builder.appName(app_name)
        .master(f"local[{getattr(cfg, 'cores', '*')}]")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.memory", cfg.driver_memory)
        .config("spark.sql.shuffle.partitions", str(cfg.shuffle_partitions))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
    )
    jar = _winfs_jar()
    if jar:
        builder = (builder.config("spark.driver.extraClassPath", jar)
                          .config("spark.hadoop.fs.file.impl", "NoPermLocalFileSystem"))
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    if os.name == "nt":
        _full_speed(os.getpid())
        _full_speed(int(spark._jvm.java.lang.ProcessHandle.current().pid()))
    return spark


def _full_speed(pid: int):
    """Windows 11 menaruh proses latar belakang (mis. kernel notebook) dalam mode hemat daya
    (EcoQoS) sehingga Spark bisa berjalan beberapa kali lebih lambat. Dimatikan untuk proses ini saja."""
    import ctypes

    class Throttling(ctypes.Structure):
        _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]

    k = ctypes.windll.kernel32
    k.OpenProcess.restype = ctypes.c_void_p
    h = k.OpenProcess(0x0200, False, pid)                       # PROCESS_SET_INFORMATION
    if h:
        info = Throttling(1, 1, 0)                              # EXECUTION_SPEED: kendalikan, matikan
        k.SetProcessInformation(ctypes.c_void_p(h), 4, ctypes.byref(info), ctypes.sizeof(info))
        k.CloseHandle(ctypes.c_void_p(h))


def _windows_fixes():
    import pyspark
    # 1) Skrip spark-submit.cmd gagal bila path instalasi PySpark mengandung spasi
    if " " in os.path.dirname(pyspark.__file__):
        raise SystemExit(
            "PySpark terpasang di path yang mengandung spasi:\n  " + os.path.dirname(pyspark.__file__)
            + "\nBuat virtualenv di folder tanpa spasi, mis.:\n"
            "  python -m venv D:\\venvs\\favorita\n"
            "  D:\\venvs\\favorita\\Scripts\\python -m pip install -r requirements.txt")
    # 2) JDK >= 16 di Windows memakai socket AF_UNIX di folder temp; folder temp yang panjang/
    #    berformat 8.3 memicu 'Unable to establish loopback connection'. Pakai folder pendek.
    tmp = _short_tmp()
    opt = f"-Djdk.net.unixdomain.tmpdir={tmp.replace(os.sep, '/')}"
    cur = os.environ.get("JAVA_TOOL_OPTIONS", "")
    if "unixdomain.tmpdir" not in cur:
        os.environ["JAVA_TOOL_OPTIONS"] = (cur + " " + opt).strip()


def _short_tmp():
    """Folder kerja pendek tanpa spasi (dipakai Java/Spark di Windows)."""
    tmp = os.environ.get("SPARK_SHORT_TMP") or os.path.join(os.environ.get("PUBLIC", "C:\\Users\\Public"),
                                                           "spark-tmp")
    os.makedirs(tmp, exist_ok=True)
    return tmp


def _has_winutils() -> bool:
    home = os.environ.get("HADOOP_HOME") or os.environ.get("hadoop.home.dir")
    return bool(home) and os.path.exists(os.path.join(home, "bin", "winutils.exe"))


def _winfs_jar():
    """Windows tanpa winutils.exe: kompilasi tools/winfs/NoPermLocalFileSystem.java (sekali saja)
    agar Spark tetap bisa menulis Parquet dan menyimpan model. None bila tidak perlu/tidak bisa."""
    if os.name != "nt" or _has_winutils():
        return None
    import pyspark
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = os.path.join(root, "tools", "winfs", "NoPermLocalFileSystem.java")
    jar = os.path.join(_short_tmp(), "winfs.jar")
    if not os.path.exists(src):
        return None
    if os.path.exists(jar) and os.path.getmtime(jar) >= os.path.getmtime(src):
        return jar.replace(os.sep, "/")
    api = glob.glob(os.path.join(os.path.dirname(pyspark.__file__), "jars", "hadoop-client-api-*.jar"))
    if not shutil.which("javac") or not api:
        return None
    out = os.path.join(_short_tmp(), "winfs-classes")
    os.makedirs(out, exist_ok=True)
    r = subprocess.run(["javac", "-nowarn", "--release", "8", "-cp", api[0], "-d", out, src],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print("[spark] gagal mengompilasi winfs:", r.stderr[:300])
        return None
    with zipfile.ZipFile(jar, "w") as z:            # berkas .jar adalah zip biasa
        for c in glob.glob(os.path.join(out, "*.class")):
            z.write(c, os.path.basename(c))
    return jar.replace(os.sep, "/")


def can_write_files() -> bool:
    """True bila Spark bisa MENULIS berkas (Parquet, model). Di Windows perlu winutils.exe atau
    kelas pengganti di tools/winfs; tanpa keduanya pipeline memakai checkpoint lokal Spark."""
    return os.name != "nt" or _has_winutils() or _winfs_jar() is not None
