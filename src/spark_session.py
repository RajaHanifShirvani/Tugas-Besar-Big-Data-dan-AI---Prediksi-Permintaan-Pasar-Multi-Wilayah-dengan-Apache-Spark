import os
import sys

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
    spark = (
        SparkSession.builder.appName(app_name)
        .master(f"local[{getattr(cfg, 'cores', '*')}]")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.memory", cfg.driver_memory)
        .config("spark.sql.shuffle.partitions", str(cfg.shuffle_partitions))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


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
    tmp = os.environ.get("SPARK_SHORT_TMP") or os.path.join(os.environ.get("PUBLIC", "C:\\Users\\Public"),
                                                           "spark-tmp")
    os.makedirs(tmp, exist_ok=True)
    opt = f"-Djdk.net.unixdomain.tmpdir={tmp.replace(os.sep, '/')}"
    cur = os.environ.get("JAVA_TOOL_OPTIONS", "")
    if "unixdomain.tmpdir" not in cur:
        os.environ["JAVA_TOOL_OPTIONS"] = (cur + " " + opt).strip()


def can_write_files() -> bool:
    """Di Windows, Spark/Hadoop butuh winutils.exe (HADOOP_HOME) untuk MENULIS file
    (Parquet, model). Tanpa itu pipeline tetap bisa jalan dengan menyimpan data di memori/disk
    lokal Spark (checkpoint) alih-alih Parquet."""
    if os.name != "nt":
        return True
    home = os.environ.get("HADOOP_HOME") or os.environ.get("hadoop.home.dir")
    return bool(home) and os.path.exists(os.path.join(home, "bin", "winutils.exe"))
