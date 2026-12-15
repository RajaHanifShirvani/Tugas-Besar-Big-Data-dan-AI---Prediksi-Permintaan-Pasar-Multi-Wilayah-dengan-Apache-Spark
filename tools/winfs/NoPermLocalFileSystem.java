import java.io.File;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.util.Arrays;

import org.apache.hadoop.fs.FileStatus;
import org.apache.hadoop.fs.LocalFileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.fs.RawLocalFileSystem;
import org.apache.hadoop.fs.permission.FsPermission;

/**
 * Sistem berkas lokal Hadoop tanpa pengaturan izin berkas (chmod).
 * Di Windows, Hadoop membutuhkan winutils.exe/hadoop.dll untuk mengatur dan memeriksa izin
 * berkas. Laptop pribadi tidak membutuhkannya, jadi langkah itu dilewati dan Spark dapat
 * menulis Parquet serta menyimpan model tanpa mengunduh berkas biner tambahan.
 * Dikompilasi otomatis oleh src/spark_session.py (perlu JDK).
 */
public class NoPermLocalFileSystem extends LocalFileSystem {
    public NoPermLocalFileSystem() { super(new Raw()); }

    public static class Raw extends RawLocalFileSystem {
        @Override public void setPermission(Path p, FsPermission permission) throws IOException { }
        @Override public void setOwner(Path p, String user, String group) throws IOException { }

        /** Status tanpa membaca izin Windows (versi bawaan memanggil winutils.exe). */
        @Override public FileStatus getFileStatus(Path p) throws IOException {
            File f = pathToFile(p);
            if (!f.exists()) throw new FileNotFoundException("File " + p + " does not exist");
            return new FileStatus(f.length(), f.isDirectory(), 1, getDefaultBlockSize(p),
                                  f.lastModified(), p.makeQualified(getUri(), getWorkingDirectory()));
        }

        @Override public FileStatus[] listStatus(Path p) throws IOException {
            File f = pathToFile(p);
            if (!f.exists()) throw new FileNotFoundException("File " + p + " does not exist");
            if (f.isFile()) return new FileStatus[] { getFileStatus(p) };
            String[] names = f.list();
            if (names == null) throw new IOException("Tidak bisa membaca folder " + p);
            Arrays.sort(names);
            FileStatus[] out = new FileStatus[names.length];
            for (int i = 0; i < names.length; i++) out[i] = getFileStatus(new Path(p, names[i]));
            return out;
        }
    }
}
