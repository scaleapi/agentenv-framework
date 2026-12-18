import java.nio.file.Files;
import java.nio.file.Paths;
import java.nio.file.attribute.BasicFileAttributes;

/** A file's modification time as Java reads it, the NIO way and the java.io way: "label epoch_seconds" lines. */
public class FileTimes {
    public static void main(String[] args) throws Exception {
        BasicFileAttributes attrs = Files.readAttributes(Paths.get(args[0]), BasicFileAttributes.class);
        System.out.println("java_nio " + attrs.lastModifiedTime().toMillis() / 1000);
        System.out.println("java_io " + new java.io.File(args[0]).lastModified() / 1000);
    }
}
