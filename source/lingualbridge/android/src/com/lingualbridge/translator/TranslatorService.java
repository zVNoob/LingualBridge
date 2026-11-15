package com.lingualbridge.translator;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.Environment;
import android.os.IBinder;
import android.os.PowerManager;

import java.io.File;
import java.io.FileOutputStream;
import java.io.FileWriter;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;

/**
 * Runs the native translator (s2st_mono, shipped unchanged as libs2st_mono.so) and acts as its button box.
 *
 * The translator talks to a button box over a serial port, one byte per message. vesp (libvesp.so) makes a
 * virtual one (a pseudo-terminal) and takes "presses" from a FIFO; this service writes those presses and
 * does what translator_boot.sh does on a rooted phone: start the translator for a mode, restart it after a
 * crash or once cool, rest on request.
 *
 * Logs go to /storage/emulated/0/Documents/LingualBridge/DATE-TIME/, one folder per app start (readable without root):
 *   app.log            this service (starts, exits, presses)
 *   translator.log     the translator's own output
 *   translator-DATE-TIME.jsonl   one per run, written when it ends: one line per utterance (heard, said, timings)
 *   esp.log            the virtual box (presses and the translator's answers)
 */
public class TranslatorService extends Service {
    static final String ACTION_PRESS = "com.lingualbridge.translator.PRESS";
    static final String EXTRA_KEY = "key";
    static final String[] MODE_NAMES = {"", "English ↔ Vietnamese", "Chinese ↔ Vietnamese", "Korean ↔ Vietnamese"};

    // read by MainActivity (same process)
    static volatile String status = "starting";
    static volatile int liveMode = 0;
    static volatile File logDir, dataDir;
    static volatile String problem = "";

    private final ScheduledExecutorService exec = Executors.newSingleThreadScheduledExecutor();
    private Process vesp, mono;
    private File tty, fifo, stateFile;
    private int runMode = 0;          // mode the translator was started for / switched to
    private int wantMode = 0;         // mode to (re)start when allowed; 0 = rest
    private boolean hot = false;
    private long hotSince = 0;
    private final List<Long> crashes = new ArrayList<>();
    private PowerManager.WakeLock wake;

    @Override public IBinder onBind(Intent i) { return null; }

    @Override public void onCreate() {
        super.onCreate();
        dataDir = getExternalFilesDir(null);
        // One folder per app start. Files in Documents belong to the app install that made them: after a reinstall
        // the old ones cannot be written (EACCES, 2026-11-15), but a new folder always can.
        String session = new SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(new Date());
        File docs = new File(new File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOCUMENTS), "LingualBridge"), session);
        if (!docs.mkdirs() || !new File(docs, "app.log").canWrite() && !touch(new File(docs, "app.log")))
            docs = new File(new File(dataDir, "logs"), session);
        docs.mkdirs();
        logDir = docs;
        startForeground(1, notification("Ready: choose a language pair"), ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE);
        PowerManager pm = getSystemService(PowerManager.class);
        wake = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "LingualBridge:translator");
        pm.addThermalStatusListener(exec, this::onThermal);
        exec.execute(this::unpackEspeak);
        exec.execute(this::unpackModels);
        exec.execute(this::startVesp);
        exec.scheduleWithFixedDelay(this::tick, 1, 1, TimeUnit.SECONDS);
        log("service started; data " + dataDir + ", logs " + logDir);
    }

    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent != null && ACTION_PRESS.equals(intent.getAction())) {
            String k = intent.getStringExtra(EXTRA_KEY);   // a String, so `am ... --es key 2` can press too
            final char key = k == null || k.isEmpty() ? ' ' : k.charAt(0);
            exec.execute(() -> press(key));
        }
        return START_NOT_STICKY;
    }

    @Override public void onDestroy() {
        log("service stopped");
        exec.shutdownNow();
        if (mono != null) mono.destroyForcibly();
        if (vesp != null) vesp.destroyForcibly();
        if (wake.isHeld()) wake.release();
        status = "stopped"; liveMode = 0;
        super.onDestroy();
    }

    // ── presses ─────────────────────────────────────────────────────────────────────────────────────────

    private void press(char key) {
        log("press " + key);
        if (key >= '1' && key <= '3') {
            int m = key - '0';
            wantMode = m; crashes.clear();
            if (alive(mono)) { send(key); runMode = m; }
            else if (!hot) startMono(m);
            else setStatus("Too hot: mode " + m + " starts when the phone cools down");
        } else if (key == '0') {
            wantMode = 0;
            if (alive(mono)) { send('0'); setStatus("Resting: unloading the models"); }
            else setStatus("Resting");
        } else if (key == '+' || key == '-') {
            if (alive(mono)) send(key);
        }
    }

    private void send(char c) {
        try (FileOutputStream o = new FileOutputStream(fifo)) { o.write(c); }
        catch (Exception e) { log("cannot write " + fifo + ": " + e); }
    }

    // ── processes ───────────────────────────────────────────────────────────────────────────────────────

    private String lib(String name) { return getApplicationInfo().nativeLibraryDir + "/" + name; }

    private void startVesp() {
        File f = getFilesDir();
        tty = new File(f, "esp.tty"); fifo = new File(f, "esp.in"); stateFile = new File(f, "esp.state");
        try {
            vesp = new ProcessBuilder(lib("libvesp.so"), tty.getPath(), fifo.getPath(), stateFile.getPath(),
                    new File(logDir, "esp.log").getPath()).redirectErrorStream(true)
                    .redirectOutput(ProcessBuilder.Redirect.appendTo(new File(logDir, "app.log"))).start();
            for (int i = 0; i < 50 && !fifo.exists(); i++) Thread.sleep(100);
            log("virtual button box: " + tty);
            setStatus("Ready: choose a language pair");
        } catch (Exception e) {
            problem = "Cannot start the button box: " + e;
            log(problem);
        }
    }

    /** espeak-ng-data (phoneme rules, in the APK's assets) -> files/espeak-ng-data, once per app version. */
    private void unpackEspeak() {
        File dst = new File(getFilesDir(), "espeak-ng-data"), mark = new File(dst, ".app-version");
        String ver;
        try { ver = Long.toString(getPackageManager().getPackageInfo(getPackageName(), 0).getLongVersionCode())
                + "-" + getPackageManager().getPackageInfo(getPackageName(), 0).lastUpdateTime; }
        catch (Exception e) { ver = "?"; }
        if (read(mark).equals(ver)) return;
        try {
            copyAsset("espeak-ng-data", dst);
            try (FileWriter w = new FileWriter(mark)) { w.write(ver); }
            log("espeak-ng-data unpacked to " + dst);
        } catch (Exception e) { problem = "Cannot unpack espeak-ng-data: " + e; log(problem); }
    }

    private void copyAsset(String path, File dst) throws java.io.IOException {
        String[] kids = getAssets().list(path);
        if (kids != null && kids.length > 0) {
            dst.mkdirs();
            for (String k : kids) copyAsset(path + "/" + k, new File(dst, k));
            return;
        }
        try (java.io.InputStream in = getAssets().open(path); FileOutputStream out = new FileOutputStream(dst)) {
            byte[] b = new byte[65536]; int n;
            while ((n = in.read(b)) > 0) out.write(b, 0, n);
        }
    }

    /**
     * The APK carries the models as uncompressed assets, models/model/* and models/voices/*: copy them into the
     * app's folder on first start (about 3 GB; skipped when they are already there).
     */
    private void unpackModels() {
        try {
            List<String[]> todo = new ArrayList<>();   // {asset path, destination}
            long total = 0;
            for (String sub : new String[]{"model", "voices"}) {
                String[] names = getAssets().list("models/" + sub);
                if (names == null) continue;
                for (String n : names) {
                    String a = "models/" + sub + "/" + n;
                    File d = new File(new File(dataDir, sub), n);
                    long len;
                    try (android.content.res.AssetFileDescriptor fd = getAssets().openFd(a)) { len = fd.getLength(); }
                    if (d.length() == len) continue;
                    todo.add(new String[]{a, d.getPath()});
                    total += len;
                }
            }
            if (todo.isEmpty()) return;
            log("copying " + todo.size() + " model files (" + total / 1048576 + " MB) out of the APK");
            long done = 0; byte[] b = new byte[1 << 20];
            for (String[] t : todo) {
                File d = new File(t[1]), part = new File(t[1] + ".part");
                d.getParentFile().mkdirs();
                try (java.io.InputStream in = getAssets().open(t[0]); FileOutputStream out = new FileOutputStream(part)) {
                    int n;
                    while ((n = in.read(b)) > 0) {
                        out.write(b, 0, n); done += n;
                        if ((done & ((64 << 20) - 1)) < n)
                            setStatus("Preparing the models (first start only): " + (100 * done / total) + "%");
                    }
                }
                if (!part.renameTo(d)) throw new java.io.IOException("cannot rename " + part);
            }
            log("models copied");
            setStatus("Ready: choose a language pair");
        } catch (Exception e) {
            problem = "Cannot copy the models out of the APK: " + e + " (is there 3.5 GB free?)";
            setStatus("Error (see below)"); log(problem);
        }
    }

    private List<String> translatorCommand(int mode) {
        // the translator writes this file when it exits, replacing any old one: one file per run
        String jsonl = new File(logDir, "translator-" + new SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(new Date()) + ".jsonl").getPath();
        return new ArrayList<>(Arrays.asList(lib("libs2st_mono.so"), "--live",
                "--asr", "model/qwen3-asr-1.7b-4lang-r7-q4km.gguf", "--mmproj", "model/mmproj-q8_0.gguf",
                "--mt", "model/hy-mt2-1.8b-q6_k.gguf", "--voices", "voices", "--espeak-data", getFilesDir().getPath(),
                "--asr-dev", "HTP1", "--mt-dev", "HTP0", "--asr-enc-dev", "GPUOpenCL", "--asr-fallback",
                "--segment-langs", "en,vi,ko", "--no-too-fast", "--max-temp", "85",
                "--silero", "model/silero_vad.onnx", "--min-seg", "1.5", "--out", jsonl,
                "--esp", tty.getPath(), "--esp-mode", Integer.toString(mode)));
    }

    private String missingData() {
        String[] need = {"model/qwen3-asr-1.7b-4lang-r7-q4km.gguf", "model/mmproj-q8_0.gguf",
                "model/hy-mt2-1.8b-q6_k.gguf", "model/silero_vad.onnx", "voices/en_US-ryan-medium.onnx",
                "voices/vi_VN-csa-voice-piper-v3-medium.onnx", "voices/zh_CN-huayan-medium.onnx", "voices/piper_ko_female_v1.onnx"};
        for (String n : need) if (!new File(dataDir, n).canRead()) return n;
        return null;
    }

    private void startMono(int mode) {
        String miss = missingData();
        if (miss != null) {
            problem = "Models not installed: " + new File(dataDir, miss) + " is missing. Run install_apk.sh.";
            setStatus("Models missing (see below)"); log(problem); return;
        }
        problem = "";
        try {
            ProcessBuilder pb = new ProcessBuilder(translatorCommand(mode)).directory(dataDir).redirectErrorStream(true)
                    .redirectOutput(ProcessBuilder.Redirect.appendTo(new File(logDir, "translator.log")));
            String libDir = getApplicationInfo().nativeLibraryDir;
            pb.environment().put("LD_LIBRARY_PATH", libDir + ":/system/lib64:/vendor/lib64");   // system first: libaaudio needs the system libbinder
            pb.environment().put("ADSP_LIBRARY_PATH", libDir + ";/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/vendor/dsp");
            appendRaw("translator.log", "\n=== " + now() + " start, mode " + mode + "\n");
            try (FileWriter w = new FileWriter(stateFile)) { w.write("loading " + mode + "\n"); }   // not the last run's state
            mono = pb.start();
            runMode = mode; wantMode = mode;
            if (!wake.isHeld()) wake.acquire();
            setStatus("Loading " + MODE_NAMES[mode] + " (about 25 s)…");
            log("translator started for mode " + mode);
            final Process p = mono;
            new Thread(() -> watch(p), "translator-watch").start();
        } catch (Exception e) {
            problem = "Cannot start the translator: " + e;
            setStatus("Error (see below)"); log(problem);
        }
    }

    private void watch(Process p) {
        int rc;
        try { rc = p.waitFor(); } catch (InterruptedException e) { return; }
        exec.execute(() -> exited(p, rc));
    }

    private void exited(Process p, int rc) {
        if (p != mono) return;
        mono = null; liveMode = 0;
        if (wake.isHeld()) wake.release();
        String tail = tail(new File(logDir, "translator.log"), 4000);
        long now = System.currentTimeMillis();
        if (tail.contains("THERMAL STOP")) {
            hot = true; hotSince = now;
            log("translator thermal stop (rc " + rc + "); restarts when cool");
            setStatus("Too hot: paused, restarts when the phone cools down");
        } else if (rc == 0) {
            log("translator exited: resting");
            if (wantMode == 0) setStatus("Resting: choose a language pair");
        } else {
            crashes.add(now);
            crashes.removeIf(t -> now - t > 300_000);
            log("translator exited rc=" + rc + "; last output: " + lastLine(tail));
            if (crashes.size() >= 3) {
                wantMode = 0; crashes.clear();
                problem = "The translator stopped 3 times in 5 minutes (rc " + rc + "). Last output: " + lastLine(tail);
                setStatus("Error: press a language pair to retry");
            } else {
                setStatus("Restarting after an error…");
                final int m = wantMode;
                exec.schedule(() -> { if (mono == null && wantMode == m && m > 0 && !hot) startMono(m); }, 5, TimeUnit.SECONDS);
            }
        }
    }

    // ── state, thermal ──────────────────────────────────────────────────────────────────────────────────

    private void tick() {
        if (hot && !alive(mono) && System.currentTimeMillis() - hotSince > 60_000
                && getSystemService(PowerManager.class).getCurrentThermalStatus() <= PowerManager.THERMAL_STATUS_LIGHT) {
            hot = false;   // the translator's own limit (THERMAL STOP) or Android's: cooled for a minute
            log("cool again");
            if (wantMode > 0) startMono(wantMode); else setStatus("Resting: choose a language pair");
        }
        if (!alive(mono) || stateFile == null) return;
        String s = read(stateFile).trim();
        if (s.matches("mode [1-9] live")) {
            int m = s.charAt(5) - '0';
            if (m != liveMode) { liveMode = m; runMode = m; log("live: mode " + m); }
            setStatus("Live: " + MODE_NAMES[Math.min(m, 3)] + ". Speak.");
        } else if (s.startsWith("loading")) {
            setStatus("Switching…");
        } else if (s.startsWith("rest")) {
            setStatus("Resting: unloading the models");
        }
    }

    private void onThermal(int st) {
        if (st >= PowerManager.THERMAL_STATUS_SEVERE && alive(mono)) {
            hot = true; hotSince = System.currentTimeMillis();
            log("thermal status " + st + ": resting until cool");
            send('0');
            setStatus("Too hot: paused, restarts when the phone cools down");
        }   // cooling down is handled in tick(): restart a minute after it is cool
    }

    private void setStatus(String s) {
        if (s.equals(status)) return;
        status = s;
        getSystemService(NotificationManager.class).notify(1, notification(s));
    }

    private Notification notification(String text) {
        NotificationManager nm = getSystemService(NotificationManager.class);
        nm.createNotificationChannel(new NotificationChannel("translator", "Translator", NotificationManager.IMPORTANCE_LOW));
        PendingIntent open = PendingIntent.getActivity(this, 0, new Intent(this, MainActivity.class), PendingIntent.FLAG_IMMUTABLE);
        return new Notification.Builder(this, "translator").setContentTitle("LingualBridge").setContentText(text)
                .setSmallIcon(android.R.drawable.ic_btn_speak_now).setContentIntent(open).setOngoing(true).build();
    }

    // ── small helpers ───────────────────────────────────────────────────────────────────────────────────

    private static boolean touch(File f) {
        try { return f.createNewFile() || f.canWrite(); } catch (Exception e) { return false; }
    }

    private static boolean alive(Process p) { return p != null && p.isAlive(); }

    private static String now() { return new SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(new Date()); }

    private void log(String s) { appendRaw("app.log", now() + " " + s + "\n"); }

    private void appendRaw(String name, String s) {
        try (FileWriter w = new FileWriter(new File(logDir, name), true)) { w.write(s); } catch (Exception ignored) { }
    }

    static String read(File f) {
        try { return new String(Files.readAllBytes(f.toPath()), StandardCharsets.UTF_8); } catch (Exception e) { return ""; }
    }

    static String tail(File f, int bytes) {
        try (RandomAccessFile r = new RandomAccessFile(f, "r")) {
            long n = r.length(), start = Math.max(0, n - bytes);
            byte[] b = new byte[(int) (n - start)];
            r.seek(start); r.readFully(b);
            return new String(b, StandardCharsets.UTF_8);
        } catch (Exception e) { return ""; }
    }

    private static String lastLine(String s) {
        String[] l = s.trim().split("\n");
        return l.length == 0 ? "" : l[l.length - 1];
    }
}
