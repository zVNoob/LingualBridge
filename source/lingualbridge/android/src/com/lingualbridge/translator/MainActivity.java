package com.lingualbridge.translator;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.File;

/** The on-screen button box: three language pairs, rest, volume, and what was heard and said. */
public class MainActivity extends Activity {
    private static final int BG = 0xFF101418, CARD = 0xFF1C232B, TEXT = 0xFFE8EDF2, DIM = 0xFF8A97A5,
            ACCENT = 0xFF3D8BFD, LIVE = 0xFF2FB36B, WARN = 0xFFE0A030;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private TextView statusView, transcriptView, infoView;
    private final Button[] modeButtons = new Button[4];
    private boolean started = false;

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        getWindow().setStatusBarColor(BG);
        setContentView(buildUi());
        // the folders install_apk.sh pushes the models into: created by the app so the app owns them
        java.io.File data = getExternalFilesDir(null);
        if (data != null) { new java.io.File(data, "model").mkdirs(); new java.io.File(data, "voices").mkdirs(); }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED)
            requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO, Manifest.permission.POST_NOTIFICATIONS}, 1);
        else startService();
    }

    @Override public void onRequestPermissionsResult(int code, String[] perms, int[] res) {
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) startService();
        else statusView.setText("Microphone permission is needed. Allow it in Settings → Apps → LingualBridge.");
    }

    private void startService() {
        if (started) return;
        started = true;
        startForegroundService(new Intent(this, TranslatorService.class));
    }

    private void press(char key) {
        if (!started) { startService(); }
        startForegroundService(new Intent(this, TranslatorService.class)
                .setAction(TranslatorService.ACTION_PRESS).putExtra(TranslatorService.EXTRA_KEY, String.valueOf(key)));
    }

    @Override protected void onResume() { super.onResume(); ui.post(refresh); }
    @Override protected void onPause() { super.onPause(); ui.removeCallbacks(refresh); }

    private final Runnable refresh = new Runnable() {
        @Override public void run() {
            String st = TranslatorService.status;
            statusView.setText(st);
            int live = TranslatorService.liveMode;
            statusView.setTextColor(st.startsWith("Live") ? LIVE : st.startsWith("Too hot") || st.startsWith("Error") ? WARN : TEXT);
            for (int m = 1; m <= 3; m++) tint(modeButtons[m], m == live ? LIVE : CARD);
            transcriptView.setText(transcript());
            String p = TranslatorService.problem;
            File logs = TranslatorService.logDir;
            infoView.setText((p.isEmpty() ? "" : p + "\n\n") + "Logs: " + (logs == null ? "…" : logs.getPath())
                    + "\nModels: " + (TranslatorService.dataDir == null ? "…" : TranslatorService.dataDir.getPath()));
            ui.postDelayed(this, 500);
        }
    };

    private static final java.util.regex.Pattern HEAD = java.util.regex.Pattern.compile("^\\[\\s*\\d+\\]\\s+(\\w+)->(\\w+)");

    /** The last utterances, from the translator's live output (translator.log): "[n] en->vi ...", "heard:", "said:". */
    private String transcript() {
        File logs = TranslatorService.logDir;
        if (logs == null) return "";
        String text = TranslatorService.tail(new File(logs, "translator.log"), 24000);
        int run = text.lastIndexOf("\n=== ");                       // this run only
        if (run >= 0) text = text.substring(run);
        java.util.ArrayList<String> items = new java.util.ArrayList<>();
        String dir = "", heard = "";
        for (String l : text.split("\n")) {
            java.util.regex.Matcher m = HEAD.matcher(l);
            if (m.find()) { dir = m.group(1) + " → " + m.group(2); heard = ""; continue; }
            String t = l.trim();
            if (t.startsWith("heard:")) heard = t.substring(6).trim();
            else if (t.startsWith("said:") && !dir.isEmpty()) {
                items.add(dir + "\n  heard: " + heard + "\n  said:  " + t.substring(5).trim());
                dir = "";
            }
        }
        if (items.isEmpty()) return "Translations appear here.";
        StringBuilder out = new StringBuilder();
        for (int i = Math.max(0, items.size() - 6); i < items.size(); i++) out.insert(0, items.get(i) + "\n\n");
        return out.toString().trim();   // newest first
    }

    // ── layout ──────────────────────────────────────────────────────────────────────────────────────────

    private View buildUi() {
        int pad = dp(16);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(BG);
        root.setPadding(pad, pad, pad, pad);
        // Android 15 draws apps edge to edge: keep the content clear of the status and navigation bars
        root.setOnApplyWindowInsetsListener((v, in) -> {
            android.graphics.Insets bars = in.getInsets(android.view.WindowInsets.Type.systemBars());
            v.setPadding(pad + bars.left, pad + bars.top, pad + bars.right, pad + bars.bottom);
            return in;
        });

        TextView title = text("LingualBridge", 22, TEXT);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        root.addView(title);
        root.addView(text("Offline speech translator: everything runs on this phone.", 13, DIM));

        statusView = text("Starting…", 18, TEXT);
        statusView.setPadding(0, dp(14), 0, dp(14));
        root.addView(statusView);

        String[] names = {"", "English ↔ Vietnamese", "Chinese ↔ Vietnamese", "Korean ↔ Vietnamese"};
        for (int m = 1; m <= 3; m++) {
            final char key = (char) ('0' + m);
            Button bt = button(m + "   " + names[m], 18);
            bt.setOnClickListener(v -> press(key));
            modeButtons[m] = bt;
            root.addView(bt, rowParams(dp(64)));
        }

        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        Button vd = button("Vol −", 16), rest = button("Rest", 16), vu = button("Vol +", 16);
        vd.setOnClickListener(v -> press('-'));
        rest.setOnClickListener(v -> press('0'));
        vu.setOnClickListener(v -> press('+'));
        for (Button bt : new Button[]{vd, rest, vu}) {
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, dp(52), 1f);
            lp.setMargins(dp(4), dp(4), dp(4), dp(4));
            row.addView(bt, lp);
        }
        root.addView(row);

        transcriptView = text("", 15, TEXT);
        ScrollView sv = new ScrollView(this);
        sv.addView(transcriptView);
        LinearLayout.LayoutParams sp = new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f);
        sp.setMargins(0, dp(12), 0, dp(8));
        root.addView(sv, sp);

        infoView = text("", 11, DIM);
        root.addView(infoView);
        return root;
    }

    private TextView text(String s, int sp, int color) {
        TextView t = new TextView(this);
        t.setText(s); t.setTextSize(sp); t.setTextColor(color);
        return t;
    }

    private Button button(String s, int sp) {
        Button b = new Button(this);
        b.setText(s); b.setTextSize(sp); b.setTextColor(TEXT); b.setAllCaps(false);
        b.setGravity(Gravity.CENTER_VERTICAL | Gravity.START);
        b.setPadding(dp(18), 0, dp(18), 0);
        tint(b, CARD);
        return b;
    }

    private void tint(Button b, int color) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(color); d.setCornerRadius(dp(12));
        if (color == CARD) d.setStroke(dp(1), 0xFF2E3946);
        b.setBackground(d);
    }

    private LinearLayout.LayoutParams rowParams(int h) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, h);
        lp.setMargins(dp(4), dp(4), dp(4), dp(4));
        return lp;
    }

    private int dp(int v) { return Math.round(v * getResources().getDisplayMetrics().density); }
}
