// envrec.cc -- profile the room and collect our own speech data on the phone.
//
// Runs from `adb shell` (no app): AAudio straight to audioserver. Three modes:
//
//   envrec probe   [--secs 3]
//       Record a few seconds with each Android input preset and report what the
//       stack granted (rate, low-latency, burst) plus noise floor, band energy
//       and clipping. Stay quiet while it runs. Pick the preset with the lowest
//       floor that still sounds natural; VOICE_COMMUNICATION applies noise
//       suppression/AEC, UNPROCESSED applies nothing.
//
//   envrec noise   [--secs 30] [--preset P] [--out DIR]
//       Long ambient recording. Saves DIR/noise_<time>.wav (useful for noise
//       augmentation and VAD tuning) and DIR/noise_<time>.json with level
//       percentiles per band and suggested energy-VAD thresholds.
//
//   envrec collect --lang L --speaker S [--prompts FILE] [--out DIR] [--preset P]
//                  [--max-secs 20] [--auto-stop-ms 1500]
//       Guided recording. For each prompt line (or free speech without --prompts),
//       press Enter to start and Enter to stop (or stop after --auto-stop-ms of
//       silence). Each take goes to DIR/<speaker>_<lang>_<n>.wav (16 kHz mono
//       16-bit) and one line in DIR/manifest.jsonl, in the ASR/ manifest format
//       (audio, text, lang, duration, source, id) plus speaker, preset and the
//       quality numbers (SNR, peak, clipping, noise floor). Keys: Enter = start/stop,
//       r = redo last, s = skip prompt, q = quit. Free-speech takes get text ""
//       and are meant to be transcribed afterwards.
//       Run with a terminal: adb -s <serial> shell -t /data/local/tmp/envrec collect ...
#include <aaudio/AAudio.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

static const int RATE = 16000;

struct Preset { const char * name; aaudio_input_preset_t id; };
static const Preset PRESETS[] = {
    {"voice_recognition",   AAUDIO_INPUT_PRESET_VOICE_RECOGNITION},
    {"unprocessed",         AAUDIO_INPUT_PRESET_UNPROCESSED},
    {"camcorder",           AAUDIO_INPUT_PRESET_CAMCORDER},
    {"voice_communication", AAUDIO_INPUT_PRESET_VOICE_COMMUNICATION},
    {"generic",             AAUDIO_INPUT_PRESET_GENERIC},
};
static aaudio_input_preset_t preset_id(const std::string & n) {
    for (auto & p : PRESETS) if (n == p.name) return p.id;
    std::fprintf(stderr, "unknown preset %s, using voice_recognition\n", n.c_str());
    return AAUDIO_INPUT_PRESET_VOICE_RECOGNITION;
}

// ── capture ──────────────────────────────────────────────────────────────────
struct StreamInfo { int rate = 0, burst = 0, buffer = 0; bool low_latency = false; std::string error; };

class Capture {
public:
    bool open(aaudio_input_preset_t preset, StreamInfo * info) {
        AAudioStreamBuilder * b = nullptr;
        if (AAudio_createStreamBuilder(&b) != AAUDIO_OK) { info->error = "builder"; return false; }
        AAudioStreamBuilder_setDirection(b, AAUDIO_DIRECTION_INPUT);
        AAudioStreamBuilder_setSampleRate(b, RATE);
        AAudioStreamBuilder_setChannelCount(b, 1);
        AAudioStreamBuilder_setFormat(b, AAUDIO_FORMAT_PCM_I16);
        AAudioStreamBuilder_setPerformanceMode(b, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
        AAudioStreamBuilder_setInputPreset(b, preset);
        aaudio_result_t r = AAudioStreamBuilder_openStream(b, &s_);
        AAudioStreamBuilder_delete(b);
        if (r != AAUDIO_OK) { info->error = AAudio_convertResultToText(r); return false; }
        info->rate = AAudioStream_getSampleRate(s_);
        info->burst = AAudioStream_getFramesPerBurst(s_);
        info->buffer = AAudioStream_getBufferSizeInFrames(s_);
        info->low_latency = AAudioStream_getPerformanceMode(s_) == AAUDIO_PERFORMANCE_MODE_LOW_LATENCY;
        if (info->rate != RATE) { info->error = "rate " + std::to_string(info->rate) + " != 16000"; close(); return false; }
        return AAudioStream_requestStart(s_) == AAUDIO_OK;
    }
    // read exactly n samples (blocking); false on error
    bool read(int16_t * dst, size_t n) {
        size_t got = 0;
        while (got < n) {
            aaudio_result_t r = AAudioStream_read(s_, dst + got, n - got, 1000000000LL);
            if (r < 0) return false;
            got += (size_t)r;
        }
        return true;
    }
    int xruns() const { return s_ ? AAudioStream_getXRunCount(s_) : 0; }
    void close() { if (s_) { AAudioStream_requestStop(s_); AAudioStream_close(s_); s_ = nullptr; } }
    ~Capture() { close(); }
private:
    AAudioStream * s_ = nullptr;
};

// ── analysis ─────────────────────────────────────────────────────────────────
static double dbfs(double rms) { return 20.0 * std::log10(rms + 1e-9); }

// 100 ms frame levels: full band, plus <300 Hz (rumble, fans, HVAC) and >3.4 kHz
// (hiss, clatter), split with one-pole filters -- enough to tell what kind of noise
// the room has, which decides between a high-pass, a noise-suppressing preset, or a
// different microphone position.
struct Levels { std::vector<double> all, low, high; double peak = 0; double clip_pct = 0; };

static Levels analyse(const std::vector<int16_t> & x) {
    Levels L;
    const size_t hop = RATE / 10;
    const double a_lo = std::exp(-2.0 * M_PI * 300.0 / RATE), a_hi = std::exp(-2.0 * M_PI * 3400.0 / RATE);
    double lp = 0, lp2 = 0;
    size_t clip = 0;
    double s_all = 0, s_lo = 0, s_hi = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double v = x[i] / 32768.0;
        lp = (1 - a_lo) * v + a_lo * lp;          // < 300 Hz
        lp2 = (1 - a_hi) * v + a_hi * lp2;        // < 3.4 kHz
        const double hi = v - lp2;                // > 3.4 kHz
        s_all += v * v; s_lo += lp * lp; s_hi += hi * hi;
        L.peak = std::max(L.peak, std::fabs(v));
        if (std::abs((int)x[i]) >= 32700) ++clip;
        if ((i + 1) % hop == 0) {
            L.all.push_back(dbfs(std::sqrt(s_all / hop)));
            L.low.push_back(dbfs(std::sqrt(s_lo / hop)));
            L.high.push_back(dbfs(std::sqrt(s_hi / hop)));
            s_all = s_lo = s_hi = 0;
        }
    }
    L.clip_pct = x.empty() ? 0 : 100.0 * clip / x.size();
    return L;
}
static double pct(std::vector<double> v, double p) {
    if (v.empty()) return -120;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)(p * (v.size() - 1) + 0.5))];
}

static void wav_write(const std::string & p, const std::vector<int16_t> & x) {
    std::ofstream f(p, std::ios::binary);
    auto w32 = [&](uint32_t v) { f.write((char *)&v, 4); };
    auto w16 = [&](uint16_t v) { f.write((char *)&v, 2); };
    const uint32_t db = (uint32_t)(x.size() * 2);
    f.write("RIFF", 4); w32(36 + db); f.write("WAVE", 4); f.write("fmt ", 4); w32(16); w16(1); w16(1);
    w32(RATE); w32(RATE * 2); w16(2); w16(16); f.write("data", 4); w32(db);
    f.write((const char *)x.data(), db);
}

static std::string json_str(const std::string & s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
        else if (c == '\n') o += "\\n";
        else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += (char)c;
    }
    return o + "\"";
}
static std::string stamp() {
    char b[32]; std::time_t t = std::time(nullptr);
    std::strftime(b, sizeof b, "%Y%m%d-%H%M%S", std::localtime(&t));
    return b;
}

// ── args ─────────────────────────────────────────────────────────────────────
struct Args {
    std::string mode, preset = "voice_recognition", out = "/data/local/tmp/envrec", prompts, lang, speaker;
    double secs = -1, max_secs = 20; int auto_stop_ms = 1500;
};
static Args parse(int argc, char ** argv) {
    Args a;
    if (argc > 1) a.mode = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string k = argv[i];
        auto v = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (k == "--secs") a.secs = std::atof(v().c_str());
        else if (k == "--preset") a.preset = v();
        else if (k == "--out") a.out = v();
        else if (k == "--prompts") a.prompts = v();
        else if (k == "--lang") a.lang = v();
        else if (k == "--speaker") a.speaker = v();
        else if (k == "--max-secs") a.max_secs = std::atof(v().c_str());
        else if (k == "--auto-stop-ms") a.auto_stop_ms = std::atoi(v().c_str());
    }
    return a;
}

// ── probe ────────────────────────────────────────────────────────────────────
static int do_probe(const Args & a) {
    const double secs = a.secs > 0 ? a.secs : 3;
    std::printf("probe: %.0f s per preset -- stay quiet\n\n", secs);
    std::printf("%-20s %5s %6s %6s | %8s %8s %8s | %8s %8s | %6s\n", "preset", "rate", "lowlat", "burst",
                "floor", "median", "p90", "<300Hz", ">3.4kHz", "clip%");
    for (auto & p : PRESETS) {
        Capture c; StreamInfo si;
        if (!c.open(p.id, &si)) { std::printf("%-20s unavailable: %s\n", p.name, si.error.c_str()); continue; }
        std::vector<int16_t> x((size_t)(secs * RATE));
        std::vector<int16_t> settle(RATE / 4);            // let AGC / NS settle
        if (!c.read(settle.data(), settle.size()) || !c.read(x.data(), x.size())) { std::printf("%-20s read failed\n", p.name); continue; }
        Levels L = analyse(x);
        std::printf("%-20s %5d %6s %6d | %8.1f %8.1f %8.1f | %8.1f %8.1f | %6.3f\n", p.name, si.rate,
                    si.low_latency ? "yes" : "no", si.burst, pct(L.all, .1), pct(L.all, .5), pct(L.all, .9),
                    pct(L.low, .5), pct(L.high, .5), L.clip_pct);
    }
    std::printf("\nlevels in dBFS. floor = 10th percentile of 100 ms frames. A quiet room is below -60.\n");
    return 0;
}

// ── noise ────────────────────────────────────────────────────────────────────
static int do_noise(const Args & a) {
    const double secs = a.secs > 0 ? a.secs : 30;
    mkdir(a.out.c_str(), 0755);
    Capture c; StreamInfo si;
    if (!c.open(preset_id(a.preset), &si)) { std::fprintf(stderr, "open failed: %s\n", si.error.c_str()); return 1; }
    std::printf("recording %.0f s of room noise (preset %s) -- normal background, nobody talking to the phone\n", secs, a.preset.c_str());
    std::vector<int16_t> x((size_t)(secs * RATE));
    if (!c.read(x.data(), x.size())) { std::fprintf(stderr, "read failed\n"); return 1; }
    Levels L = analyse(x);
    const std::string base = a.out + "/noise_" + stamp();
    wav_write(base + ".wav", x);
    // energy-VAD suggestion: the VAD's absolute floor should sit above the room's
    // loud-ish frames (p90), and onset needs headroom over the median.
    const double p90 = pct(L.all, .9), med = pct(L.all, .5);
    const double abs_floor = std::pow(10.0, (p90 + 3.0) / 20.0);
    std::ofstream j(base + ".json");
    j << "{\"preset\":" << json_str(a.preset) << ",\"secs\":" << secs << ",\"xruns\":" << c.xruns()
      << ",\"dbfs\":{\"p10\":" << pct(L.all, .1) << ",\"median\":" << med << ",\"p90\":" << p90 << ",\"max\":" << pct(L.all, 1)
      << "},\"low_band_median\":" << pct(L.low, .5) << ",\"high_band_median\":" << pct(L.high, .5)
      << ",\"peak\":" << L.peak << ",\"clip_pct\":" << L.clip_pct
      << ",\"suggested_vad\":{\"absolute_floor\":" << abs_floor << ",\"note\":\"energy VAD only; a neural VAD is recommended above -45 dBFS median\"}}\n";
    std::printf("floor %.1f / median %.1f / p90 %.1f / max %.1f dBFS;  <300 Hz %.1f, >3.4 kHz %.1f\n",
                pct(L.all, .1), med, p90, pct(L.all, 1), pct(L.low, .5), pct(L.high, .5));
    std::printf("%s\n", med > -45 ? "LOUD room: an energy VAD will misfire; use a neural VAD and/or the voice_communication preset"
                                  : med > -60 ? "moderate room: energy VAD workable with the suggested absolute_floor"
                                              : "quiet room");
    std::printf("saved %s.wav and %s.json\n", base.c_str(), base.c_str());
    return 0;
}

// ── collect ──────────────────────────────────────────────────────────────────
static int do_collect(const Args & a) {
    if (a.lang.empty() || a.speaker.empty()) { std::fprintf(stderr, "collect needs --lang and --speaker\n"); return 2; }
    std::vector<std::string> prompts;
    if (!a.prompts.empty()) {
        std::ifstream f(a.prompts);
        for (std::string l; std::getline(f, l);) if (!l.empty() && l[0] != '#') prompts.push_back(l);
        if (prompts.empty()) { std::fprintf(stderr, "no prompts in %s\n", a.prompts.c_str()); return 1; }
    }
    mkdir(a.out.c_str(), 0755);
    const std::string manifest = a.out + "/manifest.jsonl";
    int n = 0;
    { std::ifstream m(manifest); for (std::string l; std::getline(m, l);) ++n; }   // continue numbering

    Capture c; StreamInfo si;
    if (!c.open(preset_id(a.preset), &si)) { std::fprintf(stderr, "open failed: %s\n", si.error.c_str()); return 1; }

    // background reader: always draining the stream, so a take starts instantly
    std::mutex m; std::vector<int16_t> take; std::atomic<bool> recording{false}, run{true};
    std::atomic<double> live_db{-120};
    std::thread rd([&] {
        std::vector<int16_t> blk(RATE / 50);   // 20 ms
        while (run) {
            if (!c.read(blk.data(), blk.size())) break;
            double acc = 0; for (auto s : blk) acc += (double)s * s;
            live_db = dbfs(std::sqrt(acc / blk.size()) / 32768.0);
            if (recording) { std::lock_guard<std::mutex> l(m); take.insert(take.end(), blk.begin(), blk.end()); }
        }
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(400));   // let the level meter fill
    std::printf("collect: lang=%s speaker=%s preset=%s -> %s\n", a.lang.c_str(), a.speaker.c_str(), a.preset.c_str(), a.out.c_str());
    std::printf("Enter = start/stop · r = redo last · s = skip · q = quit\n");
    size_t pi = 0; std::string last_wav;
    char line[256];
    while (prompts.empty() || pi < prompts.size()) {
        const std::string text = prompts.empty() ? "" : prompts[pi];
        if (!prompts.empty()) std::printf("\n[%zu/%zu] %s\n", pi + 1, prompts.size(), text.c_str());
        else std::printf("\n[free speech #%d] speak naturally\n", n + 1);
        std::printf("  room now %.1f dBFS. Enter to start > ", live_db.load()); std::fflush(stdout);
        if (!std::fgets(line, sizeof line, stdin)) break;
        if (line[0] == 'q') break;
        if (line[0] == 's') { ++pi; continue; }
        if (line[0] == 'r') {
            if (last_wav.empty()) { std::printf("  nothing to redo\n"); continue; }
            // drop the previous take: its WAV and its manifest line, then ask that prompt again
            std::remove(last_wav.c_str());
            std::vector<std::string> keep;
            { std::ifstream in(manifest); for (std::string l; std::getline(in, l);) keep.push_back(l); }
            if (!keep.empty()) keep.pop_back();
            { std::ofstream o(manifest); for (auto & l : keep) o << l << "\n"; }
            --n; last_wav.clear();
            if (!prompts.empty() && pi > 0) --pi;
            std::printf("  previous take removed\n");
            continue;
        }

        // noise reference: the 300 ms just before the take starts
        { std::lock_guard<std::mutex> l(m); take.clear(); }
        recording = true;
        std::printf("  recording… Enter to stop (auto-stop after %d ms of silence, max %.0f s)\n", a.auto_stop_ms, a.max_secs);
        std::atomic<bool> stop{false};
        std::thread kb([&] { char b[64]; if (std::fgets(b, sizeof b, stdin)) stop = true; });
        const auto t0 = std::chrono::steady_clock::now();
        double floor_db = live_db.load(); bool spoke = false; int quiet_ms = 0;
        while (!stop) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const double d = live_db.load();
            if (secs < 0.3) floor_db = std::min(floor_db, d);
            if (d > floor_db + 12) { spoke = true; quiet_ms = 0; } else if (spoke) quiet_ms += 20;
            if ((spoke && quiet_ms >= a.auto_stop_ms) || secs >= a.max_secs) break;
        }
        recording = false;
        if (!stop) std::printf("  (auto-stopped; press Enter to continue)\n");
        kb.join();
        std::vector<int16_t> x; { std::lock_guard<std::mutex> l(m); x.swap(take); }
        if (x.size() < RATE / 2) { std::printf("  too short, not saved\n"); continue; }

        Levels L = analyse(x);
        const double noise = pct(L.all, .1), speech = pct(L.all, .9);
        char id[96]; std::snprintf(id, sizeof id, "%s_%s_%05d", a.speaker.c_str(), a.lang.c_str(), ++n);
        const std::string wav = a.out + "/" + id + ".wav";
        wav_write(wav, x);
        last_wav = wav;
        std::ofstream mf(manifest, std::ios::app);
        mf << "{\"audio\":" << json_str(wav) << ",\"text\":" << json_str(text) << ",\"lang\":" << json_str(a.lang)
           << ",\"duration\":" << x.size() / (double)RATE << ",\"source\":\"envrec\",\"id\":" << json_str(id)
           << ",\"speaker\":" << json_str(a.speaker) << ",\"preset\":" << json_str(a.preset)
           << ",\"scripted\":" << (text.empty() ? "false" : "true")
           << ",\"snr_db\":" << speech - noise << ",\"noise_dbfs\":" << noise << ",\"peak_dbfs\":" << dbfs(L.peak)
           << ",\"clip_pct\":" << L.clip_pct << "}\n";
        std::printf("  saved %s  %.1f s  SNR %.1f dB  peak %.1f dBFS%s%s\n", id, x.size() / (double)RATE, speech - noise,
                    dbfs(L.peak), L.clip_pct > 0.1 ? "  ⚠ CLIPPING: move back or speak softer" : "",
                    speech - noise < 15 ? "  ⚠ low SNR: move closer / quieter spot" : "");
        ++pi;
    }
    const int xr = c.xruns();
    run = false; rd.join(); c.close();
    std::printf("\n%d takes in %s (xruns %d)\n", n, manifest.c_str(), xr);
    return 0;
}

int main(int argc, char ** argv) {
    Args a = parse(argc, argv);
    if (a.mode == "probe") return do_probe(a);
    if (a.mode == "noise") return do_noise(a);
    if (a.mode == "collect") return do_collect(a);
    std::fprintf(stderr,
        "envrec probe   [--secs 3]\n"
        "envrec noise   [--secs 30] [--preset P] [--out DIR]\n"
        "envrec collect --lang L --speaker S [--prompts FILE] [--out DIR] [--preset P] [--max-secs 20] [--auto-stop-ms 1500]\n"
        "presets: voice_recognition (default), unprocessed, camcorder, voice_communication, generic\n");
    return 2;
}
